"""
动态多生命周期 LCA-MFA 耦合模型计算器
Dynamic Multi-lifecycle LCA-MFA Coupled Model Calculator

双轨制时间解耦算法：
  - 输入端（历史账）：闭环等效假说，以产品微观寿命 l_p 为步长
  - 输出端（未来账）：开环链式替代，以宏观元素社会停留时间 l_e 为步长

Usage:
  直接运行：python lca_mfa_model.py
  作为模块：from lca_mfa_model import run_model
"""

import math
from typing import Dict, Tuple

import matplotlib.pyplot as plt
import matplotlib.ticker as mticker
import numpy as np
import pandas as pd

# ── 中文字体（Windows 优先 Microsoft YaHei，fallback DejaVu Sans）──────────
plt.rcParams["font.family"] = ["Microsoft YaHei", "SimHei", "DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False


# ═══════════════════════════════════════════════════════════════════════════════
# 模块二：数据预处理 ── 步骤 0 归一化
# ═══════════════════════════════════════════════════════════════════════════════

def step0_normalize(
    E_primary_compound: float,
    E_process_compound: float,
    w: float,
) -> Tuple[float, float]:
    """
    将化合物级 LCI 因子折算为纯元素级因子。

    Parameters
    ----------
    E_primary_compound : 载体化合物的原生排放因子
    E_process_compound : 载体化合物的再生工艺排放因子
    w                  : 元素在载体化合物中的质量占比 (0, 1)

    Returns
    -------
    E_primary, E_process : 纯元素级排放因子
    """
    return E_primary_compound / w, E_process_compound / w


# ═══════════════════════════════════════════════════════════════════════════════
# 模块三：核心计算引擎
# ═══════════════════════════════════════════════════════════════════════════════

def step1_historical_cycles(T_produce: int, T_start: int, l_p: int) -> int:
    """
    步骤 1：计算输入端历史循环代数 i_k

        i_k = floor((T_produce - T_start) / l_p),  下限截断为 0
    """
    return max(0, math.floor((T_produce - T_start) / l_p))


def step2_f_PR(
    i_k: int,
    T_start: int,
    l_p: int,
    PR: Dict[int, float],
) -> float:
    """
    步骤 2：计算输入端历史负荷分配系数 f(PR)

    公式：
        f(PR) = [ Σ_{m=0}^{i_k} (1 - PR_m) · Π_{x=m+1}^{i_k} PR_x ] · (1 - PR_{i_k+1})

    世代-年份映射：gen m  →  year = T_start + m · l_p
    边界规定：
        · PR_0 = 0  （初始无回收，全原生投入）
        · 当连乘下限 > 上限时，连乘值恒取 1.0
    """

    def pr(gen: int) -> float:
        """按世代索引查 PR；gen=0 强制返回 0。"""
        if gen == 0:
            return 0.0
        return PR.get(T_start + gen * l_p, 0.0)

    sum_term = 0.0
    for m in range(i_k + 1):
        # 内层连乘: Π_{x=m+1}^{i_k} PR_x
        prod_inner = 1.0
        for x in range(m + 1, i_k + 1):   # 当 m == i_k 时循环为空 → prod = 1.0
            prod_inner *= pr(x)
        sum_term += (1.0 - pr(m)) * prod_inner

    return sum_term * (1.0 - pr(i_k + 1))


def step3_f_NR(
    j: int,
    T_start: int,
    l_e: int,
    NR: Dict[int, float],
) -> Tuple[float, int]:
    """
    步骤 3：计算输出端未来动态抵扣系数 f(NR)

    公式：
        t_n = j + n · l_e
        f(NR) = Σ_{n=0}^{N} [ Π_{m=0}^{n-1} NR(t_m) ] · (1 - NR(t_n))

    截断规则（N）：
        · (j - T_start) < l_e   →  N = 1  （产业刚起步）
        · (j - T_start) >= l_e  →  N = 2  （产业已成熟）

    当 Π 下限 > 上限时，连乘值恒取 1.0。
    """
    N = 1 if (j - T_start) < l_e else 2

    def nr(year: int) -> float:
        return NR.get(year, 0.0)

    f_NR = 0.0
    for n in range(N + 1):
        t_n = j + n * l_e
        # 外层连乘: Π_{m=0}^{n-1} NR(t_m)
        prod_outer = 1.0
        for m in range(n):               # 当 n == 0 时循环为空 → prod = 1.0
            prod_outer *= nr(j + m * l_e)
        f_NR += prod_outer * (1.0 - nr(t_n))

    return f_NR, N


def compute_element(
    element: str,
    params: Dict,
    PR: Dict[int, float],
    NR: Dict[int, float],
    T_produce: int,
    l_p: int,
    j: int,
) -> Dict:
    """
    对单一元素执行完整四步计算，返回包含所有中间量的字典。
    """
    T_start = params["T_start"]
    l_e     = params["l_e"]
    M       = params["M"]
    w       = params["w"]
    q       = params["q"]

    # 步骤 0 ── 归一化
    E_primary, E_process = step0_normalize(
        params["E_primary_compound"], params["E_process_compound"], w
    )

    # 步骤 1 ── 历史代数
    i_k = step1_historical_cycles(T_produce, T_start, l_p)

    # 步骤 2 ── 输入端
    f_PR  = step2_f_PR(i_k, T_start, l_p, PR)
    E_mat = f_PR * E_primary * (q ** i_k) + E_process

    # 步骤 3 ── 输出端
    f_NR, N = step3_f_NR(j, T_start, l_e, NR)
    E_sub   = f_NR * E_primary * (q ** (i_k + 1))

    # 步骤 4 ── 净效益
    E_net  = E_mat - E_sub
    impact = E_net * M

    return {
        # ── 基本参数
        "element"            : element,
        "T_start"            : T_start,
        "l_e (yr)"           : l_e,
        "M (kg)"             : M,
        "w"                  : w,
        "q"                  : q,
        # ── 步骤 0
        "E_primary (元素)"   : E_primary,
        "E_process (元素)"   : E_process,
        # ── 步骤 1
        "① i_k"             : i_k,
        # ── 步骤 2
        "② f(PR)"           : f_PR,
        "② E_materialsrecovery": E_mat,
        # ── 步骤 3
        "③ N"               : N,
        "③ f(NR)"           : f_NR,
        "③ E_substituted"   : E_sub,
        # ── 步骤 4
        "④ E_recovery_unit" : E_net,
        "④ Impact"          : impact,
    }


def run_model(
    T_produce: int,
    l_p: int,
    elements_data: Dict,
    PR_series: Dict[str, Dict[int, float]],
    NR_series: Dict[str, Dict[int, float]],
) -> Tuple[pd.DataFrame, int]:
    """
    主计算引擎：对字典中所有元素批量执行 LCA-MFA 耦合计算。

    Parameters
    ----------
    T_produce      : 产品生产年份
    l_p            : 产品使用寿命（年）
    elements_data  : 元素参数字典，格式见示例数据块
    PR_series      : 物理回收率序列 {element: {year: rate}}
    NR_series      : 宏观精炼废料掺比序列 {element: {year: rate}}

    Returns
    -------
    results_df : 包含所有中间量与最终结果的 DataFrame
    j          : 评价基准年份（= T_produce + l_p）
    """
    j = T_produce + l_p
    records = [
        compute_element(
            el, params,
            PR_series.get(el, {}),
            NR_series.get(el, {}),
            T_produce, l_p, j,
        )
        for el, params in elements_data.items()
    ]
    return pd.DataFrame(records), j


# ═══════════════════════════════════════════════════════════════════════════════
# 模块四：可视化
# ═══════════════════════════════════════════════════════════════════════════════

def visualize_results(
    df: pd.DataFrame,
    j: int,
    unit: str = "kg CO₂eq",
    save_path: str = "lca_mfa_results.png",
) -> None:
    """
    三联图可视化：
      左  ── 输入 / 输出端负荷对比柱状图
      中  ── 净效益单元值 E_recovery_unit
      右  ── 总环境影响 Impact = E_recovery_unit × M
    """
    elements = df["element"].tolist()
    E_mat    = df["② E_materialsrecovery"].values
    E_sub    = df["③ E_substituted"].values
    E_net    = df["④ E_recovery_unit"].values
    impact   = df["④ Impact"].values

    x     = np.arange(len(elements))
    w_bar = 0.38

    fig, axes = plt.subplots(1, 3, figsize=(17, 6))
    fig.suptitle(
        f"动态多生命周期 LCA-MFA 耦合模型  ·  评价基准年 {j}",
        fontsize=14, fontweight="bold", y=1.01,
    )

    # ── 颜色方案 ──────────────────────────────────────────────────────────────
    C_input  = "#D95F02"   # 输入端（橙红）
    C_output = "#1B9E77"   # 输出端抵扣（蓝绿）
    C_neg    = "#2ca02c"   # 净收益（绿）
    C_pos    = "#d62728"   # 净负荷（红）

    def add_val_labels(ax, rects, fmt="{:.3f}"):
        """在柱子顶端添加数值标签。"""
        y_range = ax.get_ylim()[1] - ax.get_ylim()[0]
        for r in rects:
            h = r.get_height()
            ax.text(
                r.get_x() + r.get_width() / 2,
                h + y_range * 0.015,
                fmt.format(h),
                ha="center", va="bottom", fontsize=8,
            )

    # ── 左图：输入端 vs 输出端 ────────────────────────────────────────────────
    ax1 = axes[0]
    b1 = ax1.bar(x - w_bar / 2, E_mat, w_bar, label="输入端负荷\n$E_{materialsrecovery}$",
                 color=C_input,  alpha=0.85, edgecolor="white")
    b2 = ax1.bar(x + w_bar / 2, E_sub, w_bar, label="输出端抵扣\n$E_{substituted}$",
                 color=C_output, alpha=0.85, edgecolor="white")
    ax1.set_xticks(x); ax1.set_xticklabels(elements, fontsize=11)
    ax1.set_ylabel(f"单位排放 ({unit} / kg 元素)")
    ax1.set_title("① 输入端负荷  vs  ② 输出端抵扣")
    ax1.legend(fontsize=9, loc="upper right")
    ax1.axhline(0, color="black", linewidth=0.8, linestyle="--")
    ax1.yaxis.set_major_formatter(mticker.FormatStrFormatter("%.2f"))
    add_val_labels(ax1, list(b1) + list(b2))

    # ── 中图：净效益单元值 ────────────────────────────────────────────────────
    ax2 = axes[1]
    colors2 = [C_neg if v <= 0 else C_pos for v in E_net]
    b3 = ax2.bar(elements, E_net, color=colors2, alpha=0.88, edgecolor="white", linewidth=1.2)
    ax2.axhline(0, color="black", linewidth=1.0)
    ax2.set_title("③ 净效益单元值 $E_{recovery\\_unit}$")
    ax2.set_ylabel(f"净排放 ({unit} / kg 元素)")
    ax2.yaxis.set_major_formatter(mticker.FormatStrFormatter("%.3f"))
    for rect, val in zip(b3, E_net):
        h   = rect.get_height()
        y_r = ax2.get_ylim()[1] - ax2.get_ylim()[0]
        off = y_r * 0.015 if h >= 0 else -y_r * 0.015
        va  = "bottom" if h >= 0 else "top"
        ax2.text(rect.get_x() + rect.get_width() / 2, h + off,
                 f"{val:.4f}", ha="center", va=va, fontsize=8.5, fontweight="bold")

    # ── 右图：总环境影响 ──────────────────────────────────────────────────────
    ax3 = axes[2]
    colors3 = [C_neg if v <= 0 else C_pos for v in impact]
    b4 = ax3.bar(elements, impact, color=colors3, alpha=0.88, edgecolor="white", linewidth=1.2)
    ax3.axhline(0, color="black", linewidth=1.0)
    ax3.set_title(f"④ 总环境影响  $Impact = E_{{recovery\\_unit}} \\times M$")
    ax3.set_ylabel(f"总影响 ({unit})")
    ax3.yaxis.set_major_formatter(mticker.ScalarFormatter(useMathText=True))
    ax3.ticklabel_format(axis="y", style="sci", scilimits=(-3, 3))
    for rect, val in zip(b4, impact):
        h   = rect.get_height()
        y_r = ax3.get_ylim()[1] - ax3.get_ylim()[0]
        off = y_r * 0.015 if h >= 0 else -y_r * 0.015
        va  = "bottom" if h >= 0 else "top"
        ax3.text(rect.get_x() + rect.get_width() / 2, h + off,
                 f"{val:.2e}", ha="center", va=va, fontsize=8, fontweight="bold")

    plt.tight_layout()
    plt.savefig(save_path, dpi=150, bbox_inches="tight")
    print(f"[图表] 已保存至 {save_path}")
    plt.show()


# ═══════════════════════════════════════════════════════════════════════════════
# 示例数据 & 主程序入口
# ═══════════════════════════════════════════════════════════════════════════════

# ── 全局时间参数 ─────────────────────────────────────────────────────────────
T_produce = 2022   # 产品生产年份
l_p       = 3      # 产品使用寿命（年）
# j = T_produce + l_p = 2025  ← 在 run_model 内部自动计算

# ── 元素参数字典 ──────────────────────────────────────────────────────────────
# 键:  元素符号
# 值:  T_start            宏观规模化回收起始年
#       l_e               元素宏观社会停留时间（年）
#       M                 单台产品中该纯元素绝对质量 (kg)
#       w                 元素在 LCI 载体化合物中的质量占比（纯小数）
#       q                 单次循环品质保留系数（金属 = 1.0）
#       E_primary_compound  载体化合物原生排放因子（如 kg CO₂eq / kg compound）
#       E_process_compound  载体化合物再生工艺排放因子
ELEMENTS_DATA = {
    "Co": {
        "T_start"            : 2015,
        "l_e"                : 15,
        "M"                  : 0.005,     # kg
        "w"                  : 0.2024,    # Co 在 LiCoO₂ 中的质量占比
        "q"                  : 1.0,
        "E_primary_compound" : 65.0,      # kg CO₂eq / kg LiCoO₂
        "E_process_compound" : 5.0,
    },
    "Li": {
        "T_start"            : 2012,
        "l_e"                : 10,
        "M"                  : 0.002,
        "w"                  : 0.1878,    # Li 在 LiCoO₂ 中的质量占比
        "q"                  : 1.0,
        "E_primary_compound" : 12.0,
        "E_process_compound" : 2.5,
    },
    "Nd": {
        "T_start"            : 2018,
        "l_e"                : 20,
        "M"                  : 0.001,
        "w"                  : 0.8573,    # Nd 在 Nd₂O₃ 中的质量占比
        "q"                  : 1.0,
        "E_primary_compound" : 35.0,
        "E_process_compound" : 8.0,
    },
}

# ── PR 序列：物理回收率 {year: rate} ──────────────────────────────────────────
# 世代 m 对应年份 = T_start + m × l_p（世代 0 由模型内部强制设为 0，无需填写）
PR_SERIES = {
    #   Co: T_start=2015, l_p=3  →  gen1=2018, gen2=2021, gen3=2024, gen4=2027 …
    "Co": {2018: 0.30, 2021: 0.50, 2024: 0.65, 2027: 0.75, 2030: 0.80},
    #   Li: T_start=2012, l_p=3  →  gen1=2015, gen2=2018, gen3=2021, gen4=2024 …
    "Li": {2015: 0.20, 2018: 0.40, 2021: 0.55, 2024: 0.68, 2027: 0.75},
    #   Nd: T_start=2018, l_p=3  →  gen1=2021, gen2=2024, gen3=2027 …
    "Nd": {2021: 0.15, 2024: 0.35, 2027: 0.50},
}

# ── NR 序列：宏观精炼废料掺比 {year: rate} ────────────────────────────────────
# 年份由 j + n × l_e 决定（在 step3_f_NR 中动态查询）
NR_SERIES = {
    "Co": {2025: 0.25, 2040: 0.40, 2055: 0.55},  # l_e=15 → t0=2025, t1=2040, t2=2055
    "Li": {2025: 0.30, 2035: 0.45, 2045: 0.60},  # l_e=10 → t0=2025, t1=2035, t2=2045
    "Nd": {2025: 0.10, 2045: 0.25, 2065: 0.40},  # l_e=20 → t0=2025, t1=2045, t2=2065
}


# ── 中间结果表展示列顺序 ─────────────────────────────────────────────────────
INTERMEDIATE_COLS = [
    "element",
    "T_start", "l_e (yr)",
    "E_primary (元素)", "E_process (元素)",
    "① i_k",
    "② f(PR)",   "② E_materialsrecovery",
    "③ N",       "③ f(NR)",       "③ E_substituted",
    "④ E_recovery_unit", "④ Impact",
]


def print_intermediate_table(df: pd.DataFrame) -> None:
    """以转置格式打印中间计算结果表，便于核对每个元素的完整计算链。"""
    display_df = df[INTERMEDIATE_COLS].set_index("element").T

    # 格式化浮点列
    fmt_cols = display_df.index.tolist()
    with pd.option_context(
        "display.max_columns", None,
        "display.width", 120,
        "display.float_format", "{:.6f}".format,
    ):
        print(display_df.to_string())


def main() -> None:
    print("=" * 70)
    print("  动态多生命周期 LCA-MFA 耦合模型计算器")
    print("=" * 70)
    print(f"  产品生产年 T_produce = {T_produce}")
    print(f"  产品寿命   l_p       = {l_p} 年")
    print(f"  评价基准年 j         = {T_produce + l_p}")
    print()

    # ── 运行模型 ─────────────────────────────────────────────────────────────
    results_df, j = run_model(T_produce, l_p, ELEMENTS_DATA, PR_SERIES, NR_SERIES)

    # ── 打印中间量表 ─────────────────────────────────────────────────────────
    print("【中间计算结果表（转置视图，每列为一个变量，每行为一种元素）】")
    print("-" * 70)
    print_intermediate_table(results_df)
    print()

    # ── 打印最终汇总 ─────────────────────────────────────────────────────────
    print("【最终结果汇总】")
    print("-" * 70)
    summary = results_df[["element", "M (kg)", "④ E_recovery_unit", "④ Impact"]].copy()
    summary.columns = ["元素", "质量 M (kg)", "E_recovery_unit", "Impact (kg CO₂eq)"]
    print(summary.to_string(index=False, float_format="{:.6f}".format))
    print()
    total = results_df["④ Impact"].sum()
    print(f"  ➤ 所有元素 Impact 之和 = {total:.4e} kg CO₂eq")
    print()

    # ── 可视化 ───────────────────────────────────────────────────────────────
    visualize_results(results_df, j)


if __name__ == "__main__":
    main()
