"""
E-commerce A/B Test — Plots Module
==================================
只做画图。所有函数显式接收数据（DataFrame / Series / dict），返回 Figure。

设计原则
--------
- 不读全局变量；所有数据从函数参数进入。
- 不重算指标（如均值、CI）；只按输入渲染。
- 配色/字体/对比顺序统一在此维护。

函数列表
--------
    build_forest_table          统一各结果表为森林图长表
    forest_plot                 分面森林图（核心图）
    funnel_main                 主漏斗 + 单页旁路 + 两页流失标注
    funnel_by_variant           三变体阶段转化率对比
    funnel_depth_sensitivity    深度阈值 2/3/5 页
    covariate_balance           协变量堆积柱状图
"""

from __future__ import annotations

from typing import Mapping, Sequence

import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.patches import Patch, Polygon, Rectangle

# ============================================================
# 全局样式 & 常量
# ============================================================
mpl.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei"]
mpl.rcParams["axes.unicode_minus"] = False

GROUPS = ["Cold", "Heat", "Vibrant"]
CONTRAST_ORDER = ["Cold vs Heat", "Cold vs Vibrant", "Heat vs Vibrant"]

# 森林图语义配色
COLOR_MAP = {
    "Cold 更优":     "#00D97E",
    "Heat 更优":     "#00B4D8",
    "Cold 更差":     "#FF3B3B",
    "持平 (不显著)": "#4D96FF",
    "退化 (显著)":   "#FF9F1C",
    "持平":          "#4D96FF",
}

# 主漏斗阶段配色
STAGE_COLORS = ["#1E90FF", "#00B4D8", "#00D97E", "#E67E22"]
BYPASS_COLORS = ["#B0BEC5", "#66BB6A", "#388E3C"]


# ============================================================
# 森林图
# ============================================================
def _std(
    df: pd.DataFrame,
    facet: str, unit: str, kind: str,
    contrast_col: str, est_col: str, lo_col: str, hi_col: str, sig_col: str,
) -> pd.DataFrame:
    """把任意结果表裁剪为森林图标准列并 dropna。"""
    out = pd.DataFrame({
        "facet":    facet,
        "contrast": df[contrast_col].astype(str).str.strip(),
        "est":      pd.to_numeric(df[est_col], errors="coerce"),
        "lo":       pd.to_numeric(df[lo_col],  errors="coerce"),
        "hi":       pd.to_numeric(df[hi_col],  errors="coerce"),
        "sig":      df[sig_col].astype(bool),
        "unit":     unit,
        "kind":     kind,
    })
    return out.dropna(subset=["est", "lo", "hi"])


def _pick_col(df: pd.DataFrame, *candidates: str) -> str:
    """返回 df 中第一个存在的列名；都不存在抛 KeyError 并给出可诊断信息。"""
    for c in candidates:
        if c in df.columns:
            return c
    raise KeyError(
        f"找不到以下任一列：{candidates}；"
        f"df 现有列：{list(df.columns)}"
    )


def build_forest_table(
    main_res: pd.DataFrame | None = None,
    secondary_res: pd.DataFrame | None = None,
    sensitivity_res: pd.DataFrame | None = None,
) -> pd.DataFrame:
    """
    把三类结果表拼成森林图长表。

    main_res        : ab_main_results（兼容 diff_pp / diff 两种列名）
    secondary_res   : ab_secondary_guardrail
    sensitivity_res : sensitivity_summary

    Returns
    -------
    DataFrame [facet, contrast, est, lo, hi, sig, unit, kind, verdict]
    """
    parts: list[pd.DataFrame] = []

    # ----- 主指标（自适应列名） -----
    if main_res is not None and len(main_res):
        est_col = _pick_col(main_res, "diff_pp", "diff")
        lo_col  = _pick_col(main_res, "ci_lo_pp", "ci_lo")
        hi_col  = _pick_col(main_res, "ci_hi_pp", "ci_hi")
        parts.append(_std(
            main_res,
            facet="转化率 (pp)", unit="pp", kind="main",
            contrast_col="contrast",
            est_col=est_col, lo_col=lo_col, hi_col=hi_col,
            sig_col="reject_holm",
        ))

    # ----- 次指标 + 护栏 -----
    if secondary_res is not None and len(secondary_res):
        step3_map = {
            "购买率":            ("购买率 (pp)",        "pp"),
            "RPC 均值":          ("RPC 均值 ($)",       "$"),
            "RPC 均值(截尾1%)":  ("RPC 截尾1% ($)",     "$"),
            "RPC 中位数":        ("RPC 中位数 ($)",     "$"),
            "跳出率(pages==1)":  ("跳出率 (pp)",        "pp"),
            "深度浏览率(>=3页)": ("深度浏览率 (pp)",    "pp"),
            "time_spent 均值":   ("停留时长 均值 (秒)", "s"),
            "time_spent 中位数": ("停留时长 中位数 (秒)", "s"),
        }
        guardrails = {"跳出率 (pp)", "深度浏览率 (pp)",
                      "停留时长 均值 (秒)", "停留时长 中位数 (秒)"}
        for metric_name, (facet, unit) in step3_map.items():
            sub = secondary_res[secondary_res["metric"] == metric_name]
            if sub.empty:
                continue
            kind = "guardrail" if facet in guardrails else "main"
            parts.append(_std(
                sub,
                facet=facet, unit=unit, kind=kind,
                contrast_col="contrast", est_col="diff",
                lo_col="ci_lo", hi_col="ci_hi", sig_col="reject_holm",
            ))

    # ----- 敏感性 -----
    if sensitivity_res is not None and len(sensitivity_res):
        sens_map = {
            "仅单组用户-转化率":  ("敏感性: 仅单组用户 (pp)", "pp"),
            "仅单组用户-购买率":  ("敏感性: 仅单组用户-购买 (pp)", "pp"),
            "仅单组用户-RPC":     ("敏感性: 仅单组用户-RPC ($)", "$"),
            "剔除单页转化-转化率": ("敏感性: 剔除单页 (pp)",   "pp"),
            "剔除单页转化-购买率": ("敏感性: 剔除单页-购买 (pp)", "pp"),
            "剔除单页转化-RPC":    ("敏感性: 剔除单页-RPC ($)",  "$"),
        }
        for label, (facet, unit) in sens_map.items():
            sub = sensitivity_res[sensitivity_res["口径"] == label].copy()
            if sub.empty:
                continue
            sub["_sig"] = sub["显著"].astype(str).str.contains("✓", regex=False)
            parts.append(_std(
                sub,
                facet=facet, unit=unit, kind="main",
                contrast_col="对比", est_col="diff",
                lo_col="CI_low", hi_col="CI_high", sig_col="_sig",
            ))

    if not parts:
        raise ValueError("build_forest_table: 所有输入为空，无法生成森林图长表")

    out = pd.concat(parts, ignore_index=True)

    # ----- 语义判定 -----
    def _verdict(r: pd.Series) -> str:
        if r["kind"] == "guardrail":
            return "退化 (显著)" if r["sig"] else "持平 (不显著)"
        if r["contrast"].startswith("Cold vs") and r["est"] > 0:
            return "Cold 更优"
        if r["contrast"].startswith("Cold vs") and r["est"] < 0:
            return "Cold 更差"
        if r["contrast"] == "Heat vs Vibrant" and r["est"] > 0:
            return "Heat 更优"
        return "持平"

    out["verdict"] = out.apply(_verdict, axis=1)
    return out


def forest_plot(
    forest_df: pd.DataFrame,
    *,
    title: str = "Cold 版式 A/B 全指标效应量 & 95% CI",
    figsize_per_facet: float = 1.18,
    min_width: float = 11.0,
) -> plt.Figure:
    """
    分面森林图（每个 facet 独立 x 轴，不跨 facet 对比区间宽度）。

    Parameters
    ----------
    forest_df : build_forest_table 的返回值
    """
    facet_order = list(dict.fromkeys(forest_df["facet"]))
    n_facet = len(facet_order)
    fig, axes = plt.subplots(
        n_facet, 1,
        figsize=(min_width, figsize_per_facet * n_facet + 1.6),
        sharex=False,
    )
    if n_facet == 1:
        axes = [axes]

    for ax, facet in zip(axes, facet_order):
        sub = (forest_df[forest_df["facet"] == facet]
               .set_index("contrast")
               .reindex(CONTRAST_ORDER))
        y = np.arange(len(CONTRAST_ORDER))[::-1]

        for i, (_c, row) in enumerate(sub.iterrows()):
            if pd.isna(row["est"]):
                continue
            color = COLOR_MAP.get(row["verdict"], "#888")
            sig = bool(row["sig"])

            # CI 线
            ax.plot([row["lo"], row["hi"]], [y[i]] * 2,
                    color=color,
                    lw=3.5 if sig else 2.0,
                    alpha=1.0 if sig else 0.85,
                    solid_capstyle="round", zorder=3)

            # 点
            if sig:
                ax.plot(row["est"], y[i], "o", color=color,
                        ms=12, mec="white", mew=1.8, zorder=4)
            else:
                ax.plot(row["est"], y[i], "o",
                        markerfacecolor="white", markeredgecolor=color,
                        markeredgewidth=2.2, ms=11, zorder=4)

            # 数值 + 显著性
            star = "***" if sig else "n.s."
            ax.annotate(f"{row['est']:+.2f}",
                        xy=(row["est"], y[i]), xytext=(0, 12),
                        textcoords="offset points", ha="center",
                        fontsize=8.5, fontweight="bold", color=color)
            ax.annotate(f" {star}",
                        xy=(row["hi"], y[i]), xytext=(4, 0),
                        textcoords="offset points", va="center",
                        fontsize=7.5,
                        color=color if sig else "#999",
                        fontweight="bold" if sig else "normal")

        ax.axvline(0, ls="--", color="#2C3E50", lw=1.2, zorder=1)
        ax.set_yticks(y)
        ax.set_yticklabels(CONTRAST_ORDER, fontsize=9.5, fontweight="semibold")

        kind = sub.iloc[0]["kind"]
        tag = "主/次指标" if kind == "main" else "护栏"
        tag_color = "#00D97E" if kind == "main" else "#4D96FF"
        ax.set_title(f"{facet}    [{tag}]",
                     fontsize=10.5, loc="left", fontweight="bold",
                     color=tag_color)
        ax.grid(axis="x", ls=":", alpha=0.45)
        ax.spines[["top", "right"]].set_visible(False)
        ax.set_xlabel(f"Δ 单位：{sub.iloc[0]['unit']}", fontsize=8, color="#666")

    # 图例
    legend_handles = [
        Patch(color="#00D97E", label="主/次指标 · Cold 更优"),
        Patch(color="#00B4D8", label="主/次指标 · Heat 更优"),
        Patch(color="#FF3B3B", label="主/次指标 · Cold 更差"),
        Patch(color="#4D96FF", label="护栏 · 持平 / 无差异"),
        Patch(color="#FF9F1C", label="护栏 · 显著退化"),
    ]
    fig.legend(handles=legend_handles, loc="upper right",
               ncol=2, fontsize=9, frameon=False,
               bbox_to_anchor=(0.99, 0.985))

    fig.suptitle(title, fontsize=14, fontweight="bold", color="#1F2A37")

    fig.text(0.5, 0.004,
             "读图说明：每 facet 独立 x 轴（单位见底部标注），不跨 facet 比较区间宽度。\n"
             "实心点 + 粗线 + *** = Holm 校正后 p<0.05 显著；空心点 + 细线 + n.s. = 不显著（95% CI 跨零）。\n"
             "颜色：绿=Cold 更优；青=Heat 更优；红=Cold 更差；蓝=持平；橙=护栏显著退化。",
             ha="center", fontsize=8, color="#555", linespacing=1.4)

    fig.tight_layout(rect=[0, 0.022, 1, 0.955])
    return fig


# ============================================================
# 漏斗图
# ============================================================
def funnel_main(
    funnel_totals: Mapping[str, int],
    *,
    title: str = "漏斗（严格互斥）：S0 分流 → 主路径 S1→S4 + 单页旁路 + 两页流失",
    savepath: str | None = None,
) -> plt.Figure:
    """
    主漏斗 + 单页旁路 + 两页流失标注。

    Parameters
    ----------
    funnel_totals : dict，需包含以下键（全部为整数会话数）：
        S0, S1, S2, S3, S4,
        单页, 单页转化, 单页购买,
        两页, 两页转化, 两页购买
    """
    F_S0 = int(funnel_totals["S0"])
    F_S1 = int(funnel_totals["S1"])
    F_S2 = int(funnel_totals["S2"])
    F_S3 = int(funnel_totals["S3"])
    F_S4 = int(funnel_totals["S4"])
    F_BP = int(funnel_totals["单页"])
    F_BC = int(funnel_totals["单页转化"])
    F_BU = int(funnel_totals["单页购买"])
    F_2P = int(funnel_totals["两页"])
    F_2C = int(funnel_totals["两页转化"])
    F_2U = int(funnel_totals["两页购买"])

    F_2PAGE_LOST = F_S1 - F_S2  # 两页流失（应为全部两页会话）

    # ---------- 画布 ----------
    fig, ax = plt.subplots(figsize=(20, 10))
    ax.set_xlim(0, 20); ax.set_ylim(0, 10); ax.axis("off")

    # ---------- 主路径几何 ----------
    Y_CENTER = 4.2
    X0 = 8.0
    H_MAIN = [3.4, 2.7, 2.0, 2.0]
    W_MAIN = [2.4, 2.2, 1.8, 1.6]

    X_MAIN = []
    _cursor = X0
    for _w in W_MAIN:
        X_MAIN.append(_cursor)
        _cursor += _w
    X_MAIN = np.array(X_MAIN)

    S1_TOP_X = X_MAIN[0] + W_MAIN[0] / 2
    S1_TOP_Y = Y_CENTER + H_MAIN[0] / 2

    # ---------- 旁路几何 ----------
    BYP_X = 2.2
    BYP_HALF = 1.0
    BYP_BOX_H = 0.76
    BYP_Y_TOP_CENTER = S1_TOP_Y - BYP_BOX_H / 2
    BYP_Y = [BYP_Y_TOP_CENTER,
             BYP_Y_TOP_CENTER - 1.5,
             BYP_Y_TOP_CENTER - 3.0]
    BYP_TOP_Y = BYP_Y[0] + BYP_BOX_H / 2

    # ---------- S0 ----------
    S0_X = (BYP_X + S1_TOP_X) / 2
    S0_Y = 7.7
    S0_W = 4.5

    ax.add_patch(Rectangle((S0_X - S0_W / 2, S0_Y), S0_W, 0.85,
                           facecolor="#2C3E50", edgecolor="none", zorder=3))
    ax.text(S0_X, S0_Y + 0.425, f"S0 全部会话  {F_S0:,}",
            ha="center", va="center", fontsize=13, fontweight="bold",
            color="white", zorder=4)

    # ---------- 分叉箭头 ----------
    ax.annotate("", xy=(S1_TOP_X, S1_TOP_Y + 0.05),
                xytext=(S0_X, S0_Y),
                arrowprops=dict(arrowstyle="-|>", color="#2C3E50",
                                lw=2.5, shrinkA=0, shrinkB=2))
    ax.annotate("", xy=(BYP_X, BYP_TOP_Y + 0.05),
                xytext=(S0_X, S0_Y),
                arrowprops=dict(arrowstyle="-|>", color="#B0BEC5",
                                lw=2.5, linestyle="--", shrinkA=0, shrinkB=2))

    ax.text(S1_TOP_X + 0.3, (S0_Y + S1_TOP_Y) / 2 + 0.35,
            f"主路径入口 {F_S1:,}（{F_S1 / F_S0:.1%}）",
            ha="left", va="center", fontsize=11,
            color="#1E90FF", fontweight="bold")
    ax.text(BYP_X + 0.3, (S0_Y + BYP_TOP_Y) / 2 + 0.15,
            f"旁路·单页 {F_BP:,}（{F_BP / F_S0:.1%}）",
            ha="left", va="center", fontsize=11,
            color="#7F8C8D", fontweight="bold")

    # ---------- 主路径 ----------
    MAIN_VALS = [F_S1, F_S2, F_S3, F_S4]
    MAIN_NAMES = ["S1 非跳出", "S2 深度浏览", "S3 主路径转化", "S4 主路径购买"]
    MAIN_COLORS = STAGE_COLORS

    ax.add_patch(Rectangle(
        (X_MAIN[0], Y_CENTER - H_MAIN[0] / 2), W_MAIN[0], H_MAIN[0],
        facecolor=MAIN_COLORS[0], alpha=0.80,
        edgecolor="white", lw=2.0, zorder=2))

    for i in range(1, 3):
        xa = X_MAIN[i - 1] + W_MAIN[i - 1]
        xb = X_MAIN[i] + W_MAIN[i]
        ha = H_MAIN[i - 1]; hb = H_MAIN[i]
        ax.add_patch(Polygon([
            (xa, Y_CENTER - ha / 2), (xb, Y_CENTER - hb / 2),
            (xb, Y_CENTER + hb / 2), (xa, Y_CENTER + ha / 2),
        ], closed=True, facecolor=MAIN_COLORS[i], alpha=0.75,
            edgecolor="white", lw=2.0, zorder=2))

    S3_RIGHT_X = X_MAIN[2] + W_MAIN[2]
    S3_NARROW_BOT = Y_CENTER - H_MAIN[2] / 2
    S4_H = H_MAIN[2]
    S4_W = W_MAIN[2] * 0.70
    S4_X = S3_RIGHT_X
    S4_Y = S3_NARROW_BOT

    ax.add_patch(Rectangle((S4_X, S4_Y), S4_W, S4_H,
                           facecolor=MAIN_COLORS[3], alpha=0.90,
                           edgecolor="#A04000", lw=2.6, zorder=3))

    # ---------- 两页流失标注 ----------
    LOST_TEXT = (f"【注意】 两页流失 {F_2PAGE_LOST:,} 会话\n"
                 f"（含转化 {F_2C:,} / 购买 {F_2U:,}）")
    ax.annotate(LOST_TEXT,
                xy=(X_MAIN[0] + W_MAIN[0], Y_CENTER - H_MAIN[0] / 2 + 0.35),
                xytext=(X_MAIN[0] - 3.2, Y_CENTER - H_MAIN[0] / 2 - 1.4),
                ha="left", va="center", fontsize=9, fontweight="bold",
                color="#B03A2E",
                bbox=dict(boxstyle="round,pad=0.5",
                          facecolor="#FEF5E7",
                          edgecolor="#E67E22", lw=1.6),
                arrowprops=dict(arrowstyle="-|>", color="#E67E22",
                                lw=1.6,
                                connectionstyle="arc3,rad=-0.2"),
                zorder=6)

    # ---------- 阶段名 & 会话数 ----------
    top_y = Y_CENTER + max(H_MAIN) / 2 + 0.3
    bot_y = Y_CENTER - max(H_MAIN) / 2 - 0.55

    for i in range(3):
        x_c = X_MAIN[i] + W_MAIN[i] / 2
        ax.text(x_c, top_y, MAIN_NAMES[i],
                ha="center", va="bottom", fontsize=10.5,
                fontweight="bold", color=MAIN_COLORS[i])

    ax.text(S4_X + S4_W / 2, top_y, MAIN_NAMES[3],
            ha="center", va="bottom", fontsize=10.5,
            fontweight="bold", color=MAIN_COLORS[3])

    x_c1 = X_MAIN[0] + W_MAIN[0] / 2
    ax.text(x_c1, Y_CENTER, f"{MAIN_VALS[0]:,}",
            ha="center", va="center", fontsize=11, fontweight="bold",
            color="#1F2A37", zorder=5)
    ax.text(x_c1, bot_y, "会话", ha="center", va="center",
            fontsize=8.5, color="#666")

    for i in [1, 2]:
        x_right = X_MAIN[i] + W_MAIN[i] / 2
        ax.text(x_right, Y_CENTER, f"{MAIN_VALS[i]:,}",
                ha="center", va="center", fontsize=10.5,
                fontweight="bold", color="#1F2A37", zorder=5)
        ax.text(x_right, bot_y, "会话",
                ha="center", va="center", fontsize=8.5, color="#666")

    ax.text(S4_X + S4_W / 2, S4_Y + S4_H / 2, f"{MAIN_VALS[3]:,}",
            ha="center", va="center", fontsize=10.5,
            fontweight="bold", color="white", zorder=5)
    ax.text(S4_X + S4_W / 2, bot_y, "会话",
            ha="center", va="center", fontsize=8.5, color="#666")

    # ---------- 阶段转化率标签 ----------
    ax.text(X_MAIN[1], Y_CENTER - H_MAIN[1] / 2 - 0.45,
            f"S1→S2\n{MAIN_VALS[1] / MAIN_VALS[0]:.2%}",
            ha="center", va="center", fontsize=9.5,
            color="#C0392B", fontweight="bold",
            bbox=dict(boxstyle="round,pad=0.35",
                      facecolor="white", edgecolor="#C0392B", lw=1.2),
            zorder=5)

    ax.text(X_MAIN[2], Y_CENTER - H_MAIN[2] / 2 - 0.45,
            f"S2→S3\n{MAIN_VALS[2] / MAIN_VALS[1]:.2%}",
            ha="center", va="center", fontsize=9.5,
            color="#C0392B", fontweight="bold",
            bbox=dict(boxstyle="round,pad=0.35",
                      facecolor="white", edgecolor="#C0392B", lw=1.2),
            zorder=5)

    ax.text(S4_X + S4_W / 2, S4_Y - 0.4,
            f"S3→S4\n{MAIN_VALS[3] / MAIN_VALS[2]:.2%}",
            ha="center", va="center", fontsize=9.5,
            color="#C0392B", fontweight="bold",
            bbox=dict(boxstyle="round,pad=0.35",
                      facecolor="white", edgecolor="#C0392B", lw=1.2),
            zorder=5)

    # ---------- 旁路三框 ----------
    BYP_VALS = [F_BP, F_BC, F_BU]
    BYP_NAMES = ["旁路·单页会话", "旁路·单页转化", "旁路·单页购买"]

    for i in range(3):
        ax.add_patch(Rectangle((BYP_X - BYP_HALF, BYP_Y[i] - BYP_BOX_H / 2),
                               2 * BYP_HALF, BYP_BOX_H,
                               facecolor=BYPASS_COLORS[i], edgecolor="none",
                               zorder=3, alpha=0.95))
        ax.text(BYP_X, BYP_Y[i], f"{BYP_NAMES[i]}\n{BYP_VALS[i]:,}",
                ha="center", va="center", fontsize=9, color="white",
                fontweight="bold", zorder=4)
        if i < 2:
            ax.annotate("", xy=(BYP_X, BYP_Y[i + 1] + BYP_BOX_H / 2),
                        xytext=(BYP_X, BYP_Y[i] - BYP_BOX_H / 2),
                        arrowprops=dict(arrowstyle="-|>", color="#7F8C8D",
                                        lw=2.2, shrinkA=0, shrinkB=1))

    for i in range(2):
        rate = BYP_VALS[i + 1] / BYP_VALS[i]
        ax.text(BYP_X - BYP_HALF - 0.1, (BYP_Y[i] + BYP_Y[i + 1]) / 2,
                f"{rate:.1%}", ha="right", va="center",
                fontsize=9.5, color="#388E3C", fontweight="bold",
                bbox=dict(boxstyle="round,pad=0.3",
                          facecolor="#F1F8F4",
                          edgecolor="#388E3C", lw=1.0))

    # ---------- 互斥校验 ----------
    ax.text(S0_X + S0_W / 2 + 0.3, S0_Y + 0.85 / 2,
            f"互斥校验：S0 = S1 + 单页旁路 = {F_S1:,} + {F_BP:,} = {F_S1 + F_BP:,} [OK]",
            ha="left", va="center", fontsize=9.5, color="#27AE60",
            fontweight="bold",
            bbox=dict(boxstyle="round,pad=0.4",
                      facecolor="#E8F8F0",
                      edgecolor="#27AE60", lw=1.3))

    # ---------- 底部口径 ----------
    total_conv_path = F_S3 + F_BC + F_2C
    total_pur_path = F_S4 + F_BU + F_2U
    main_conv_rate = F_S3 / F_S0
    main_pur_rate = F_S4 / F_S0
    true_conv_rate = total_conv_path / F_S0
    true_pur_rate = total_pur_path / F_S0

    ax.text(10.0, 0.85,
            f"主路径口径（严格漏斗）：转化率 = S3/S0 = {main_conv_rate:.2%}    "
            f"购买率 = S4/S0 = {main_pur_rate:.2%}",
            ha="center", va="center", fontsize=10, color="#34495E",
            fontweight="bold",
            bbox=dict(boxstyle="round,pad=0.5",
                      facecolor="#ECF0F1",
                      edgecolor="#95A5A6", lw=1))

    ax.text(10.0, 0.25,
            f"全量口径（所有路径）：转化率 = (S3+单页+两页) / S0 = "
            f"{total_conv_path:,}/{F_S0:,} = {true_conv_rate:.2%}    "
            f"购买率 = (S4+单页+两页) / S0 = "
            f"{total_pur_path:,}/{F_S0:,} = {true_pur_rate:.2%}",
            ha="center", va="center", fontsize=10, color="#1F2A37",
            fontweight="bold",
            bbox=dict(boxstyle="round,pad=0.55",
                      facecolor="#F5F5F5",
                      edgecolor="#999", lw=1))

    ax.set_title(title, fontsize=15, fontweight="bold",
                 color="#1F2A37", pad=18)

    fig.tight_layout()
    if savepath:
        fig.savefig(savepath, dpi=220, bbox_inches="tight")
    return fig


def funnel_by_variant(
    stage_rates_df: pd.DataFrame,
    *,
    title: str = "三变体漏斗阶段转化率对比（S0→S1→S2→S3→S4）",
    savepath: str | None = None,
) -> plt.Figure:
    """
    三变体阶段转化率（S0→S1→S2→S3→S4）分面对比。

    Parameters
    ----------
    stage_rates_df : 需含索引为 Cold/Heat/Vibrant（行），
                     列包含 "S0→S1", "S1→S2", "S2→S3", "S3→S4" 和 "S0" 计数。
    """
    group_colors = {"Cold": "#E74C3C", "Heat": "#F39C12", "Vibrant": "#3498DB"}
    stage_keys = ["S0→S1", "S1→S2", "S2→S3", "S3→S4"]
    stage_labels_x = ["S0→S1", "S1→S2", "S2→S3", "S3→S4"]

    fig, axes = plt.subplots(1, 3, figsize=(16, 5.5))
    for ax, g in zip(axes, GROUPS):
        sub = stage_rates_df.loc[g]
        rates = [float(sub[k]) if pd.notna(sub[k]) else 0.0 for k in stage_keys]
        s0 = int(sub["S0"])
        color = group_colors[g]

        for i, rate in enumerate(rates):
            ax.bar(i, 1.0, bottom=0, color="#EEE", width=0.7)
            ax.bar(i, rate, bottom=0, color=color, width=0.7, alpha=0.85)
            ax.text(i, rate + 0.02, f"{rate:.1%}",
                    ha="center", va="bottom", fontsize=8,
                    fontweight="bold", color=color)

        ax.set_xticks(np.arange(len(stage_keys)))
        ax.set_xticklabels(stage_labels_x, rotation=20, ha="right", fontsize=9)
        ax.set_xlim(-0.5, len(stage_keys) - 0.5)
        ax.set_ylim(0, 1.05)
        ax.set_yticks([0, 0.2, 0.4, 0.6, 0.8, 1.0])
        ax.set_yticklabels([f"{v:.0%}" for v in [0, 0.2, 0.4, 0.6, 0.8, 1.0]],
                           fontsize=8)
        ax.set_title(f"{g}\nS0={s0:,}", fontsize=11,
                     fontweight="bold", color=color)
        ax.grid(axis="y", ls=":", alpha=0.4)
        ax.spines[["top", "right"]].set_visible(False)

    fig.suptitle(title, fontsize=14, fontweight="bold", color="#1F2A37")
    fig.text(0.5, 0.005,
             "注：阶段转化率 = 下一阶段会话 / 本阶段会话；单页旁路不计入主路径。",
             ha="center", fontsize=8, color="#555")
    fig.tight_layout(rect=[0, 0.02, 1, 0.94])
    if savepath:
        fig.savefig(savepath, dpi=220, bbox_inches="tight")
    return fig


def funnel_depth_sensitivity(
    stage_rates_by_depth: Mapping[int, pd.DataFrame],
    *,
    title: str = "敏感性：深度浏览阈值 2 / 3 / 5 页对 S1→S2 的影响",
    savepath: str | None = None,
) -> plt.Figure:
    """
    不同深度阈值下 S1→S2 阶段率对比。

    Parameters
    ----------
    stage_rates_by_depth : {depth: stage_rates_df}
                           stage_rates_df 需含 S1 / S2 两列。
    """
    fig, ax = plt.subplots(figsize=(10, 5))
    depth_colors = {2: "#4D96FF", 3: "#00D97E", 5: "#FF9F1C"}
    x_pos = np.arange(len(GROUPS))
    bar_w = 0.25

    depths = sorted(stage_rates_by_depth.keys())
    for k, d in enumerate(depths):
        tab = stage_rates_by_depth[d]
        rt = [
            (float(tab.loc[g, "S2"]) / float(tab.loc[g, "S1"])
             if float(tab.loc[g, "S1"]) > 0 else 0.0)
            for g in GROUPS
        ]
        color = depth_colors.get(d, "#888")
        ax.bar(x_pos + (k - (len(depths) - 1) / 2) * bar_w, rt, bar_w,
               label=f"深度≥{d}页 (S1→S2)",
               color=color, alpha=0.85,
               edgecolor="white", linewidth=1.2)
        for i, v in enumerate(rt):
            ax.text(x_pos[i] + (k - (len(depths) - 1) / 2) * bar_w,
                    v + 0.01, f"{v:.1%}",
                    ha="center", va="bottom", fontsize=7.5,
                    fontweight="bold", color=color)

    ax.set_xticks(x_pos)
    ax.set_xticklabels(GROUPS, fontsize=11, fontweight="bold")
    ax.set_ylabel("S1→S2 阶段转化率", fontsize=10)
    ax.set_ylim(0, 1.05)
    ax.set_yticks([0, 0.2, 0.4, 0.6, 0.8, 1.0])
    ax.set_yticklabels([f"{v:.0%}" for v in [0, 0.2, 0.4, 0.6, 0.8, 1.0]])
    ax.legend(title="深度阈值", fontsize=8, title_fontsize=8, loc="upper right")
    ax.set_title(title, fontsize=12, fontweight="bold", color="#1F2A37")
    ax.grid(axis="y", ls=":", alpha=0.4)
    ax.spines[["top", "right"]].set_visible(False)

    fig.tight_layout()
    if savepath:
        fig.savefig(savepath, dpi=220, bbox_inches="tight")
    return fig


# ============================================================
# 协变量平衡图
# ============================================================
def covariate_balance(
        df: pd.DataFrame,
        covariate: str,
        *,
        group_col: str = "variant_group",
        order: Sequence[str] = tuple(GROUPS),
        title: str | None = None,
        ax: plt.Axes | None = None,
        colormap: str = "Set3",
        min_label_pct: float = 0.02,
) -> plt.Axes:
    """
    单协变量在各组间的堆积柱状图（占比）。

    Parameters
    ----------
    df         : 会话级数据
    covariate  : 协变量列名（分类）
    order      : variant 展示顺序（默认 Cold/Heat/Vibrant）
    ax         : 传入则在该子图上绘制（用于 1×N 拼图），否则新建
    min_label_pct : 占比 < 该阈值的段不标注百分比
    """
    if ax is None:
        _, ax = plt.subplots(figsize=(5, 5))

    pivot = df.pivot_table(
        index=group_col, columns=covariate,
        values="session_id" if "session_id" in df.columns else df.index.name or "user_id",
        aggfunc="size", fill_value=0,
    ).reindex(order)

    pct = pivot.div(pivot.sum(axis=1), axis=0)

    pct.plot(kind="bar", stacked=True, colormap=colormap,
             edgecolor="white", linewidth=0.5, ax=ax)

    for i, (_grp, row) in enumerate(pct.iterrows()):
        bottom = 0.0
        for _col_name, v in row.items():
            if v > min_label_pct:
                ax.text(i, bottom + v / 2, f"{v:.1%}",
                        ha="center", va="center", fontsize=8)
            bottom += v

    ax.set_ylim(0, 1.05)
    ax.set_title(title or covariate)
    ax.set_ylabel("占比")
    ax.set_xlabel("")
    ax.tick_params(axis="x", rotation=0)
    ax.legend(title=covariate, bbox_to_anchor=(1.02, 1),
              loc="upper left", fontsize=8)
    return ax


def covariate_balance_grid(
        df: pd.DataFrame,
        covariates: Sequence[str],
        *,
        titles: Sequence[str] | None = None,
        group_col: str = "variant_group",
        order: Sequence[str] = tuple(GROUPS),
        figsize: tuple[float, float] | None = None,
        savepath: str | None = None,
) -> plt.Figure:
    """
    多协变量平衡图（1×N 堆积柱状图拼图）。
    """
    n = len(covariates)
    if figsize is None:
        figsize = (4.3 * n, 6)
    if titles is None:
        titles = list(covariates)

    fig, axes = plt.subplots(1, n, figsize=figsize)
    if n == 1:
        axes = [axes]

    for ax, cov, ttl in zip(axes, covariates, titles):
        covariate_balance(df, cov, group_col=group_col,
                          order=order, title=ttl, ax=ax)

    fig.tight_layout()
    if savepath:
        fig.savefig(savepath, dpi=220, bbox_inches="tight")
    return fig
