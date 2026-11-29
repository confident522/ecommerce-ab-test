"""
E-commerce A/B Test — Metrics Module
====================================
纯计算模块：不画图、不读全局 df、不打印。所有函数显式传入 DataFrame。

约定
----
- 分组列: `variant_group`  (Cold / Heat / Vibrant，Cold 为对照)
- 用户列: `user_id`        (聚类 bootstrap 的抽样单位)
- 会话列: `session_id`     (分析单位)
- 收入列: `revenue_$`
- 主要 outcome 均为 0/1 或连续列，函数通过 `is_binary` 控制

提供的函数
----------
基础统计
    - point_rates_by_group
    - holm_adjust
置信区间与检验
    - cluster_bootstrap_pairwise     (比例 / 均值 / 中位数 / 截尾)
    - cluster_bootstrap_rpc_diff     (RPC = sum/sessions)
    - gee_binary_main_effect         (GEE 主效应, 按 user 聚类)
    - extract_or_table               (GEE OR 表, Cold 为对照)
特殊分析
    - two_part_model_rpc             (购买率 × 金额 拆分)
    - funnel_stage_rates             (漏斗阶段率)
    - funnel_stage_diff              (漏斗阶段率差 + cluster bootstrap)
    - strat_bootstrap                (按协变量分层做 cluster bootstrap)
    - verify_funnel_integrity        (漏斗口径完整性校验)
"""

from __future__ import annotations

from typing import Iterable, Sequence

import numpy as np
import pandas as pd
import statsmodels.api as sm
import statsmodels.formula.api as smf
from scipy import stats
from statsmodels.stats.multitest import multipletests
from statsmodels.stats.proportion import confint_proportions_2indep

# ============================================================
# 常量
# ============================================================
GROUPS: list[str] = ["Cold", "Heat", "Vibrant"]
PAIRS: list[tuple[str, str]] = [
    ("Cold", "Heat"),
    ("Cold", "Vibrant"),
    ("Heat", "Vibrant"),
]
CONTROL = "Cold"


# ============================================================
# 基础统计
# ============================================================
def point_rates_by_group(
    df: pd.DataFrame,
    outcome: str,
    group_col: str = "variant_group",
    is_binary: bool = True,
) -> pd.Series:
    """各组 outome 的点估计（比例 or 均值）。"""
    if is_binary:
        return df.groupby(group_col, observed=True)[outcome].mean().reindex(GROUPS)
    return df.groupby(group_col, observed=True)[outcome].mean().reindex(GROUPS)


def holm_adjust(
    res_df: pd.DataFrame,
    p_col: str = "p_raw",
    alpha: float = 0.05,
) -> pd.DataFrame:
    """在 res_df 上按 Holm 校正，新增 p_holm / reject_holm 两列（返回副本）。"""
    out = res_df.copy()
    if p_col not in out.columns:
        raise KeyError(f"{p_col!r} not in DataFrame")
    p_vals = out[p_col].fillna(1.0).values
    reject, p_adj, _, _ = multipletests(p_vals, alpha=alpha, method="holm")
    out["p_holm"] = p_adj
    out["reject_holm"] = reject
    return out


# ============================================================
# Cluster Bootstrap（按 user_id 重抽样）
# ============================================================
def _bootstrap_group_stats(
    df: pd.DataFrame,
    outcome: str,
    group_col: str,
    user_col: str,
    *,
    B: int,
    seed: int,
    is_binary: bool,
    use_median: bool,
    trim_q: float | None,
) -> dict[str, np.ndarray]:
    """内部工具：返回 {group: boot_values}。"""
    rng = np.random.RandomState(seed)
    users = df[user_col].unique()
    boot: dict[str, np.ndarray] = {g: np.full(B, np.nan) for g in GROUPS}

    for b in range(B):
        sampled = rng.choice(users, size=len(users), replace=True)
        s = df[df[user_col].isin(sampled)]
        for g in GROUPS:
            vals = s.loc[s[group_col] == g, outcome].dropna()
            if len(vals) == 0:
                continue
            if trim_q is not None:
                lo, hi = vals.quantile([trim_q, 1 - trim_q])
                vals = vals[(vals >= lo) & (vals <= hi)]
            if use_median:
                boot[g][b] = vals.median()
            else:
                boot[g][b] = vals.mean()
    return boot


def _point_stat(
    df: pd.DataFrame,
    outcome: str,
    group_col: str,
    *,
    is_binary: bool,
    use_median: bool,
    trim_q: float | None,
) -> dict[str, float]:
    """各组点估计（与 bootstrap 同口径）。"""
    ests: dict[str, float] = {}
    for g in GROUPS:
        s = df.loc[df[group_col] == g, outcome].dropna()
        if trim_q is not None:
            lo, hi = s.quantile([trim_q, 1 - trim_q])
            s = s[(s >= lo) & (s <= hi)]
        ests[g] = float(s.median() if use_median else s.mean())
    return ests


def cluster_bootstrap_pairwise(
    df: pd.DataFrame,
    outcome: str,
    *,
    group_col: str = "variant_group",
    user_col: str = "user_id",
    is_binary: bool = True,
    use_median: bool = False,
    trim_q: float | None = None,
    B: int = 2000,
    seed: int = 42,
    scale: float | None = None,
    holm: bool = True,
) -> pd.DataFrame:
    """
    按 user 聚类的两两 bootstrap，比较比例差或均值差。

    返回列: contrast, est_a, est_b, diff, ci_lo, ci_hi, p_raw[, p_holm, reject_holm]
    diff/ci 量纲由scale控制（默认 binary→×100(pp)，continuous→×1）。
    """
    if scale is None:
        scale = 100.0 if is_binary else 1.0

    boot = _bootstrap_group_stats(
        df, outcome, group_col, user_col,
        B=B, seed=seed, is_binary=is_binary,
        use_median=use_median, trim_q=trim_q,
    )
    ests = _point_stat(
        df, outcome, group_col,
        is_binary=is_binary, use_median=use_median, trim_q=trim_q,
    )

    rows = []
    for a, b_grp in PAIRS:
        db = boot[a] - boot[b_grp]
        db = db[~np.isnan(db)]
        diff = ests[a] - ests[b_grp]
        ci_lo, ci_hi = np.percentile(db, [2.5, 97.5])
        dc = db - db.mean()
        p = 2 * min((dc >= abs(diff)).mean(), (dc <= -abs(diff)).mean())
        p = max(p, 1.0 / B)
        rows.append(dict(
            contrast=f"{a} vs {b_grp}",
            est_a=ests[a], est_b=ests[b_grp],
            diff=diff * scale,
            ci_lo=ci_lo * scale,
            ci_hi=ci_hi * scale,
            p_raw=p,
        ))
    out = pd.DataFrame(rows)
    if holm:
        out = holm_adjust(out)
    return out


def cluster_bootstrap_rpc_diff(
    df: pd.DataFrame,
    *,
    group_col: str = "variant_group",
    value_col: str = "revenue_$",
    user_col: str = "user_id",
    n_boot: int = 10000,
    ci: int = 95,
    seed: int = 42,
) -> pd.DataFrame:
    """
    RPC（每会话收入）= sum(revenue)/n_sessions，按 user 聚合是 ratio of sums。
    返回列: contrast, rpc_control, rpc_treat, diff, ci_lo, ci_hi, p_raw[, p_holm, reject_holm]
    """
    rng = np.random.default_rng(seed)

    def user_agg(sub: pd.DataFrame):
        g = sub.groupby(user_col)[value_col].agg(["sum", "size"])
        return g["sum"].values.astype(float), g["size"].values.astype(float)

    def rpc_sum(sub: pd.DataFrame) -> float:
        return sub[value_col].sum() / len(sub)

    # 点估计
    pts = {g: rpc_sum(df[df[group_col] == g]) for g in GROUPS}

    rows = []
    for a, b_grp in PAIRS:
        an, ad = user_agg(df[df[group_col] == a])
        bn, bd = user_agg(df[df[group_col] == b_grp])
        obs = pts[a] - pts[b_grp]

        diffs = np.empty(n_boot)
        for i in range(n_boot):
            ia = rng.integers(0, len(an), len(an))
            ib = rng.integers(0, len(bn), len(bn))
            diffs[i] = an[ia].sum() / ad[ia].sum() - bn[ib].sum() / bd[ib].sum()

        lo, hi = np.percentile(diffs, [(100 - ci) / 2, 100 - (100 - ci) / 2])
        p = 2 * min((diffs <= 0).mean(), (diffs >= 0).mean())
        rows.append(dict(
            contrast=f"{a} vs {b_grp}",
            rpc_a=pts[a], rpc_b=pts[b_grp],
            diff=obs, ci_lo=lo, ci_hi=hi, p_raw=p,
        ))
    out = pd.DataFrame(rows)
    return holm_adjust(out)


# ============================================================
# GEE / 回归
# ============================================================
def gee_binary_main_effect(
    df: pd.DataFrame,
    outcome: str,
    *,
    covariates: Sequence[str] | None = None,
    group_col: str = "variant_group",
    user_col: str = "user_id",
):
    """
    二值 outcome 的 GEE（Binomial + Exchangeable），按 user 聚类。
    covariates=None → 未调整；否则拼入调整公式。
    """
    formula = f"{outcome} ~ C({group_col})"
    if covariates:
        for cov in covariates:
            formula += f" + C({cov})"
    model = smf.gee(
        formula,
        groups=user_col,                             # 用户聚类
        data=df,
        family=sm.families.Binomial(),               # 二元因变量
        cov_struct=sm.cov_struct.Exchangeable(),     # 同一用户的所有session相关程度相同
    ).fit()
    return model                                     # 返回gee模型对象


def extract_or_table(
    model,
    *,
    control: str = CONTROL,
    group_col: str = "variant_group",
) -> pd.DataFrame:
    """
    从 GEE 二值模型提取 OR 表（control 参照）。
    返回列: contrast, OR, OR_lo, OR_hi, p
    """
    prefix = f"C({group_col})[T."
    params = model.params
    bse = model.bse
    pvals = model.pvalues
    z = stats.norm.ppf(0.975)

    rows = []
    for name in params.index:
        if not name.startswith(prefix):
            continue
        short = name.replace(prefix, "").rstrip("]")
        beta = params[name]
        se = bse[name]
        # 模型系数是 short vs Cold 的 OR；反转成 Cold vs short
        OR = float(np.exp(-beta))
        lo = float(np.exp(-(beta + z * se)))
        hi = float(np.exp(-(beta - z * se)))
        rows.append(dict(
            contrast=f"{control} vs {short}",
            OR=OR, OR_lo=lo, OR_hi=hi,
            p=float(pvals[name]),
        ))
    return pd.DataFrame(rows)


def two_part_model_rpc(
    df: pd.DataFrame,
    *,
    covariates: Sequence[str] | None = None,
    group_col: str = "variant_group",
    user_col: str = "user_id",
    purchase_col: str = "is_purchase",
    revenue_col: str = "revenue_$",
) -> dict:
    """
    RPC 两部分模型：
      Part A: 是否购买 ~ variant + cov  (logistic GEE)
      Part B: log(1+revenue) ~ variant + cov  (OLS, cluster by user)
    返回 dict({"partA": model, "partB": model})
    """
    formula = f"{purchase_col} ~ C({group_col})"
    if covariates:
        for cov in covariates:
            formula += f" + C({cov})"
    partA = smf.gee(
        formula, groups=user_col, data=df,
        family=sm.families.Binomial(),
        cov_struct=sm.cov_struct.Exchangeable(),
    ).fit()

    buyers = df[df[purchase_col] == 1].copy()
    buyers["_log_rev"] = np.log1p(buyers[revenue_col])
    formula_b = f"_log_rev ~ C({group_col})"
    if covariates:
        for cov in covariates:
            formula_b += f" + C({cov})"
    partB = smf.ols(formula_b, data=buyers).fit(
        cov_type="cluster", cov_kwds={"groups": buyers[user_col]}
    )
    return {"partA": partA, "partB": partB}


# ============================================================
# 分层分析
# ============================================================
def strat_bootstrap(
    df: pd.DataFrame,
    *,
    outcome: str = "conversion_flag",
    strat_col: str = "traffic_source",
    group_col: str = "variant_group",
    user_col: str = "user_id",
    B: int = 1500,
    seed: int = 42,
    min_n: int = 30,
) -> pd.DataFrame:
    """
    在 strat_col 的每一层内，做 cluster bootstrap 两两比较（比例差, 单位 pp）。
    返回列: stratum, contrast, n_a, n_b, est_a, est_b, diff(pp), ci_lo(pp),
            ci_hi(pp), p_raw, checkable, note
    """
    rng = np.random.RandomState(seed)
    rows = []
    strata = df[strat_col].dropna().unique()

    for level in strata:
        sub = df[df[strat_col] == level]
        n_by_g = {g: int((sub[group_col] == g).sum()) for g in GROUPS}
        checkable = all(n_by_g[g] >= min_n for g in GROUPS)
        ests = {g: float(sub.loc[sub[group_col] == g, outcome].mean())
                for g in GROUPS if n_by_g[g] > 0}

        boot: dict[str, np.ndarray] | None = None
        if checkable:
            users = sub[user_col].unique()
            boot = {g: np.full(B, np.nan) for g in GROUPS}
            for b in range(B):
                sampled = rng.choice(users, size=len(users), replace=True)
                s = sub[sub[user_col].isin(sampled)]
                for g in GROUPS:
                    v = s.loc[s[group_col] == g, outcome].dropna()
                    if len(v):
                        boot[g][b] = v.mean()

        for a, b_grp in PAIRS:
            if a not in ests or b_grp not in ests:
                rows.append(dict(
                    stratum=str(level), contrast=f"{a} vs {b_grp}",
                    n_a=n_by_g[a], n_b=n_by_g[b_grp],
                    est_a=np.nan, est_b=np.nan, diff=np.nan,
                    ci_lo=np.nan, ci_hi=np.nan, p_raw=np.nan,
                    checkable=False, note="样本缺组",
                ))
                continue

            diff = ests[a] - ests[b_grp]
            if checkable and boot is not None:
                db = boot[a] - boot[b_grp]
                db = db[~np.isnan(db)]
                ci_lo, ci_hi = np.percentile(db, [2.5, 97.5])
                dc = db - db.mean()
                p = 2 * min((dc >= abs(diff)).mean(), (dc <= -abs(diff)).mean())
                p = max(p, 1.0 / B)
                rows.append(dict(
                    stratum=str(level), contrast=f"{a} vs {b_grp}",
                    n_a=n_by_g[a], n_b=n_by_g[b_grp],
                    est_a=ests[a], est_b=ests[b_grp],
                    diff=diff * 100, ci_lo=ci_lo * 100, ci_hi=ci_hi * 100,
                    p_raw=p, checkable=True, note="",
                ))
            else:
                rows.append(dict(
                    stratum=str(level), contrast=f"{a} vs {b_grp}",
                    n_a=n_by_g[a], n_b=n_by_g[b_grp],
                    est_a=ests[a], est_b=ests[b_grp],
                    diff=diff * 100, ci_lo=np.nan, ci_hi=np.nan,
                    p_raw=np.nan, checkable=False, note="某组样本<阈值，仅描述",
                ))
    out = pd.DataFrame(rows)
    # 每个 stratum 内部做 Holm（仅对 checkable 行）
    out = out.copy()
    out["p_holm"] = np.nan
    out["reject_holm"] = False
    for stratum, idx in out[out["checkable"]].groupby("stratum").groups.items():
        sub = out.loc[idx]
        reject, p_adj, _, _ = multipletests(
            sub["p_raw"].fillna(1.0).values, method="holm"
        )
        out.loc[idx, "p_holm"] = p_adj
        out.loc[idx, "reject_holm"] = reject
    return out


# ============================================================
# 漏斗
# ============================================================
def funnel_stage_rates(
    df: pd.DataFrame,
    *,
    group_col: str = "variant_group",
    pages_col: str = "pages_visited",
    conv_col: str = "conversion_flag",
    purchase_col: str = "is_purchase",
) -> pd.DataFrame:
    """
    返回每变体的阶段率 & 汇总口径（含两页旁路，修正了旧口径）。

    主路径：S0 → S1(≥2页) → S2(≥3页) → S3(≥3页&转化) → S4(≥3页&转化&购买)
    旁路①：单页 (pages==1) 的转化 / 购买
    旁路②：两页 (pages==2) 的转化 / 购买
    """
    def _stats(sub: pd.DataFrame) -> pd.Series:
        pv = sub[pages_col]
        s0 = len(sub)
        s1 = int((pv >= 2).sum())
        s2 = int((pv >= 3).sum())
        s3 = int(((pv >= 3) & (sub[conv_col] == 1)).sum())
        s4 = int(((pv >= 3) & (sub[conv_col] == 1) & (sub[purchase_col] == 1)).sum())

        bp = int((pv == 1).sum())
        bc = int(((pv == 1) & (sub[conv_col] == 1)).sum())
        bu = int(((pv == 1) & (sub[purchase_col] == 1)).sum())

        p2 = int((pv == 2).sum())
        c2 = int(((pv == 2) & (sub[conv_col] == 1)).sum())
        u2 = int(((pv == 2) & (sub[purchase_col] == 1)).sum())

        return pd.Series({
            "S0": s0, "S1": s1, "S2": s2, "S3": s3, "S4": s4,
            "单页": bp, "单页转化": bc, "单页购买": bu,
            "两页": p2, "两页转化": c2, "两页购买": u2,
            "S0→S1": s1 / s0 if s0 else np.nan,
            "S1→S2": s2 / s1 if s1 else np.nan,
            "S2→S3": s3 / s2 if s2 else np.nan,
            "S3→S4": s4 / s3 if s3 else np.nan,
            "主路径转化率": s3 / s0 if s0 else np.nan,
            "主路径购买率": s4 / s0 if s0 else np.nan,
            "全量转化率": (s3 + bc + c2) / s0 if s0 else np.nan,
            "全量购买率": (s4 + bu + u2) / s0 if s0 else np.nan,
        })

    per_group = df.groupby(group_col, observed=True).apply(_stats)
    total = _stats(df).rename("TOTAL")
    out = pd.concat([per_group, total.to_frame().T])
    return out


_STAGE_TO_NUMDENOM = {
    "S0toS1": lambda sub: (
        int((sub["pages_visited"] >= 2).sum()), len(sub)
    ),
    "S1toS2": lambda sub: (
        int((sub["pages_visited"] >= 3).sum()),
        int((sub["pages_visited"] >= 2).sum()),
    ),
    "S2toS3": lambda sub: (
        int(((sub["pages_visited"] >= 3) & (sub["conversion_flag"] == 1)).sum()),
        int((sub["pages_visited"] >= 3).sum()),
    ),
    "S3toS4": lambda sub: (
        int(((sub["pages_visited"] >= 3) & (sub["conversion_flag"] == 1)
             & (sub["is_purchase"] == 1)).sum()),
        int(((sub["pages_visited"] >= 3) & (sub["conversion_flag"] == 1)).sum()),
    ),
    "single_conv": lambda sub: (
        int(sub.loc[sub["pages_visited"] == 1, "conversion_flag"].sum()),
        int((sub["pages_visited"] == 1).sum()),
    ),
    "2page_conv": lambda sub: (
        int(sub.loc[sub["pages_visited"] == 2, "conversion_flag"].sum()),
        int((sub["pages_visited"] == 2).sum()),
    ),
    "true_conv": lambda sub: (int((sub["conversion_flag"] == 1).sum()), len(sub)),
    "true_pur": lambda sub: (int((sub["is_purchase"] == 1).sum()), len(sub)),
}

STAGE_LABELS = {
    "S0toS1":      "S0→S1 非跳出率",
    "S1toS2":      "S1→S2 深度浏览率",
    "S2toS3":      "S2→S3 转化率",
    "S3toS4":      "S3→S4 购买率",
    "single_conv": "旁路 单页转化率",
    "2page_conv":  "旁路 两页转化率",
    "true_conv":   "全量转化率（所有路径）",
    "true_pur":    "全量购买率（所有路径）",
}


def funnel_stage_diff(
    df: pd.DataFrame,
    stage_name: str,
    *,
    B: int = 2000,
    seed: int = 42,
) -> pd.DataFrame:
    """
    指定阶段的两两比例差 + cluster bootstrap CI + Holm。
    stage_name ∈ {"S0toS1","S1toS2","S2toS3","S3toS4",
                  "single_conv","2page_conv","true_conv","true_pur"}
    """
    if stage_name not in _STAGE_TO_NUMDENOM:
        raise ValueError(f"unknown stage_name: {stage_name!r}")

    rng = np.random.RandomState(seed)
    users = df["user_id"].unique()
    fn = _STAGE_TO_NUMDENOM[stage_name]

    boot = {g: np.full(B, np.nan) for g in GROUPS}
    for b in range(B):
        sampled = rng.choice(users, size=len(users), replace=True)
        s = df[df["user_id"].isin(sampled)]
        for g in GROUPS:
            n, d = fn(s[s["variant_group"] == g])
            if d > 0:
                boot[g][b] = n / d

    rows = []
    for a, b_grp in PAIRS:
        n_a, d_a = fn(df[df["variant_group"] == a])
        n_b, d_b = fn(df[df["variant_group"] == b_grp])
        if d_a == 0 or d_b == 0:
            rows.append(dict(
                contrast=f"{a} vs {b_grp}",
                p_a=np.nan, p_b=np.nan,
                diff_pp=np.nan, ci_lo_pp=np.nan, ci_hi_pp=np.nan, p_raw=np.nan,
            ))
            continue
        p_a, p_b = n_a / d_a, n_b / d_b
        diff = p_a - p_b
        db = boot[a] - boot[b_grp]
        db = db[~np.isnan(db)]
        ci_lo, ci_hi = np.percentile(db, [2.5, 97.5])
        dc = db - db.mean()
        p = 2 * min((dc >= abs(diff)).mean(), (dc <= -abs(diff)).mean())
        p = max(p, 1.0 / B)
        rows.append(dict(
            contrast=f"{a} vs {b_grp}",
            p_a=p_a, p_b=p_b,
            diff_pp=diff * 100,
            ci_lo_pp=ci_lo * 100, ci_hi_pp=ci_hi * 100,
            p_raw=p,
        ))

    out = pd.DataFrame(rows)
    out["stage"] = stage_name
    out["stage_label"] = STAGE_LABELS[stage_name]
    return holm_adjust(out)


def verify_funnel_integrity(df: pd.DataFrame) -> dict:
    """
    校验漏斗口径完整性（不依赖全局 df；返回 dict，供 notebook 断言）。
    """
    pv = df["pages_visited"]
    conv = df["conversion_flag"].astype(int)
    pur = df["is_purchase"].astype(int) if "is_purchase" in df.columns \
        else (df["conversion_type"] == "Purchase").astype(int)

    S0 = len(df)
    S1 = int((pv >= 2).sum())
    S2 = int((pv >= 3).sum())
    S3 = int(((pv >= 3) & (conv == 1)).sum())
    S4 = int(((pv >= 3) & (conv == 1) & (pur == 1)).sum())
    BP = int((pv == 1).sum())
    BC = int(((pv == 1) & (conv == 1)).sum())
    BU = int(((pv == 1) & (pur == 1)).sum())
    P2 = int((pv == 2).sum())
    C2 = int(((pv == 2) & (conv == 1)).sum())
    U2 = int(((pv == 2) & (pur == 1)).sum())

    true_conv = int(conv.sum())
    true_pur = int(pur.sum())

    checks = {
        "S0 = S1 + 单页": S0 == S1 + BP,
        "购买 = S4 + 单页购买 + 两页购买": true_pur == S4 + BU + U2,
        "转化 = S3 + 单页转化 + 两页转化": true_conv == S3 + BC + C2,
        "S1 = S2 + 两页": S1 == S2 + P2,
    }
    return {
        "counts": dict(S0=S0, S1=S1, S2=S2, S3=S3, S4=S4,
                       BP=BP, BC=BC, BU=BU, P2=P2, C2=C2, U2=U2,
                       true_conv=true_conv, true_pur=true_pur),
        "checks": checks,
        "all_ok": all(checks.values()),
    }