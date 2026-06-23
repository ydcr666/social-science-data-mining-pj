from __future__ import annotations

import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from .config import (
    COVARIATES_A,
    COVARIATES_B,
    COVARIATES_C,
    EVENT_STUDY_BASE,
    MIN_OUTCOME_YEARS_SUBSAMPLE,
    MIN_WASTE_YEARS_SUBSAMPLE,
    N_PLACEBO_DRAWS,
    OUTCOME,
    OUTCOME_LABEL,
    OUTCOME_LOG,
    OUTCOME_UNIT,
    PLACEBO_YEARS,
    POLICY_YEAR,
    RESULTS_DIR,
    TREAT_CITY,
    YEAR_END,
    YEAR_START,
)
from .covid_purge import PURGED_OUTCOME, prepare_purged_panel
from .data import add_event_study_dummies, load_panel, regression_sample
from .regression import result_row, results_to_table, twfe_cluster

plt.rcParams["font.sans-serif"] = ["SimHei", "Microsoft YaHei", "DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False


def _ensure_dirs() -> tuple[Path, Path]:
    tab = RESULTS_DIR / "tables"
    fig = RESULTS_DIR / "figures"
    tab.mkdir(parents=True, exist_ok=True)
    fig.mkdir(parents=True, exist_ok=True)
    return tab, fig


def exp0_descriptive(df: pd.DataFrame, tab: Path, fig: Path) -> pd.DataFrame:
    d = regression_sample(df)
    sh = d[d["city"] == TREAT_CITY].sort_values("data_year")

    d = d.copy()
    d["group"] = np.where(
        d["city"] == TREAT_CITY,
        np.where(d["data_year"] >= POLICY_YEAR, "上海-政策后", "上海-政策前"),
        np.where(d["data_year"] >= POLICY_YEAR, "对照-政策后", "对照-政策前"),
    )
    desc_vars = [
        OUTCOME,
        "population_10k",
        "gdp_100m_yuan",
        "tertiary_share",
        "fiscal_revenue_10k_yuan",
    ]
    rows = []
    for g, sub in d.groupby("group"):
        row = {"group": g, "N": len(sub)}
        for v in desc_vars:
            if v in sub.columns:
                row[f"{v}_mean"] = sub[v].mean()
                row[f"{v}_sd"] = sub[v].std()
        rows.append(row)
    desc = pd.DataFrame(rows)
    desc.to_csv(tab / "exp0_descriptive_by_group.csv", index=False, encoding="utf-8-sig")

    overview = pd.DataFrame(
        [
            {
                "year_start": YEAR_START,
                "year_end": YEAR_END,
                "n_cities": d["city"].nunique(),
                "n_obs_regression": len(d),
                "shanghai_obs": len(sh),
                "control_cities": d[d["city"] != TREAT_CITY]["city"].nunique(),
                "outcome_missing_pct": 100 * df[OUTCOME].isna().mean(),
            }
        ]
    )
    overview.to_csv(tab / "exp0_sample_overview.csv", index=False, encoding="utf-8-sig")

    fig0, ax = plt.subplots(figsize=(8, 4.5))
    ax.plot(sh["data_year"], sh[OUTCOME], "o-", color="#c0392b", linewidth=2, markersize=6)
    ax.axvline(POLICY_YEAR, color="gray", linestyle="--", alpha=0.8, label="2019 垃圾分类")
    ax.set_xlabel("年份")
    ax.set_ylabel(f"{OUTCOME_LABEL}（{OUTCOME_UNIT}）")
    ax.set_title(f"{TREAT_CITY}{OUTCOME_LABEL}（{YEAR_START}–{YEAR_END}）")
    ax.legend()
    ax.grid(True, alpha=0.3)
    fig0.tight_layout()
    fig0.savefig(fig / "fig1_shanghai_co2_trend.png", dpi=150)
    plt.close(fig0)

    return desc


def exp1_event_study(df: pd.DataFrame, tab: Path, fig: Path) -> pd.DataFrame:
    d = regression_sample(df)
    d, es_cols = add_event_study_dummies(d, EVENT_STUDY_BASE)
    res = twfe_cluster(d, OUTCOME, es_cols)

    rows = []
    for col in es_cols:
        year = int(col.split("_")[1])
        rows.append(
            {
                "year": year,
                "coef": float(res["params"][col]),
                "se": float(res["bse"][col]),
                "pvalue": float(res["pvalues"][col]),
            }
        )
    es = pd.DataFrame(rows).sort_values("year")
    es.to_csv(tab / "exp1_event_study.csv", index=False, encoding="utf-8-sig")

    plot_df = pd.concat(
        [pd.DataFrame([{"year": EVENT_STUDY_BASE, "coef": 0.0, "se": 0.0}]), es],
        ignore_index=True,
    ).sort_values("year")
    plot_df["ci_lo"] = plot_df["coef"] - 1.96 * plot_df["se"]
    plot_df["ci_hi"] = plot_df["coef"] + 1.96 * plot_df["se"]

    fig1, ax = plt.subplots(figsize=(9, 5))
    ax.axhline(0, color="black", linewidth=0.8)
    ax.axvline(POLICY_YEAR - 0.5, color="gray", linestyle="--", alpha=0.7, label="政策实施")
    ax.errorbar(
        plot_df["year"],
        plot_df["coef"],
        yerr=1.96 * plot_df["se"],
        fmt="o-",
        capsize=3,
        color="#2980b9",
    )
    ax.set_xlabel("年份")
    ax.set_ylabel(f"相对{EVENT_STUDY_BASE}年的效应（{OUTCOME_UNIT}）")
    ax.set_title(f"事件研究：{TREAT_CITY} vs 35个对照城市（{YEAR_START}–{YEAR_END}）")
    ax.legend()
    ax.grid(True, alpha=0.3)
    fig1.tight_layout()
    fig1.savefig(fig / "fig2_event_study.png", dpi=150)
    plt.close(fig1)

    return es


def exp2_baseline_did(df: pd.DataFrame) -> dict:
    d = regression_sample(df)
    return twfe_cluster(d, OUTCOME, ["shanghai_did"])


def exp3_covariates(df: pd.DataFrame) -> list[dict]:
    specs = [
        ("DID + ln(GDP)", COVARIATES_A),
        ("DID + ln(GDP) + 三产比重", COVARIATES_B),
        ("DID + ln(GDP) + 财政收入", COVARIATES_C),
    ]
    out = []
    for name, covs in specs:
        d = regression_sample(df, extra_cols=covs)
        regs = ["shanghai_did"] + covs
        out.append({"name": name, "result": twfe_cluster(d, OUTCOME, regs)})
    return out


def exp4_alt_outcome(df: pd.DataFrame) -> dict:
    d = regression_sample(df, outcome=OUTCOME_LOG)
    return twfe_cluster(d, OUTCOME_LOG, ["shanghai_did"])


def exp5_subsamples(df: pd.DataFrame) -> list[dict]:
    specs = [
        (
            f"高覆盖城市(碳排放≥{MIN_OUTCOME_YEARS_SUBSAMPLE}年)",
            {"min_waste_years": MIN_OUTCOME_YEARS_SUBSAMPLE},
        ),
        (
            "剔除计划单列市对照",
            {"exclude_plan_cities": True},
        ),
        (
            "剔除对照城市自身政策后期",
            {"exclude_control_post_policy": True},
        ),
    ]
    out = []
    for name, kw in specs:
        d = regression_sample(df, **kw)
        out.append({"name": name, "result": twfe_cluster(d, OUTCOME, ["shanghai_did"])})
    return out


def exp6_covid_robustness(df: pd.DataFrame) -> list[dict]:
    d_full = regression_sample(df)
    d_pre_covid = regression_sample(
        df[df["data_year"] <= 2019]
    )
    d_no_covid_years = regression_sample(
        df[~df["data_year"].isin([2020, 2021, 2022])]
    )
    return [
        {"name": "全样本 2006–2022", "result": twfe_cluster(d_full, OUTCOME, ["shanghai_did"])},
        {
            "name": "截断样本 2006–2019（剔除疫情年）",
            "result": twfe_cluster(d_pre_covid, OUTCOME, ["shanghai_did"]),
        },
        {
            "name": "剔除 2020–2022 观测",
            "result": twfe_cluster(d_no_covid_years, OUTCOME, ["shanghai_did"]),
        },
    ]


def _ensure_ln(df: pd.DataFrame, outcome: str) -> str:
    col = f"_ln_{outcome}"
    if col not in df.columns:
        df[col] = np.where(df[outcome] > 0, np.log(df[outcome]), np.nan)
    return col


def collect_regression_battery(
    df: pd.DataFrame,
    outcome: str,
    sample_tag: str,
    treat_var: str = "shanghai_did",
) -> list[dict]:
    data = df.copy()
    _ensure_ln(data, outcome)
    ln_y = f"_ln_{outcome}"
    rows: list[dict] = []

    def tag(spec: str) -> str:
        return f"[{sample_tag}] {spec}"

    d0 = regression_sample(data, outcome=outcome)
    if treat_var == "shanghai_did":
        r = twfe_cluster(d0, outcome, ["shanghai_did"])
        rows.append({**result_row(tag("基准DID"), r, "shanghai_did"), "sample": sample_tag})
    else:
        r = twfe_cluster(d0, outcome, [treat_var])
        rows.append({**result_row(tag("2019政策单年"), r, treat_var), "sample": sample_tag})

    if treat_var != "shanghai_policy_2019_only":
        for name, covs in [
            ("DID+ln(GDP)", COVARIATES_A),
            ("DID+ln(GDP)+三产比重", COVARIATES_B),
            ("DID+ln(GDP)+财政收入", COVARIATES_C),
        ]:
            d = regression_sample(data, outcome=outcome, extra_cols=covs)
            r = twfe_cluster(d, outcome, ["shanghai_did"] + covs)
            rows.append({**result_row(tag(name), r, "shanghai_did"), "sample": sample_tag})

        d_ln = regression_sample(data, outcome=ln_y)
        if not d_ln.empty and d_ln[ln_y].notna().any():
            r = twfe_cluster(d_ln, ln_y, ["shanghai_did"])
            rows.append({**result_row(tag("因变量ln(碳排放)"), r, "shanghai_did"), "sample": sample_tag})

        for name, kw in [
            ("高覆盖城市≥12年", {"min_waste_years": MIN_OUTCOME_YEARS_SUBSAMPLE}),
            ("剔除计划单列市", {"exclude_plan_cities": True}),
            ("剔除对照城市政策后期", {"exclude_control_post_policy": True}),
        ]:
            d = regression_sample(data, outcome=outcome, **kw)
            r = twfe_cluster(d, outcome, ["shanghai_did"])
            rows.append({**result_row(tag(name), r, "shanghai_did"), "sample": sample_tag})

    return rows


def exp7_placebo(
    df: pd.DataFrame,
    tab: Path,
    fig: Path | None = None,
    *,
    outcome: str = OUTCOME,
    treat_var: str = "shanghai_did",
    file_tag: str = "",
    fig_name: str = "fig3_placebo_distribution.png",
    draw_fig: bool = True,
) -> pd.DataFrame:
    d = regression_sample(df, outcome=outcome)
    rows = []

    for py in PLACEBO_YEARS:
        dd = d.copy()
        dd["placebo_did"] = ((dd["city"] == TREAT_CITY) & (dd["data_year"] >= py)).astype(int)
        res = twfe_cluster(dd, outcome, ["placebo_did"])
        rows.append(result_row(f"虚假政策年{py}{file_tag}", res, "placebo_did"))

    rng = np.random.default_rng(42)
    controls = d[d["city"] != TREAT_CITY]["city"].unique()
    placebo_coefs = []
    for _ in range(N_PLACEBO_DRAWS):
        fake_city = rng.choice(controls)
        fake_year = int(rng.choice([2017, 2018, 2019]))
        dd = d.copy()
        dd["fake_did"] = ((dd["city"] == fake_city) & (dd["data_year"] >= fake_year)).astype(int)
        if dd["fake_did"].sum() == 0:
            continue
        try:
            res = twfe_cluster(dd, outcome, ["fake_did"])
            placebo_coefs.append(float(res["params"]["fake_did"]))
        except Exception:
            continue

    d0 = regression_sample(df, outcome=outcome)
    true = twfe_cluster(d0, outcome, [treat_var])
    true_b = float(true["params"][treat_var])
    if placebo_coefs:
        rows.append(
            {
                "spec": f"随机伪处理500次{file_tag}",
                "variable": "empirical_p",
                "coef": true_b,
                "se": np.nan,
                "pvalue": float(np.mean(np.abs(placebo_coefs) >= abs(true_b))),
                "nobs": true["nobs"],
                "r2": true["r2"],
            }
        )

    placebo_df = pd.DataFrame(rows)
    out_name = f"exp7_placebo{file_tag}.csv" if file_tag else "exp7_placebo.csv"
    placebo_df.to_csv(tab / out_name, index=False, encoding="utf-8-sig")

    if draw_fig and fig is not None and placebo_coefs and fig_name:
        fig7, ax = plt.subplots(figsize=(7, 4))
        ax.hist(placebo_coefs, bins=40, color="#95a5a6", edgecolor="white", alpha=0.85)
        ax.axvline(true_b, color="#c0392b", linewidth=2, label=f"真实系数 = {true_b:.2f}")
        ax.set_xlabel("安慰剂系数")
        ax.set_ylabel("频数")
        ax.set_title(f"安慰剂分布{file_tag}")
        ax.legend()
        fig7.tight_layout()
        fig7.savefig(fig / fig_name, dpi=150)
        plt.close(fig7)

    return placebo_df


def exp9_full_battery(df: pd.DataFrame, purged_df: pd.DataFrame, tab: Path, fig: Path) -> pd.DataFrame:
    all_rows: list[dict] = []

    all_rows += collect_regression_battery(df, OUTCOME, "A_原始2006-2022")

    precovid = df[df["data_year"] <= 2019].copy()
    all_rows += collect_regression_battery(precovid, OUTCOME, "B_剔除疫情2006-2019")

    all_rows += collect_regression_battery(purged_df, PURGED_OUTCOME, "C_CCP剥离2006-2022")

    all_rows += collect_regression_battery(
        purged_df,
        PURGED_OUTCOME,
        "D_2019政策单年",
        treat_var="shanghai_policy_2019_only",
    )

    battery = pd.DataFrame(all_rows)
    battery.to_csv(tab / "table_full_battery.csv", index=False, encoding="utf-8-sig")

    for tag in battery["sample"].unique():
        sub = battery[battery["sample"] == tag]
        safe = tag.replace("/", "-")
        sub.to_csv(tab / f"battery_{safe}.csv", index=False, encoding="utf-8-sig")

    d = regression_sample(purged_df, outcome=PURGED_OUTCOME)
    sh = d[d["city"] == TREAT_CITY].sort_values("data_year")
    desc_p = []
    for label, sub in [
        ("上海-政策前", sh[sh["data_year"] < POLICY_YEAR]),
        ("上海-政策后", sh[sh["data_year"] >= POLICY_YEAR]),
    ]:
        if len(sub):
            desc_p.append(
                {
                    "group": label,
                    "N": len(sub),
                    "原始碳排放均值": sub[OUTCOME].mean(),
                    "CCP碳排放均值": sub[PURGED_OUTCOME].mean(),
                }
            )
    pd.DataFrame(desc_p).to_csv(tab / "exp0_descriptive_purged_sh.csv", index=False, encoding="utf-8-sig")

    exp7_placebo(
        precovid, tab, fig,
        outcome=OUTCOME, file_tag="_precovid",
        fig_name="fig6_placebo_precovid.png",
    )
    exp7_placebo(
        purged_df, tab, fig,
        outcome=PURGED_OUTCOME, treat_var="shanghai_did", file_tag="_ccp",
        fig_name="fig7_placebo_ccp.png",
    )

    es_raw = pd.read_csv(tab / "exp1_event_study.csv")
    es_ccp = pd.read_csv(tab / "exp8_event_study_purged.csv")
    fig_cmp, ax = plt.subplots(figsize=(10, 5))
    ax.axhline(0, color="black", linewidth=0.8)
    ax.axvline(POLICY_YEAR - 0.5, color="gray", linestyle="--", alpha=0.7)
    ax.errorbar(
        es_raw["year"], es_raw["coef"], yerr=1.96 * es_raw["se"],
        fmt="o--", capsize=3, color="#2980b9", label="原始因变量",
    )
    ax.errorbar(
        es_ccp["year"], es_ccp["coef"], yerr=1.96 * es_ccp["se"],
        fmt="s-", capsize=3, color="#27ae60", label="CCP剥离后",
    )
    ax.set_xlabel("年份")
    ax.set_ylabel(f"事件研究系数（{OUTCOME_UNIT}）")
    ax.set_title("事件研究对比：原始 vs CCP（基准年2018）")
    ax.legend()
    ax.grid(True, alpha=0.3)
    fig_cmp.tight_layout()
    fig_cmp.savefig(fig / "fig8_event_study_compare.png", dpi=150)
    plt.close(fig_cmp)

    return battery


def exp7_placebo_legacy(df: pd.DataFrame, tab: Path, fig: Path) -> pd.DataFrame:
    return exp7_placebo(df, tab, fig, file_tag="", fig_name="fig3_placebo_distribution.png")


def exp8_covid_purge(df: pd.DataFrame, tab: Path, fig: Path) -> tuple[pd.DataFrame, pd.DataFrame]:
    purged_df, shocks = prepare_purged_panel(df)
    shocks.to_csv(tab / "exp8_covid_shocks.csv", index=False, encoding="utf-8-sig")

    rows = []
    specs = [
        (
            "【主结果】CCP-4 2019政策单年效应",
            purged_df,
            PURGED_OUTCOME,
            ["shanghai_policy_2019_only"],
            False,
            "shanghai_policy_2019_only",
        ),
        (
            "CCP-1 上海剥离疫情后全样本DID",
            purged_df,
            PURGED_OUTCOME,
            ["shanghai_did"],
            False,
            "shanghai_did",
        ),
        (
            "CCP-3 上海剥离+ln(GDP)",
            purged_df,
            PURGED_OUTCOME,
            ["shanghai_did", "ln_gdp_100m_yuan"],
            False,
            "shanghai_did",
        ),
        (
            "CCP-5 效应分解:2019与2020+",
            purged_df,
            PURGED_OUTCOME,
            ["shanghai_policy_2019_only", "shanghai_post_covid"],
            False,
            "shanghai_policy_2019_only",
        ),
        (
            "对照: 2006-2019截断样本",
            df[df["data_year"] <= 2019],
            OUTCOME,
            ["shanghai_did"],
            False,
            "shanghai_did",
        ),
        (
            "对照: 原始Y全样本DID",
            df,
            OUTCOME,
            ["shanghai_did"],
            False,
            "shanghai_did",
        ),
    ]

    decomp_second = None
    for name, data, y, xs, trends, key in specs:
        extra = [c for c in xs if c not in ("shanghai_did", "shanghai_policy_2019_only", "shanghai_post_covid")]
        d = regression_sample(data, outcome=y, extra_cols=extra if extra else None)
        res = twfe_cluster(d, y, xs, city_trends=trends)
        row = result_row(name, res, key)
        rows.append(row)
        if name.startswith("CCP-5"):
            decomp_second = result_row(name + " [2020+]", res, "shanghai_post_covid")

    if decomp_second:
        rows.append(decomp_second)

    ccp = pd.DataFrame(rows)
    ccp.to_csv(tab / "table_ccp_innovation.csv", index=False, encoding="utf-8-sig")

    sh = purged_df[purged_df["city"] == TREAT_CITY].sort_values("data_year")
    sh_reg = sh.dropna(subset=[OUTCOME, PURGED_OUTCOME])
    fig8, ax = plt.subplots(figsize=(8, 4.5))
    ax.plot(sh_reg["data_year"], sh_reg[OUTCOME], "o--", color="#95a5a6", label="原始碳排放")
    ax.plot(
        sh_reg["data_year"],
        sh_reg[PURGED_OUTCOME],
        "s-",
        color="#27ae60",
        linewidth=2,
        label="CCP剥离疫情后",
    )
    ax.axvline(POLICY_YEAR, color="gray", linestyle="--", alpha=0.8)
    ax.axvspan(2020, 2022.5, alpha=0.12, color="orange", label="疫情期")
    ax.set_xlabel("年份")
    ax.set_ylabel(OUTCOME_UNIT)
    ax.set_title(f"上海市{OUTCOME_LABEL}：原始序列与CCP调整序列")
    ax.legend()
    ax.grid(True, alpha=0.3)
    fig8.tight_layout()
    fig8.savefig(fig / "fig4_ccp_shanghai_series.png", dpi=150)
    plt.close(fig8)

    d = regression_sample(purged_df, outcome=PURGED_OUTCOME)
    d, es_cols = add_event_study_dummies(d, EVENT_STUDY_BASE)
    es_res = twfe_cluster(d, PURGED_OUTCOME, es_cols)
    es_rows = []
    for col in es_cols:
        year = int(col.split("_")[1])
        es_rows.append(
            {
                "year": year,
                "coef": float(es_res["params"][col]),
                "se": float(es_res["bse"][col]),
                "pvalue": float(es_res["pvalues"][col]),
            }
        )
    es_p = pd.DataFrame(es_rows).sort_values("year")
    es_p.to_csv(tab / "exp8_event_study_purged.csv", index=False, encoding="utf-8-sig")

    plot_df = pd.concat(
        [
            pd.DataFrame([{"year": EVENT_STUDY_BASE, "coef": 0.0, "se": 0.0}]),
            es_p,
        ],
        ignore_index=True,
    ).sort_values("year")
    fig9, ax = plt.subplots(figsize=(9, 5))
    ax.axhline(0, color="black", linewidth=0.8)
    ax.axvline(POLICY_YEAR - 0.5, color="gray", linestyle="--", alpha=0.7)
    ax.errorbar(
        plot_df["year"],
        plot_df["coef"],
        yerr=1.96 * plot_df["se"],
        fmt="o-",
        capsize=3,
        color="#27ae60",
    )
    ax.set_xlabel("年份")
    ax.set_ylabel(f"相对{EVENT_STUDY_BASE}年（CCP因变量，{OUTCOME_UNIT}）")
    ax.set_title("CCP剥离后事件研究")
    ax.grid(True, alpha=0.3)
    fig9.tight_layout()
    fig9.savefig(fig / "fig5_event_study_purged.png", dpi=150)
    plt.close(fig9)

    return ccp, purged_df


def _collect_main_table(df: pd.DataFrame) -> pd.DataFrame:
    rows = []
    r2 = exp2_baseline_did(df)
    rows.append(result_row("(1) 基准 DID", r2, "shanghai_did"))

    for i, item in enumerate(exp3_covariates(df), start=2):
        rows.append(
            result_row(f"({i}) {item['name']}", item["result"], "shanghai_did")
        )

    r4 = exp4_alt_outcome(df)
    rows.append(result_row(f"({len(rows)+1}) 因变量: ln(碳排放)", r4, "shanghai_did"))

    for item in exp5_subsamples(df):
        rows.append(result_row(item["name"], item["result"], "shanghai_did"))

    for item in exp6_covid_robustness(df):
        rows.append(result_row(item["name"], item["result"], "shanghai_did"))

    return results_to_table(rows)


def run_all(data_path) -> None:
    tab, fig = _ensure_dirs()
    df = load_panel(data_path)

    print(f"样本 {YEAR_START}–{YEAR_END}，城市 {df['city'].nunique()}，观测 {len(df)}")

    exp0_descriptive(df, tab, fig)
    print("完成 实验0 描述性统计")

    exp1_event_study(df, tab, fig)
    print("完成 实验1 事件研究")

    main = _collect_main_table(df)
    main.to_csv(tab / "table_main_regressions.csv", index=False, encoding="utf-8-sig")
    print("完成 实验2–6 主回归表")

    exp7_placebo(df, tab, fig, file_tag="", fig_name="fig3_placebo_distribution.png")
    print("完成 实验7 安慰剂（原始样本）")

    ccp, purged_df = exp8_covid_purge(df, tab, fig)
    print("完成 实验8 CCP疫情剥离")

    battery = exp9_full_battery(df, purged_df, tab, fig)
    print("完成 实验9 三套样本完整实验复跑")
    print(battery.groupby("sample")[["spec", "coef", "pvalue"]].head(3))

    meta = {
        "treat_city": TREAT_CITY,
        "control": "除上海外35城",
        "sample_years": [YEAR_START, YEAR_END],
        "outcome": OUTCOME,
        "purged_outcome": PURGED_OUTCOME,
        "policy_year": POLICY_YEAR,
        "event_study_base": EVENT_STUDY_BASE,
        "innovation": "Control-group Counterfactual Purging (CCP)",
    }
    (RESULTS_DIR / "run_meta.json").write_text(
        json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print(f"\n全部结果已保存至: {RESULTS_DIR.resolve()}")
