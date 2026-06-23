from __future__ import annotations

import numpy as np
import pandas as pd

from .config import (
    EVENT_STUDY_BASE,
    OUTCOME,
    OUTCOME_LOG,
    POLICY_YEAR,
    TREAT_CITY,
    YEAR_END,
    YEAR_START,
)


def load_panel(path) -> pd.DataFrame:
    df = pd.read_csv(path, encoding="utf-8-sig")
    df = df[(df["data_year"] >= YEAR_START) & (df["data_year"] <= YEAR_END)].copy()
    df["is_shanghai"] = (df["city"] == TREAT_CITY).astype(int)
    df["shanghai_post"] = (
        (df["city"] == TREAT_CITY) & (df["data_year"] >= POLICY_YEAR)
    ).astype(int)
    df["shanghai_did"] = df["shanghai_post"]

    df["ln_gdp_100m_yuan"] = np.where(
        df["gdp_100m_yuan"] > 0, np.log(df["gdp_100m_yuan"]), np.nan
    )
    df["ln_fiscal_revenue_10k_yuan"] = np.where(
        df["fiscal_revenue_10k_yuan"] > 0,
        np.log(df["fiscal_revenue_10k_yuan"]),
        np.nan,
    )
    df[OUTCOME_LOG] = np.where(df[OUTCOME] > 0, np.log(df[OUTCOME]), np.nan)

    df["post2019"] = (df["data_year"] >= POLICY_YEAR).astype(int)
    return df


def regression_sample(
    df: pd.DataFrame,
    outcome: str = OUTCOME,
    extra_cols: list[str] | None = None,
    *,
    exclude_control_post_policy: bool = False,
    min_waste_years: int | None = None,
    exclude_plan_cities: bool = False,
) -> pd.DataFrame:
    d = df.copy()

    if exclude_plan_cities:
        plan = {"深圳", "厦门", "宁波", "青岛", "大连"}
        d = d[(d["city"] == TREAT_CITY) | (~d["city"].isin(plan))]

    if exclude_control_post_policy:
        # 对照城市自身实施垃圾分类后的年份不再作为对照
        mask_own = (
            (d["city"] != TREAT_CITY)
            & d["policy_year"].notna()
            & (d["data_year"] >= d["policy_year"])
        )
        d = d[~mask_own]

    if min_waste_years is not None:
        valid = (
            d.groupby("city")[outcome]
            .apply(lambda s: s.notna().sum())
            .loc[lambda s: s >= min_waste_years]
            .index
        )
        d = d[d["city"].isin(valid)]

    need = [outcome, "city", "data_year", "shanghai_did"]
    if extra_cols:
        need += extra_cols
    d = d.dropna(subset=[outcome])
    return d.sort_values(["city", "data_year"]).reset_index(drop=True)


def add_event_study_dummies(df: pd.DataFrame, base_year: int = EVENT_STUDY_BASE) -> tuple[pd.DataFrame, list[str]]:
    d = df.copy()
    years = sorted(d["data_year"].unique())
    es_cols = []
    for y in years:
        if y == base_year:
            continue
        col = f"es_{y}"
        d[col] = ((d["city"] == TREAT_CITY) & (d["data_year"] == y)).astype(int)
        es_cols.append(col)
    return d, es_cols
