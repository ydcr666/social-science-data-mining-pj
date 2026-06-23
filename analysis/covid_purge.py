from __future__ import annotations

import numpy as np
import pandas as pd

from .config import OUTCOME, POLICY_YEAR, TREAT_CITY

COVID_YEARS = [2020, 2021, 2022]
PURGED_OUTCOME = "co2_covid_purged"
BASELINE_YEARS = (2017, 2018, 2019)


def estimate_covid_shocks(
    df: pd.DataFrame,
    outcome: str = OUTCOME,
    baseline_years: tuple[int, ...] = BASELINE_YEARS,
) -> pd.DataFrame:
    ctrl = df[df["city"] != TREAT_CITY].dropna(subset=[outcome])
    base = ctrl[ctrl["data_year"].isin(baseline_years)][outcome].mean()
    rows = []
    for y in COVID_YEARS:
        sub = ctrl[ctrl["data_year"] == y][outcome]
        if sub.empty:
            continue
        mean_y = sub.mean()
        rows.append(
            {
                "data_year": y,
                "control_mean": mean_y,
                "baseline_mean": base,
                "covid_shock": mean_y - base,
                "n_control_cities": sub.index.nunique() if hasattr(sub.index, "nunique") else len(sub),
            }
        )
    return pd.DataFrame(rows)


def apply_covid_purge(
    df: pd.DataFrame,
    shocks: pd.DataFrame,
    outcome: str = OUTCOME,
    out_col: str = PURGED_OUTCOME,
    *,
    shanghai_only: bool = True,
) -> pd.DataFrame:
    d = df.copy()
    d[out_col] = d[outcome]
    shock_map = dict(zip(shocks["data_year"], shocks["covid_shock"]))
    for y, shock in shock_map.items():
        if shanghai_only:
            mask = (d["city"] == TREAT_CITY) & (d["data_year"] == y)
        else:
            mask = d["data_year"] == y
        d.loc[mask, out_col] = d.loc[mask, out_col] - shock
    return d


def add_policy_covid_split(df: pd.DataFrame) -> pd.DataFrame:
    d = df.copy()
    d["shanghai_policy_2019_only"] = (
        (d["city"] == TREAT_CITY) & (d["data_year"] == POLICY_YEAR)
    ).astype(int)
    d["shanghai_post_covid"] = (
        (d["city"] == TREAT_CITY) & (d["data_year"].isin(COVID_YEARS))
    ).astype(int)
    d["shanghai_did_precovid"] = (
        (d["city"] == TREAT_CITY) & (d["data_year"] >= POLICY_YEAR) & (d["data_year"] < 2020)
    ).astype(int)
    return d


def prepare_purged_panel(df: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    shocks = estimate_covid_shocks(df)
    purged = apply_covid_purge(df, shocks)
    purged = add_policy_covid_split(purged)
    return purged, shocks


def shocks_to_jsonable(shocks: pd.DataFrame) -> list[dict]:
    return shocks.to_dict(orient="records")
