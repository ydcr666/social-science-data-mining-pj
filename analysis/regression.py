from __future__ import annotations

import pandas as pd
import statsmodels.formula.api as smf


def twfe_cluster(
    df: pd.DataFrame,
    outcome: str,
    regressors: list[str],
    cluster_col: str = "city",
    *,
    city_trends: bool = False,
) -> dict:
    d = df.dropna(subset=[outcome] + regressors + [cluster_col, "data_year"]).copy()
    if d.empty:
        raise ValueError("回归样本为空，请检查变量缺失。")

    x_part = " + ".join(regressors)
    trend = " + C(city):data_year" if city_trends else ""
    formula = f"{outcome} ~ {x_part} + C(city) + C(data_year){trend}"
    model = smf.ols(formula, data=d).fit(
        cov_type="cluster", cov_kwds={"groups": d[cluster_col]}
    )

    params = model.params
    bse = model.bse
    pvalues = model.pvalues

    return {
        "model": model,
        "nobs": int(model.nobs),
        "r2": float(model.rsquared),
        "params": params,
        "bse": bse,
        "pvalues": pvalues,
        "regressors": regressors,
        "outcome": outcome,
    }


def result_row(name: str, res: dict, reg: str | None = None) -> dict:
    key = reg or (res["regressors"][0] if len(res["regressors"]) == 1 else None)
    if key is None or key not in res["params"].index:
        avail = [k for k in res["params"].index if k in res["regressors"]]
        key = avail[0] if avail else key
    if key not in res["params"].index:
        return {
            "spec": name,
            "variable": reg or "NA",
            "coef": float("nan"),
            "se": float("nan"),
            "pvalue": float("nan"),
            "nobs": res["nobs"],
            "r2": res["r2"],
        }
    return {
        "spec": name,
        "variable": key,
        "coef": float(res["params"][key]),
        "se": float(res["bse"][key]),
        "pvalue": float(res["pvalues"][key]),
        "nobs": res["nobs"],
        "r2": res["r2"],
    }


def results_to_table(rows: list[dict]) -> pd.DataFrame:
    return pd.DataFrame(rows)
