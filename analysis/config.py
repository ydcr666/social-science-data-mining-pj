from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DATA_FILE = ROOT / "data" / "analysis_panel_full.csv"
RESULTS_DIR = ROOT / "results"

TREAT_CITY = "上海"
YEAR_START = 2006
YEAR_END = 2022
POLICY_YEAR = 2019
EVENT_STUDY_BASE = 2018

OUTCOME = "co2_emission_mt"
OUTCOME_LOG = "ln_co2_emission_mt"
OUTCOME_LABEL = "表观CO2排放量"
OUTCOME_UNIT = "Mt"

COVARIATES_A = ["ln_gdp_100m_yuan"]
COVARIATES_B = COVARIATES_A + ["tertiary_share"]
COVARIATES_C = COVARIATES_A + ["ln_fiscal_revenue_10k_yuan"]

PLACEBO_YEARS = [2016, 2017]
MIN_OUTCOME_YEARS_SUBSAMPLE = 12
MIN_WASTE_YEARS_SUBSAMPLE = MIN_OUTCOME_YEARS_SUBSAMPLE
N_PLACEBO_DRAWS = 500
