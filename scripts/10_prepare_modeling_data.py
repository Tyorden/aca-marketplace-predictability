#!/usr/bin/env python3
"""Build the Paper A modeling table from the public county file
(data/county_public.csv, written by scripts/00_build_from_public.py).

- Sample: every county of the 30 HealthCare.gov states in plan year 2026
  (28 FFM states plus AR and OR on the federal platform; "FFM" stays the
  short label used throughout the scripts), 2,055 counties.
- Targets, all at county grain from the CMS plan-year 2026 Plan Attributes
  and Service Area PUFs: plan count; issuer count; bronze, silver and gold
  metal shares; PPO share of plans; any-PPO binary. Two extra columns are
  carried for the robustness script: plan_count_statewide (distinct plans
  offered anywhere in the state) and issuer_count_qhp (issuers among the
  counted plans).
- Features: F1 pure demographics (44 columns); F2 = F1 + coverage mix.
- Flag: small-population counties (< 500 people).

Writes data/modeling_table.csv and prints a manifest.
"""
import json
import os

import pandas as pd

BASE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

# The 30 HealthCare.gov states of plan year 2026 (the PUF universe; see 00_build_from_public.py).
FFM_STATES = [
    "AK", "AL", "AR", "AZ", "DE", "FL", "HI", "IA", "IN", "KS", "LA", "MI",
    "MO", "MS", "MT", "NC", "ND", "NE", "NH", "OH", "OK", "OR", "SC", "SD",
    "TN", "TX", "UT", "WI", "WV", "WY",
]

F1_FEATURES = [
    # age structure
    "age_under6_sh", "age_6_18_sh", "age_19_25_sh", "age_26_34_sh",
    "age_35_44_sh", "age_45_54_sh", "age_55_64_sh", "age_65_74_sh",
    "age_75plus_sh",
    # race / ethnicity
    "race_white_nh_sh", "race_black_sh", "race_aian_sh", "race_asian_sh",
    "race_nhopi_sh", "race_other_race_sh", "race_two_plus_sh",
    "race_hispanic_sh",
    # income brackets
    "inc_lt25k_sh", "inc_25_50k_sh", "inc_50_75k_sh", "inc_75_100k_sh",
    "inc_100k_plus_sh",
    # FPL bands
    "fpl_lt100_sh", "fpl_lt138_sh", "fpl_138_399_sh", "fpl_400plus_sh",
    # education
    "edu_lt_hs_sh", "edu_hs_sh", "edu_some_college_sh", "edu_bachelors_plus_sh",
    # employment / work
    "emp_employed_sh", "emp_unemployed_sh", "emp_nilf_sh",
    "work_fulltime_sh", "work_parttime_sh", "work_no_work_sh",
    # citizenship
    "cit_native_born_sh", "cit_foreign_born_sh", "cit_naturalized_sh",
    "cit_noncitizen_sh",
    # other
    "disability_sh", "female_sh", "log_population", "uninsured_rate",
]

F2_EXTRA = [
    "cov_employer_sh", "cov_direct_purchase_sh", "cov_medicare_sh",
    "cov_medicaid_sh",
]

TARGETS = ["plan_count", "issuer_count", "metal_bronze_share",
           "metal_silver_share", "metal_gold_share", "ptype_ppo_share",
           "any_ppo"]
EXTRA = ["plan_count_statewide", "issuer_count_qhp"]


def main():
    df = pd.read_csv(f"{BASE}/data/county_public.csv", dtype={"county_fips": str})
    n0 = len(df)
    assert sorted(df["state_code"].unique()) == sorted(FFM_STATES), "state set differs"
    df["pop_weight"] = df["Total Population"].clip(lower=1)
    df["flag_pop_lt500"] = (df["Total Population"] < 500).astype(int)

    keep = (["county_fips", "state_code", "Total Population", "pop_weight",
             "flag_pop_lt500"] + F1_FEATURES + F2_EXTRA + TARGETS + EXTRA)
    out = df[keep].copy()
    nulls = out[F1_FEATURES + F2_EXTRA + TARGETS].isna().sum()
    assert nulls.sum() == 0, f"null features or targets:\n{nulls[nulls > 0]}"
    out.to_csv(f"{BASE}/data/modeling_table.csv", index=False)

    manifest = {
        "counties": n0,
        "n_states": int(out["state_code"].nunique()),
        "flag_pop_lt500": int(out["flag_pop_lt500"].sum()),
        "any_ppo_prevalence": float(out["any_ppo"].mean()),
        "plan_count_varies_within_states": int(
            (out.groupby("state_code")["plan_count"].nunique() > 1).sum()),
        "issuer_count_varies_within_states": int(
            (out.groupby("state_code")["issuer_count"].nunique() > 1).sum()),
        "feature_nulls_F1": int(out[F1_FEATURES].isna().sum().sum()),
        "feature_nulls_F2extra": int(out[F2_EXTRA].isna().sum().sum()),
        "per_state_n": out["state_code"].value_counts().to_dict(),
    }
    print(json.dumps(manifest, indent=2))


if __name__ == "__main__":
    main()
