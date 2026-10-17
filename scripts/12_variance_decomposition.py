#!/usr/bin/env python3
"""Variance decomposition on the full FFM sample (no CV): how much of each
target's variance is state identity vs demographics?

For each target: OLS R2 of
  (a) state dummies alone
  (b) F1 demographics alone
  (c) both
Incremental R2 in both directions, plus the exact 2-block Shapley split
(with two blocks Shapley = average of each block's marginal contribution
over the two orderings).

This is a descriptive decomposition, not prediction, so in-sample OLS fit is
the point (no ridge variant is computed). Unweighted and population-weighted
rows.

Output: results/variance_decomposition.csv
"""
import os

import numpy as np
import pandas as pd
from sklearn.linear_model import LinearRegression

BASE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
import sys
from importlib import import_module
sys.path.insert(0, f"{BASE}/scripts")
prep = import_module("10_prepare_modeling_data")
F1 = prep.F1_FEATURES

TARGETS = ["plan_count", "issuer_count", "metal_bronze_share",
           "metal_silver_share", "metal_gold_share", "ptype_ppo_share",
           "any_ppo"]


def r2_ols(X, y, w=None):
    m = LinearRegression().fit(X, y, sample_weight=w)
    yhat = m.predict(X)
    ww = w if w is not None else np.ones_like(y)
    ybar = np.average(y, weights=ww)
    return 1 - np.average((y - yhat) ** 2, weights=ww) / \
        np.average((y - ybar) ** 2, weights=ww)


def main():
    df = pd.read_csv(f"{BASE}/data/modeling_table.csv")
    rows = []
    for target in TARGETS:
        sub = df[df[target].notna()].reset_index(drop=True)
        y = sub[target].to_numpy(float)
        Xd = sub[F1].to_numpy(float)                      # demographics
        Xs = pd.get_dummies(sub["state_code"], drop_first=True) \
               .to_numpy(float)                           # state dummies
        Xb = np.hstack([Xd, Xs])
        for wname, w in [("unweighted", None),
                         ("pop_weighted", sub["pop_weight"].to_numpy(float))]:
            r2_s = r2_ols(Xs, y, w)
            r2_d = r2_ols(Xd, y, w)
            r2_b = r2_ols(Xb, y, w)
            shap_state = 0.5 * (r2_s + (r2_b - r2_d))
            shap_demo = 0.5 * (r2_d + (r2_b - r2_s))
            rows.append({
                "target": target, "weighting": wname, "n": len(y),
                "r2_state_alone": r2_s, "r2_demo_alone": r2_d,
                "r2_both": r2_b,
                "incr_state_given_demo": r2_b - r2_d,
                "incr_demo_given_state": r2_b - r2_s,
                "shapley_state": shap_state, "shapley_demo": shap_demo,
                "shapley_state_share_of_r2": shap_state / r2_b if r2_b > 0 else np.nan,
            })
        print(f"{target:22s} state={rows[-2]['r2_state_alone']:.3f} "
              f"demo={rows[-2]['r2_demo_alone']:.3f} "
              f"both={rows[-2]['r2_both']:.3f}")
    pd.DataFrame(rows).to_csv(f"{BASE}/results/variance_decomposition.csv",
                              index=False)


if __name__ == "__main__":
    main()
