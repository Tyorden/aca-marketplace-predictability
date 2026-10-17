#!/usr/bin/env python3
"""State-grouped 5-fold cross-validation over several random partitions of the states.

The main analysis (11_loso_cv.py) runs the grouped scheme once, with the states assigned to
five folds by one seeded permutation (seed 42). This script repeats the grouped scheme for
each target's best model (the learner with the highest LOSO population-weighted R2 in
results/metrics_pooled.csv, feature set F1) under the seed-42 partition and ten further
partitions (seeds 0 to 9), with the same model and fold code as the main analysis, and
records the pooled out-of-fold metrics of every run beside the archived random 5-fold and
LOSO values. The seed-42 rows reproduce the archived grouped values.

Output: results/grouped_partitions.csv (one row per target and partition seed).
"""
import os
import sys
from importlib import import_module

import numpy as np
import pandas as pd
import sklearn.base

BASE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, f"{BASE}/scripts")
prep = import_module("10_prepare_modeling_data")
cv11 = import_module("11_loso_cv")

SEEDS = [42] + list(range(10))
LEARNERS = ["ridge", "rf", "hgb", "knn"]


def main():
    df = pd.read_csv(f"{BASE}/data/modeling_table.csv")
    pooled = pd.read_csv(f"{BASE}/results/metrics_pooled.csv")
    p1 = pooled[(pooled.featset == "F1") & pooled.model.isin(LEARNERS)]
    best = (p1[p1.scheme == "loso"].sort_values("r2_w", ascending=False)
            .groupby("target").first()["model"].to_dict())
    feats = prep.F1_FEATURES
    models = cv11.make_models(feats)
    rows = []
    for target in cv11.TARGETS:
        model_name = best[target]
        sub = df[df[target].notna()].reset_index(drop=True)
        X = sub[feats].to_numpy(float)
        y = sub[target].to_numpy(float)
        w = sub["pop_weight"].to_numpy(float)
        states = sub["state_code"].to_numpy()
        ref = {s: p1[(p1.target == target) & (p1.model == model_name) & (p1.scheme == s)].iloc[0]
               for s in ("random5", "loso")}
        for seed in SEEDS:
            yhat = np.full(len(y), np.nan)
            for tr, te, _ in cv11.fold_indices("grouped5", states, len(y), rng_seed=seed):
                m = sklearn.base.clone(models[model_name])
                m.fit(X[tr], y[tr])
                yhat[te] = m.predict(X[te])
            met = cv11.metrics_row(y, yhat, w, target == "any_ppo")
            row = {"target": target, "model": model_name, "partition_seed": seed,
                   "grouped_r2_w": met["r2_w"], "grouped_r2_u": met["r2_u"],
                   "grouped_mae_w": met["mae_w"], "grouped_mae_u": met["mae_u"],
                   "random5_r2_w": ref["random5"]["r2_w"], "random5_r2_u": ref["random5"]["r2_u"],
                   "loso_r2_w": ref["loso"]["r2_w"], "loso_r2_u": ref["loso"]["r2_u"]}
            rows.append(row)
            print(f"{target:22s} {model_name:6s} seed {seed:2d} grouped r2_w={met['r2_w']:+.3f} "
                  f"r2_u={met['r2_u']:+.3f} (random {row['random5_r2_w']:+.3f}, loso {row['loso_r2_w']:+.3f})",
                  flush=True)
    out = pd.DataFrame(rows)
    out.to_csv(f"{BASE}/results/grouped_partitions.csv", index=False)
    summ = out.groupby("target").agg(
        grouped_w_min=("grouped_r2_w", "min"), grouped_w_max=("grouped_r2_w", "max"),
        grouped_u_min=("grouped_r2_u", "min"), grouped_u_max=("grouped_r2_u", "max"),
        below_loso_w=("grouped_r2_w", lambda s: int((s < out.loc[s.index, "loso_r2_w"]).sum())),
        below_loso_u=("grouped_r2_u", lambda s: int((s < out.loc[s.index, "loso_r2_u"]).sum())),
        min_gap_w=("grouped_r2_w", lambda s: float((out.loc[s.index, "random5_r2_w"] - s).min())),
        min_gap_u=("grouped_r2_u", lambda s: float((out.loc[s.index, "random5_r2_u"] - s).min())))
    pd.set_option("display.width", 200)
    print(summ.round(3).to_string())


if __name__ == "__main__":
    main()
