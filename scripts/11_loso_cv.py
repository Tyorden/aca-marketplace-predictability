#!/usr/bin/env python3
"""Paper A main analysis: LOSO CV vs within-sample random CV.

Schemes:
  loso     — leave-one-state-out (30 folds)
  random5  — pooled random 5-fold (shuffled, seed 42): the "apparent skill" contrast
  grouped5 — states randomly partitioned into 5 groups (seed 42): sanity check,
             should look like LOSO

Models: ridge (standardized, alpha tuned in-fold via RidgeCV), random forest,
HistGradientBoosting, KNN (k tuned in-fold via GridSearchCV), plus two
baselines: training-set mean, log-population-only OLS.

All preprocessing lives inside sklearn Pipelines fit on the training fold only.
Evaluation: population-weighted and unweighted R2/MAE, unweighted Spearman
(no standard weighted Spearman), pooled over out-of-fold predictions and
per-state. AUC added for the any_ppo binary target.

Outputs (results/):
  metrics_pooled.csv, metrics_per_state.csv, predictions_oof.csv.gz
"""
import os
import time
import numpy as np
import pandas as pd
from scipy.stats import spearmanr
from sklearn.dummy import DummyRegressor
from sklearn.ensemble import HistGradientBoostingRegressor, RandomForestRegressor
from sklearn.linear_model import LinearRegression, RidgeCV
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import GridSearchCV, KFold
from sklearn.neighbors import KNeighborsRegressor
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

BASE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SEED = 42

from importlib import import_module
import sys
sys.path.insert(0, f"{BASE}/scripts")
prep = import_module("10_prepare_modeling_data")
F1 = prep.F1_FEATURES
F2 = F1 + prep.F2_EXTRA

TARGETS = ["plan_count", "issuer_count", "metal_bronze_share",
           "metal_silver_share", "metal_gold_share", "ptype_ppo_share",
           "any_ppo"]
MIX_TARGETS = {"metal_bronze_share", "metal_silver_share", "metal_gold_share",
               "ptype_ppo_share", "any_ppo"}


def make_models(feature_names):
    logpop_idx = [feature_names.index("log_population")]

    class ColSel:
        """Picklable column selector for the log-pop baseline."""
        def __init__(self, idx):
            self.idx = idx
        def fit(self, X, y=None):
            return self
        def transform(self, X):
            return np.asarray(X)[:, self.idx]
        def get_params(self, deep=True):
            return {"idx": self.idx}
        def set_params(self, **p):
            self.idx = p.get("idx", self.idx)
            return self

    return {
        "baseline_mean": DummyRegressor(strategy="mean"),
        "baseline_logpop": Pipeline([("sel", ColSel(logpop_idx)),
                                     ("ols", LinearRegression())]),
        "ridge": Pipeline([("sc", StandardScaler()),
                           ("m", RidgeCV(alphas=np.logspace(-3, 4, 15)))]),
        "rf": RandomForestRegressor(n_estimators=300, min_samples_leaf=2,
                                    n_jobs=-1, random_state=SEED),
        "hgb": HistGradientBoostingRegressor(random_state=SEED),
        "knn": GridSearchCV(
            Pipeline([("sc", StandardScaler()),
                      ("m", KNeighborsRegressor())]),
            param_grid={"m__n_neighbors": [3, 5, 10, 20, 40]},
            cv=KFold(5, shuffle=True, random_state=SEED),
            scoring="neg_mean_absolute_error", n_jobs=-1),
    }


def weighted_r2(y, yhat, w):
    ybar = np.average(y, weights=w)
    ss_res = np.average((y - yhat) ** 2, weights=w)
    ss_tot = np.average((y - ybar) ** 2, weights=w)
    return 1.0 - ss_res / ss_tot if ss_tot > 0 else np.nan


def metrics_row(y, yhat, w, binary=False):
    out = {
        "n": len(y),
        "r2_w": weighted_r2(y, yhat, w),
        "r2_u": weighted_r2(y, yhat, np.ones_like(w)),
        "mae_w": np.average(np.abs(y - yhat), weights=w),
        "mae_u": np.mean(np.abs(y - yhat)),
        "spearman": spearmanr(y, yhat).correlation if len(y) > 2 else np.nan,
    }
    if binary and 0 < y.mean() < 1:
        out["auc"] = roc_auc_score(y, yhat)
    else:
        out["auc"] = np.nan
    return out


def fold_indices(scheme, states, n, rng_seed=SEED):
    """Yield (train_idx, test_idx, fold_label) for the scheme."""
    idx = np.arange(n)
    if scheme == "loso":
        for st in np.unique(states):
            te = idx[states == st]
            yield idx[states != st], te, st
    elif scheme == "random5":
        for k, (tr, te) in enumerate(
                KFold(5, shuffle=True, random_state=rng_seed).split(idx)):
            yield tr, te, f"fold{k}"
    elif scheme == "grouped5":
        rng = np.random.default_rng(rng_seed)
        uniq = np.array(sorted(np.unique(states)))
        perm = rng.permutation(len(uniq))
        group_of = {st: g for g, chunk in
                    enumerate(np.array_split(uniq[perm], 5)) for st in chunk}
        g = np.array([group_of[s] for s in states])
        for k in range(5):
            yield idx[g != k], idx[g == k], f"group{k}"


def main():
    df = pd.read_csv(f"{BASE}/data/modeling_table.csv")
    pooled_rows, state_rows, pred_rows = [], [], []
    t_start = time.time()

    for featset_name, feats in [("F1", F1), ("F2", F2)]:
        models = make_models(feats)
        for target in TARGETS:
            sub = df[df[target].notna()].reset_index(drop=True)
            X = sub[feats].to_numpy(float)
            y = sub[target].to_numpy(float)
            w = sub["pop_weight"].to_numpy(float)
            states = sub["state_code"].to_numpy()
            binary = target == "any_ppo"
            for scheme in ["loso", "random5", "grouped5"]:
                for mname, proto in models.items():
                    t0 = time.time()
                    yhat = np.full(len(y), np.nan)
                    fold_lab = np.empty(len(y), dtype=object)
                    for tr, te, lab in fold_indices(scheme, states, len(y)):
                        import sklearn.base
                        model = sklearn.base.clone(proto)
                        model.fit(X[tr], y[tr])
                        yhat[te] = model.predict(X[te])
                        fold_lab[te] = lab
                    row = {"target": target, "featset": featset_name,
                           "scheme": scheme, "model": mname,
                           "seconds": round(time.time() - t0, 1)}
                    row.update(metrics_row(y, yhat, w, binary))
                    pooled_rows.append(row)
                    # per-state metrics from pooled OOF predictions
                    if scheme in ("loso", "random5"):
                        for st in np.unique(states):
                            m = states == st
                            srow = {"target": target, "featset": featset_name,
                                    "scheme": scheme, "model": mname,
                                    "state": st}
                            srow.update(metrics_row(y[m], yhat[m], w[m], binary))
                            state_rows.append(srow)
                        pred_rows.append(pd.DataFrame({
                            "county_fips": sub["county_fips"],
                            "state": states, "target": target,
                            "featset": featset_name, "scheme": scheme,
                            "model": mname, "y_true": y, "y_pred": yhat,
                            "pop_weight": w, "fold": fold_lab}))
                    print(f"{featset_name} {target:22s} {scheme:8s} {mname:16s} "
                          f"r2_w={row['r2_w']:+.3f} r2_u={row['r2_u']:+.3f} "
                          f"({row['seconds']}s)", flush=True)

    pd.DataFrame(pooled_rows).to_csv(f"{BASE}/results/metrics_pooled.csv",
                                     index=False)
    pd.DataFrame(state_rows).to_csv(f"{BASE}/results/metrics_per_state.csv",
                                    index=False)
    pd.concat(pred_rows).to_csv(f"{BASE}/results/predictions_oof.csv.gz",
                                index=False, compression="gzip")
    print(f"TOTAL {time.time() - t_start:.0f}s")


if __name__ == "__main__":
    main()
