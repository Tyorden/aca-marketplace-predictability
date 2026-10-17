#!/usr/bin/env python3
"""Robustness analyses for Paper A (public-data build).

A. Drop counties with population < 500: the two count targets, LOSO.

B. Issuer-count definition: issuer_count_qhp (distinct issuers among the
   plans counted in plan_count) in place of issuer_count (distinct issuers
   with a service area covering the county), LOSO and random 5-fold.

C. State-level leave-one-out (n = 30): aggregate demographics to the state
   (population-weighted county shares; log of state population) and
   predict state-level targets, leave-one-out = leave-one-state-out.
   State targets: the population-weighted mean of each county target
   (plan_count, issuer_count, the three metal shares, PPO share), the
   number of distinct plans offered anywhere in the state
   (plan_count_statewide), and any_ppo = 1 if any county of the state has
   a PPO plan. Ridge + KNN + RF + baselines.

Outputs: results/robustness_flags.csv, results/state_level_loo.csv,
         results/state_level_loo_predictions.csv
"""
import os
import sys
from importlib import import_module

import numpy as np
import pandas as pd
import sklearn.base
from sklearn.dummy import DummyRegressor
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import LinearRegression, RidgeCV
from sklearn.model_selection import GridSearchCV, KFold
from sklearn.neighbors import KNeighborsRegressor
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

BASE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SEED = 42
sys.path.insert(0, f"{BASE}/scripts")
prep = import_module("10_prepare_modeling_data")
cv11 = import_module("11_loso_cv")
F1 = prep.F1_FEATURES


def run_cv(sub, target, feats, schemes=("loso", "random5"), models=None,
           label=""):
    models = models or cv11.make_models(feats)
    X = sub[feats].to_numpy(float)
    y = sub[target].to_numpy(float)
    w = sub["pop_weight"].to_numpy(float)
    states = sub["state_code"].to_numpy()
    rows = []
    for scheme in schemes:
        for mname, proto in models.items():
            yhat = np.full(len(y), np.nan)
            for tr, te, _ in cv11.fold_indices(scheme, states, len(y)):
                m = sklearn.base.clone(proto)
                m.fit(X[tr], y[tr])
                yhat[te] = m.predict(X[te])
            row = {"analysis": label, "target": target, "scheme": scheme,
                   "model": mname}
            row.update(cv11.metrics_row(y, yhat, w, target == "any_ppo"))
            rows.append(row)
            print(f"{label:24s} {target:20s} {scheme:8s} {mname:16s} "
                  f"r2_w={row['r2_w']:+.3f} r2_u={row['r2_u']:+.3f}",
                  flush=True)
    return rows


def state_level_loo(df):
    """Aggregate to state; LOO prediction of state-level targets."""
    g = df.groupby("state_code")
    st = g.apply(lambda d: pd.Series(
        {f: np.average(d[f], weights=d["pop_weight"])
         for f in F1 if f != "log_population"}), include_groups=False)
    st["log_population"] = np.log(g["Total Population"].sum())
    mean_targets = ["plan_count", "issuer_count", "metal_bronze_share",
                    "metal_silver_share", "metal_gold_share", "ptype_ppo_share"]
    for t in mean_targets:
        st[t] = g.apply(lambda d, t=t: np.average(d[t], weights=d["pop_weight"]),
                        include_groups=False)
    st["plan_count_statewide"] = g["plan_count_statewide"].first()
    st["any_ppo"] = (g["any_ppo"].max() > 0).astype(int)
    targets = mean_targets + ["plan_count_statewide", "any_ppo"]
    st["state_pop"] = g["Total Population"].sum()
    st = st.reset_index()

    feats = F1
    models = {
        "baseline_mean": DummyRegressor(strategy="mean"),
        "baseline_logpop": LinearRegression(),
        "ridge": Pipeline([("sc", StandardScaler()),
                           ("m", RidgeCV(alphas=np.logspace(-2, 5, 15)))]),
        "rf": RandomForestRegressor(n_estimators=500, min_samples_leaf=2,
                                    random_state=SEED, n_jobs=-1),
        "knn": GridSearchCV(
            Pipeline([("sc", StandardScaler()),
                      ("m", KNeighborsRegressor())]),
            param_grid={"m__n_neighbors": [3, 5, 7, 10]},
            cv=KFold(5, shuffle=True, random_state=SEED),
            scoring="neg_mean_absolute_error"),
    }
    X = st[feats].to_numpy(float)
    Xlp = st[["log_population"]].to_numpy(float)
    rows, preds = [], []
    for t in targets:
        y = st[t].to_numpy(float)
        for mname, proto in models.items():
            yhat = np.full(len(y), np.nan)
            for i in range(len(y)):
                tr = np.arange(len(y)) != i
                m = sklearn.base.clone(proto)
                if mname == "baseline_logpop":
                    m.fit(Xlp[tr], y[tr])
                    yhat[i] = m.predict(Xlp[[i]])[0]
                else:
                    m.fit(X[tr], y[tr])
                    yhat[i] = m.predict(X[[i]])[0]
            sw = st["state_pop"].to_numpy(float)
            row = {"analysis": "state_level_loo", "target": t, "model": mname,
                   "n": len(y)}
            row.update({k: v for k, v in
                        cv11.metrics_row(y, yhat, sw, t == "any_ppo").items()
                        if k != "n"})
            rows.append(row)
            print(f"state_level_loo {t:20s} {mname:16s} "
                  f"r2_u={row['r2_u']:+.3f} spearman={row['spearman']:+.3f}",
                  flush=True)
            preds.append(pd.DataFrame({"state": st["state_code"], "target": t,
                                       "model": mname, "y_true": y,
                                       "y_pred": yhat}))
    pd.concat(preds).to_csv(f"{BASE}/results/state_level_loo_predictions.csv",
                            index=False)
    return rows


def main():
    df = pd.read_csv(f"{BASE}/data/modeling_table.csv")

    # A. drop counties under 500 people
    rows = []
    sub = df[df["flag_pop_lt500"] == 0].reset_index(drop=True)
    for t in ["issuer_count", "plan_count"]:
        rows += run_cv(sub, t, F1, schemes=("loso",), label="pop_ge500")

    # B. the plan-level issuer-count definition
    rows += run_cv(df, "issuer_count_qhp", F1, label="issuer_qhp_definition")
    pd.DataFrame(rows).to_csv(f"{BASE}/results/robustness_flags.csv",
                              index=False)

    # C. state-level LOO
    pd.DataFrame(state_level_loo(df)).to_csv(
        f"{BASE}/results/state_level_loo.csv", index=False)


if __name__ == "__main__":
    main()
