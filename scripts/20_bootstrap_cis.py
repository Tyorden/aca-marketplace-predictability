#!/usr/bin/env python3
"""State-cluster bootstrap CIs for the headline pooled R2 metrics (audit M2).

Reuses the archived out-of-fold predictions (results/predictions_oof.csv.gz);
no model re-fitting. For each target (best model per Table 1, feature set F1)
and each archived CV scheme (loso, random5):

  - resample the 30 FFM states with replacement, B = 1000 reps, seed 42;
  - the SAME resampled state sets are applied to both schemes within a rep,
    so the random-minus-LOSO gap is bootstrapped paired;
  - recompute pooled population-weighted and unweighted R2 on the pooled
    OOF predictions of the resampled counties (a state drawn k times
    contributes its counties k times);
  - report the 95% percentile interval.

grouped5 OOF predictions were not archived by 11_loso_cv.py (it saves
predictions only for loso and random5); grouped5 is the control scheme, not
a headline metric, so no re-generation is done.

Output: results/bootstrap_cis.csv, one row per target x scheme x metric,
plus gap rows (scheme = "random5_minus_loso").
"""
import os

import numpy as np
import pandas as pd

BASE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SEED = 42
B = 1000

# Best model per target = highest LOSO weighted R2 among ridge/rf/hgb/knn,
# feature set F1 (paper Table 1), read from results/metrics_pooled.csv.
TARGETS = ["plan_count", "issuer_count", "metal_bronze_share",
           "metal_silver_share", "metal_gold_share", "ptype_ppo_share",
           "any_ppo"]
SCHEMES = ["loso", "random5"]


def best_models():
    p = pd.read_csv(f"{BASE}/results/metrics_pooled.csv")
    p = p[(p["featset"] == "F1") & (p["scheme"] == "loso")
          & p["model"].isin(["ridge", "rf", "hgb", "knn"])]
    best = (p.sort_values("r2_w", ascending=False).groupby("target").first()
            ["model"].to_dict())
    return {t: best[t] for t in TARGETS}


def weighted_r2(y, yhat, w):
    ybar = np.average(y, weights=w)
    ss_res = np.average((y - yhat) ** 2, weights=w)
    ss_tot = np.average((y - ybar) ** 2, weights=w)
    return 1.0 - ss_res / ss_tot if ss_tot > 0 else np.nan


def main():
    df = pd.read_csv(f"{BASE}/results/predictions_oof.csv.gz")
    df = df[df["featset"] == "F1"]
    BEST_MODEL = best_models()
    print("best model per target (LOSO r2_w):", BEST_MODEL)
    n_counties = df["county_fips"].nunique()

    states = np.array(sorted(df["state"].unique()))
    n_states = len(states)
    assert n_states == 30, f"expected 30 FFM states, got {n_states}"

    # One resample matrix, seed 42, shared across targets and schemes so the
    # gap bootstrap is paired.
    rng = np.random.default_rng(SEED)
    resamples = rng.integers(0, n_states, size=(B, n_states))

    # Pre-index county arrays per (target, scheme, state) for speed.
    rows = []
    for target, model in BEST_MODEL.items():
        arrs = {}  # scheme -> state -> (y, yhat, w)
        for scheme in SCHEMES:
            sub = df[(df["target"] == target) & (df["model"] == model)
                     & (df["scheme"] == scheme)]
            assert len(sub) == n_counties, (target, scheme, len(sub))
            arrs[scheme] = {
                st: (g["y_true"].to_numpy(float),
                     g["y_pred"].to_numpy(float),
                     g["pop_weight"].to_numpy(float))
                for st, g in sub.groupby("state")
            }

        # Point estimates on the full sample (must match metrics_pooled.csv).
        point = {}
        for scheme in SCHEMES:
            y = np.concatenate([a[0] for a in arrs[scheme].values()])
            p = np.concatenate([a[1] for a in arrs[scheme].values()])
            w = np.concatenate([a[2] for a in arrs[scheme].values()])
            point[scheme] = {"r2_w": weighted_r2(y, p, w),
                             "r2_u": weighted_r2(y, p, np.ones_like(w))}

        boot = {(s, m): np.empty(B) for s in SCHEMES for m in ("r2_w", "r2_u")}
        for b in range(B):
            picked = states[resamples[b]]
            for scheme in SCHEMES:
                y = np.concatenate([arrs[scheme][st][0] for st in picked])
                p = np.concatenate([arrs[scheme][st][1] for st in picked])
                w = np.concatenate([arrs[scheme][st][2] for st in picked])
                boot[(scheme, "r2_w")][b] = weighted_r2(y, p, w)
                boot[(scheme, "r2_u")][b] = weighted_r2(y, p, np.ones_like(w))

        for scheme in SCHEMES:
            for metric in ("r2_w", "r2_u"):
                v = boot[(scheme, metric)]
                rows.append({
                    "target": target, "model": model, "scheme": scheme,
                    "metric": metric, "point": point[scheme][metric],
                    "ci_lo": np.percentile(v, 2.5),
                    "ci_hi": np.percentile(v, 97.5),
                    "n_boot": B, "seed": SEED,
                })
        for metric in ("r2_w", "r2_u"):
            gap = boot[("random5", metric)] - boot[("loso", metric)]
            rows.append({
                "target": target, "model": model,
                "scheme": "random5_minus_loso", "metric": metric,
                "point": point["random5"][metric] - point["loso"][metric],
                "ci_lo": np.percentile(gap, 2.5),
                "ci_hi": np.percentile(gap, 97.5),
                "n_boot": B, "seed": SEED,
            })
        print(f"{target}: done", flush=True)

    out = pd.DataFrame(rows)
    out.to_csv(f"{BASE}/results/bootstrap_cis.csv", index=False)

    # Console report: point [CI] per target/scheme, plus overlap check.
    pd.set_option("display.width", 200)
    for metric in ("r2_w", "r2_u"):
        print(f"\n=== {metric} ===")
        for target in BEST_MODEL:
            g = {r["scheme"]: r for _, r in out[
                (out["target"] == target) & (out["metric"] == metric)
            ].iterrows()}
            lo_r, hi_r = g["random5"]["ci_lo"], g["random5"]["ci_hi"]
            lo_l, hi_l = g["loso"]["ci_lo"], g["loso"]["ci_hi"]
            overlap = (lo_r <= hi_l) and (lo_l <= hi_r)
            gap = g["random5_minus_loso"]
            print(f"{target:22s} random {g['random5']['point']:+.3f} "
                  f"[{lo_r:+.3f},{hi_r:+.3f}]  loso {g['loso']['point']:+.3f} "
                  f"[{lo_l:+.3f},{hi_l:+.3f}]  overlap={overlap}  "
                  f"gap {gap['point']:+.3f} [{gap['ci_lo']:+.3f},{gap['ci_hi']:+.3f}]")


if __name__ == "__main__":
    main()
