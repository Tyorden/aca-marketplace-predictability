#!/usr/bin/env python3
"""Publication figures for Paper A (matplotlib, grayscale-safe, PDF+PNG).

F1 feature set, population-weighted R2 as primary metric (unweighted reported
in tables). Best model per target chosen by pooled LOSO r2_w.

  fig1_pred_vs_actual  — LOSO out-of-fold predicted vs actual, best model per target
  fig2_per_state_r2    — per-state LOSO vs random-CV R2 dot plot (issuer count)
  fig3_decomposition   — state-alone / demographics-alone / both R2 per target
  fig4_loso_vs_random  — pooled random-CV vs LOSO R2 dumbbell per target
"""
import os

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

BASE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
FIG = f"{BASE}/results/figures"

plt.rcParams.update({
    "font.size": 8.5, "axes.titlesize": 9, "axes.labelsize": 8.5,
    "xtick.labelsize": 8, "ytick.labelsize": 8, "legend.fontsize": 8,
    "axes.grid": True, "grid.color": "0.88", "grid.linewidth": 0.6,
    "axes.edgecolor": "0.3", "axes.linewidth": 0.8,
    "axes.spines.top": False, "axes.spines.right": False,
    "figure.dpi": 200, "savefig.dpi": 300, "font.family": "sans-serif",
})

NICE = {
    "plan_count": "Plan count",
    "issuer_count": "Issuer count",
    "metal_bronze_share": "Bronze share",
    "metal_silver_share": "Silver share",
    "metal_gold_share": "Gold share",
    "ptype_ppo_share": "PPO share",
    "any_ppo": "Any-PPO (binary)",
}
ORDER = list(NICE)


def save(fig, name):
    fig.savefig(f"{FIG}/{name}.pdf", bbox_inches="tight")
    fig.savefig(f"{FIG}/{name}.png", bbox_inches="tight")
    plt.close(fig)
    print("saved", name)


def main():
    pooled = pd.read_csv(f"{BASE}/results/metrics_pooled.csv")
    per_state = pd.read_csv(f"{BASE}/results/metrics_per_state.csv")
    preds = pd.read_csv(f"{BASE}/results/predictions_oof.csv.gz")
    decomp = pd.read_csv(f"{BASE}/results/variance_decomposition.csv")

    real = ["ridge", "rf", "hgb", "knn"]
    p1 = pooled[(pooled.featset == "F1")]
    best = (p1[(p1.scheme == "loso") & (p1.model.isin(real))]
            .sort_values("r2_w", ascending=False)
            .groupby("target").first().reset_index()
            .set_index("target")["model"].to_dict())
    print("best model per target (LOSO r2_w):", best)

    # ---- fig 1: predicted vs actual, LOSO, best model per target -----------
    fig, axes = plt.subplots(2, 4, figsize=(10.5, 5.4))
    for ax, t in zip(axes.flat, ORDER):
        d = preds[(preds.target == t) & (preds.scheme == "loso") &
                  (preds.featset == "F1") & (preds.model == best[t])]
        r = p1[(p1.scheme == "loso") & (p1.model == best[t]) &
               (p1.target == t)].iloc[0]
        ax.scatter(d.y_true, d.y_pred, s=5, c="0.25", alpha=0.35, lw=0,
                   rasterized=True)
        lo = min(d.y_true.min(), d.y_pred.min())
        hi = max(d.y_true.max(), d.y_pred.max())
        pad = 0.04 * (hi - lo)
        ax.plot([lo - pad, hi + pad], [lo - pad, hi + pad], color="0.6",
                lw=0.8, zorder=0)
        ax.set_xlim(lo - pad, hi + pad); ax.set_ylim(lo - pad, hi + pad)
        ax.set_title(f"{NICE[t]}\n{best[t]}, R$^2_w$={r.r2_w:.3f}, "
                     f"R$^2_u$={r.r2_u:.3f}", fontsize=8)
        ax.set_aspect("equal", adjustable="box")
    for ax in axes[:, 0]:
        ax.set_ylabel("Predicted (LOSO)")
    for ax in axes[1, :]:
        ax.set_xlabel("Actual")
    axes.flat[-1].axis("off")
    fig.suptitle("Out-of-state predictions vs actual (leave-one-state-out, "
                 "F1 demographics)", y=1.02)
    fig.tight_layout()
    save(fig, "fig1_pred_vs_actual_loso")

    # ---- fig 2: per-state R2, issuer count, LOSO vs random CV --------------
    t = "issuer_count"
    m = best[t]
    ps = per_state[(per_state.target == t) & (per_state.featset == "F1") &
                   (per_state.model == m)]
    lo_ = ps[ps.scheme == "loso"].set_index("state")
    rd_ = ps[ps.scheme == "random5"].set_index("state")
    # drop states with no within-state issuer variance (per-state R2 undefined)
    states = lo_["r2_u"].dropna().sort_values().index
    ypos = np.arange(len(states))
    FLOOR = -6.0  # display clip; clipped values annotated with their number
    def clip(v):
        return max(v, FLOOR)
    fig, ax = plt.subplots(figsize=(5.2, 6.2))
    ax.axvline(0, color="0.4", lw=0.8)
    for y0, st in zip(ypos, states):
        rv, lv = rd_.loc[st, "r2_u"], lo_.loc[st, "r2_u"]
        ax.plot([clip(rv), clip(lv)], [y0, y0], color="0.75", lw=1, zorder=1)
        clipped = []
        if lv < FLOOR:
            clipped.append(f"LOSO {lv:.1f}")
        if rv < FLOOR:
            clipped.append(f"CV {rv:.1f}")
        if clipped:
            ax.annotate("  " + ", ".join(clipped), (FLOOR, y0),
                        xytext=(6, -1.5), textcoords="offset points",
                        ha="left", va="center", fontsize=6, color="0.25")
    ax.scatter([clip(v) for v in rd_.loc[states, "r2_u"]], ypos, marker="o",
               facecolors="white", edgecolors="0.2", s=28, zorder=2,
               label="Random 5-fold CV")
    ax.scatter([clip(v) for v in lo_.loc[states, "r2_u"]], ypos, marker="o",
               color="0.1", s=28, zorder=3, label="Leave-one-state-out")
    ax.set_yticks(ypos)
    ax.set_yticklabels([f"{s} (n={int(lo_.loc[s,'n'])})" for s in states],
                       fontsize=7)
    ax.set_xlabel("Per-state R$^2$ (unweighted, out-of-fold)\n"
                  f"values below ${FLOOR:.0f}$ clipped and annotated")
    ax.set_title(f"Issuer count: within-state R$^2$ by state ({m})")
    ax.set_xlim(FLOOR - 0.55, 1.1)
    ax.legend(loc="upper left", frameon=False)
    save(fig, "fig2_per_state_r2_issuer")

    # ---- fig 3: variance decomposition -------------------------------------
    d = decomp[decomp.weighting == "unweighted"].set_index("target") \
        .loc[ORDER]
    x = np.arange(len(ORDER))
    wd = 0.26
    fig, ax = plt.subplots(figsize=(7.2, 3.4))
    ax.bar(x - wd, d.r2_state_alone, wd, color="0.15", label="State dummies alone")
    ax.bar(x, d.r2_demo_alone, wd, color="0.55", label="Demographics alone (F1)")
    ax.bar(x + wd, d.r2_both, wd, color="0.85", edgecolor="0.3", lw=0.6,
           label="Both")
    for xi, v in zip(x, d.r2_demo_alone):
        ax.text(xi, v + 0.02, f"{v:.2f}", ha="center", fontsize=7, color="0.2")
    ax.set_xticks(x)
    ax.set_xticklabels([NICE[t].replace(" (", "\n(") for t in ORDER],
                       fontsize=7.5)
    ax.set_ylabel("In-sample OLS R$^2$")
    ax.set_ylim(0, 1.12)
    ax.set_title("Variance decomposition: state identity vs demographics "
                 "(county level, full FFM sample)")
    ax.legend(frameon=False, ncol=3, loc="upper center",
              bbox_to_anchor=(0.5, -0.18))
    save(fig, "fig3_variance_decomposition")

    # ---- fig 4: pooled random CV vs LOSO dumbbell ---------------------------
    rows = []
    for t in ORDER:
        r_l = p1[(p1.scheme == "loso") & (p1.model == best[t]) &
                 (p1.target == t)].iloc[0]
        r_r = p1[(p1.scheme == "random5") & (p1.model == best[t]) &
                 (p1.target == t)].iloc[0]
        rows.append((t, r_r.r2_w, r_l.r2_w))
    rows = rows[::-1]
    ypos = np.arange(len(rows))
    fig, ax = plt.subplots(figsize=(6.0, 3.6))
    ax.axvline(0, color="0.4", lw=0.8)
    floor = -0.5
    for y0, (t, rr, rl) in zip(ypos, rows):
        rl_c = max(rl, floor)
        ax.plot([rl_c, rr], [y0, y0], color="0.75", lw=1.2, zorder=1)
        if rl < floor:
            ax.annotate(f"{rl:.2f}", (floor, y0), textcoords="offset points",
                        xytext=(-4, -1), ha="right", fontsize=7, color="0.2")
    ax.scatter([r[1] for r in rows], ypos, marker="o", facecolors="white",
               edgecolors="0.2", s=40, zorder=2, label="Random 5-fold CV")
    ax.scatter([max(r[2], floor) for r in rows], ypos, marker="o", color="0.1",
               s=40, zorder=3, label="Leave-one-state-out")
    ax.set_yticks(ypos)
    ax.set_yticklabels([f"{NICE[t]} [{best[t]}]" for t, _, _ in rows],
                       fontsize=7.5)
    ax.set_xlabel("Pooled out-of-fold R$^2$ (population-weighted)")
    ax.set_xlim(floor - 0.28, 1.05)
    ax.set_title("Apparent skill vs transportable skill (best model per target)")
    ax.legend(loc="center left", frameon=False)
    save(fig, "fig4_loso_vs_random")


if __name__ == "__main__":
    main()
