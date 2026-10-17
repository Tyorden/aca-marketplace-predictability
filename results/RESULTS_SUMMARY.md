# Results summary (public-data build, 2026-10-12)

Sample: 2,055 counties in the 30 HealthCare.gov states of plan year 2026
(data/modeling_table.csv, built by scripts/00_build_from_public.py and
scripts/10_prepare_modeling_data.py from the CMS PY2026 Plan Attributes and
Service Area PUFs and the ACS 2019-2023 county tables). Feature set F1 = 44
pure-demographic columns; F2 = F1 + 4 coverage-mix shares. Primary metric:
population-weighted out-of-fold R2 (r2_w); unweighted (r2_u) always beside it.
Seed 42. All preprocessing inside sklearn Pipelines fit on training folds only.
Every target is at county grain: plan count varies within 26 of 30 states,
issuer count within 24.

## 1. Headline: LOSO vs random-CV R2, best model per target (F1)

Source: results/metrics_pooled.csv (best model = highest LOSO r2_w among
ridge/rf/hgb/knn). n = 2,055 counties per cell. Brackets: state-cluster
bootstrap 95% CIs (results/bootstrap_cis.csv; B = 1000, seed 42, 30 states
resampled with replacement, paired across schemes).

| Target | Best model | Random 5-fold r2_w | LOSO r2_w | Random r2_u | LOSO r2_u |
|---|---|---|---|---|---|
| Plan count | rf | 0.591 [-0.41, 0.69] | **0.157** [-1.01, 0.42] | 0.423 | 0.060 |
| Issuer count | rf | 0.607 [-0.00, 0.70] | **0.321** [-0.45, 0.52] | 0.326 | -0.015 |
| Bronze share | rf | 0.384 | **-0.440** [-1.06, -0.26] | 0.324 | -0.325 |
| Silver share | ridge | 0.164 | **-0.001** [-0.29, 0.23] | 0.170 | -0.115 |
| Gold share | ridge | 0.260 | **-0.213** [-1.10, -0.09] | 0.161 | -0.236 |
| PPO share | hgb | 0.466 | **0.028** [-0.49, 0.24] | 0.486 | 0.075 |
| Any-PPO (binary) | rf | 0.432 | **-0.141** [-0.81, 0.07] | 0.393 | -0.097 (AUC 0.589) |

The paired random-minus-LOSO gap excludes zero for all seven targets, weighted
and unweighted (smallest weighted gap: silver share 0.17 [0.07, 0.28]; issuer
count 0.29 [0.12, 0.47]). Marginal random and LOSO intervals overlap for 5 of
7 targets weighted and 4 of 7 unweighted. The state-grouped 5-fold control
(one partition of the states, seed 42) falls at least 0.25 below random CV for
every target, weighted and unweighted, and lands on either side of LOSO (below
it for 6 of 7 targets weighted and 3 of 7 unweighted in this partition; gold
share is 0.138 above weighted). Over ten further partitions (seeds 0 to 9;
results/grouped_partitions.csv, scripts/15_grouped_partitions.py) the grouped
value falls below LOSO for between 2 and 7 of the 7 targets weighted and stays
at least 0.15 below random CV for every target in every partition; grouped
weighted R2 for issuer count ranges from -0.005 to 0.357. Four of the five mix
targets are negative under LOSO weighted; PPO share ends at 0.028.

## 2. Baselines (F1, LOSO)

- Issuer count: rf r2_w 0.321 vs log-pop 0.077 (weighted win). Unweighted the
  log-population baseline wins: 0.092 vs rf -0.015, ridge -0.043, hgb -0.117,
  knn -0.151. Spearman 0.263 (log-pop) vs 0.062 (rf).
- Plan count: rf r2_w 0.157 vs training mean -0.511 and log-pop 0.038.
  Unweighted, log-pop 0.119 beats every learner (rf 0.060 at best). Best
  unweighted MAE 17.5 plans (ridge) against county plan counts of 8 to 215.
- Mix targets: 19 of 20 learner-target pairs negative under LOSO weighted; 13
  of 20 trail the training-mean predictor.

## 3. Variance decomposition (results/variance_decomposition.csv, n = 2,055)

| Target | Weighting | State | Demo | Both | Shapley state | Shapley demo | State share |
|---|---|---|---|---|---|---|---|
| Issuer count | unweighted | 0.504 | 0.218 | 0.628 | 0.456 | 0.171 | 0.727 |
| Issuer count | weighted | 0.562 | 0.660 | 0.812 | 0.357 | 0.455 | 0.440 |
| Plan count | unweighted | 0.628 | 0.329 | 0.735 | 0.517 | 0.218 | 0.704 |
| Plan count | weighted | 0.759 | 0.660 | 0.890 | 0.495 | 0.396 | 0.556 |
| Bronze share | unweighted | 0.812 | 0.147 | 0.817 | 0.741 | 0.076 | 0.906 |
| Silver share | unweighted | 0.631 | 0.226 | 0.650 | 0.527 | 0.123 | 0.811 |
| Gold share | unweighted | 0.759 | 0.197 | 0.765 | 0.663 | 0.101 | 0.867 |
| PPO share | unweighted | 0.917 | 0.326 | 0.921 | 0.756 | 0.165 | 0.821 |
| Any-PPO | unweighted | 0.904 | 0.216 | 0.906 | 0.797 | 0.109 | 0.879 |

Weighted state shares for the mix targets run from 0.724 (silver) to 0.802
(PPO share). No row is degenerate.

## 4. State-level leave-one-out (n = 30; results/state_level_loo.csv)

State targets: population-weighted county means (plan count, issuer count, the
three metal shares, PPO share), the statewide number of distinct plans, and
any-PPO anywhere in the state. Unweighted R2 over the 30 held-out predictions;
best model among ridge, rf, knn.

| Target | Best model r2_u | Log-pop r2_u | Reading |
|---|---|---|---|
| Plan count (county mean) | 0.336 (rf) | 0.440 | population alone beats the models |
| Statewide distinct plans | 0.214 (rf) | 0.295 | population alone beats the models |
| Issuer count (county mean) | 0.265 (ridge) | 0.509 | population alone beats the models |
| Bronze share | -0.145 (knn) | -0.159 | unpredictable |
| Silver share | -0.064 (rf) | 0.063 | unpredictable |
| Gold share | -0.071 (ridge) | -0.127 | unpredictable |
| PPO share | 0.324 (knn) | 0.345 | no demographic edge |
| Any-PPO | 0.007 (knn; AUC 0.622) | 0.010 (AUC 0.641) | no edge |

(The baseline_mean Spearman of -1.0 is the leave-one-out mean artifact; ignore.)

## 5. Robustness (results/robustness_flags.csv; metrics_pooled.csv for F2)

- Dropping the 7 counties under 500 people: issuer rf r2_w 0.324 (main 0.321);
  plan count rf 0.147 (main 0.157).
- Issuer-count definition: issuers among the counted plans (issuer_count_qhp)
  equal the service-area count in every county; the LOSO numbers are identical
  (rf 0.321 / -0.015).
- F1 vs F2: issuer rf 0.279 vs 0.321; plan count best 0.143 vs 0.157; silver
  0.038 and PPO share 0.012 with F2 (the other three mix targets negative).

## 6. Per-state pattern (results/metrics_per_state.csv; fig2)

Issuer count, rf, LOSO, unweighted per-state R2: positive in 7 states (TX
0.46, AZ 0.25, MO 0.24, MS 0.23, MI 0.23, OK 0.22, FL 0.22); negative in the
other 17 defined states, with WY -23.35, AK -15.17, OR -12.99; median of the
24 defined values -1.18; six states have no within-state issuer variance
(AR, DE, HI, MT, NE, WV). Under random CV the same forest is negative in 16
of 24 defined states; Texas 0.56 random, 0.46 LOSO.

## 7. Bottom line

1. The random-CV to LOSO collapse is the result: apparent predictability of
   0.16 to 0.61 (weighted) falls to 0.32 at best (issuer count), 0.16 for plan
   count, and to 0.03 or below for every mix target; unweighted, nothing stays
   above 0.08. The paired gap is above zero for all seven targets.
2. Demographics beat the log-population baseline clearly only weighted and only
   for the two count targets (weighted, the PPO-share and gold-share models lead
   it by at most 0.03); for the typical county population alone does better.
3. State identity carries 73% of the explained issuer-count variance
   unweighted and 44% weighted; 70% and 56% for plan count; 72% to 91% for
   the mix targets.
4. Every input is public and the build script downloads it (see
   data/provenance_public.md).

## Files

- results/metrics_pooled.csv — 252 rows: 7 targets x 6 models x 3 CV schemes x F1/F2
- results/metrics_per_state.csv — per-state OOF metrics, loso + random5
- results/predictions_oof.csv.gz — county-level out-of-fold predictions (loso, random5)
- results/variance_decomposition.csv — state/demo/both R2 + Shapley, weighted and unweighted
- results/bootstrap_cis.csv — state-cluster bootstrap CIs and paired gaps
- results/state_level_loo.csv, results/state_level_loo_predictions.csv — n = 30 analysis
- results/robustness_flags.csv — robustness legs
- results/figures/fig{1,2,3,4}*.pdf/png — figures (grayscale-safe)
