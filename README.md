# Can demographics predict the insurance market?

Code, data and results for the paper "Can demographics predict the insurance market? A
leave-one-state-out evaluation of county-level prediction of Affordable Care Act Marketplace
structure" (Tyler Satchel Orden, independent researcher, 2026; manuscript prepared for journal
submission).

## What the study does

For the 2,055 counties of the 30 states whose residents enroll through HealthCare.gov in plan
year 2026, the study predicts seven measures of Marketplace structure (plan count, issuer
count, bronze, silver and gold shares of plans, PPO share, and a binary any-PPO indicator) from
44 county demographic features, and compares random 5-fold cross-validation with
state-grouped 5-fold and leave-one-state-out (LOSO) cross-validation. It adds a state-cluster
bootstrap, an exact two-block Shapley decomposition of in-sample variance into state identity
and demographics, a state-level leave-one-out check, per-state results, and sensitivity
checks, including the grouped scheme over eleven random partitions of the states.

## Data

Every input is public and the builder downloads it (see `DATA.md` and
`data/provenance_public.md`):

- CMS Health Insurance Exchange Public Use Files, plan year 2026: the Plan Attributes PUF and the
  Service Area PUF (files dated 10 Aug 2026, downloaded 12 Oct 2026).
- American Community Survey 2019-2023 five-year estimates, table-based summary files, county
  rows of 21 detailed tables (B27001, C27001A to C27001I, B27020, B18135, B27019, B27011,
  C27012, B27015, C27016, C27004 to C27007).
- The list of the 30 HealthCare.gov states for plan year 2026 (28 federally facilitated
  marketplaces plus Arkansas and Oregon, state-based marketplaces on the federal platform) is
  taken from KFF State Health Facts, "State Health Insurance Marketplace Types, 2026", and
  checked against the state set of the PUFs. KFF's 2026 insurer-participation page is cited in
  the paper for a descriptive national count only; it is not used in the analysis.

## Reproducing the results

Environment used: Python 3.13.1 with scikit-learn 1.9.0, pandas 3.0.3, numpy 2.5.1, scipy
1.18.0 and matplotlib 3.11.0. Random seed 42 throughout. Run from any working directory; every
script finds the repository root from its own location.

```
python3 scripts/00_build_from_public.py      # downloads the public files (about 1.1 GB; the PUF zips and the county rows used, about 14 MB, are cached in data/raw_public/) and writes data/county_public.csv
python3 scripts/10_prepare_modeling_data.py  # writes data/modeling_table.csv
python3 scripts/12_variance_decomposition.py # results/variance_decomposition.csv
python3 scripts/11_loso_cv.py                # results/metrics_pooled.csv, metrics_per_state.csv, predictions_oof.csv.gz (about 25 to 40 minutes)
python3 scripts/13_robustness.py             # results/robustness_flags.csv, state_level_loo.csv, state_level_loo_predictions.csv (about 5 to 20 minutes)
python3 scripts/20_bootstrap_cis.py          # results/bootstrap_cis.csv
python3 scripts/15_grouped_partitions.py     # results/grouped_partitions.csv (about 5 minutes)
python3 scripts/14_figures.py                # results/figures/
```

`data/county_public.csv`, `data/modeling_table.csv` and every result file in `results/` are
the versions the paper reports. Reruns reproduce the data files byte for byte and the R2 and
MAE values to at least 1e-12; rank statistics (Spearman, AUC) move at the 1e-6 level because
of floating-point tie handling. `results/RESULTS_SUMMARY.md` summarizes the numbers; a public
run log is in `RUN_LOG.md`.

## Files

- `scripts/00_build_from_public.py`: downloads the PUFs and the ACS tables and builds the county
  file (targets, features, provenance record).
- `scripts/10_prepare_modeling_data.py`: the modeling table (feature sets F1 and F2, targets,
  flags).
- `scripts/11_loso_cv.py`: the main cross-validation (7 targets, 6 models, 3 schemes, 2 feature
  sets).
- `scripts/12_variance_decomposition.py`: state dummies versus demographics, in-sample OLS R2
  with the exact two-block Shapley split, unweighted and population-weighted.
- `scripts/13_robustness.py`: the drop of counties under 500 people, the issuer-definition
  check, and the state-level leave-one-out analysis (n = 30).
- `scripts/20_bootstrap_cis.py`: state-cluster bootstrap intervals and paired random-minus-LOSO
  gaps from the archived out-of-fold predictions.
- `scripts/15_grouped_partitions.py`: the state-grouped scheme over eleven partitions of the
  states.
- `scripts/14_figures.py`: the four figures.
- `data/`: the built county file, the modeling table and the provenance record (the raw
  downloads are cached in `data/raw_public/`, which is not committed).
- `results/`: every result file the paper uses and the figures.

## A caveat on one result file

`results/metrics_per_state.csv` reports per-state out-of-fold metrics for every target and
model. Where a target has no within-state variance in a state (or none up to floating-point
rounding), the per-state R2 is undefined; the file prints NaN where the variance is exactly
zero and meaningless very large negative values where it is zero only up to rounding. The paper
uses only the issuer-count rows, which are well defined in the 24 states with within-state
variation in issuer count.

## Use of a large language model

Claude (Anthropic), a large language model, wrote and ran the analysis code under the author's
direction; separate reruns reproduced every reported number. The paper discloses this in its
Methods and Acknowledgments.

## License

MIT (see `LICENSE`). The CMS and Census Bureau source files are public-domain US government
data.
