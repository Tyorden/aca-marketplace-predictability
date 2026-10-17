# Run log (public)

Environment: Python 3.13.1; scikit-learn 1.9.0, pandas 3.0.3, numpy 2.5.1, scipy 1.18.0,
matplotlib 3.11.0 (a virtual environment on macOS). Random seed 42 everywhere (fold shuffles,
grouped-fold state assignment, forest and boosting random states, the bootstrap resample matrix,
the extra partition seeds 0 to 9 in script 15). Every script takes its root from its own file
location, so the scripts run from any working directory.

Order and approximate wall times on a shared, heavily loaded 16-core machine (2026-10-12):

| Script | Output | Wall time |
|---|---|---|
| 00_build_from_public.py | data/county_public.csv, data/provenance_public.md | about 1 minute with the files cached; the first run downloads about 1.1 GB |
| 10_prepare_modeling_data.py | data/modeling_table.csv | under 1 second |
| 12_variance_decomposition.py | results/variance_decomposition.csv | 2 seconds |
| 11_loso_cv.py | results/metrics_pooled.csv, metrics_per_state.csv, predictions_oof.csv.gz | 23 to 40 minutes (252 model-scheme-target runs) |
| 13_robustness.py | results/robustness_flags.csv, state_level_loo.csv, state_level_loo_predictions.csv | 5 to 20 minutes |
| 20_bootstrap_cis.py | results/bootstrap_cis.csv | 2 seconds (no refitting) |
| 15_grouped_partitions.py | results/grouped_partitions.csv | about 4 minutes |
| 14_figures.py | results/figures/ | 3 seconds |

Reproduction: independent reruns of the whole chain reproduced `data/county_public.csv`,
`data/modeling_table.csv`, `data/provenance_public.md` and `results/variance_decomposition.csv`
byte for byte, the R2 and MAE values of every other result file to within 1e-12, out-of-fold
predictions to within 1e-13, and rank statistics (Spearman, AUC) to within 1e-5; every number
the paper prints is unchanged at its printed precision. Per-state R2 cells for state-target
pairs with no within-state variance are undefined (see the caveat in README.md).
