# Manuscript → code → data map

Cohorts: **H** = historical averaged-label (n=1,729) · **K** = corrected compound-label
(n=1,707 eligible, **1,700** in the 1,010 retained pairs). The manuscript reports K.

| Manuscript element | Code | Data in | Results in | Status |
|---|---|---|---|---|
| Table 3 — 26 fingerprints, 10 descriptor sets | `code/00_fp_desc_benchmark/stereoatlas_benchmark.py` | `data/source/`, external `fingerprints/` | `data/benchmark_tables/fingerprint_benchmark_v2.csv`, `descriptor_benchmark_v2.csv` | complete |
| Stereo-sensitivity, pair similarity (E1–E6) | same | `data/source/` | `data/tanimoto_results/` | complete |
| QC — mirror test, conformer noise floor, stereo consistency | `code/03_models_historical/stereoatlas_steps0to4.py` | `data/source/` | `data/qc/` | complete |
| 3D fingerprints — E3FP, AtomPair3D | same | `data/source/` | `data/fingerprints_3d/` | complete |
| Feature blocks F1–F11 | `code/02_features/` | `data/source/` | `data/feature_blocks/*.npz` | complete |
| Cohort construction, 1,010 pairs, family folds | `code/04_cohort_corrected/` | — | `data/cohort/` | complete |
| Form A compound regression (H) + ablation | `code/03_models_historical/stereoatlas_steps5to7.py` | `data/feature_blocks/` | `results/historical_n1729/` | complete |
| Corrected benchmark, all 15 OOF evaluations (K) | `code/04_cohort_corrected/run_benchmark.py`, `validate_benchmark.py` | `data/cohort/`, `data/feature_blocks/` | `results/corrected_n1700/` | complete |
| Table 4 ablation, n=1700 | `code/04_cohort_corrected/rebuild_table4_ablation.py` | as above | `results/corrected_n1700/table4_ablation_n1700.csv` | complete |
| Docking comparison — AD4, Vina, GNINA | — | `data/docking/` | `data/docking/` | complete |
| 54-model learner sweep | `code/08_lazypredict/` | `data/feature_blocks/` | `code/08_lazypredict/RESULTS.md` | complete |
| Figures 1–5 | `code/07_figures/`, `code/04_cohort_corrected/make_fig*.py` | — | `results/figures/` | complete |
| Form A headline, n=1700 | `code/05_formulations/` | `data/cohort/`, `data/feature_blocks/` | `results/corrected_n1700/` | complete |
| Form B LambdaRank | `code/05_formulations/stereoatlas_lambdarank.py` | `data/cohort/`, `data/feature_blocks/` | `results/corrected_n1700/` | complete |
| Form C pair-delta classifier | `code/05_formulations/stereoatlas_formC_max.py` | `data/cohort/`, `data/feature_blocks/` | `results/corrected_n1700/` | complete |
| Table 5 ensembles | `code/06_ensemble/` | `data/cohort/`, `results/corrected_n1700/` | `results/corrected_n1700/` | complete |

## Traps for anyone rerunning this

1. `data/cohort/pairs_used.csv` carries **two** label pairs. Use `y_fold2` / `y_fold10`
   (532 / 187 positives) — these are what the manuscript reports.
   `label_fold2` / `label_fold10` give 621 / 234 and are superseded.
2. Use `data/cohort/family_folds.csv` as-is. Regenerating the split changes every metric
   in the third decimal.
3. Blend weights are **0.30 / 0.30 / 0.30 / 0.05 / 0.05**, set at
   `code/06_ensemble/stereoatlas_lr_gnina.py` lines 285 / 292 / 299. Not 0.20 × 5.
4. `code/02_features/compute_chiral_desc.py` contains an absolute path to
   `all_fp_desc_1/compounds_smiles_RORg_1735.csv`. Point it at `data/source/` instead.
5. Metrics differ by convention. The manuscript uses seed-averaged OOF pooled once;
   per-fold means and per-seed pooled means give different numbers from identical predictions.
6. **Two Form A variants exist and are not interchangeable.**
   `results/corrected_n1700/oof_formA_noF9_n1700.csv` gives rho 0.7583 / RMSE 0.6184 —
   this is the manuscript headline (reported as 0.758). The F1-only LightGBM variant
   `oof_formA_lgb_1700.csv` scores rho 0.7600 / RMSE 0.6148.
   It is a different model, not a later draft. The manuscript cites the former
   deliberately: selecting the higher-scoring variant after seeing all scores would be
   a winner's-curse selection, and the 0.002 difference is within the seed-to-seed spread.
7. **`metrics_oof_ensemble.csv` rows are at n=1707, not n=1700.** They are not directly
   comparable to the headline. n=1707 is all eligible compounds; n=1700 is those inside
   the 1,010 retained pairs.
8. **Form C differs by cohort.** The corrected-cohort Form C is LightGBM; the XGBoost
   pair-delta files under `results/historical_n1729/` are from the historical cohort.
   Two different models with similar names — check the cohort before comparing.
9. `code/02_features/compute_map4c.py` supports both `map4` and `MAP4` module names via
   `importlib` with an import-cache-purge fallback when MAP4 is installed.

10. **Packaged directory layout.** All active scripts under `code/` use the relative
    package layout (`data/cohort/`, `data/feature_blocks/`, `data/fingerprints_3d/`,
    `data/benchmark_tables/`, `data/qc/`, `data/tanimoto_results/`,
    `results/historical_n1729/`, `results/figures/`).

11. **`results/corrected_n1700/oof_compound_lr_map4c.npz`** contains the compound-level
    LR-MAP4C out-of-fold scores (`cids` 1700, `oof_score_mean` 1700, `oof_seeds` 3x1700)
    consumed by `code/06_ensemble/stereoatlas_push_max.py`.

12. **`code/05_formulations/save_formA_oof_final.py`** accepts `--data-dir` (default
    `data`) and `--results-dir` (default `results/corrected_n1700`).

13. **Archival scripts.** The earlier-stage scripts
    `00_fp_desc_benchmark/stereoatlas_benchmark.py`,
    `03_models_historical/{stereoatlas_steps0to4,stereoatlas_steps5to7,stereoatlas_ml_pipeline}.py`,
    and `07_figures/{plot_model_performance,generate_mtech_docx,fig_ML_fold_clean}.py`
    reference the unbundled ~800 MB raw fingerprint/descriptor cache described in
    `EXTERNAL_DATA.md` and are included for provenance.

14. **Forms B/C AUROC/MCC grid** — `results/corrected_n1700/formsBC_auroc_mcc_grid.csv`,
    with `formsBC_grid_verification.csv` recording the 22 cross-checks against Tables 5
    and 6 (all pass to 1e-6). The ensemble appears as two rows corresponding to the
    two published decision conventions (`convention L` AUROC in Table 5 and `zs` sign-based
    MCC in Table 6).

15. **Table 6 backing data** — `results/corrected_n1700/table6_confusion_2x2.csv`
    (7 models x 2 thresholds: TP/FP/FN/TN, accuracy, precision, recall, F1, MCC) and
    `table6_confusion_tier.csv` (5x5 tier confusion, actual tier from y_delta).
    MCC is a closed-form function of the four counts, so the matrices visualise where the
    errors fall rather than adding a measurement.
