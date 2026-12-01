# Stereo-aware machine learning for RORγt inverse agonists

Code, curated datasets, precomputed feature matrices, and out-of-fold (OOF) predictions accompanying the manuscript.

**Authors:** Saisaran Thangaraj, N. Arul Murugan\* (IIIT-Delhi)  
*\*Corresponding author*

---

## Availability

This package provides the reproducibility materials for the RORγt stereoisomer potency-prediction benchmark (`n = 1,700` compounds; `1,010` retained stereoisomer pairs across `804` stereochemical families):

- **Cohort & CV splits (`data/cohort/`):** Compound definitions, retained stereoisomer pairs, and saved 5-fold GroupKFold assignments (`family_folds.csv`, 3 seeds: `42`, `17`, `91`).
- **Input structures & feature blocks (`data/source/`, `data/feature_blocks/`):** Curated input SMILES (`compounds_smiles_RORg_1735.csv`) and precomputed F1–F11 `.npz` feature matrices consumed by the models.
- **Docking scores (`data/docking/`):** AutoDock4, AutoDock Vina, and GNINA docking scores (PDB 7NPC box) together with complete-coverage GNINA annotations (`gnina_features_complete.csv`).
- **Stereo-sensitivity & QC (`data/tanimoto_results/`, `data/fingerprints_3d/`, `data/qc/`, `data/benchmark_tables/`):** Summary tables and outputs for the fingerprint/descriptor stereo-sensitivity benchmark, 3D fingerprints, and quality-control checks.
- **Model outputs & OOF predictions (`results/corrected_n1700/`, `results/figures/`):** Seed-averaged out-of-fold predictions, model leaderboards, confusion matrices, Forms B/C AUROC–MCC grid, and figure outputs for the `n = 1,700` benchmark (with `results/historical_n1729/` retained for archival provenance).
- **Pipeline scripts (`code/`):** Scripts for feature construction (`02_features/`), corrected-cohort evaluation (`04_cohort_corrected/`), Form A/B/C models (`05_formulations/`), ensembles (`06_ensemble/`), figure generation (`07_figures/`), and the 54-model learner sweep (`08_lazypredict/`), plus archival earlier-stage scripts (`00_fp_desc_benchmark/`, `01_qc/`–`03_models_historical/`).
- **Regenerable raw caches (`EXTERNAL_DATA.md`):** Large intermediate per-compound fingerprint/descriptor CSVs (~800 MB) are referenced rather than bundled and can be regenerated directly from `data/source/compounds_smiles_RORg_1735.csv`.

See **`MANIFEST.md`** for the complete mapping from manuscript tables and figures to scripts, inputs, and result files.

---

## Quick start

```bash
# 1. Create environment (tested on Linux, Python 3.10, CPU only)
conda env create -f environment.yml && conda activate ml_ror
# or: pip install -r requirements.txt

# 2. Verify archive integrity (every file should report OK)
sha256sum -c checksums.sha256          # macOS: shasum -a 256 -c checksums.sha256

# 3. Regenerate the headline blend from packaged OOF predictions (~10 s)
mkdir -p scratch
cp results/corrected_n1700/oof_compound_mlp_noF9.npz \
   results/corrected_n1700/oof_pair_cls.npz scratch/
python code/06_ensemble/stereoatlas_final_c_blend.py --data-dir data/ --out-dir scratch --blend-only
# Compare scratch/final_leaderboard.csv against results/corrected_n1700/final_leaderboard.csv
```

All active pipeline scripts accept `--data-dir data/`.

---

## Repository layout

```text
code/
  00_fp_desc_benchmark/          Fingerprint & descriptor stereo-sensitivity benchmark (archival)
  01_qc/ .. 03_models_historical/ Historical n=1,729 pipeline (archival)
  02_features/                   Feature-block construction (F1–F11)
  04_cohort_corrected/           Cohort construction and n=1,700 benchmark
  05_formulations/               Form A / B / C model definitions
  06_ensemble/                   Ensemble and blend scripts
  07_figures/                    Figure generation
  08_lazypredict/                54-model learner sweep
data/
  cohort/                        Pairs, compounds, and saved family folds
  feature_blocks/                F1–F11 feature matrices (.npz)
  docking/                       AD4 / Vina / GNINA scores
  source/                        Input SMILES
  qc/, fingerprints_3d/, benchmark_tables/, tanimoto_results/
results/
  corrected_n1700/               Reported n=1,700 results, OOF predictions, leaderboards
  historical_n1729/              Earlier cohort outputs (archival)
  figures/                       Generated figures
```

---

## Licence

- **Code:** MIT License (`LICENSE`)
- **Data and results (`data/`, `results/`):** Creative Commons Attribution 4.0 International (CC BY 4.0)

---

## Citation

https://doi.org/10.5281/zenodo.24720857

Saisaran Thangaraj, N. Arul Murugan. *Stereo-Aware Machine Learning for RORγ Stereoisomer Potency Prediction* IIIT-Delhi, 2026. Zenodo.
