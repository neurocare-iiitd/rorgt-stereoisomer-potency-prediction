# External data — referenced, not bundled

On the authoring workstation, these intermediates reside under `M.tech_desc_fp/` and can
be deposited separately or regenerated with the scripts named below:

| Content | Path | Size | Regenerate with |
|---|---|---|---|
| Per-compound fingerprint CSVs, 26 methods (RDKit + PaDEL) | `all_fp_desc_1/fingerprints/` | 155 MB | `code/00_fp_desc_benchmark/stereoatlas_benchmark.py` |
| Per-compound descriptor CSVs, 10 sets | `all_fp_desc_1/descriptors/` | 175 MB | same |
| Excel mirrors of the above (redundant) | `all_fp_desc_1/excel/` | 312 MB | — do not deposit |
| Generation logs | `all_fp_desc_1/logs/` | 152 MB | — do not deposit |
| Four-tool Tanimoto benchmark | `tanimoto_benchmark/` | 23 MB | `generate_reports.py` therein |

Bundled instead:
- `data/source/compounds_smiles_RORg_1735.csv` — the input every one of the above derives from
- `data/tanimoto_results/` — the E1–E6 similarity and stereo-sensitivity outputs (6 MB)
- `data/feature_blocks/*.npz` — the F1–F11 matrices actually consumed by the models (21 MB)
- `data/benchmark_tables/` — the summary tables that appear as manuscript Table 3

Anyone reproducing Table 3 needs only the bundled SMILES file plus the benchmark
script; the 800 MB of intermediates are a cache, not a dependency.
