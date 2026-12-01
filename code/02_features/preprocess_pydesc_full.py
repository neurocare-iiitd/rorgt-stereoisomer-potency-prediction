"""
preprocess_pydesc_full.py
=========================
Preprocesses the full PyDescC 107,964-descriptor CSV into a clean .npz
feature block for ML training. Runs on the SERVER to avoid Mac heat issues.

Usage (from ML_model/ directory on server):
    python preprocess_pydesc_full.py \
        --input  descriptor_results/pydescriptor/pydescriptorc_3D_results_merged.csv \
        --disc   tanimoto_results/pydescc_discriminating_descriptors.csv \
        --output feature_blocks/F9_PyDescC_Full.npz \
        --var-threshold 1e-6 \
        --log    preprocess_pydesc_full.log

Strategy:
    1. Load raw CSV  (107,964 descriptor cols × 1,735 rows)
    2. Drop zero/near-zero variance columns  (var < threshold, default 1e-6)
       → retains ~46,528 columns
    3. Optionally intersect with pre-computed discriminating descriptor list
       → retains only cols that are chiral-differentiating across pairs
    4. Save as .npz with keys: cids, features (float32), feature_names, filter_stats
"""

import argparse
import logging
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------
def parse_args():
    p = argparse.ArgumentParser(description="Preprocess full PyDescC CSV to .npz")
    p.add_argument("--input",         required=True, help="Path to pydescriptorc_3D_results_merged.csv")
    p.add_argument("--disc",          default=None,  help="Path to pydescc_discriminating_descriptors.csv (optional)")
    p.add_argument("--output",        required=True, help="Output .npz path")
    p.add_argument("--var-threshold", type=float, default=1e-6, help="Variance threshold (default: 1e-6, keeps ~46k cols)")
    p.add_argument("--disc-min-pairs",type=int,   default=0,    help="Min n_pairs_differentiated to keep from disc list (0=use all disc)")
    p.add_argument("--log",           default="preprocess_pydesc_full.log", help="Log file path")
    return p.parse_args()


# ---------------------------------------------------------------------------
# Logging setup
# ---------------------------------------------------------------------------
def setup_logging(log_path: str):
    fmt = "%(asctime)s %(levelname)s %(message)s"
    logging.basicConfig(
        level=logging.INFO,
        format=fmt,
        handlers=[
            logging.StreamHandler(sys.stdout),
            logging.FileHandler(log_path, mode="w"),
        ],
    )
    return logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------
def main():
    args = parse_args()
    log = setup_logging(args.log)

    t_start = time.time()

    # ------------------------------------------------------------------
    # 1. Load raw CSV
    # ------------------------------------------------------------------
    log.info(f"Loading raw CSV: {args.input}")
    df = pd.read_csv(args.input, low_memory=False)
    log.info(f"  Shape: {df.shape}  (rows × cols including ID)")

    id_col = df.columns[0]          # 'compound_chembl_id'
    cids   = df[id_col].values      # CHEMBL IDs
    X_raw  = df.drop(columns=[id_col])
    all_names = X_raw.columns.to_numpy()
    log.info(f"  Compounds: {len(cids)}, Raw descriptors: {len(all_names)}")

    # ------------------------------------------------------------------
    # 2. Coerce to numeric (in case any string columns sneak in)
    # ------------------------------------------------------------------
    log.info("Coercing all columns to numeric …")
    X_num = X_raw.apply(pd.to_numeric, errors="coerce")
    n_na_cols = (X_num.isnull().sum() > 0).sum()
    log.info(f"  Columns with NaN after coerce: {n_na_cols}")

    # Drop columns that are entirely NaN after coerce
    all_nan_mask = X_num.isnull().all(axis=0)
    if all_nan_mask.any():
        X_num = X_num.loc[:, ~all_nan_mask]
        all_names = all_names[~all_nan_mask]
        log.info(f"  Dropped {all_nan_mask.sum()} all-NaN columns → {X_num.shape[1]} remaining")

    # Fill any remaining NaN with column mean (shouldn't be needed, but safe)
    if X_num.isnull().any().any():
        col_means = X_num.mean()
        X_num = X_num.fillna(col_means)
        log.info("  Filled residual NaN with column means")

    # ------------------------------------------------------------------
    # 3. Variance filter  (applied on FULL dataset for preprocessing step)
    #    Note: in the ML pipeline, VarianceThreshold is re-fit per fold.
    #    Here we do a global pass to save the dramatically smaller matrix.
    # ------------------------------------------------------------------
    log.info(f"Computing variance (threshold = {args.var_threshold}) …")
    var = X_num.var(axis=0)
    keep_var = var >= args.var_threshold
    n_removed_var = (~keep_var).sum()
    log.info(f"  Zero/near-zero variance cols removed: {n_removed_var}")
    log.info(f"  Remaining after variance filter:      {keep_var.sum()}")

    X_filtered = X_num.loc[:, keep_var]
    names_filtered = all_names[keep_var.values]

    # ------------------------------------------------------------------
    # 4. Optionally intersect with discriminating descriptor list
    # ------------------------------------------------------------------
    if args.disc is not None:
        log.info(f"Loading discriminating descriptors: {args.disc}")
        disc_df = pd.read_csv(args.disc)
        if args.disc_min_pairs > 0:
            disc_df = disc_df[disc_df["n_pairs_differentiated"] >= args.disc_min_pairs]
            log.info(f"  Filtered to ≥{args.disc_min_pairs} pairs differentiated → {len(disc_df)} descriptors")

        disc_set = set(disc_df["descriptor_name"].values)
        disc_mask = np.array([n in disc_set for n in names_filtered])
        only_disc = X_filtered.loc[:, disc_mask]
        names_disc = names_filtered[disc_mask]
        log.info(f"  Intersection with disc list: {disc_mask.sum()} / {len(names_filtered)} kept")

        # Save discriminating-only as separate key (optional bonus)
        X_disc_arr = only_disc.values.astype(np.float32)
    else:
        X_disc_arr = None
        names_disc = None

    # ------------------------------------------------------------------
    # 5. Save .npz
    # ------------------------------------------------------------------
    X_out = X_filtered.values.astype(np.float32)
    log.info(f"Saving .npz: {args.output}  shape={X_out.shape}")

    save_dict = {
        "cids":          cids,
        "features":      X_out,
        "feature_names": names_filtered,
        "filter_stats":  np.array([
            len(all_names),            # total_raw
            int(n_removed_var),        # removed_zero_var
            int(keep_var.sum()),       # kept_after_var
        ]),
    }
    if X_disc_arr is not None:
        save_dict["features_disc"]      = X_disc_arr
        save_dict["feature_names_disc"] = names_disc

    Path(args.output).parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(args.output, **save_dict)

    size_mb = Path(args.output).stat().st_size / 1e6
    elapsed = time.time() - t_start
    log.info(f"Done. File size: {size_mb:.1f} MB, elapsed: {elapsed:.1f}s")

    # ------------------------------------------------------------------
    # 6. Summary report to stdout
    # ------------------------------------------------------------------
    print("\n" + "="*60)
    print("PREPROCESSING SUMMARY")
    print("="*60)
    print(f"  Input:                 {args.input}")
    print(f"  Output:                {args.output}")
    print(f"  Compounds (rows):      {len(cids)}")
    print(f"  Raw descriptors:       {len(all_names)}")
    print(f"  After variance filter: {keep_var.sum()}  (var >= {args.var_threshold})")
    if X_disc_arr is not None:
        print(f"  After disc filter:     {len(names_disc)}  (intersect with discriminating list)")
    print(f"  Output dtype:          float32")
    print(f"  Output .npz keys:      cids, features, feature_names, filter_stats" +
          (", features_disc, feature_names_disc" if X_disc_arr is not None else ""))
    print(f"  File size:             {size_mb:.1f} MB")
    print(f"  Total time:            {elapsed:.1f}s")
    print("="*60)


if __name__ == "__main__":
    main()
