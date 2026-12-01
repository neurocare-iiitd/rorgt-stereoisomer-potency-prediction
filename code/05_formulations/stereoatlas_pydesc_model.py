"""
stereoatlas_pydesc_model.py
===========================
StereoAtlas RORγ — Full PyDescC ML Model
Author : Arul Murugan (M.Tech)
Project: StereoAtlas RORγ Stereoselectivity

Modes
-----
A : F9 (46k PyDescC) alone — LightGBM
B : F1 (8192 chiral FPs) + F9 (46k) concatenated — LightGBM
C : Stacked ensemble — LGBM + RF + BayesianRidge → Ridge meta-learner
D : F9 + AD4 docking score appended — LightGBM

Validation : GroupKFold-5 × seeds [42,17,91] from family_folds.csv
Labels     : individual pact_A / pact_B (NOT pair-averaged)
Direction  : 972 non-tied pairs (pact_A ≠ pact_B)
Baseline   : RMSE=0.6245, ρ=0.7496, direction_strict=52.6% (F1-only LightGBM)

Usage
-----
conda activate ml_ror
cd ~/ml_ror_gamma

python scripts/stereoatlas_pydesc_model.py --mode ALL
python scripts/stereoatlas_pydesc_model.py --mode A
python scripts/stereoatlas_pydesc_model.py --mode B --n-jobs 36 --gpu-device 0
"""

from __future__ import annotations

import argparse
import logging
import os
import sys
import time
import warnings
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import joblib
import numpy as np
import pandas as pd
from scipy import stats
from sklearn.feature_selection import VarianceThreshold
from sklearn.linear_model import BayesianRidge, Ridge
from sklearn.preprocessing import StandardScaler

warnings.filterwarnings("ignore", category=UserWarning)
warnings.filterwarnings("ignore", category=FutureWarning)

# ──────────────────────────────────────────────────────────────────────────────
# BASELINES (F1-only LightGBM — our targets to beat)
# ──────────────────────────────────────────────────────────────────────────────
BASELINE = {
    "RMSE":             0.6245,
    "SpearmanR":        0.7496,
    "R2":               0.5570,
    "Direction_strict": 0.5260,
    "Direction_AD4":    0.5740,   # F1 + AD4 hybrid baseline
}

SEEDS  = [42, 17, 91]
N_FOLDS = 5


# ──────────────────────────────────────────────────────────────────────────────
# CLI
# ──────────────────────────────────────────────────────────────────────────────
def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description="StereoAtlas RORγ — Full PyDescC ML Model",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    p.add_argument("--mode",           default="ALL",
                   choices=["A", "B", "C", "D", "ALL"],
                   help="Training mode")
    p.add_argument("--data-dir",       default=".",
                   help="Root data directory (contains data/ and results/ subdirs)")
    p.add_argument("--n-jobs",         type=int, default=36,
                   help="CPU threads for sklearn/LightGBM")
    p.add_argument("--gpu-device",     type=int, default=0,
                   help="GPU device index (set -1 to force CPU)")
    p.add_argument("--checkpoint-dir", default=None,
                   help="Checkpoint directory (default: <data-dir>/checkpoints)")
    p.add_argument("--results-dir",    default=None,
                   help="Results directory (default: <data-dir>/results)")
    p.add_argument("--log-file",       default=None,
                   help="Log file path (default: <data-dir>/logs/train_pydesc.log)")
    p.add_argument("--var-threshold",  type=float, default=0.01,
                   help="Per-fold VarianceThreshold (in-fold preprocessing)")
    p.add_argument("--n-bootstrap",    type=int, default=1000,
                   help="Bootstrap resamples for direction CI")
    return p.parse_args()


# ──────────────────────────────────────────────────────────────────────────────
# LOGGING
# ──────────────────────────────────────────────────────────────────────────────
def setup_logging(log_path: str) -> logging.Logger:
    Path(log_path).parent.mkdir(parents=True, exist_ok=True)
    fmt = "%(asctime)s [%(levelname)s] %(message)s"
    logging.basicConfig(
        level=logging.INFO, format=fmt,
        handlers=[
            logging.StreamHandler(sys.stdout),
            logging.FileHandler(log_path, mode="a"),
        ],
    )
    return logging.getLogger("stereoatlas")


# ──────────────────────────────────────────────────────────────────────────────
# DATA LOADING
# ──────────────────────────────────────────────────────────────────────────────
def load_npz(path: str) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Load a StereoAtlas .npz feature block.

    Returns
    -------
    cids          : (N,) array of CHEMBL IDs (object dtype)
    features      : (N, D) float32 feature matrix
    feature_names : (D,) array of descriptor names
    """
    d = np.load(path, allow_pickle=True)
    cids   = d["cids"]
    X      = d["features"].astype(np.float32)
    names  = d["feature_names"]
    return cids, X, names


def build_compound_df(pairs_used_path: str) -> pd.DataFrame:
    """Pivot pairs_used.csv → one row per compound.

    Returns DataFrame with columns: [cid, family_id, pact, ad4_score, vina_score]
    """
    df = pd.read_csv(pairs_used_path)

    side_A = df[["compound_A", "family_id", "pact_A", "ad4_score_A", "vina_score_A"]].copy()
    side_A.columns = ["cid", "family_id", "pact", "ad4_score", "vina_score"]

    side_B = df[["compound_B", "family_id", "pact_B", "ad4_score_B", "vina_score_B"]].copy()
    side_B.columns = ["cid", "family_id", "pact", "ad4_score", "vina_score"]

    compounds = (
        pd.concat([side_A, side_B], ignore_index=True)
        .drop_duplicates("cid")
        .reset_index(drop=True)
    )
    return compounds


def align_features(
    cids_npz: np.ndarray,
    X_npz: np.ndarray,
    compound_df: pd.DataFrame,
) -> Tuple[np.ndarray, pd.DataFrame]:
    """Align feature matrix rows to compound_df order.

    Returns
    -------
    X_aligned      : (N_matched, D) feature matrix, same order as comp_df_matched
    comp_df_matched: compound_df rows that have features (inner join)
    """
    cid_to_idx = {c: i for i, c in enumerate(cids_npz)}
    mask = compound_df["cid"].isin(cid_to_idx)
    comp_matched = compound_df[mask].copy().reset_index(drop=True)
    row_indices  = [cid_to_idx[c] for c in comp_matched["cid"]]
    X_aligned    = X_npz[row_indices]
    return X_aligned, comp_matched


def load_folds(folds_path: str) -> pd.DataFrame:
    return pd.read_csv(folds_path)   # columns: seed, fold, family_id


def load_pairs_for_direction(pairs_used_path: str) -> pd.DataFrame:
    """Return non-tied pairs (pact_A ≠ pact_B) for direction evaluation."""
    df = pd.read_csv(pairs_used_path)
    non_tied = df[df["pact_A"] != df["pact_B"]].copy().reset_index(drop=True)
    return non_tied


# ──────────────────────────────────────────────────────────────────────────────
# GPU / MODEL HELPERS
# ──────────────────────────────────────────────────────────────────────────────
def check_gpu(gpu_device: int, log: logging.Logger) -> bool:
    """Check GPU availability; return True if usable."""
    if gpu_device < 0:
        log.info("GPU disabled by --gpu-device -1. Using CPU.")
        return False
    try:
        import subprocess
        r = subprocess.run(
            ["nvidia-smi", "--query-gpu=name,memory.total,memory.free",
             "--format=csv,noheader"],
            capture_output=True, text=True, timeout=10,
        )
        log.info(f"GPU: {r.stdout.strip()}")
        return True
    except Exception as e:
        log.warning(f"nvidia-smi failed ({e}). Falling back to CPU.")
        return False


def make_lgbm(seed: int, n_jobs: int, use_gpu: bool,
              gpu_device: int = 0, colsample: float = 0.1):
    """Build a LightGBM regressor with appropriate device settings."""
    try:
        import lightgbm as lgb
    except ImportError:
        raise ImportError("lightgbm not installed. Run: pip install lightgbm")

    params = dict(
        n_estimators=2000,
        learning_rate=0.03,
        num_leaves=63,
        min_child_samples=10,
        subsample=0.8,
        colsample_bytree=colsample,
        reg_alpha=0.1,
        reg_lambda=1.0,
        n_jobs=n_jobs,
        random_state=seed,
        verbose=-1,
    )
    if use_gpu:
        params.update(device="gpu", gpu_platform_id=0, gpu_device_id=gpu_device)
    return lgb.LGBMRegressor(**params)


def fit_lgbm(model, X_tr: np.ndarray, y_tr: np.ndarray,
             X_val: np.ndarray, y_val: np.ndarray):
    """Fit LightGBM with early stopping; auto-fallback to CPU if GPU build missing."""
    import lightgbm as lgb

    def _fit_with_es(m):
        m.fit(
            X_tr, y_tr,
            eval_set=[(X_val, y_val)],
            callbacks=[lgb.early_stopping(100, verbose=False),
                       lgb.log_evaluation(0)],
        )

    try:
        _fit_with_es(model)
    except lgb.basic.LightGBMError as e:
        if "GPU Tree Learner" in str(e) or "USE_GPU" in str(e):
            # GPU build not available — strip GPU params and retry on CPU
            logging.getLogger("stereoatlas").warning(
                "LightGBM GPU build not available. Falling back to CPU.")
            model.set_params(device="cpu")
            model.__dict__.pop("gpu_platform_id", None)
            model.__dict__.pop("gpu_device_id",   None)
            try:
                _fit_with_es(model)
            except Exception:
                model.set_params(n_estimators=500)
                model.fit(X_tr, y_tr)
        else:
            # Other LightGBM error — fallback without early stopping
            logging.getLogger("stereoatlas").warning(f"LightGBM fit error: {e}. Retrying without ES.")
            model.set_params(n_estimators=500)
            model.fit(X_tr, y_tr)
    except Exception as e:
        logging.getLogger("stereoatlas").warning(f"Unexpected fit error: {e}. Retrying n_estimators=500.")
        model.set_params(n_estimators=500)
        model.fit(X_tr, y_tr)
    return model


# ──────────────────────────────────────────────────────────────────────────────
# PREPROCESSING (inside each fold — fit on train only)
# ──────────────────────────────────────────────────────────────────────────────
def preprocess(
    X_train: np.ndarray,
    X_test: np.ndarray,
    var_threshold: float = 0.01,
) -> Tuple[np.ndarray, np.ndarray, VarianceThreshold, StandardScaler]:
    """Apply VarianceThreshold + StandardScaler (fit on train, transform both)."""
    vt = VarianceThreshold(threshold=var_threshold)
    X_tr = vt.fit_transform(X_train)
    X_te = vt.transform(X_test)

    scaler = StandardScaler()
    X_tr = scaler.fit_transform(X_tr)
    X_te = scaler.transform(X_te)

    return X_tr.astype(np.float32), X_te.astype(np.float32), vt, scaler


# ──────────────────────────────────────────────────────────────────────────────
# EVALUATION
# ──────────────────────────────────────────────────────────────────────────────
def compute_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> Dict[str, float]:
    """Compute RMSE, Spearman ρ, R²."""
    rmse = np.sqrt(np.mean((y_true - y_pred) ** 2))
    r, _  = stats.spearmanr(y_true, y_pred)
    ss_res = np.sum((y_true - y_pred) ** 2)
    ss_tot = np.sum((y_true - np.mean(y_true)) ** 2)
    r2 = 1 - ss_res / ss_tot if ss_tot > 0 else float("nan")
    return {"RMSE": rmse, "SpearmanR": r, "R2": r2}


def direction_accuracy(
    pairs_df: pd.DataFrame,
    oof_preds: pd.DataFrame,
) -> Dict[str, float]:
    """Compute strict and half-credit direction accuracy on non-tied pairs.

    Parameters
    ----------
    pairs_df : non-tied pairs with columns [compound_A, compound_B, pact_A, pact_B]
    oof_preds: OOF predictions with columns [row_id, y_pred] (mean over seeds/folds)
    """
    pred_map = dict(zip(oof_preds["row_id"], oof_preds["y_pred"]))

    results = []
    for _, row in pairs_df.iterrows():
        pred_A = pred_map.get(row["compound_A"], np.nan)
        pred_B = pred_map.get(row["compound_B"], np.nan)
        if np.isnan(pred_A) or np.isnan(pred_B):
            continue
        true_dir = np.sign(row["pact_A"] - row["pact_B"])
        pred_dir = np.sign(pred_A - pred_B)
        strict = 1.0 if pred_dir == true_dir else 0.0
        half   = 1.0 if pred_dir == true_dir else (0.5 if pred_dir == 0 else 0.0)
        results.append({"strict": strict, "half": half})

    if not results:
        return {"Direction_strict": np.nan, "Direction_halfcredit": np.nan, "n_pairs": 0}

    arr = pd.DataFrame(results)
    return {
        "Direction_strict":     arr["strict"].mean(),
        "Direction_halfcredit": arr["half"].mean(),
        "n_pairs":              len(arr),
    }


def bootstrap_direction_ci(
    pairs_df: pd.DataFrame,
    oof_preds: pd.DataFrame,
    n_bootstrap: int = 1000,
    ci: float = 0.95,
) -> Dict[str, float]:
    """Bootstrap 95% CI for strict direction accuracy."""
    pred_map = dict(zip(oof_preds["row_id"], oof_preds["y_pred"]))

    scores = []
    for _, row in pairs_df.iterrows():
        pred_A = pred_map.get(row["compound_A"], np.nan)
        pred_B = pred_map.get(row["compound_B"], np.nan)
        if np.isnan(pred_A) or np.isnan(pred_B):
            continue
        true_dir = np.sign(row["pact_A"] - row["pact_B"])
        pred_dir = np.sign(pred_A - pred_B)
        scores.append(1.0 if pred_dir == true_dir else 0.0)

    scores = np.array(scores)
    boot = [np.mean(np.random.choice(scores, len(scores), replace=True))
            for _ in range(n_bootstrap)]
    alpha = (1 - ci) / 2
    return {
        "Direction_strict_CI_lo": np.quantile(boot, alpha),
        "Direction_strict_CI_hi": np.quantile(boot, 1 - alpha),
    }


# ──────────────────────────────────────────────────────────────────────────────
# CHECKPOINT HELPERS
# ──────────────────────────────────────────────────────────────────────────────
def ckpt_path(ckpt_dir: str, mode: str, seed: int, fold: int) -> str:
    return os.path.join(ckpt_dir, f"mode{mode}_seed{seed}_fold{fold}.pkl")


def load_ckpt(path: str) -> Optional[dict]:
    if os.path.exists(path):
        return joblib.load(path)
    return None


def save_ckpt(path: str, data: dict) -> None:
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(data, path)


# ──────────────────────────────────────────────────────────────────────────────
# FOLD RUNNER (generic — used by A, B, D)
# ──────────────────────────────────────────────────────────────────────────────
def run_folds(
    variant: str,
    X: np.ndarray,
    comp_df: pd.DataFrame,
    folds_df: pd.DataFrame,
    args: argparse.Namespace,
    use_gpu: bool,
    log: logging.Logger,
    colsample: float = 0.1,
) -> pd.DataFrame:
    """Run GroupKFold × 3 seeds, return OOF predictions DataFrame."""
    all_oof = []

    for seed in SEEDS:
        seed_folds = folds_df[folds_df["seed"] == seed]
        for fold_id in range(N_FOLDS):
            cp = ckpt_path(args.checkpoint_dir, variant, seed, fold_id)
            cached = load_ckpt(cp)
            if cached is not None:
                log.info(f"  [{variant}] seed={seed} fold={fold_id} — loaded from checkpoint")
                all_oof.append(cached["oof_df"])
                continue

            t0 = time.time()
            # Build train/test indices by family_id
            test_families  = set(seed_folds[seed_folds["fold"] == fold_id]["family_id"])
            train_families = set(seed_folds[seed_folds["fold"] != fold_id]["family_id"])

            test_mask  = comp_df["family_id"].isin(test_families)
            train_mask = comp_df["family_id"].isin(train_families)

            X_train_raw = X[train_mask.values]
            X_test_raw  = X[test_mask.values]
            y_train = comp_df.loc[train_mask, "pact"].values
            y_test  = comp_df.loc[test_mask,  "pact"].values

            # Preprocess inside fold
            X_tr, X_te, vt, scaler = preprocess(
                X_train_raw, X_test_raw, var_threshold=args.var_threshold)

            # Inner validation split for early stopping (last 10% of train)
            n_val = max(10, int(0.1 * len(y_train)))
            X_tr_fit, X_val_es = X_tr[:-n_val], X_tr[-n_val:]
            y_tr_fit, y_val_es = y_train[:-n_val], y_train[-n_val:]

            np.random.seed(seed)
            model = make_lgbm(seed, args.n_jobs, use_gpu, args.gpu_device, colsample)
            model = fit_lgbm(model, X_tr_fit, y_tr_fit, X_val_es, y_val_es)

            y_pred = model.predict(X_te)
            test_comp = comp_df[test_mask].copy()

            oof_df = pd.DataFrame({
                "variant":   variant,
                "seed":      seed,
                "fold":      fold_id,
                "row_id":    test_comp["cid"].values,
                "family_id": test_comp["family_id"].values,
                "y_true":    y_test,
                "y_pred":    y_pred,
            })
            all_oof.append(oof_df)

            elapsed = time.time() - t0
            m = compute_metrics(y_test, y_pred)
            log.info(
                f"  [{variant}] seed={seed} fold={fold_id} | "
                f"RMSE={m['RMSE']:.4f} ρ={m['SpearmanR']:.4f} "
                f"n_features={X_tr.shape[1]} | {elapsed:.0f}s"
            )
            save_ckpt(cp, {"oof_df": oof_df, "n_features": X_tr.shape[1]})

    return pd.concat(all_oof, ignore_index=True)


# ──────────────────────────────────────────────────────────────────────────────
# MODE A — Full PyDescC alone
# ──────────────────────────────────────────────────────────────────────────────
def run_mode_A(
    data: dict,
    args: argparse.Namespace,
    use_gpu: bool,
    log: logging.Logger,
) -> pd.DataFrame:
    log.info("=" * 60)
    log.info("MODE A — F9 PyDescC Full (46k) alone — LightGBM")
    log.info("=" * 60)

    X, comp_df = data["X_f9"], data["comp_df"]
    log.info(f"  Feature matrix: {X.shape}")

    return run_folds(
        variant="F9_only", X=X, comp_df=comp_df,
        folds_df=data["folds_df"], args=args,
        use_gpu=use_gpu, log=log, colsample=0.1,
    )


# ──────────────────────────────────────────────────────────────────────────────
# MODE B — F1 + F9 concatenated
# ──────────────────────────────────────────────────────────────────────────────
def run_mode_B(
    data: dict,
    args: argparse.Namespace,
    use_gpu: bool,
    log: logging.Logger,
) -> pd.DataFrame:
    log.info("=" * 60)
    log.info("MODE B — F1 (8192) + F9 (46k) concatenated — LightGBM")
    log.info("=" * 60)

    cids_f1, X_f1_raw, _ = data["f1"]
    comp_df = data["comp_df"]

    # data["X_f9"] is already aligned to comp_df order (1700 rows)
    # Build cid → row index in the ALIGNED F9 matrix (NOT raw 1735-row matrix)
    cid_to_f9_aligned = {c: i for i, c in enumerate(comp_df["cid"].values)}
    cid_to_f1         = {c: i for i, c in enumerate(cids_f1)}

    # Keep only compounds present in both F1 and aligned F9
    mask_both = comp_df["cid"].apply(lambda c: c in cid_to_f1 and c in cid_to_f9_aligned)
    if not mask_both.all():
        log.warning(f"  {(~mask_both).sum()} compounds missing from F1; dropping them.")
    comp_both = comp_df[mask_both].copy().reset_index(drop=True)

    idx_f1     = [cid_to_f1[c]         for c in comp_both["cid"]]
    idx_f9_arr = [cid_to_f9_aligned[c] for c in comp_both["cid"]]

    X_f1_aligned = X_f1_raw[idx_f1].astype(np.float32)
    X_f9_aligned = data["X_f9"][idx_f9_arr].astype(np.float32)
    X_combined   = np.hstack([X_f1_aligned, X_f9_aligned])

    log.info(f"  Combined feature matrix: {X_combined.shape} (F1+F9)")

    return run_folds(
        variant="F1_F9", X=X_combined, comp_df=comp_both,
        folds_df=data["folds_df"], args=args,
        use_gpu=use_gpu, log=log, colsample=0.08,
    )


# ──────────────────────────────────────────────────────────────────────────────
# MODE C — Stacked Ensemble
# ──────────────────────────────────────────────────────────────────────────────
def run_mode_C(
    data: dict,
    args: argparse.Namespace,
    use_gpu: bool,
    log: logging.Logger,
) -> pd.DataFrame:
    log.info("=" * 60)
    log.info("MODE C — Stacked Ensemble (LGBM + RF + BayesianRidge → Ridge)")
    log.info("=" * 60)

    from sklearn.ensemble import RandomForestRegressor
    import lightgbm as lgb

    X, comp_df = data["X_f9"], data["comp_df"]
    folds_df   = data["folds_df"]
    all_oof    = []

    for seed in SEEDS:
        seed_folds = folds_df[folds_df["seed"] == seed]

        # Collect OOF meta-features from each base learner
        meta_oof = np.full((len(comp_df), 3), np.nan, dtype=np.float64)

        for fold_id in range(N_FOLDS):
            cp = ckpt_path(args.checkpoint_dir, "C", seed, fold_id)
            cached = load_ckpt(cp)
            if cached is not None:
                log.info(f"  [C] seed={seed} fold={fold_id} — loaded checkpoint")
                idx = cached["test_indices"]
                meta_oof[idx, :] = cached["meta_oof"]
                continue

            t0 = time.time()
            test_families  = set(seed_folds[seed_folds["fold"] == fold_id]["family_id"])
            train_families = set(seed_folds[seed_folds["fold"] != fold_id]["family_id"])

            test_mask  = comp_df["family_id"].isin(test_families)
            train_mask = comp_df["family_id"].isin(train_families)

            test_idx = np.where(test_mask.values)[0]

            X_train_raw = X[train_mask.values]
            X_test_raw  = X[test_mask.values]
            y_train = comp_df.loc[train_mask, "pact"].values
            y_test  = comp_df.loc[test_mask,  "pact"].values

            X_tr, X_te, vt, scaler = preprocess(
                X_train_raw, X_test_raw, var_threshold=args.var_threshold)

            n_val = max(10, int(0.1 * len(y_train)))
            X_tr_fit, X_val_es = X_tr[:-n_val], X_tr[-n_val:]
            y_tr_fit, y_val_es = y_train[:-n_val], y_train[-n_val:]

            np.random.seed(seed)
            fold_meta = np.zeros((len(y_test), 3), dtype=np.float64)

            # Base learner 0: LightGBM (GPU)
            lgbm_m = make_lgbm(seed, args.n_jobs, use_gpu, args.gpu_device, 0.1)
            lgbm_m = fit_lgbm(lgbm_m, X_tr_fit, y_tr_fit, X_val_es, y_val_es)
            fold_meta[:, 0] = lgbm_m.predict(X_te)
            m0 = compute_metrics(y_test, fold_meta[:, 0])
            log.info(f"  [C-LGBM]  seed={seed} fold={fold_id} RMSE={m0['RMSE']:.4f}")

            # Base learner 1: RandomForest (CPU)
            rf = RandomForestRegressor(
                n_estimators=300, max_features=0.1,
                min_samples_leaf=3, n_jobs=args.n_jobs, random_state=seed)
            rf.fit(X_tr, y_train)
            fold_meta[:, 1] = rf.predict(X_te)
            m1 = compute_metrics(y_test, fold_meta[:, 1])
            log.info(f"  [C-RF]    seed={seed} fold={fold_id} RMSE={m1['RMSE']:.4f}")

            # Base learner 2: BayesianRidge (CPU)
            br = BayesianRidge(max_iter=500)
            br.fit(X_tr, y_train)
            fold_meta[:, 2] = br.predict(X_te)
            m2 = compute_metrics(y_test, fold_meta[:, 2])
            log.info(f"  [C-BR]    seed={seed} fold={fold_id} RMSE={m2['RMSE']:.4f}")

            meta_oof[test_idx, :] = fold_meta
            save_ckpt(cp, {"meta_oof": fold_meta, "test_indices": test_idx})
            log.info(f"  [C] seed={seed} fold={fold_id} done in {time.time()-t0:.0f}s")

        # Meta-learner: Ridge on OOF meta-features
        valid_mask = ~np.isnan(meta_oof[:, 0])
        meta_model = Ridge(alpha=1.0)
        meta_model.fit(meta_oof[valid_mask], comp_df.loc[valid_mask, "pact"].values)
        y_stacked = meta_model.predict(meta_oof[valid_mask])

        oof_df = pd.DataFrame({
            "variant":   "Stacked_F9",
            "seed":      seed,
            "fold":      -1,
            "row_id":    comp_df.loc[valid_mask, "cid"].values,
            "family_id": comp_df.loc[valid_mask, "family_id"].values,
            "y_true":    comp_df.loc[valid_mask, "pact"].values,
            "y_pred":    y_stacked,
        })
        all_oof.append(oof_df)
        m = compute_metrics(oof_df["y_true"].values, oof_df["y_pred"].values)
        log.info(f"  [C-Stacked] seed={seed} RMSE={m['RMSE']:.4f} ρ={m['SpearmanR']:.4f}")

    return pd.concat(all_oof, ignore_index=True)


# ──────────────────────────────────────────────────────────────────────────────
# MODE D — F9 + AD4 docking score
# ──────────────────────────────────────────────────────────────────────────────
def run_mode_D(
    data: dict,
    args: argparse.Namespace,
    use_gpu: bool,
    log: logging.Logger,
) -> pd.DataFrame:
    log.info("=" * 60)
    log.info("MODE D — F9 (46k) + AD4 docking score — LightGBM")
    log.info("=" * 60)

    comp_df = data["comp_df"].copy()
    X_f9    = data["X_f9"]

    # Append ad4_score as an extra feature column (fill NaN with 0)
    ad4_col = comp_df["ad4_score"].fillna(0.0).values.reshape(-1, 1).astype(np.float32)
    X_combined = np.hstack([X_f9, ad4_col])
    log.info(f"  Feature matrix: {X_combined.shape} (F9 + AD4)")

    return run_folds(
        variant="F9_AD4", X=X_combined, comp_df=comp_df,
        folds_df=data["folds_df"], args=args,
        use_gpu=use_gpu, log=log, colsample=0.1,
    )


# ──────────────────────────────────────────────────────────────────────────────
# AGGREGATE & REPORT
# ──────────────────────────────────────────────────────────────────────────────
def aggregate_oof(oof_df: pd.DataFrame) -> pd.DataFrame:
    """Average OOF predictions across seeds/folds per compound."""
    return (
        oof_df.groupby(["variant", "row_id", "family_id", "y_true"])["y_pred"]
        .mean()
        .reset_index()
    )


def build_leaderboard_row(
    variant: str,
    oof_df: pd.DataFrame,
    pairs_df: pd.DataFrame,
    n_features: int,
    n_bootstrap: int,
    log: logging.Logger,
) -> dict:
    """Compute full metrics for one variant."""
    avg = aggregate_oof(oof_df)

    # Regression metrics per (seed, fold) then aggregate
    per_fold = []
    for (seed, fold), grp in oof_df.groupby(["seed", "fold"]):
        m = compute_metrics(grp["y_true"].values, grp["y_pred"].values)
        per_fold.append(m)

    rmse_vals = [m["RMSE"]     for m in per_fold]
    r_vals    = [m["SpearmanR"] for m in per_fold]
    r2_vals   = [m["R2"]       for m in per_fold]

    dir_res = direction_accuracy(pairs_df, avg.rename(columns={"row_id": "row_id"}))
    ci_res  = bootstrap_direction_ci(pairs_df, avg, n_bootstrap=n_bootstrap)

    log.info(
        f"  [{variant}] RMSE={np.mean(rmse_vals):.4f}±{np.std(rmse_vals):.4f} "
        f"ρ={np.mean(r_vals):.4f} Dir={dir_res['Direction_strict']:.4f} "
        f"CI=[{ci_res['Direction_strict_CI_lo']:.4f},{ci_res['Direction_strict_CI_hi']:.4f}]"
    )

    return {
        "variant":                  variant,
        "n_features_input":         n_features,
        "RMSE_mean":                np.mean(rmse_vals),
        "RMSE_std":                 np.std(rmse_vals),
        "SpearmanR_mean":           np.mean(r_vals),
        "SpearmanR_std":            np.std(r_vals),
        "R2_mean":                  np.mean(r2_vals),
        "R2_std":                   np.std(r2_vals),
        "Direction_strict":         dir_res["Direction_strict"],
        "Direction_halfcredit":     dir_res["Direction_halfcredit"],
        "Direction_strict_CI_lo":   ci_res["Direction_strict_CI_lo"],
        "Direction_strict_CI_hi":   ci_res["Direction_strict_CI_hi"],
        "n_pairs_direction":        dir_res["n_pairs"],
    }


def write_results_md(leaderboard: pd.DataFrame, results_dir: str) -> None:
    """Write a markdown benchmark report."""
    Path(results_dir).mkdir(parents=True, exist_ok=True)
    path = os.path.join(results_dir, "RESULTS_pydesc_full.md")

    lines = [
        "# StereoAtlas RORγ — Full PyDescC Model Results",
        f"\n_Generated: {pd.Timestamp.now().isoformat()}_\n",
        "## Baselines to Beat\n",
        "| Metric | F1-only (baseline) | F1+AD4 hybrid |",
        "|---|---|---|",
        f"| RMSE | {BASELINE['RMSE']} | — |",
        f"| Spearman ρ | {BASELINE['SpearmanR']} | — |",
        f"| Direction (strict) | {BASELINE['Direction_strict']:.4f} | {BASELINE['Direction_AD4']:.4f} |",
        "\n## Results\n",
        "| Variant | n_features | RMSE | ρ | R² | Dir strict | Dir half-credit | Dir CI 95% |",
        "|---|---|---|---|---|---|---|---|",
    ]

    for _, row in leaderboard.iterrows():
        beat_base = "✅" if row["Direction_strict"] > BASELINE["Direction_strict"] else "❌"
        beat_ad4  = "🏆" if row["Direction_strict"] > BASELINE["Direction_AD4"] else ""
        lines.append(
            f"| {row['variant']} | {int(row['n_features_input']):,} "
            f"| {row['RMSE_mean']:.4f}±{row['RMSE_std']:.4f} "
            f"| {row['SpearmanR_mean']:.4f}±{row['SpearmanR_std']:.4f} "
            f"| {row['R2_mean']:.4f}±{row['R2_std']:.4f} "
            f"| {row['Direction_strict']:.4f} {beat_base}{beat_ad4} "
            f"| {row['Direction_halfcredit']:.4f} "
            f"| [{row['Direction_strict_CI_lo']:.4f}, {row['Direction_strict_CI_hi']:.4f}] |"
        )

    lines += [
        "\n## Notes",
        "- Validation: GroupKFold-5 × seeds [42, 17, 91] = 15 folds total",
        "- Labels: individual pact_A / pact_B (not pair-averaged)",
        "- Direction evaluated on 972 non-tied pairs (pact_A ≠ pact_B)",
        "- In-fold preprocessing: VarianceThreshold(0.01) + StandardScaler (fit on train only)",
        "- Bootstrap CI: 1000 resamples, 95% interval",
        "\n---",
        "*Author: Arul Murugan (M.Tech) | StereoAtlas RORγ*",
    ]

    with open(path, "w") as f:
        f.write("\n".join(lines))


# ──────────────────────────────────────────────────────────────────────────────
# STARTUP VALIDATION
# ──────────────────────────────────────────────────────────────────────────────
def validate_data(data: dict, log: logging.Logger) -> None:
    """Assert critical shape/content invariants before any training."""
    X_f9   = data["X_f9"]
    comp_df = data["comp_df"]
    folds_df = data["folds_df"]

    # X_f9 here is already aligned to pairs_used compounds (inner join)
    # Full raw F9 has 1735 rows; after alignment to pairs_used it's ~1700
    assert X_f9.shape[0] >= 1500, f"Too few compounds after alignment: {X_f9.shape[0]}"
    assert X_f9.shape[1] >= 40000, f"Expected ~46k features, got {X_f9.shape[1]}"
    assert not np.isnan(X_f9).any(), "NaN found in F9 feature matrix!"
    assert not np.isinf(X_f9).any(), "Inf found in F9 feature matrix!"

    assert "pact"      in comp_df.columns, "Missing 'pact' column"
    assert "family_id" in comp_df.columns, "Missing 'family_id' column"
    assert "ad4_score" in comp_df.columns, "Missing 'ad4_score' column"

    assert folds_df["seed"].nunique() == 3,      "Expected 3 seeds in family_folds.csv"
    assert sorted(folds_df["fold"].unique()) == list(range(5)), "Expected folds 0-4"

    non_tied = data["pairs_non_tied"]
    assert len(non_tied) == 972, f"Expected 972 non-tied pairs, got {len(non_tied)}"

    log.info("✓ All startup assertions passed")
    log.info(f"  F9 shape:       {X_f9.shape}")
    log.info(f"  Compounds:      {len(comp_df)}")
    log.info(f"  Non-tied pairs: {len(non_tied)}")
    log.info(f"  Seeds:          {sorted(folds_df['seed'].unique())}")


# ──────────────────────────────────────────────────────────────────────────────
# MAIN
# ──────────────────────────────────────────────────────────────────────────────
def main() -> None:
    args = parse_args()

    # Resolve directories
    data_root       = Path(args.data_dir).resolve()
    ckpt_dir        = args.checkpoint_dir or str(data_root.parent / "checkpoints")
    results_dir     = args.results_dir    or str(data_root.parent / "results")
    log_dir         = str(data_root.parent / "logs")
    log_file        = args.log_file       or str(Path(log_dir) / "train_pydesc.log")
    args.checkpoint_dir = ckpt_dir

    Path(ckpt_dir).mkdir(parents=True, exist_ok=True)
    Path(results_dir).mkdir(parents=True, exist_ok=True)

    log = setup_logging(log_file)
    log.info("StereoAtlas RORγ — Full PyDescC ML Model")
    log.info(f"Mode: {args.mode} | data_dir: {data_root}")
    log.info(f"n_jobs: {args.n_jobs} | gpu_device: {args.gpu_device}")

    use_gpu = check_gpu(args.gpu_device, log)

    # ── Load data ─────────────────────────────────────────────────────────────
    f9_path  = str(data_root / "feature_blocks"        / "F9_PyDescC_Full.npz")
    f1_path  = str(data_root / "feature_blocks"        / "F1_rdkit_chiral_fps.npz")
    pu_path  = str(data_root / "cohort"/ "pairs_used.csv")
    fld_path = str(data_root / "cohort"/ "family_folds.csv")

    log.info(f"Loading F9: {f9_path}")
    cids_f9, X_f9, names_f9 = load_npz(f9_path)
    log.info(f"Loading F1: {f1_path}")
    f1 = load_npz(f1_path)

    log.info(f"Building compound DataFrame from: {pu_path}")
    comp_all = build_compound_df(pu_path)
    X_f9_aligned, comp_df = align_features(cids_f9, X_f9, comp_all)

    folds_df     = load_folds(fld_path)
    pairs_non_tied = load_pairs_for_direction(pu_path)

    data = {
        "cids_f9":        cids_f9,
        "X_f9":           X_f9_aligned,
        "names_f9":       names_f9,
        "f1":             f1,
        "comp_df":        comp_df,
        "folds_df":       folds_df,
        "pairs_non_tied": pairs_non_tied,
    }

    validate_data(data, log)

    # ── Run modes ─────────────────────────────────────────────────────────────
    modes_to_run = ["A", "B", "C", "D"] if args.mode == "ALL" else [args.mode]
    all_oof_dfs   = []
    leaderboard   = []
    n_features_map = {"A": X_f9_aligned.shape[1], "B": X_f9_aligned.shape[1] + f1[1].shape[1],
                      "C": X_f9_aligned.shape[1], "D": X_f9_aligned.shape[1] + 1}

    for mode in modes_to_run:
        log.info(f"\n{'='*60}\nStarting Mode {mode}\n{'='*60}")
        t_mode = time.time()

        if mode == "A":
            oof = run_mode_A(data, args, use_gpu, log)
        elif mode == "B":
            oof = run_mode_B(data, args, use_gpu, log)
        elif mode == "C":
            oof = run_mode_C(data, args, use_gpu, log)
        elif mode == "D":
            oof = run_mode_D(data, args, use_gpu, log)

        all_oof_dfs.append(oof)
        variant = oof["variant"].iloc[0]

        row = build_leaderboard_row(
            variant=variant,
            oof_df=oof,
            pairs_df=pairs_non_tied,
            n_features=n_features_map.get(mode, X_f9_aligned.shape[1]),
            n_bootstrap=args.n_bootstrap,
            log=log,
        )
        leaderboard.append(row)
        log.info(f"Mode {mode} complete in {(time.time()-t_mode)/60:.1f} min")

    # ── Save outputs ──────────────────────────────────────────────────────────
    all_oof = pd.concat(all_oof_dfs, ignore_index=True)
    lb_df   = pd.DataFrame(leaderboard)

    oof_out = os.path.join(results_dir, "oof_pydesc_full_predictions.csv")
    lb_out  = os.path.join(results_dir, "leaderboard_pydesc_full.csv")

    all_oof.to_csv(oof_out, index=False)
    lb_df.to_csv(lb_out, index=False)
    write_results_md(lb_df, results_dir)

    log.info(f"\nOOF predictions → {oof_out}")
    log.info(f"Leaderboard     → {lb_out}")
    log.info(f"Report          → {os.path.join(results_dir, 'RESULTS_pydesc_full.md')}")

    # ── Print final comparison ────────────────────────────────────────────────
    log.info("\n" + "=" * 60)
    log.info("FINAL LEADERBOARD vs BASELINE")
    log.info("=" * 60)
    log.info(f"{'Variant':<15} {'RMSE':>8} {'ρ':>8} {'Dir%':>8} {'Beat F1?':>10} {'Beat AD4?':>10}")
    log.info("-" * 65)
    for _, r in lb_df.iterrows():
        beat_f1  = "✅" if r["Direction_strict"] > BASELINE["Direction_strict"] else "❌"
        beat_ad4 = "✅" if r["Direction_strict"] > BASELINE["Direction_AD4"]    else "❌"
        log.info(
            f"{r['variant']:<15} {r['RMSE_mean']:>8.4f} {r['SpearmanR_mean']:>8.4f} "
            f"{r['Direction_strict']*100:>7.2f}% {beat_f1:>10} {beat_ad4:>10}"
        )
    log.info(f"{'BASELINE(F1)':<<15} {BASELINE['RMSE']:>8.4f} {BASELINE['SpearmanR']:>8.4f} "
             f"{BASELINE['Direction_strict']*100:>7.2f}%")


if __name__ == "__main__":
    main()
