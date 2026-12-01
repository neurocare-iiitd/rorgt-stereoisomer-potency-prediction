"""
stereoatlas_smart_ensemble.py
==============================
StereoAtlas RORγ — Smart Feature Selection + Model Benchmark + Ensemble

Strategy
--------
Step 1: Select best PyDescC features
         - Load discriminating_descriptors.csv (sorted by mean_abs_delta)
         - Take top N most stereochemically discriminating PyDescC features
         - N tested: 500, 1000, 2000, 5000

Step 2: Benchmark algorithms on selected PyDescC features
         - LightGBM, RandomForest, Ridge, ElasticNet, XGBoost
         - GroupKFold-5 × 3 seeds (same protocol as before)
         - Find best model for PyDescC specifically

Step 3: Build final ensemble
         - Model 1: LightGBM on F1 (8192 chiral fingerprints) — existing best
         - Model 2: Best PyDescC model on top-N discriminating features
         - Meta-learner: Ridge stacking on OOF predictions

Usage
-----
conda activate ml_ror
cd ~/ml_ror_gamma

# Step 1+2: Benchmark algorithms on PyDescC feature subsets
python scripts/stereoatlas_smart_ensemble.py --step benchmark

# Step 3: Run final ensemble with best config found
python scripts/stereoatlas_smart_ensemble.py --step ensemble --best-n 1000 --best-model ridge

# Run everything
python scripts/stereoatlas_smart_ensemble.py --step all
"""

from __future__ import annotations

import argparse
import logging
import os
import sys
import time
import warnings
from pathlib import Path
from typing import Dict, List, Tuple

import joblib
import numpy as np
import pandas as pd
from scipy import stats
from sklearn.ensemble import RandomForestRegressor
from sklearn.feature_selection import VarianceThreshold
from sklearn.linear_model import BayesianRidge, ElasticNet, Ridge
from sklearn.metrics import roc_auc_score
from sklearn.preprocessing import StandardScaler

warnings.filterwarnings("ignore")

SEEDS   = [42, 17, 91]
N_FOLDS = 5

BASELINE = {
    "RMSE":             0.6245,
    "SpearmanR":        0.7496,
    "Direction_strict": 0.5260,
    "Direction_AD4":    0.5740,
}


# ─────────────────────────────────────────────────────────────────────────────
# CLI
# ─────────────────────────────────────────────────────────────────────────────
def parse_args():
    p = argparse.ArgumentParser(formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    p.add_argument("--step",      default="all",
                   choices=["benchmark", "ensemble", "all"])
    p.add_argument("--data-dir",  default=os.path.expanduser("~/ml_ror_gamma/data"))
    p.add_argument("--n-jobs",    type=int, default=36)
    p.add_argument("--best-n",    type=int, default=None,
                   help="Top-N PyDescC features to use in ensemble (auto-selected if None)")
    p.add_argument("--best-model",default=None,
                   help="Best PyDescC model name for ensemble (auto-selected if None)")
    p.add_argument("--top-ns",    nargs="+", type=int,
                   default=[500, 1000, 2000, 5000],
                   help="Feature counts to benchmark")
    return p.parse_args()


# ─────────────────────────────────────────────────────────────────────────────
# LOGGING
# ─────────────────────────────────────────────────────────────────────────────
def setup_logging(data_dir: str) -> logging.Logger:
    log_dir = Path(data_dir).parent / "logs"
    log_dir.mkdir(parents=True, exist_ok=True)
    fmt = "%(asctime)s [%(levelname)s] %(message)s"
    logging.basicConfig(
        level=logging.INFO, format=fmt,
        handlers=[
            logging.StreamHandler(sys.stdout),
            logging.FileHandler(str(log_dir / "smart_ensemble.log"), mode="a"),
        ],
    )
    return logging.getLogger("ensemble")


# ─────────────────────────────────────────────────────────────────────────────
# DATA LOADING
# ─────────────────────────────────────────────────────────────────────────────
def load_npz(path: str):
    d = np.load(path, allow_pickle=True)
    return d["cids"], d["features"].astype(np.float32), d["feature_names"]


def build_compound_df(pairs_used_path: str) -> pd.DataFrame:
    df = pd.read_csv(pairs_used_path)
    A = df[["compound_A","family_id","pact_A","ad4_score_A"]].rename(
        columns={"compound_A":"cid","pact_A":"pact","ad4_score_A":"ad4"})
    B = df[["compound_B","family_id","pact_B","ad4_score_B"]].rename(
        columns={"compound_B":"cid","pact_B":"pact","ad4_score_B":"ad4"})
    return pd.concat([A, B]).drop_duplicates("cid").reset_index(drop=True)


def align_to_comp(cids_npz, X_npz, comp_df):
    cid_map = {c: i for i, c in enumerate(cids_npz)}
    mask = comp_df["cid"].isin(cid_map)
    comp_matched = comp_df[mask].copy().reset_index(drop=True)
    idx = [cid_map[c] for c in comp_matched["cid"]]
    return X_npz[idx], comp_matched


def load_pairs_nontied(pairs_path: str) -> pd.DataFrame:
    df = pd.read_csv(pairs_path)
    return df[df["pact_A"] != df["pact_B"]].copy().reset_index(drop=True)


# ─────────────────────────────────────────────────────────────────────────────
# FEATURE SELECTION — PyDescC discriminating features
# ─────────────────────────────────────────────────────────────────────────────
def select_discriminating_features(
    X_f9: np.ndarray,
    names_f9: np.ndarray,
    disc_path: str,
    top_n: int,
    log: logging.Logger,
) -> Tuple[np.ndarray, np.ndarray]:
    """Select top-N PyDescC features by mean_abs_delta (most discriminating across pairs)."""
    disc = pd.read_csv(disc_path)
    # Sort by mean absolute delta between stereoisomers — largest = most discriminating
    disc = disc.sort_values("mean_abs_delta", ascending=False)
    top_names = set(disc["descriptor_name"].head(top_n).values)

    # Find column indices in F9 feature matrix
    keep_idx = [i for i, n in enumerate(names_f9) if n in top_names]
    if len(keep_idx) < top_n:
        log.warning(f"  Only {len(keep_idx)} of {top_n} requested features found in F9")

    X_selected = X_f9[:, keep_idx]
    names_selected = names_f9[keep_idx]
    log.info(f"  Selected {X_selected.shape[1]} features (top-{top_n} by mean_abs_delta)")
    return X_selected, names_selected


# ─────────────────────────────────────────────────────────────────────────────
# PREPROCESSING
# ─────────────────────────────────────────────────────────────────────────────
def preprocess(X_train, X_test, var_threshold=0.001):
    """Fit VarianceThreshold + StandardScaler on train, transform both."""
    vt = VarianceThreshold(threshold=var_threshold)
    Xtr = vt.fit_transform(X_train)
    Xte = vt.transform(X_test)
    sc = StandardScaler()
    Xtr = sc.fit_transform(Xtr)
    Xte = sc.transform(Xte)
    return Xtr.astype(np.float32), Xte.astype(np.float32), vt, sc


# ─────────────────────────────────────────────────────────────────────────────
# MODEL ZOO — algorithms to benchmark on PyDescC
# ─────────────────────────────────────────────────────────────────────────────
def get_model_zoo(n_jobs: int, seed: int) -> Dict:
    """Return candidate models to benchmark on PyDescC features."""
    models = {}

    # LightGBM (already tested, included as reference)
    try:
        import lightgbm as lgb
        models["lgbm"] = lgb.LGBMRegressor(
            n_estimators=1000, learning_rate=0.05, num_leaves=63,
            colsample_bytree=0.3, subsample=0.8,
            reg_alpha=0.1, reg_lambda=1.0,
            n_jobs=n_jobs, random_state=seed, verbose=-1,
        )
    except ImportError:
        pass

    # XGBoost
    try:
        import xgboost as xgb
        models["xgboost"] = xgb.XGBRegressor(
            n_estimators=1000, learning_rate=0.05, max_depth=5,
            colsample_bytree=0.3, subsample=0.8,
            reg_alpha=0.1, reg_lambda=1.0,
            n_jobs=n_jobs, random_state=seed,
            tree_method="hist", verbosity=0,
        )
    except ImportError:
        pass

    # RandomForest — often competitive on high-dimensional continuous features
    models["random_forest"] = RandomForestRegressor(
        n_estimators=500, max_features=0.15,
        min_samples_leaf=3, n_jobs=n_jobs, random_state=seed,
    )

    # Ridge — strong baseline for high-dimensional, correlated features
    models["ridge"] = Ridge(alpha=10.0)

    # ElasticNet — feature selection via L1+L2 regularisation
    models["elasticnet"] = ElasticNet(
        alpha=0.01, l1_ratio=0.5, max_iter=5000, random_state=seed,
    )

    # BayesianRidge — automatic regularisation strength
    models["bayesian_ridge"] = BayesianRidge(max_iter=500)

    return models


def fit_model(name: str, model, X_tr, y_tr, X_val, y_val):
    """Fit a model; use early stopping for boosters, standard fit for others."""
    try:
        import lightgbm as lgb
        import xgboost as xgb

        if isinstance(model, lgb.LGBMRegressor):
            model.fit(X_tr, y_tr,
                      eval_set=[(X_val, y_val)],
                      callbacks=[lgb.early_stopping(50, verbose=False),
                                 lgb.log_evaluation(0)])
            return model
        elif isinstance(model, xgb.XGBRegressor):
            model.fit(X_tr, y_tr,
                      eval_set=[(X_val, y_val)],
                      verbose=False)
            return model
    except Exception:
        pass

    model.fit(X_tr, y_tr)
    return model


# ─────────────────────────────────────────────────────────────────────────────
# EVALUATION
# ─────────────────────────────────────────────────────────────────────────────
def compute_metrics(y_true, y_pred):
    rmse = float(np.sqrt(np.mean((y_true - y_pred) ** 2)))
    r, _  = stats.spearmanr(y_true, y_pred)
    return {"RMSE": rmse, "SpearmanR": float(r)}


def direction_and_auroc(pairs_df, oof_df):
    """Compute direction accuracy + AUROC from averaged OOF predictions."""
    avg = oof_df.groupby("row_id")["y_pred"].mean()
    pred_map = avg.to_dict()

    strict, labels, scores = [], [], []
    for _, row in pairs_df.iterrows():
        pA = pred_map.get(row["compound_A"], np.nan)
        pB = pred_map.get(row["compound_B"], np.nan)
        if np.isnan(pA) or np.isnan(pB):
            continue
        true_dir = np.sign(row["pact_A"] - row["pact_B"])
        pred_dir = np.sign(pA - pB)
        strict.append(1.0 if pred_dir == true_dir else 0.0)
        labels.append(1 if row["pact_A"] > row["pact_B"] else 0)
        scores.append(pA - pB)

    direction = float(np.mean(strict)) if strict else np.nan
    try:
        auroc = float(roc_auc_score(labels, scores))
    except Exception:
        auroc = np.nan
    return direction, auroc


# ─────────────────────────────────────────────────────────────────────────────
# CROSS-VALIDATION RUNNER
# ─────────────────────────────────────────────────────────────────────────────
def run_cv(
    name: str,
    X: np.ndarray,
    comp_df: pd.DataFrame,
    folds_df: pd.DataFrame,
    n_jobs: int,
    ckpt_dir: str,
    log: logging.Logger,
) -> pd.DataFrame:
    """Run GroupKFold-5 × 3 seeds for a single model+feature config."""
    all_oof = []

    for seed in SEEDS:
        seed_folds = folds_df[folds_df["seed"] == seed]
        np.random.seed(seed)
        models = get_model_zoo(n_jobs, seed)

        # Pick the model for this run by name
        model_name = name.split("__")[0]   # e.g. "ridge__top500" → "ridge"
        model = models.get(model_name)
        if model is None:
            log.warning(f"Model '{model_name}' not found in zoo; skipping")
            return pd.DataFrame()

        for fold_id in range(N_FOLDS):
            ckpt = os.path.join(ckpt_dir, f"se_{name}_s{seed}_f{fold_id}.pkl")
            if os.path.exists(ckpt):
                cached = joblib.load(ckpt)
                all_oof.append(cached["oof_df"])
                log.info(f"  [{name}] s={seed} f={fold_id} — ckpt")
                continue

            t0 = time.time()
            test_fams  = set(seed_folds[seed_folds["fold"] == fold_id]["family_id"])
            train_fams = set(seed_folds[seed_folds["fold"] != fold_id]["family_id"])

            te_mask = comp_df["family_id"].isin(test_fams)
            tr_mask = comp_df["family_id"].isin(train_fams)

            X_tr_raw, X_te_raw = X[tr_mask.values], X[te_mask.values]
            y_tr = comp_df.loc[tr_mask, "pact"].values
            y_te = comp_df.loc[te_mask, "pact"].values

            X_tr, X_te, _, _ = preprocess(X_tr_raw, X_te_raw, var_threshold=0.001)

            n_val = max(10, int(0.1 * len(y_tr)))
            X_tr_fit, X_val = X_tr[:-n_val], X_tr[-n_val:]
            y_tr_fit, y_val = y_tr[:-n_val], y_tr[-n_val:]

            import copy
            m = copy.deepcopy(model)
            m = fit_model(model_name, m, X_tr_fit, y_tr_fit, X_val, y_val)
            y_pred = m.predict(X_te)

            m_scores = compute_metrics(y_te, y_pred)
            log.info(
                f"  [{name}] s={seed} f={fold_id} | "
                f"RMSE={m_scores['RMSE']:.4f} ρ={m_scores['SpearmanR']:.4f} "
                f"n_feat={X_tr.shape[1]} | {time.time()-t0:.0f}s"
            )

            oof_df = pd.DataFrame({
                "run_name": name, "seed": seed, "fold": fold_id,
                "row_id":   comp_df.loc[te_mask, "cid"].values,
                "family_id":comp_df.loc[te_mask, "family_id"].values,
                "y_true":   y_te, "y_pred": y_pred,
            })
            all_oof.append(oof_df)
            joblib.dump({"oof_df": oof_df}, ckpt)

    return pd.concat(all_oof, ignore_index=True) if all_oof else pd.DataFrame()


# ─────────────────────────────────────────────────────────────────────────────
# STEP 1+2: BENCHMARK — find best model × feature count for PyDescC
# ─────────────────────────────────────────────────────────────────────────────
def run_benchmark(args, data, log):
    """Benchmark each model × top-N feature subset. Returns leaderboard DataFrame."""
    disc_path  = os.path.join(args.data_dir, "tanimoto_results",
                              "pydescc_discriminating_descriptors.csv")
    folds_df   = data["folds_df"]
    comp_df    = data["comp_df"]
    cids_f9    = data["cids_f9"]
    X_f9_full  = data["X_f9_full"]    # 1735 × 46528 (raw, before alignment)
    names_f9   = data["names_f9"]
    pairs_nt   = data["pairs_non_tied"]
    ckpt_dir   = str(Path(args.data_dir).parent / "checkpoints" / "benchmark")
    Path(ckpt_dir).mkdir(parents=True, exist_ok=True)

    # Algorithms to test on PyDescC
    model_names = ["ridge", "elasticnet", "bayesian_ridge", "random_forest", "lgbm"]
    # For speed: test on top-500 and top-2000 first; refine after
    top_ns = args.top_ns

    rows = []
    for top_n in top_ns:
        log.info(f"\n{'='*60}")
        log.info(f"Selecting top-{top_n} discriminating PyDescC features")

        X_sel, names_sel = select_discriminating_features(
            X_f9_full, names_f9, disc_path, top_n, log)

        # Align to comp_df
        cid_map = {c: i for i, c in enumerate(cids_f9)}
        mask = comp_df["cid"].isin(cid_map)
        comp_m = comp_df[mask].copy().reset_index(drop=True)
        idx    = [cid_map[c] for c in comp_m["cid"]]
        X_aligned = X_sel[idx]

        for model_name in model_names:
            run_name = f"{model_name}__top{top_n}"
            log.info(f"\n--- {run_name} ---")

            oof = run_cv(
                name=run_name, X=X_aligned, comp_df=comp_m,
                folds_df=folds_df, n_jobs=args.n_jobs,
                ckpt_dir=ckpt_dir, log=log,
            )
            if oof.empty:
                continue

            per_fold = [compute_metrics(g["y_true"].values, g["y_pred"].values)
                        for (s, f), g in oof.groupby(["seed", "fold"])]
            rmse_m  = float(np.mean([m["RMSE"]      for m in per_fold]))
            rmse_s  = float(np.std( [m["RMSE"]      for m in per_fold]))
            rho_m   = float(np.mean([m["SpearmanR"] for m in per_fold]))
            dir_acc, auroc = direction_and_auroc(pairs_nt, oof)

            row = {"run_name": run_name, "model": model_name, "top_n": top_n,
                   "RMSE_mean": rmse_m, "RMSE_std": rmse_s,
                   "SpearmanR_mean": rho_m, "Direction": dir_acc, "AUROC": auroc}
            rows.append(row)
            log.info(f"  RMSE={rmse_m:.4f} ρ={rho_m:.4f} Dir={dir_acc:.4f} AUROC={auroc:.4f}")

    lb = pd.DataFrame(rows).sort_values("Direction", ascending=False)
    out = str(Path(args.data_dir).parent / "results" / "benchmark_pydesc_features.csv")
    lb.to_csv(out, index=False)
    log.info(f"\nBenchmark leaderboard saved → {out}")

    log.info("\n" + "="*65)
    log.info(f"{'Run':<30} {'RMSE':>8} {'ρ':>8} {'Dir%':>8} {'AUROC':>8}")
    log.info("-" * 65)
    for _, r in lb.iterrows():
        log.info(f"{r['run_name']:<30} {r['RMSE_mean']:>8.4f} {r['SpearmanR_mean']:>8.4f} "
                 f"{r['Direction']*100:>7.2f}% {r['AUROC']:>8.4f}")

    best_row = lb.iloc[0]
    log.info(f"\n>>> BEST for PyDescC: model={best_row['model']}, top_n={int(best_row['top_n'])}")
    log.info(f">>> Direction={best_row['Direction']:.4f}, AUROC={best_row['AUROC']:.4f}")
    return lb


# ─────────────────────────────────────────────────────────────────────────────
# STEP 3: FINAL ENSEMBLE — F1(LightGBM) + best PyDescC model
# ─────────────────────────────────────────────────────────────────────────────
def run_final_ensemble(args, data, best_n: int, best_model_name: str, log):
    """
    Ensemble:
      Base 1: LightGBM on F1 chiral fingerprints (8,192 bits)
      Base 2: Best PyDescC model on top-N discriminating features
      Meta:   Ridge stacking on OOF predictions
    """
    import copy

    log.info("\n" + "="*60)
    log.info(f"FINAL ENSEMBLE: F1-LightGBM + {best_model_name}(top{best_n})")
    log.info("="*60)

    disc_path = os.path.join(args.data_dir, "tanimoto_results",
                             "pydescc_discriminating_descriptors.csv")
    folds_df  = data["folds_df"]
    comp_df   = data["comp_df"]
    pairs_nt  = data["pairs_non_tied"]
    ckpt_dir  = str(Path(args.data_dir).parent / "checkpoints" / "ensemble")
    Path(ckpt_dir).mkdir(parents=True, exist_ok=True)

    # ── Prepare F1 matrix ──────────────────────────────────────────────────
    cids_f1, X_f1_raw, _ = data["f1"]
    cid_to_f1 = {c: i for i, c in enumerate(cids_f1)}

    # ── Prepare PyDescC selected features ──────────────────────────────────
    X_sel, names_sel = select_discriminating_features(
        data["X_f9_full"], data["names_f9"], disc_path, best_n, log)
    cid_to_f9_raw = {c: i for i, c in enumerate(data["cids_f9"])}

    # ── Align comp_df to compounds having BOTH F1 and F9 ──────────────────
    mask = comp_df["cid"].apply(lambda c: c in cid_to_f1 and c in cid_to_f9_raw)
    comp_both = comp_df[mask].copy().reset_index(drop=True)
    log.info(f"  Compounds with both F1 and F9: {len(comp_both)}")

    idx_f1     = [cid_to_f1[c]     for c in comp_both["cid"]]
    idx_f9_raw = [cid_to_f9_raw[c] for c in comp_both["cid"]]
    X_f1  = X_f1_raw[idx_f1].astype(np.float32)
    X_f9s = X_sel[idx_f9_raw].astype(np.float32)

    # OOF meta-feature matrix: N × 2  (lgbm_f1_pred, pydesc_pred)
    meta_oof = np.full((len(comp_both), 2), np.nan, dtype=np.float64)

    all_individual_oof = {
        "F1_LGBM": [],
        f"F9_{best_model_name}_top{best_n}": [],
    }

    try:
        import lightgbm as lgb
        HAS_LGB = True
    except ImportError:
        HAS_LGB = False

    for seed in SEEDS:
        seed_folds = folds_df[folds_df["seed"] == seed]
        np.random.seed(seed)
        pydesc_models = get_model_zoo(args.n_jobs, seed)
        pydesc_model  = pydesc_models.get(best_model_name)

        for fold_id in range(N_FOLDS):
            ckpt = os.path.join(ckpt_dir, f"ens_s{seed}_f{fold_id}.pkl")
            if os.path.exists(ckpt):
                cached = joblib.load(ckpt)
                test_idx = cached["test_idx"]
                meta_oof[test_idx, 0] = cached["pred_f1"]
                meta_oof[test_idx, 1] = cached["pred_f9"]
                all_individual_oof["F1_LGBM"].append(cached["oof_f1"])
                all_individual_oof[f"F9_{best_model_name}_top{best_n}"].append(cached["oof_f9"])
                log.info(f"  [Ensemble] s={seed} f={fold_id} — ckpt")
                continue

            t0 = time.time()
            test_fams  = set(seed_folds[seed_folds["fold"] == fold_id]["family_id"])
            train_fams = set(seed_folds[seed_folds["fold"] != fold_id]["family_id"])

            te_mask = comp_both["family_id"].isin(test_fams)
            tr_mask = comp_both["family_id"].isin(train_fams)
            test_idx = np.where(te_mask.values)[0]

            y_tr = comp_both.loc[tr_mask, "pact"].values
            y_te = comp_both.loc[te_mask, "pact"].values

            # ── Base 1: LightGBM on F1 ──────────────────────────────────
            X_f1_tr, X_f1_te, vt1, sc1 = preprocess(
                X_f1[tr_mask.values], X_f1[te_mask.values], var_threshold=0.0)
            n_val = max(10, int(0.1 * len(y_tr)))

            if HAS_LGB:
                lgbm_f1 = lgb.LGBMRegressor(
                    n_estimators=2000, learning_rate=0.03, num_leaves=63,
                    colsample_bytree=0.4, subsample=0.8,
                    reg_alpha=0.1, reg_lambda=1.0,
                    n_jobs=args.n_jobs, random_state=seed, verbose=-1)
                try:
                    lgbm_f1.fit(
                        X_f1_tr[:-n_val], y_tr[:-n_val],
                        eval_set=[(X_f1_tr[-n_val:], y_tr[-n_val:])],
                        callbacks=[lgb.early_stopping(100, verbose=False),
                                   lgb.log_evaluation(0)])
                except Exception:
                    lgbm_f1.set_params(n_estimators=500)
                    lgbm_f1.fit(X_f1_tr, y_tr)
                pred_f1 = lgbm_f1.predict(X_f1_te)
            else:
                # Fallback to Ridge if LightGBM unavailable
                ridge = Ridge(alpha=1.0)
                ridge.fit(X_f1_tr, y_tr)
                pred_f1 = ridge.predict(X_f1_te)

            m1 = compute_metrics(y_te, pred_f1)
            log.info(f"  [F1-LGBM] s={seed} f={fold_id} "
                     f"RMSE={m1['RMSE']:.4f} ρ={m1['SpearmanR']:.4f}")

            # ── Base 2: Best PyDescC model on top-N features ─────────────
            X_f9_tr, X_f9_te, vt2, sc2 = preprocess(
                X_f9s[tr_mask.values], X_f9s[te_mask.values], var_threshold=0.001)

            m_f9 = copy.deepcopy(pydesc_model)
            m_f9 = fit_model(best_model_name, m_f9,
                             X_f9_tr[:-n_val], y_tr[:-n_val],
                             X_f9_tr[-n_val:], y_tr[-n_val:])
            pred_f9 = m_f9.predict(X_f9_te)

            m2 = compute_metrics(y_te, pred_f9)
            log.info(f"  [F9-{best_model_name}] s={seed} f={fold_id} "
                     f"RMSE={m2['RMSE']:.4f} ρ={m2['SpearmanR']:.4f} "
                     f"n_feat={X_f9_tr.shape[1]}")

            # Store meta-features
            meta_oof[test_idx, 0] = pred_f1
            meta_oof[test_idx, 1] = pred_f9

            comp_te = comp_both[te_mask]
            oof_f1 = pd.DataFrame({"run_name": "F1_LGBM", "seed": seed, "fold": fold_id,
                                   "row_id": comp_te["cid"].values,
                                   "family_id": comp_te["family_id"].values,
                                   "y_true": y_te, "y_pred": pred_f1})
            oof_f9 = pd.DataFrame({"run_name": f"F9_{best_model_name}_top{best_n}",
                                   "seed": seed, "fold": fold_id,
                                   "row_id": comp_te["cid"].values,
                                   "family_id": comp_te["family_id"].values,
                                   "y_true": y_te, "y_pred": pred_f9})
            all_individual_oof["F1_LGBM"].append(oof_f1)
            all_individual_oof[f"F9_{best_model_name}_top{best_n}"].append(oof_f9)

            joblib.dump({"test_idx": test_idx, "pred_f1": pred_f1, "pred_f9": pred_f9,
                         "oof_f1": oof_f1, "oof_f9": oof_f9}, ckpt)
            log.info(f"  [Ensemble fold] done in {time.time()-t0:.0f}s")

    # ── Meta-learner: Ridge on [pred_f1, pred_f9] ──────────────────────────
    valid = ~np.isnan(meta_oof[:, 0])
    y_all = comp_both.loc[valid, "pact"].values
    meta_model = Ridge(alpha=1.0)
    meta_model.fit(meta_oof[valid], y_all)
    y_stacked = meta_model.predict(meta_oof[valid])

    log.info(f"\n  Meta-learner weights: F1={meta_model.coef_[0]:.3f}, "
             f"F9={meta_model.coef_[1]:.3f}, bias={meta_model.intercept_:.3f}")

    stacked_oof = pd.DataFrame({
        "run_name": "ENSEMBLE_F1_F9",
        "seed": -1, "fold": -1,
        "row_id":    comp_both.loc[valid, "cid"].values,
        "family_id": comp_both.loc[valid, "family_id"].values,
        "y_true":    y_all,
        "y_pred":    y_stacked,
    })

    # ── Evaluate all: individual bases + ensemble ───────────────────────────
    log.info("\n" + "="*65)
    log.info("ENSEMBLE RESULTS vs BASELINE")
    log.info("="*65)
    log.info(f"{'Model':<35} {'RMSE':>8} {'ρ':>8} {'Dir%':>8} {'AUROC':>8}")
    log.info("-"*65)

    all_results = []
    for run_name, oof_list in all_individual_oof.items():
        if not oof_list:
            continue
        oof = pd.concat(oof_list, ignore_index=True)
        pf  = [compute_metrics(g["y_true"].values, g["y_pred"].values)
               for (s, f), g in oof.groupby(["seed", "fold"])]
        rmse_m = float(np.mean([m["RMSE"] for m in pf]))
        rho_m  = float(np.mean([m["SpearmanR"] for m in pf]))
        dir_acc, auroc = direction_and_auroc(pairs_nt, oof)
        log.info(f"{run_name:<35} {rmse_m:>8.4f} {rho_m:>8.4f} "
                 f"{dir_acc*100:>7.2f}% {auroc:>8.4f}")
        all_results.append({"run_name": run_name, "RMSE_mean": rmse_m,
                            "SpearmanR_mean": rho_m, "Direction": dir_acc, "AUROC": auroc})

    # Ensemble itself
    stack_metrics = compute_metrics(stacked_oof["y_true"].values, stacked_oof["y_pred"].values)
    dir_ens, auroc_ens = direction_and_auroc(pairs_nt, stacked_oof)
    log.info(f"{'ENSEMBLE_F1_F9':<35} {stack_metrics['RMSE']:>8.4f} "
             f"{stack_metrics['SpearmanR']:>8.4f} {dir_ens*100:>7.2f}% {auroc_ens:>8.4f}")
    log.info(f"{'BASELINE(F1-only)':<35} {BASELINE['RMSE']:>8.4f} {BASELINE['SpearmanR']:>8.4f} "
             f"{BASELINE['Direction_strict']*100:>7.2f}%")

    all_results.append({"run_name": "ENSEMBLE_F1_F9", "RMSE_mean": stack_metrics["RMSE"],
                        "SpearmanR_mean": stack_metrics["SpearmanR"],
                        "Direction": dir_ens, "AUROC": auroc_ens})

    # Save
    results_dir = str(Path(args.data_dir).parent / "results")
    Path(results_dir).mkdir(parents=True, exist_ok=True)

    stacked_oof.to_csv(os.path.join(results_dir, "oof_smart_ensemble.csv"), index=False)
    pd.DataFrame(all_results).to_csv(
        os.path.join(results_dir, "leaderboard_smart_ensemble.csv"), index=False)
    log.info(f"\nResults saved to {results_dir}")

    return stacked_oof, pd.DataFrame(all_results)


# ─────────────────────────────────────────────────────────────────────────────
# MAIN
# ─────────────────────────────────────────────────────────────────────────────
def main():
    args = parse_args()
    log  = setup_logging(args.data_dir)

    log.info("StereoAtlas RORγ — Smart Feature Selection + Ensemble")
    log.info(f"Step: {args.step} | data_dir: {args.data_dir}")

    # ── Load all data once ────────────────────────────────────────────────
    data_dir = args.data_dir
    log.info("Loading data …")

    cids_f9, X_f9_full, names_f9 = load_npz(
        os.path.join(data_dir, "feature_blocks", "F9_PyDescC_Full.npz"))
    f1 = load_npz(os.path.join(data_dir, "feature_blocks", "F1_rdkit_chiral_fps.npz"))

    pairs_path = os.path.join(data_dir, "cohort", "pairs_used.csv")
    comp_all   = build_compound_df(pairs_path)

    # Align F9 to comp_df
    cid_map_f9 = {c: i for i, c in enumerate(cids_f9)}
    mask_f9    = comp_all["cid"].isin(cid_map_f9)
    comp_df    = comp_all[mask_f9].copy().reset_index(drop=True)

    folds_df   = pd.read_csv(os.path.join(data_dir, "cohort", "family_folds.csv"))
    pairs_nt   = load_pairs_nontied(pairs_path)

    data = {
        "cids_f9":       cids_f9,
        "X_f9_full":     X_f9_full,   # 1735 × 46528 (raw, not aligned)
        "names_f9":      names_f9,
        "f1":            f1,
        "comp_df":       comp_df,
        "folds_df":      folds_df,
        "pairs_non_tied":pairs_nt,
    }

    log.info(f"  F9 shape: {X_f9_full.shape} | Compounds (aligned): {len(comp_df)}")
    log.info(f"  Non-tied pairs: {len(pairs_nt)}")

    best_n     = args.best_n
    best_model = args.best_model

    if args.step in ("benchmark", "all"):
        lb = run_benchmark(args, data, log)
        if best_n is None or best_model is None:
            best_row   = lb.iloc[0]
            best_n     = best_n     or int(best_row["top_n"])
            best_model = best_model or best_row["model"]
            log.info(f"\nAuto-selected: model={best_model}, top_n={best_n}")

    if args.step in ("ensemble", "all"):
        best_n     = best_n     or 1000
        best_model = best_model or "ridge"
        run_final_ensemble(args, data, best_n, best_model, log)


if __name__ == "__main__":
    main()
