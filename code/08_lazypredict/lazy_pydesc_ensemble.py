"""
lazy_pydesc_ensemble.py
=======================
StereoAtlas RORγ — LazyPredict on PyDescC features → auto-ensemble with F1

Pipeline
--------
Phase 1 : LazyPredict benchmark on top-N discriminating PyDescC features
          (mirrors original run_lazypredict.py protocol exactly)
Phase 2 : Auto-select best PyDescC model from leaderboard
Phase 3 : Build final ensemble
            Base-1  : LightGBM on F1  (8,192 chiral fingerprints)
            Base-2  : Best PyDescC model on top-N selected features
            Meta    : Ridge stacking on OOF predictions from both bases

Usage
-----
conda activate ml_ror
pip install lazypredict      # if not already installed
cd ~/ml_ror_gamma

# Phase 1 — LazyPredict benchmark (run all models on PyDescC)
python scripts/lazy_pydesc_ensemble.py --phase benchmark --top-n 1000

# Phase 2+3 — Once benchmark done, auto-select + build ensemble
python scripts/lazy_pydesc_ensemble.py --phase ensemble --top-n 1000

# Run everything end-to-end
python scripts/lazy_pydesc_ensemble.py --phase all --top-n 1000

# Run with specific top-n values to compare
python scripts/lazy_pydesc_ensemble.py --phase all --top-n 500
python scripts/lazy_pydesc_ensemble.py --phase all --top-n 2000
"""

from __future__ import annotations

import argparse
import json
import logging
import os
import copy
import sys
import time
import traceback
import warnings
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import joblib
import numpy as np
import pandas as pd
from scipy.stats import spearmanr
from sklearn.linear_model import Ridge
from sklearn.feature_selection import VarianceThreshold
from sklearn.metrics import mean_squared_error, r2_score
from sklearn.preprocessing import StandardScaler

warnings.filterwarnings("ignore")

# ─────────────────────────────────────────────────────────────────────────────
# CONSTANTS — mirrors original run_lazypredict.py
# ─────────────────────────────────────────────────────────────────────────────
SEEDS   = [42, 17, 91]
N_FOLDS = 5
EPS     = 1e-8

BASELINE = {
    "RMSE":             0.6245,
    "SpearmanR":        0.7496,
    "Direction_strict": 0.5260,
    "Direction_AD4":    0.5740,
}

# Models known to be problematic (from original LazyPredict run)
SKIP_MODELS = {
    "Lars", "LassoLarsIC", "RANSACRegressor",
    "LinearRegression", "TransformedTargetRegressor",  # catastrophic RMSE ~700
}


# ─────────────────────────────────────────────────────────────────────────────
# CLI
# ─────────────────────────────────────────────────────────────────────────────
def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description="LazyPredict on PyDescC + F1 Ensemble",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    p.add_argument("--phase",    default="all",
                   choices=["benchmark", "ensemble", "all"])
    p.add_argument("--data-dir", default=os.path.expanduser("~/ml_ror_gamma/data"))
    p.add_argument("--top-n",   type=int, default=1000,
                   help="Top-N discriminating PyDescC features to use")
    p.add_argument("--n-jobs",  type=int, default=36)
    p.add_argument("--budget",  type=int, default=300,
                   help="Per-model time budget in seconds (for LazyPredict phase)")
    p.add_argument("--workers", type=int, default=4,
                   help="Parallel workers for LazyPredict phase")
    p.add_argument("--best-model", default=None,
                   help="Force a specific model name (skips auto-selection)")
    p.add_argument("--pca-components", type=int, default=150,
                   help="PCA components after StandardScaler (0 = disable PCA). "
                        "Recommended: 100-200 for PyDescC features.")
    # Internal worker flag (used by subprocess launcher)
    p.add_argument("--_worker_model", default=None)
    return p.parse_args()


# ─────────────────────────────────────────────────────────────────────────────
# LOGGING
# ─────────────────────────────────────────────────────────────────────────────
def setup_logging(log_path: str) -> logging.Logger:
    Path(log_path).parent.mkdir(parents=True, exist_ok=True)
    fmt = "%(asctime)s [%(levelname)s] %(message)s"
    handlers = [logging.StreamHandler(sys.stdout),
                logging.FileHandler(log_path, mode="a")]
    logging.basicConfig(level=logging.INFO, format=fmt, handlers=handlers)
    return logging.getLogger("lazy_pydesc")


# ─────────────────────────────────────────────────────────────────────────────
# DATA LOADING
# ─────────────────────────────────────────────────────────────────────────────
def load_npz(path: str) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    d = np.load(path, allow_pickle=True)
    return d["cids"], d["features"].astype(np.float32), d["feature_names"]


def build_compound_df(pairs_path: str) -> pd.DataFrame:
    df = pd.read_csv(pairs_path)
    A = df[["compound_A","family_id","pact_A","ad4_score_A"]].rename(
            columns={"compound_A":"compound_id","pact_A":"pact","ad4_score_A":"ad4"})
    B = df[["compound_B","family_id","pact_B","ad4_score_B"]].rename(
            columns={"compound_B":"compound_id","pact_B":"pact","ad4_score_B":"ad4"})
    return (pd.concat([A, B], ignore_index=True)
              .drop_duplicates("compound_id")
              .reset_index(drop=True))


def select_top_features(
    X_full: np.ndarray,
    names: np.ndarray,
    disc_path: str,
    top_n: int,
) -> Tuple[np.ndarray, np.ndarray]:
    """Return top-N PyDescC features sorted by mean_abs_delta (most discriminating)."""
    disc = pd.read_csv(disc_path).sort_values("mean_abs_delta", ascending=False)
    top_set = set(disc["descriptor_name"].head(top_n).values)
    idx  = [i for i, n in enumerate(names) if n in top_set][:top_n]
    return X_full[:, idx], names[idx]


def preprocess_fold(X_tr: np.ndarray, X_te: np.ndarray,
                    var_thr: float = 0.001,
                    pca_components: int = 150,
                    ) -> Tuple[np.ndarray, np.ndarray]:
    """VarianceThreshold → StandardScaler → optional PCA, fitted on train only.

    PCA is strongly recommended for PyDescC features:
    - Removes multicollinearity (atom-type descriptors are highly correlated)
    - Fixes Ridge/linear models (default alpha assumes uncorrelated features)
    - Reduces dimension from ~900 → 100-200 meaningful components
    - Captures >95% variance in far fewer dimensions
    """
    from sklearn.decomposition import PCA

    vt = VarianceThreshold(threshold=var_thr)
    Xtr = vt.fit_transform(X_tr)
    Xte = vt.transform(X_te)

    sc = StandardScaler()
    Xtr = sc.fit_transform(Xtr)
    Xte = sc.transform(Xte)

    if pca_components > 0:
        n_comp = min(pca_components, Xtr.shape[0] - 1, Xtr.shape[1])
        pca = PCA(n_components=n_comp, random_state=42)
        Xtr = pca.fit_transform(Xtr)
        Xte = pca.transform(Xte)
        var_explained = pca.explained_variance_ratio_.cumsum()[-1]
        # uncomment to debug: print(f"PCA {n_comp} components → {var_explained:.1%} variance")

    return Xtr.astype(np.float32), Xte.astype(np.float32)


# ─────────────────────────────────────────────────────────────────────────────
# METRICS
# ─────────────────────────────────────────────────────────────────────────────
def metrics(y_true: np.ndarray, y_pred: np.ndarray) -> dict:
    rmse = float(np.sqrt(mean_squared_error(y_true, y_pred)))
    r2   = float(r2_score(y_true, y_pred))
    rho  = float(spearmanr(y_true, y_pred).statistic) if np.ptp(y_pred) > EPS else np.nan
    return {"RMSE": rmse, "R2": r2, "SpearmanR": rho}


def pair_direction(pairs_df: pd.DataFrame, oof_df: pd.DataFrame) -> dict:
    """Compute strict direction accuracy + AUROC from OOF predictions."""
    from sklearn.metrics import roc_auc_score
    lut = oof_df.groupby("compound_id")["y_pred"].mean().to_dict()

    strict, labels, scores = [], [], []
    for _, row in pairs_df.iterrows():
        pA = lut.get(row["compound_A"], np.nan)
        pB = lut.get(row["compound_B"], np.nan)
        if np.isnan(pA) or np.isnan(pB):
            continue
        true_sign = np.sign(row["pact_A"] - row["pact_B"])
        pred_sign = np.sign(pA - pB)
        if true_sign == 0:
            continue
        strict.append(1.0 if pred_sign == true_sign else 0.0)
        labels.append(1 if row["pact_A"] > row["pact_B"] else 0)
        scores.append(pA - pB)

    return {
        "Direction_strict": float(np.mean(strict)) if strict else np.nan,
        "AUROC":            float(roc_auc_score(labels, scores)) if len(set(labels)) > 1 else np.nan,
        "n_pairs":          len(strict),
    }


# ─────────────────────────────────────────────────────────────────────────────
# PHASE 1 — LazyPredict-style benchmark on PyDescC features
# ─────────────────────────────────────────────────────────────────────────────
def run_single_model(
    model_name: str,
    comp_df: pd.DataFrame,
    X_pydesc: np.ndarray,
    folds_df: pd.DataFrame,
    pairs_df: pd.DataFrame,
    run_dir: Path,
    n_jobs: int,
    pca_components: int = 150,
) -> dict:
    """Train one model with GroupKFold-5 × 3 seeds. Returns status dict."""
    try:
        from lazypredict.Supervised import LazyRegressor
    except ImportError:
        raise ImportError("pip install lazypredict")

    run_dir.mkdir(parents=True, exist_ok=True)
    status_path = run_dir / "status.json"
    if status_path.exists():
        st = json.loads(status_path.read_text())
        if st.get("state") == "complete":
            return st

    start = time.monotonic()
    completed = []
    y_all = comp_df["pact"].to_numpy()

    try:
        registry = dict(LazyRegressor()._get_estimator_list())
        if model_name not in registry:
            raise ValueError(f"Model '{model_name}' not in LazyRegressor registry")
        cls = registry[model_name]

        for seed in SEEDS:
            mapping  = folds_df[folds_df["seed"] == seed].set_index("family_id")["fold"]
            fold_ids = comp_df["family_id"].map(mapping).to_numpy()

            for fold in range(N_FOLDS):
                out_path = run_dir / f"pred_{seed}_{fold}.csv"
                if out_path.exists():
                    completed.append(pd.read_csv(out_path))
                    continue

                tr_idx = np.flatnonzero(fold_ids != fold)
                te_idx = np.flatnonzero(fold_ids == fold)

                X_tr_raw = X_pydesc[tr_idx]
                X_te_raw = X_pydesc[te_idx]
                X_tr, X_te = preprocess_fold(X_tr_raw, X_te_raw,
                                             pca_components=pca_components)
                y_tr = y_all[tr_idx]
                y_te = y_all[te_idx]

                # Build model via LazyPredict registry (gets default params)
                defaults  = cls().get_params() if hasattr(cls(), "get_params") else {}
                overrides = {}
                if "n_jobs" in defaults:
                    overrides["n_jobs"] = n_jobs
                if "random_state" in defaults:
                    overrides["random_state"] = seed

                def _make_model(**kw):
                    return cls(**{**overrides, **kw})
                _make_model.__name__   = model_name
                _make_model.__module__ = cls.__module__

                reg = LazyRegressor(
                    regressors=[_make_model],
                    verbose=0,
                    ignore_warnings=True,
                    predictions=True,
                    random_state=seed,
                    cv=None,
                )
                t0 = time.monotonic()
                scores, predictions = reg.fit(X_tr, X_te, y_tr, y_te)
                if model_name not in predictions:
                    raise RuntimeError(
                        f"LazyPredict returned no predictions for {model_name}: "
                        f"{reg.errors}"
                    )
                y_pred = predictions[model_name].to_numpy()
                assert len(y_pred) == len(te_idx)

                record = comp_df.iloc[te_idx][["compound_id","family_id"]].copy()
                record["seed"]   = seed
                record["fold"]   = fold
                record["y_true"] = y_te
                record["y_pred"] = y_pred
                record.to_csv(out_path, index=False)
                completed.append(record)

                m = metrics(y_te, y_pred)
                print(
                    f"  {model_name} s={seed} f={fold} | "
                    f"RMSE={m['RMSE']:.4f} ρ={m['SpearmanR']:.4f} | "
                    f"{len(completed)}/15 folds | {time.monotonic()-t0:.0f}s",
                    flush=True,
                )

        # Aggregate
        oof = pd.concat(completed, ignore_index=True)
        oof.to_csv(run_dir / "oof_predictions.csv", index=False)

        by_seed = []
        for seed, g in oof.groupby("seed"):
            m = metrics(g["y_true"].values, g["y_pred"].values)
            by_seed.append({"seed": seed, **m})
        pd.DataFrame(by_seed).to_csv(run_dir / "metrics_by_seed.csv", index=False)

        dir_res = pair_direction(pairs_df, oof.rename(columns={"compound_id":"compound_id"}))

        status = {
            "state":            "complete",
            "model":            model_name,
            "RMSE_mean":        float(np.mean([r["RMSE"] for r in by_seed])),
            "RMSE_std":         float(np.std( [r["RMSE"] for r in by_seed])),
            "SpearmanR_mean":   float(np.mean([r["SpearmanR"] for r in by_seed])),
            "Direction_strict": dir_res["Direction_strict"],
            "AUROC":            dir_res["AUROC"],
            "n_pairs":          dir_res["n_pairs"],
            "seconds":          time.monotonic() - start,
        }

    except Exception as e:
        status = {
            "state":     "failed",
            "model":     model_name,
            "error":     repr(e),
            "traceback": traceback.format_exc(),
            "seconds":   time.monotonic() - start,
        }
        print(f"  {model_name} FAILED: {e}", flush=True)

    (run_dir / "status.json").write_text(json.dumps(status, indent=2))
    return status


def run_benchmark(
    args: argparse.Namespace,
    comp_df: pd.DataFrame,
    X_pydesc: np.ndarray,
    folds_df: pd.DataFrame,
    pairs_df: pd.DataFrame,
    results_dir: Path,
    log: logging.Logger,
) -> pd.DataFrame:
    """Run LazyPredict on all models on PyDescC top-N features."""
    try:
        from lazypredict.Supervised import LazyRegressor
    except ImportError:
        log.error("lazypredict not installed. Run: pip install lazypredict")
        sys.exit(1)

    benchmark_dir = results_dir / f"lazy_pydesc_top{args.top_n}"
    benchmark_dir.mkdir(parents=True, exist_ok=True)

    # Get full model list from LazyPredict
    all_models = [
        name for name in dict(LazyRegressor()._get_estimator_list()).keys()
        if name not in SKIP_MODELS
    ]
    log.info(f"LazyPredict registry: {len(all_models)} models to benchmark")
    log.info(f"Feature matrix: {X_pydesc.shape} | top-{args.top_n} discriminating features")

    from concurrent.futures import ThreadPoolExecutor, as_completed

    def _run_one(model_name: str) -> dict:
        run_dir = benchmark_dir / model_name
        return run_single_model(
            model_name=model_name,
            comp_df=comp_df,
            X_pydesc=X_pydesc,
            folds_df=folds_df,
            pairs_df=pairs_df,
            run_dir=run_dir,
            n_jobs=max(1, args.n_jobs // args.workers),
            pca_components=args.pca_components,
        )

    statuses = []
    with ThreadPoolExecutor(max_workers=args.workers) as ex:
        futures = {ex.submit(_run_one, m): m for m in all_models}
        for future in as_completed(futures):
            st = future.result()
            statuses.append(st)
            if st["state"] == "complete":
                log.info(
                    f"  ✓ {st['model']:<35} RMSE={st['RMSE_mean']:.4f} "
                    f"Dir={st['Direction_strict']:.4f} AUROC={st['AUROC']:.4f}"
                )

    # Build leaderboard
    completed = [s for s in statuses if s["state"] == "complete"]
    failed    = [s for s in statuses if s["state"] != "complete"]

    if not completed:
        log.error("No models completed successfully.")
        return pd.DataFrame()

    lb = (pd.DataFrame(completed)
            .sort_values("Direction_strict", ascending=False)
            .reset_index(drop=True))
    lb.insert(0, "rank", lb.index + 1)
    lb.to_csv(benchmark_dir / "leaderboard.csv", index=False)

    if failed:
        pd.DataFrame(failed).to_csv(benchmark_dir / "failed_models.csv", index=False)

    # Print leaderboard
    log.info("\n" + "="*70)
    log.info(f"LAZYPREDICT LEADERBOARD — PyDescC top-{args.top_n} features")
    log.info("="*70)
    log.info(f"{'Rank':<5} {'Model':<35} {'RMSE':>8} {'ρ':>8} {'Dir%':>8} {'AUROC':>8}")
    log.info("-"*70)
    for _, r in lb.head(15).iterrows():
        beat = "✅" if r["Direction_strict"] > BASELINE["Direction_strict"] else ""
        log.info(
            f"  {int(r['rank']):<3} {r['model']:<35} "
            f"{r['RMSE_mean']:>8.4f} {r['SpearmanR_mean']:>8.4f} "
            f"{r['Direction_strict']*100:>7.2f}% {r['AUROC']:>8.4f} {beat}"
        )
    log.info(f"  {'BASELINE(F1-only)':<38} "
             f"{BASELINE['RMSE']:>8.4f} {BASELINE['SpearmanR']:>8.4f} "
             f"{BASELINE['Direction_strict']*100:>7.2f}%")
    log.info(f"\n  Best for PyDescC: {lb.iloc[0]['model']} "
             f"(Dir={lb.iloc[0]['Direction_strict']:.4f}, "
             f"AUROC={lb.iloc[0]['AUROC']:.4f})")
    log.info(f"  Failed: {len(failed)} models → {benchmark_dir/'failed_models.csv'}")

    return lb


# ─────────────────────────────────────────────────────────────────────────────
# PHASE 2+3 — Final Ensemble: F1-LightGBM + best PyDescC model
# ─────────────────────────────────────────────────────────────────────────────
def run_ensemble(
    best_model_name: str,
    args: argparse.Namespace,
    comp_df: pd.DataFrame,
    X_pydesc: np.ndarray,
    X_f1: np.ndarray,
    cids_f1: np.ndarray,
    folds_df: pd.DataFrame,
    pairs_df: pd.DataFrame,
    results_dir: Path,
    log: logging.Logger,
) -> pd.DataFrame:
    """
    Final ensemble:
      Base-1 : LightGBM  on F1 (8,192 chiral fingerprints)
      Base-2 : best_model on top-N discriminating PyDescC features
      Meta   : Ridge(alpha=1.0) stacking on OOF predictions
    """
    try:
        from lazypredict.Supervised import LazyRegressor
        import lightgbm as lgb
        HAS_LGB = True
    except ImportError:
        HAS_LGB = False
        log.warning("LightGBM not available. Using Ridge for Base-1.")

    log.info("\n" + "="*60)
    log.info(f"FINAL ENSEMBLE: LightGBM(F1) + {best_model_name}(PyDescC top{args.top_n})")
    log.info("="*60)

    ckpt_dir = results_dir / f"ensemble_ckpts_top{args.top_n}"
    ckpt_dir.mkdir(parents=True, exist_ok=True)

    # Align F1 to comp_df order
    cid_to_f1 = {c: i for i, c in enumerate(cids_f1)}
    mask_f1   = comp_df["compound_id"].isin(cid_to_f1)
    comp_both  = comp_df[mask_f1].copy().reset_index(drop=True)
    idx_f1     = [cid_to_f1[c] for c in comp_both["compound_id"]]
    X_f1_aligned = X_f1[idx_f1].astype(np.float32)

    # Align PyDescC to comp_both
    cid_to_f9  = {c: i for i, c in enumerate(comp_df["compound_id"])}
    idx_f9     = [cid_to_f9[c] for c in comp_both["compound_id"]]
    X_f9_aligned = X_pydesc[idx_f9].astype(np.float32)
    log.info(f"  Compounds: {len(comp_both)} | F1: {X_f1_aligned.shape[1]} | "
             f"PyDescC selected: {X_f9_aligned.shape[1]}")

    # Build best PyDescC model via LazyPredict registry
    try:
        registry = dict(LazyRegressor()._get_estimator_list())
        BestCls  = registry.get(best_model_name)
    except Exception:
        BestCls = None

    meta_oof  = np.full((len(comp_both), 2), np.nan, dtype=np.float64)
    oof_f1_all, oof_f9_all = [], []

    for seed in SEEDS:
        seed_folds = folds_df[folds_df["seed"] == seed]
        mapping    = seed_folds.set_index("family_id")["fold"]
        fold_ids   = comp_both["family_id"].map(mapping).to_numpy()

        for fold in range(N_FOLDS):
            ckpt = ckpt_dir / f"s{seed}_f{fold}.pkl"
            if ckpt.exists():
                cache = joblib.load(ckpt)
                tidx  = cache["test_idx"]
                meta_oof[tidx, 0] = cache["pred_f1"]
                meta_oof[tidx, 1] = cache["pred_f9"]
                oof_f1_all.append(cache["oof_f1"])
                oof_f9_all.append(cache["oof_f9"])
                log.info(f"  s={seed} f={fold} — loaded ckpt")
                continue

            t0 = time.monotonic()
            tr_idx = np.flatnonzero(fold_ids != fold)
            te_idx = np.flatnonzero(fold_ids == fold)
            y_tr = comp_both.iloc[tr_idx]["pact"].values
            y_te = comp_both.iloc[te_idx]["pact"].values
            n_val = max(10, int(0.1 * len(y_tr)))

            # ── Base-1: LightGBM on F1 ─────────────────────────────────────
            X_f1_tr, X_f1_te = preprocess_fold(
                X_f1_aligned[tr_idx], X_f1_aligned[te_idx],
                var_thr=0.0, pca_components=0)         # No PCA on F1 (sparse binary)

            if HAS_LGB:
                m1 = lgb.LGBMRegressor(
                    n_estimators=2000, learning_rate=0.03, num_leaves=63,
                    colsample_bytree=0.4, subsample=0.8,
                    reg_alpha=0.1, reg_lambda=1.0,
                    n_jobs=args.n_jobs, random_state=seed, verbose=-1,
                )
                try:
                    m1.fit(X_f1_tr[:-n_val], y_tr[:-n_val],
                           eval_set=[(X_f1_tr[-n_val:], y_tr[-n_val:])],
                           callbacks=[lgb.early_stopping(100, verbose=False),
                                      lgb.log_evaluation(0)])
                except Exception:
                    m1.set_params(n_estimators=500)
                    m1.fit(X_f1_tr, y_tr)
            else:
                m1 = Ridge(alpha=1.0)
                m1.fit(X_f1_tr, y_tr)

            pred_f1 = m1.predict(X_f1_te)
            sc1 = metrics(y_te, pred_f1)
            log.info(f"  [F1-LGBM]   s={seed} f={fold} RMSE={sc1['RMSE']:.4f} ρ={sc1['SpearmanR']:.4f}")

            # ── Base-2: Best PyDescC model ─────────────────────────────────
            X_f9_tr, X_f9_te = preprocess_fold(
                X_f9_aligned[tr_idx], X_f9_aligned[te_idx],
                var_thr=0.001, pca_components=args.pca_components)  # PCA on PyDescC

            if BestCls is not None:
                defaults  = BestCls().get_params() if hasattr(BestCls(), "get_params") else {}
                overrides = {}
                if "n_jobs"       in defaults: overrides["n_jobs"]       = args.n_jobs
                if "random_state" in defaults: overrides["random_state"] = seed
                m2 = BestCls(**overrides)
            else:
                m2 = Ridge(alpha=10.0)
            m2.fit(X_f9_tr, y_tr)
            pred_f9 = m2.predict(X_f9_te)
            sc2 = metrics(y_te, pred_f9)
            log.info(f"  [F9-{best_model_name:<12}] s={seed} f={fold} "
                     f"RMSE={sc2['RMSE']:.4f} ρ={sc2['SpearmanR']:.4f} "
                     f"n_feat={X_f9_tr.shape[1]}")

            meta_oof[te_idx, 0] = pred_f1
            meta_oof[te_idx, 1] = pred_f9

            comp_te = comp_both.iloc[te_idx]
            oof_f1 = pd.DataFrame({
                "model": "F1_LightGBM", "seed": seed, "fold": fold,
                "compound_id": comp_te["compound_id"].values,
                "family_id":   comp_te["family_id"].values,
                "y_true": y_te, "y_pred": pred_f1,
            })
            oof_f9 = pd.DataFrame({
                "model": f"F9_{best_model_name}_top{args.top_n}",
                "seed": seed, "fold": fold,
                "compound_id": comp_te["compound_id"].values,
                "family_id":   comp_te["family_id"].values,
                "y_true": y_te, "y_pred": pred_f9,
            })
            oof_f1_all.append(oof_f1)
            oof_f9_all.append(oof_f9)

            joblib.dump({
                "test_idx": te_idx, "pred_f1": pred_f1,
                "pred_f9":  pred_f9, "oof_f1":  oof_f1, "oof_f9": oof_f9,
            }, ckpt)
            log.info(f"    fold done in {time.monotonic()-t0:.0f}s")

    # ── Meta-learner: Ridge on [pred_f1, pred_f9] ──────────────────────────
    valid   = ~np.isnan(meta_oof[:, 0])
    y_valid = comp_both.loc[valid, "pact"].values
    meta    = Ridge(alpha=1.0)
    meta.fit(meta_oof[valid], y_valid)
    y_stacked = meta.predict(meta_oof[valid])

    log.info(f"\n  Meta-learner weights → "
             f"F1(LightGBM)={meta.coef_[0]:.4f}  "
             f"F9({best_model_name})={meta.coef_[1]:.4f}  "
             f"bias={meta.intercept_:.4f}")
    log.info("  (Larger weight = more trusted base learner)")

    stacked_oof = pd.DataFrame({
        "model":       "ENSEMBLE_F1_F9_STACKED",
        "compound_id": comp_both.loc[valid, "compound_id"].values,
        "family_id":   comp_both.loc[valid, "family_id"].values,
        "y_true":      y_valid,
        "y_pred":      y_stacked,
    })

    # ── Evaluate all three ─────────────────────────────────────────────────
    log.info("\n" + "="*65)
    log.info("FINAL RESULTS vs BASELINE")
    log.info("="*65)
    log.info(f"{'Model':<38} {'RMSE':>8} {'ρ':>8} {'Dir%':>8} {'AUROC':>8}")
    log.info("-"*65)

    all_results = []
    for label, oof_list in [
        ("F1_LightGBM",                    oof_f1_all),
        (f"F9_{best_model_name}_top{args.top_n}", oof_f9_all),
    ]:
        oof     = pd.concat(oof_list, ignore_index=True)
        per_fold = [metrics(g["y_true"].values, g["y_pred"].values)
                    for (s, f), g in oof.groupby(["seed","fold"])]
        rmse_m  = float(np.mean([m["RMSE"]      for m in per_fold]))
        rho_m   = float(np.mean([m["SpearmanR"] for m in per_fold]))
        dir_res = pair_direction(pairs_df, oof)
        beat = "✅" if dir_res["Direction_strict"] > BASELINE["Direction_strict"] else ""
        log.info(f"  {label:<38} {rmse_m:>8.4f} {rho_m:>8.4f} "
                 f"{dir_res['Direction_strict']*100:>7.2f}% "
                 f"{dir_res['AUROC']:>8.4f} {beat}")
        all_results.append({
            "model": label, "RMSE_mean": rmse_m, "SpearmanR_mean": rho_m,
            **dir_res,
        })

    # Ensemble
    ens_m    = metrics(stacked_oof["y_true"].values, stacked_oof["y_pred"].values)
    ens_dir  = pair_direction(pairs_df, stacked_oof)
    beat_ens = "✅" if ens_dir["Direction_strict"] > BASELINE["Direction_strict"] else ""
    beat_ad4 = "🏆" if ens_dir["Direction_strict"] > BASELINE["Direction_AD4"]    else ""
    log.info(f"  {'ENSEMBLE_F1_F9_STACKED':<38} {ens_m['RMSE']:>8.4f} "
             f"{ens_m['SpearmanR']:>8.4f} {ens_dir['Direction_strict']*100:>7.2f}% "
             f"{ens_dir['AUROC']:>8.4f} {beat_ens}{beat_ad4}")
    log.info(f"  {'BASELINE F1-only':<38} {BASELINE['RMSE']:>8.4f} "
             f"{BASELINE['SpearmanR']:>8.4f} {BASELINE['Direction_strict']*100:>7.2f}%")

    all_results.append({
        "model": "ENSEMBLE_F1_F9_STACKED",
        "RMSE_mean": ens_m["RMSE"], "SpearmanR_mean": ens_m["SpearmanR"],
        **ens_dir,
    })

    # Save
    stacked_oof.to_csv(results_dir / f"oof_ensemble_top{args.top_n}.csv", index=False)
    pd.DataFrame(all_results).to_csv(
        results_dir / f"leaderboard_ensemble_top{args.top_n}.csv", index=False)
    log.info(f"\nResults saved to {results_dir}")
    return pd.DataFrame(all_results)


# ─────────────────────────────────────────────────────────────────────────────
# MAIN
# ─────────────────────────────────────────────────────────────────────────────
def main() -> None:
    args = parse_args()
    data_dir    = Path(args.data_dir)
    results_dir = data_dir.parent / "results" / "lazy_pydesc"
    results_dir.mkdir(parents=True, exist_ok=True)

    log = setup_logging(str(data_dir.parent / "logs" / "lazy_pydesc_ensemble.log"))
    log.info("StereoAtlas RORγ — LazyPredict on PyDescC + Ensemble")
    log.info(f"Phase: {args.phase} | top_n: {args.top_n} | data_dir: {data_dir}")

    # ── Load all data ─────────────────────────────────────────────────────
    log.info("Loading data …")
    pairs_path = str(data_dir / "cohort" / "pairs_used.csv")
    disc_path  = str(data_dir / "tanimoto_results"  / "pydescc_discriminating_descriptors.csv")

    cids_f9, X_f9_full, names_f9 = load_npz(
        str(data_dir / "feature_blocks" / "F9_PyDescC_Full.npz"))
    cids_f1, X_f1_raw, _ = load_npz(
        str(data_dir / "feature_blocks" / "F1_rdkit_chiral_fps.npz"))

    comp_df  = build_compound_df(pairs_path)
    folds_df = pd.read_csv(str(data_dir / "cohort" / "family_folds.csv"))
    pairs_df = pd.read_csv(pairs_path)
    pairs_nt = pairs_df[pairs_df["pact_A"] != pairs_df["pact_B"]].reset_index(drop=True)

    # Select top-N discriminating PyDescC features
    log.info(f"Selecting top-{args.top_n} discriminating PyDescC features …")
    X_sel, names_sel = select_top_features(X_f9_full, names_f9, disc_path, args.top_n)

    # Align to comp_df
    cid_map = {c: i for i, c in enumerate(cids_f9)}
    mask    = comp_df["compound_id"].isin(cid_map)
    comp_aligned = comp_df[mask].copy().reset_index(drop=True)
    idx     = [cid_map[c] for c in comp_aligned["compound_id"]]
    X_pydesc = X_sel[idx]

    log.info(f"  Compounds: {len(comp_aligned)} | "
             f"PyDescC selected features: {X_pydesc.shape[1]} | "
             f"Non-tied pairs: {len(pairs_nt)}")

    best_model = args.best_model

    # ── Phase 1: LazyPredict Benchmark ───────────────────────────────────
    if args.phase in ("benchmark", "all"):
        log.info(f"\nPhase 1 — LazyPredict benchmark | top-{args.top_n} features")
        lb = run_benchmark(
            args=args,
            comp_df=comp_aligned,
            X_pydesc=X_pydesc,
            folds_df=folds_df,
            pairs_df=pairs_nt,
            results_dir=results_dir,
            log=log,
        )
        if best_model is None and not lb.empty:
            best_model = lb.iloc[0]["model"]
            log.info(f"\n>>> Auto-selected best PyDescC model: {best_model}")

    # ── Phase 2+3: Final Ensemble ────────────────────────────────────────
    if args.phase in ("ensemble", "all"):
        best_model = best_model or "Ridge"
        # Load leaderboard if not from this run
        lb_path = results_dir / f"lazy_pydesc_top{args.top_n}" / "leaderboard.csv"
        if args.phase == "ensemble" and best_model is None and lb_path.exists():
            lb = pd.read_csv(lb_path)
            best_model = lb.iloc[0]["model"]
            log.info(f"Auto-selected best model from saved leaderboard: {best_model}")

        log.info(f"\nPhase 2+3 — Building ensemble with: {best_model}")
        run_ensemble(
            best_model_name=best_model,
            args=args,
            comp_df=comp_aligned,
            X_pydesc=X_pydesc,
            X_f1=X_f1_raw,
            cids_f1=cids_f1,
            folds_df=folds_df,
            pairs_df=pairs_nt,
            results_dir=results_dir,
            log=log,
        )


if __name__ == "__main__":
    main()
