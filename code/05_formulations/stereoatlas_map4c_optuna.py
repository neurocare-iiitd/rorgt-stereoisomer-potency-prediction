"""
stereoatlas_map4c_optuna.py
============================
StereoAtlas RORγ — MAP4C feature combinations + Optuna hyperparameter tuning.

Pipeline
--------
Phase 1 — MAP4C Combination Benchmark
    Test all feature combinations involving MAP4C as pair-difference models.
    δ5:  ΔF10 (MAP4C) only
    δ6:  ΔF9  + ΔF10
    δ7:  ΔF1  + ΔF10
    δ8:  ΔF9  + ΔF10 + ΔAD4
    δ9:  ΔF1  + ΔF10 + ΔAD4
    δ10: ΔF9  + ΔF1  + ΔF10
    δ11: ΔF9  + ΔF1  + ΔF10 + ΔAD4  (everything)

Phase 2 — Optuna Hyperparameter Tuning (on best combination)
    n_trials=60, metric=AUROC_fold≥10, pruning=MedianPruner.

Phase 3 — Bootstrap CI (on final best model)
    1000 resamples, 95% CI for Direction % and AUROC fold≥10.

Usage
-----
conda activate ml_ror
cd ~/ml_ror_gamma
python scripts/stereoatlas_map4c_optuna.py --mode all --n-jobs 36 --n-trials 60
"""

from __future__ import annotations

import argparse
import json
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
from sklearn.linear_model import Ridge
from sklearn.metrics import roc_auc_score
from sklearn.preprocessing import StandardScaler

warnings.filterwarnings("ignore")

# ─────────────────────────────────────────────────────────────────────────────
SEEDS   = [42, 17, 91]
N_FOLDS = 5
EPS     = 1e-8

BASELINE = {
    "Direction_strict":  0.5260,   # F1-only
    "Direction_AD4":     0.5740,   # F1+AD4
    "Direction_best":    0.5895,   # δ3/δ4 pair-delta (current best)
    "AUROC_fold10_best": 0.7686,   # δ1_ΔF9_LGBM (highest so far)
    "AUROC_target":      0.80,     # Goal
}

# Existing pair-delta OOF results (load if available, else re-run)
EXISTING_OOF = {
    "delta_f9":  "checkpoints/pair_delta/d1_DF9_s{s}_f{f}.pkl",
    "delta_f1":  "checkpoints/pair_delta/d2_DF1_s{s}_f{f}.pkl",
}


# ─────────────────────────────────────────────────────────────────────────────
# CLI
# ─────────────────────────────────────────────────────────────────────────────
def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description="MAP4C combinations + Optuna tuning",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    p.add_argument("--mode",     default="all",
                   choices=["phase1", "phase2", "phase3", "all"])
    p.add_argument("--data-dir", default=os.path.expanduser("~/ml_ror_gamma/data"))
    p.add_argument("--n-jobs",   type=int, default=36)
    p.add_argument("--n-trials", type=int, default=60,
                   help="Optuna trials (Phase 2)")
    p.add_argument("--augment",  action="store_true", default=True)
    p.add_argument("--no-augment", dest="augment", action="store_false")
    p.add_argument("--skip-optuna", action="store_true", default=False,
                   help="Skip Phase 2 even if AUROC < target")
    return p.parse_args()


# ─────────────────────────────────────────────────────────────────────────────
# LOGGING
# ─────────────────────────────────────────────────────────────────────────────
def setup_logging(log_dir: str) -> logging.Logger:
    Path(log_dir).mkdir(parents=True, exist_ok=True)
    fmt = "%(asctime)s [%(levelname)s] %(message)s"
    logging.basicConfig(
        level=logging.INFO, format=fmt,
        handlers=[
            logging.StreamHandler(sys.stdout),
            logging.FileHandler(
                os.path.join(log_dir, "map4c_optuna.log"), mode="a"),
        ],
    )
    return logging.getLogger("map4c_optuna")


# ─────────────────────────────────────────────────────────────────────────────
# DATA LOADING
# ─────────────────────────────────────────────────────────────────────────────
def load_npz(path: str) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    d = np.load(path, allow_pickle=True)
    return d["cids"], d["features"].astype(np.float32), d["feature_names"]


def build_pair_deltas(
    pairs_path: str,
    features: dict,  # name → (cids, X)
    log: logging.Logger,
) -> Tuple[pd.DataFrame, dict]:
    """
    Build pair-level delta matrices for all feature sets.
    Returns meta_df and dict of delta matrices.
    """
    pairs = pd.read_csv(pairs_path)
    log.info(f"  pairs_used: {pairs.shape}")

    # Build cid → index maps
    cid_maps = {
        name: {c: i for i, c in enumerate(cids)}
        for name, (cids, _) in features.items()
    }

    meta_rows = []
    delta_rows = {name: [] for name in features}

    skipped = 0
    for _, row in pairs.iterrows():
        cA, cB = row["compound_A"], row["compound_B"]

        # Check all feature sets have both compounds
        ok = all(
            cA in cid_maps[name] and cB in cid_maps[name]
            for name in features
        )
        if not ok:
            skipped += 1
            continue

        for name, (cids, X) in features.items():
            iA = cid_maps[name][cA]
            iB = cid_maps[name][cB]
            delta_rows[name].append((X[iA] - X[iB]).astype(np.float32))

        meta_rows.append({
            "pair_id":    row["pair_id"],
            "family_id":  row["family_id"],
            "compound_A": cA,
            "compound_B": cB,
            "pact_A":     row["pact_A"],
            "pact_B":     row["pact_B"],
            "delta_pact": row["pact_A"] - row["pact_B"],
            "delta_ad4":  row.get("ad4_score_A", 0.0) - row.get("ad4_score_B", 0.0),
            "non_tied":   abs(row["pact_A"] - row["pact_B"]) > EPS,
        })

    meta_df = pd.DataFrame(meta_rows).reset_index(drop=True)
    delta_mats = {
        name: np.stack(delta_rows[name]).astype(np.float32)
        for name in features
    }

    log.info(f"  Built {len(meta_df)} pairs ({skipped} skipped)")
    log.info(f"  Non-tied: {meta_df['non_tied'].sum()}")
    for name, mat in delta_mats.items():
        log.info(f"  Δ{name}: {mat.shape}")

    return meta_df, delta_mats


# ─────────────────────────────────────────────────────────────────────────────
# PREPROCESSING
# ─────────────────────────────────────────────────────────────────────────────
def preprocess_delta(
    X_tr: np.ndarray, X_te: np.ndarray, var_thr: float = 1e-6,
) -> Tuple[np.ndarray, np.ndarray, int]:
    vt  = VarianceThreshold(threshold=var_thr)
    Xtr = vt.fit_transform(X_tr)
    Xte = vt.transform(X_te)
    sc  = StandardScaler()
    Xtr = sc.fit_transform(Xtr).astype(np.float32)
    Xte = sc.transform(Xte).astype(np.float32)
    return Xtr, Xte, int(Xtr.shape[1])


# ─────────────────────────────────────────────────────────────────────────────
# EVALUATION
# ─────────────────────────────────────────────────────────────────────────────
def evaluate_delta(
    meta_df: pd.DataFrame,
    pred_delta: np.ndarray,
    label: str,
    log: logging.Logger,
) -> dict:
    true_delta = meta_df["delta_pact"].values
    non_tied   = meta_df["non_tied"].values

    rmse = float(np.sqrt(np.mean((true_delta - pred_delta) ** 2)))
    rho, _ = stats.spearmanr(true_delta, pred_delta)

    nt_true = true_delta[non_tied]
    nt_pred = pred_delta[non_tied]
    correct  = np.sign(nt_pred) == np.sign(nt_true)
    tied_pred = np.abs(nt_pred) < EPS
    strict    = float(np.mean(correct))

    try:
        auroc = float(roc_auc_score((nt_true > 0).astype(int), nt_pred))
    except Exception:
        auroc = float("nan")

    log10_fold = np.abs(meta_df.loc[non_tied, "delta_pact"].values)
    labels_bin = (nt_true > 0).astype(int)

    auroc_fold2 = auroc_fold10 = float("nan")
    if (log10_fold >= np.log10(2)).sum() > 1:
        m = log10_fold >= np.log10(2)
        auroc_fold2 = float(roc_auc_score(labels_bin[m], nt_pred[m]))
    if (log10_fold >= 1.0).sum() > 1:
        m = log10_fold >= 1.0
        auroc_fold10 = float(roc_auc_score(labels_bin[m], nt_pred[m]))

    beat_base = "✅" if strict > BASELINE["Direction_strict"] else "❌"
    beat_best = "🏆" if strict > BASELINE["Direction_best"]   else ""
    above_tgt = "🎯" if auroc_fold10 >= BASELINE["AUROC_target"] else ""

    log.info(
        f"  [{label}] Dir={strict*100:.2f}% {beat_base}{beat_best} | "
        f"AUROC={auroc:.4f} fold≥2={auroc_fold2:.4f} "
        f"fold≥10={auroc_fold10:.4f} {above_tgt} | "
        f"RMSE_Δ={rmse:.4f} ρ={rho:.4f}"
    )
    return {
        "variant":             label,
        "Direction_strict":    strict,
        "AUROC_all":           auroc,
        "AUROC_fold2":         auroc_fold2,
        "AUROC_fold10":        auroc_fold10,
        "RMSE_delta":          rmse,
        "SpearmanR_delta":     float(rho),
        "n_pairs":             int(non_tied.sum()),
    }


def bootstrap_ci(
    meta_df: pd.DataFrame,
    pred_delta: np.ndarray,
    n_boot: int = 1000,
    log: Optional[logging.Logger] = None,
) -> dict:
    non_tied   = meta_df["non_tied"].values
    true_delta = meta_df.loc[non_tied, "delta_pact"].values
    nt_pred    = pred_delta[non_tied]
    log10_fold = np.abs(true_delta)
    labels_bin = (true_delta > 0).astype(int)

    dir_boots, auroc_boots, auroc10_boots = [], [], []
    rng = np.random.default_rng(42)
    idx = np.arange(len(true_delta))

    for _ in range(n_boot):
        bi = rng.choice(idx, len(idx), replace=True)
        dir_boots.append(np.mean(np.sign(nt_pred[bi]) == np.sign(true_delta[bi])))
        try:
            auroc_boots.append(float(roc_auc_score(labels_bin[bi], nt_pred[bi])))
        except Exception:
            pass
        m10 = log10_fold[bi] >= 1.0
        if m10.sum() > 1:
            try:
                auroc10_boots.append(
                    float(roc_auc_score(labels_bin[bi][m10], nt_pred[bi][m10])))
            except Exception:
                pass

    ci = {
        "Direction_lo": float(np.quantile(dir_boots, 0.025)),
        "Direction_hi": float(np.quantile(dir_boots, 0.975)),
        "AUROC_all_lo": float(np.quantile(auroc_boots, 0.025)) if auroc_boots else float("nan"),
        "AUROC_all_hi": float(np.quantile(auroc_boots, 0.975)) if auroc_boots else float("nan"),
        "AUROC10_lo":   float(np.quantile(auroc10_boots, 0.025)) if auroc10_boots else float("nan"),
        "AUROC10_hi":   float(np.quantile(auroc10_boots, 0.975)) if auroc10_boots else float("nan"),
    }
    if log:
        log.info(f"  Bootstrap CI (n={n_boot}):")
        log.info(f"    Direction: [{ci['Direction_lo']*100:.1f}%, {ci['Direction_hi']*100:.1f}%]")
        log.info(f"    AUROC fold≥10: [{ci['AUROC10_lo']:.4f}, {ci['AUROC10_hi']:.4f}]")
    return ci


# ─────────────────────────────────────────────────────────────────────────────
# MODEL
# ─────────────────────────────────────────────────────────────────────────────
def make_lgbm(seed: int, n_jobs: int, params: Optional[dict] = None):
    try:
        import lightgbm as lgb
        default = dict(
            n_estimators=2000,
            learning_rate=0.03,
            num_leaves=63,
            min_child_samples=5,
            subsample=0.8,
            colsample_bytree=0.2,
            reg_alpha=0.1,
            reg_lambda=1.0,
            n_jobs=n_jobs,
            random_state=seed,
            verbose=-1,
        )
        if params:
            default.update(params)
        return lgb.LGBMRegressor(**default)
    except ImportError:
        from sklearn.ensemble import GradientBoostingRegressor
        return GradientBoostingRegressor(n_estimators=500, learning_rate=0.05,
                                         max_depth=5, random_state=seed)


def fit_lgbm(model, X_tr, y_tr, X_val, y_val):
    try:
        import lightgbm as lgb
        model.fit(
            X_tr, y_tr,
            eval_set=[(X_val, y_val)],
            callbacks=[lgb.early_stopping(150, verbose=False),
                       lgb.log_evaluation(0)],
        )
    except Exception:
        model.set_params(n_estimators=500)
        model.fit(X_tr, y_tr)
    return model


# ─────────────────────────────────────────────────────────────────────────────
# CROSS-VALIDATION RUNNER
# ─────────────────────────────────────────────────────────────────────────────
def run_cv(
    variant: str,
    X_delta: np.ndarray,
    meta_df: pd.DataFrame,
    folds_df: pd.DataFrame,
    n_jobs: int,
    augment: bool,
    ckpt_dir: str,
    log: logging.Logger,
    lgbm_params: Optional[dict] = None,
) -> np.ndarray:
    n_pairs   = len(meta_df)
    oof_preds = np.full((n_pairs, len(SEEDS)), np.nan)

    for si, seed in enumerate(SEEDS):
        seed_folds  = folds_df[folds_df["seed"] == seed]
        fam_to_fold = seed_folds.set_index("family_id")["fold"].to_dict()
        pair_folds  = meta_df["family_id"].map(fam_to_fold).values
        fold_preds  = np.full(n_pairs, np.nan)
        np.random.seed(seed)

        for fold in range(N_FOLDS):
            ckpt = os.path.join(ckpt_dir, f"{variant}_s{seed}_f{fold}.pkl")
            if os.path.exists(ckpt):
                cache = joblib.load(ckpt)
                fold_preds[cache["te_idx"]] = cache["pred"]
                log.info(f"  [{variant}] s={seed} f={fold} — cached "
                         f"(n_feat={cache['n_feat']})")
                continue

            t0     = time.time()
            te_idx = np.where(pair_folds == fold)[0]
            tr_idx = np.where(pair_folds != fold)[0]

            X_tr_raw = X_delta[tr_idx]
            X_te_raw = X_delta[te_idx]
            y_tr     = meta_df.iloc[tr_idx]["delta_pact"].values
            y_te     = meta_df.iloc[te_idx]["delta_pact"].values

            if augment:
                X_tr_raw = np.vstack([X_tr_raw, -X_tr_raw])
                y_tr     = np.concatenate([y_tr, -y_tr])

            X_tr, X_te, n_feat = preprocess_delta(X_tr_raw, X_te_raw)

            n_val = max(5, int(0.1 * len(y_tr)))
            model = make_lgbm(seed, n_jobs, lgbm_params)
            model = fit_lgbm(model, X_tr[:-n_val], y_tr[:-n_val],
                             X_tr[-n_val:], y_tr[-n_val:])
            pred = model.predict(X_te)
            fold_preds[te_idx] = pred

            nt = meta_df.iloc[te_idx]["non_tied"].values
            dir_acc = float(np.mean(np.sign(pred[nt]) == np.sign(y_te[nt]))) if nt.sum() > 0 else float("nan")
            log.info(
                f"  [{variant}] s={seed} f={fold} | "
                f"RMSE_Δ={np.sqrt(np.mean((y_te-pred)**2)):.4f} "
                f"Dir={dir_acc*100:.1f}% n_feat={n_feat} | {time.time()-t0:.0f}s"
            )
            joblib.dump({"te_idx": te_idx, "pred": pred, "n_feat": n_feat}, ckpt)

        oof_preds[:, si] = fold_preds

    return np.nanmean(oof_preds, axis=1)


# ─────────────────────────────────────────────────────────────────────────────
# PHASE 1 — MAP4C COMBINATIONS
# ─────────────────────────────────────────────────────────────────────────────
def build_combination_matrix(
    combo: list,
    delta_mats: dict,
    meta_df: pd.DataFrame,
) -> np.ndarray:
    """Stack feature delta matrices for a given combination."""
    parts = []
    for feat in combo:
        if feat == "ad4":
            parts.append(
                meta_df["delta_ad4"].fillna(0).values.reshape(-1, 1).astype(np.float32))
        else:
            parts.append(delta_mats[feat])
    return np.hstack(parts)


COMBINATIONS = {
    "d5_DMAP4C":               ["map4c"],
    "d6_DF9_DMAP4C":           ["f9", "map4c"],
    "d7_DF1_DMAP4C":           ["f1", "map4c"],
    "d8_DF9_DMAP4C_DAD4":      ["f9", "map4c", "ad4"],
    "d9_DF1_DMAP4C_DAD4":      ["f1", "map4c", "ad4"],
    "d10_DF9_DF1_DMAP4C":      ["f9", "f1", "map4c"],
    "d11_DF9_DF1_DMAP4C_DAD4": ["f9", "f1", "map4c", "ad4"],
}


def phase1_combinations(data: dict, args, ckpt_dir: str, results_dir: str,
                         log: logging.Logger) -> List[dict]:
    log.info("\n" + "=" * 70)
    log.info("PHASE 1 — MAP4C Feature Combination Benchmark")
    log.info("=" * 70)

    Path(ckpt_dir).mkdir(parents=True, exist_ok=True)
    Path(results_dir).mkdir(parents=True, exist_ok=True)

    results = []
    all_preds = {}

    for variant, combo in COMBINATIONS.items():
        log.info(f"\n  → {variant}  features: {'+'.join(combo)}")
        X = build_combination_matrix(combo, data["delta_mats"], data["meta_df"])
        log.info(f"    input shape: {X.shape}")

        pred = run_cv(
            variant=variant,
            X_delta=X,
            meta_df=data["meta_df"],
            folds_df=data["folds_df"],
            n_jobs=args.n_jobs,
            augment=args.augment,
            ckpt_dir=ckpt_dir,
            log=log,
        )
        res = evaluate_delta(data["meta_df"], pred, variant, log)
        results.append(res)
        all_preds[variant] = pred

    # Leaderboard
    lb = pd.DataFrame(results).sort_values("AUROC_fold10", ascending=False)
    lb.to_csv(os.path.join(results_dir, "leaderboard_map4c_phase1.csv"), index=False)

    log.info("\n" + "=" * 70)
    log.info("PHASE 1 LEADERBOARD (sorted by AUROC fold≥10)")
    log.info("=" * 70)
    log.info(f"  {'Variant':<35} {'Dir%':>7} {'AUROC≥10':>10} {'Beat?':>8}")
    log.info("  " + "-" * 65)
    for _, row in lb.iterrows():
        beat = "🏆" if row["AUROC_fold10"] > BASELINE["AUROC_fold10_best"] else \
               "✅" if row["AUROC_fold10"] > 0.74 else ""
        tgt  = "🎯" if row["AUROC_fold10"] >= BASELINE["AUROC_target"] else ""
        log.info(
            f"  {row['variant']:<35} "
            f"{row['Direction_strict']*100:>6.2f}% "
            f"{row['AUROC_fold10']:>10.4f} {beat}{tgt}"
        )
    log.info(f"  {'BASELINE δ1_ΔF9 (best AUROC)':35} "
             f"{'56.28%':>7} {'0.7686':>10}")
    log.info(f"  {'BASELINE δ4 (best Direction)':35} "
             f"{'58.95%':>7} {'0.7668':>10}")

    return results, all_preds, lb


# ─────────────────────────────────────────────────────────────────────────────
# PHASE 2 — OPTUNA TUNING
# ─────────────────────────────────────────────────────────────────────────────
def phase2_optuna(
    best_variant: str,
    best_combo: list,
    data: dict,
    args,
    ckpt_dir: str,
    results_dir: str,
    log: logging.Logger,
) -> Tuple[dict, np.ndarray]:
    try:
        import optuna
        optuna.logging.set_verbosity(optuna.logging.WARNING)
    except ImportError:
        log.error("optuna not installed: pip install optuna")
        sys.exit(1)

    log.info("\n" + "=" * 70)
    log.info(f"PHASE 2 — Optuna Tuning on: {best_variant}")
    log.info(f"  n_trials={args.n_trials} | metric=AUROC fold≥10")
    log.info("=" * 70)

    X_base = build_combination_matrix(best_combo, data["delta_mats"], data["meta_df"])
    meta_df  = data["meta_df"]
    folds_df = data["folds_df"]
    non_tied = meta_df["non_tied"].values
    log10_fold = np.abs(meta_df.loc[non_tied, "delta_pact"].values)
    labels_bin = (meta_df.loc[non_tied, "delta_pact"].values > 0).astype(int)

    def objective(trial):
        params = {
            "num_leaves":         trial.suggest_int("num_leaves", 31, 255),
            "min_child_samples":  trial.suggest_int("min_child_samples", 3, 30),
            "learning_rate":      trial.suggest_float("learning_rate", 0.01, 0.10, log=True),
            "colsample_bytree":   trial.suggest_float("colsample_bytree", 0.1, 0.5),
            "subsample":          trial.suggest_float("subsample", 0.6, 1.0),
            "reg_alpha":          trial.suggest_float("reg_alpha", 0.0, 2.0),
            "reg_lambda":         trial.suggest_float("reg_lambda", 0.5, 5.0),
            "n_estimators":       trial.suggest_int("n_estimators", 1000, 4000, step=500),
        }

        # Use seed=42 only, fold 0-4 for speed during tuning
        seed = 42
        seed_folds  = folds_df[folds_df["seed"] == seed]
        fam_to_fold = seed_folds.set_index("family_id")["fold"].to_dict()
        pair_folds  = meta_df["family_id"].map(fam_to_fold).values

        fold_preds = np.full(len(meta_df), np.nan)
        for fold in range(N_FOLDS):
            te_idx   = np.where(pair_folds == fold)[0]
            tr_idx   = np.where(pair_folds != fold)[0]
            X_tr_raw = X_base[tr_idx]
            X_te_raw = X_base[te_idx]
            y_tr     = meta_df.iloc[tr_idx]["delta_pact"].values
            y_te     = meta_df.iloc[te_idx]["delta_pact"].values

            if args.augment:
                X_tr_raw = np.vstack([X_tr_raw, -X_tr_raw])
                y_tr     = np.concatenate([y_tr, -y_tr])

            X_tr, X_te, _ = preprocess_delta(X_tr_raw, X_te_raw)
            n_val = max(5, int(0.1 * len(y_tr)))

            model = make_lgbm(seed, args.n_jobs, params)
            model = fit_lgbm(model, X_tr[:-n_val], y_tr[:-n_val],
                             X_tr[-n_val:], y_tr[-n_val:])
            fold_preds[te_idx] = model.predict(X_te)

            # Pruning check at fold 2
            if fold == 2:
                nt_so_far = non_tied & ~np.isnan(fold_preds)
                if nt_so_far.sum() > 30:
                    nt_pred = fold_preds[nt_so_far]
                    nt_true_b = (meta_df.loc[nt_so_far, "delta_pact"].values > 0).astype(int)
                    interim = float(roc_auc_score(nt_true_b, nt_pred))
                    trial.report(interim, fold)
                    if trial.should_prune():
                        raise optuna.TrialPruned()

        nt_pred    = fold_preds[non_tied]
        m10        = log10_fold >= 1.0
        if m10.sum() < 5:
            return 0.5
        return float(roc_auc_score(labels_bin[m10], nt_pred[m10]))

    # Run study
    study = optuna.create_study(
        direction="maximize",
        pruner=optuna.pruners.MedianPruner(n_startup_trials=10, n_warmup_steps=2),
        sampler=optuna.samplers.TPESampler(seed=42),
    )
    log.info(f"  Starting Optuna study: {args.n_trials} trials …")
    t0 = time.time()
    study.optimize(objective, n_trials=args.n_trials, show_progress_bar=False)
    log.info(f"  Done in {(time.time()-t0)/60:.1f} min")
    log.info(f"  Best AUROC fold≥10 (seed=42 only): {study.best_value:.4f}")
    log.info(f"  Best params: {study.best_params}")

    # Save study and best params
    Path(results_dir).mkdir(parents=True, exist_ok=True)
    best_params = study.best_params
    with open(os.path.join(results_dir, "best_params.json"), "w") as f:
        json.dump({"variant": best_variant, "params": best_params,
                   "optuna_best_auroc_seed42": study.best_value}, f, indent=2)
    joblib.dump(study, os.path.join(results_dir, "optuna_study.pkl"))

    # Full 15-fold evaluation with best params
    log.info(f"\n  Running full 15-fold CV with best params …")
    ckpt_tuned = os.path.join(ckpt_dir, "tuned")
    Path(ckpt_tuned).mkdir(parents=True, exist_ok=True)
    pred_tuned = run_cv(
        variant=f"{best_variant}_tuned",
        X_delta=X_base,
        meta_df=meta_df,
        folds_df=folds_df,
        n_jobs=args.n_jobs,
        augment=args.augment,
        ckpt_dir=ckpt_tuned,
        log=log,
        lgbm_params=best_params,
    )
    res_tuned = evaluate_delta(meta_df, pred_tuned, f"{best_variant}_optuna", log)
    return res_tuned, pred_tuned, best_params


# ─────────────────────────────────────────────────────────────────────────────
# PHASE 3 — BOOTSTRAP CI
# ─────────────────────────────────────────────────────────────────────────────
def phase3_bootstrap(
    meta_df: pd.DataFrame,
    best_pred: np.ndarray,
    best_label: str,
    results_dir: str,
    log: logging.Logger,
) -> dict:
    log.info("\n" + "=" * 70)
    log.info(f"PHASE 3 — Bootstrap CI (n=1000) for: {best_label}")
    log.info("=" * 70)

    ci = bootstrap_ci(meta_df, best_pred, n_boot=1000, log=log)

    # Save
    ci["variant"] = best_label
    with open(os.path.join(results_dir, "bootstrap_ci.json"), "w") as f:
        json.dump(ci, f, indent=2)

    return ci


# ─────────────────────────────────────────────────────────────────────────────
# FINAL REPORT
# ─────────────────────────────────────────────────────────────────────────────
def write_final_report(
    phase1_results: list,
    optuna_result: Optional[dict],
    ci: Optional[dict],
    best_label: str,
    results_dir: str,
    log: logging.Logger,
) -> None:
    all_results = phase1_results.copy()
    if optuna_result:
        all_results.append(optuna_result)

    lb = pd.DataFrame(all_results).sort_values("AUROC_fold10", ascending=False)
    lb.to_csv(os.path.join(results_dir, "leaderboard_final.csv"), index=False)

    lines = [
        "# StereoAtlas RORγ — MAP4C + Optuna Final Results",
        f"\n_Generated: {pd.Timestamp.now().isoformat()}_",
        "\n## Phase 1 — MAP4C Combinations\n",
        "| Variant | Direction % | AUROC all | AUROC fold≥10 | New Best? |",
        "|---|---|---|---|---|",
    ]
    for _, row in lb.iterrows():
        beat = "🏆" if row["AUROC_fold10"] > BASELINE["AUROC_fold10_best"] else ""
        tgt  = "🎯" if row["AUROC_fold10"] >= BASELINE["AUROC_target"] else ""
        lines.append(
            f"| {row['variant']} "
            f"| {row['Direction_strict']*100:.2f}% "
            f"| {row['AUROC_all']:.4f} "
            f"| {row['AUROC_fold10']:.4f} {beat}{tgt} |"
        )

    lines += [
        f"| **BASELINE δ1_ΔF9** | 56.28% | — | 0.7686 | — |",
        f"| **BASELINE δ4_Ensemble** | 58.95% | — | 0.7668 | — |",
        f"| **BASELINE F1-only** | 52.60% | — | ~0.65 | — |",
    ]

    if optuna_result:
        lines += [
            "\n## Phase 2 — Optuna Tuned Result\n",
            f"| {optuna_result['variant']} | {optuna_result['Direction_strict']*100:.2f}% "
            f"| {optuna_result['AUROC_all']:.4f} | {optuna_result['AUROC_fold10']:.4f} |",
        ]

    if ci:
        lines += [
            "\n## Phase 3 — Bootstrap CI (1000 resamples)\n",
            f"**Model: {ci['variant']}**",
            f"- Direction: {(ci['Direction_lo'])*100:.1f}% – {(ci['Direction_hi'])*100:.1f}% (95% CI)",
            f"- AUROC fold≥10: {ci['AUROC10_lo']:.4f} – {ci['AUROC10_hi']:.4f} (95% CI)",
        ]

    target_hit = any(r.get("AUROC_fold10", 0) >= BASELINE["AUROC_target"]
                     for r in all_results)
    lines += [
        f"\n## Goal: AUROC fold≥10 ≥ 0.80",
        f"**{'🎯 TARGET ACHIEVED' if target_hit else '📊 Not yet — see next steps'}**",
        "\n---",
        "*Validation: GroupKFold-5 × seeds [42,17,91] | 972 non-tied pairs | Aug: reversed pairs*",
        "*Author: Arul Murugan (M.Tech) | StereoAtlas RORγ*",
    ]

    with open(os.path.join(results_dir, "RESULTS_map4c_optuna.md"), "w") as f:
        f.write("\n".join(lines))
    log.info(f"Report saved → {results_dir}/RESULTS_map4c_optuna.md")


# ─────────────────────────────────────────────────────────────────────────────
# MAIN
# ─────────────────────────────────────────────────────────────────────────────
def main() -> None:
    args     = parse_args()
    data_dir = Path(args.data_dir)
    proj_dir = data_dir.parent

    results_dir_p1  = str(proj_dir / "results" / "map4c_combinations")
    results_dir_opt = str(proj_dir / "results" / "optuna_tuning")
    ckpt_dir        = str(proj_dir / "checkpoints" / "map4c_delta")
    log_dir         = str(proj_dir / "logs")

    log = setup_logging(log_dir)
    log.info("=" * 70)
    log.info("StereoAtlas RORγ — MAP4C Combinations + Optuna Tuning")
    log.info(f"Mode: {args.mode} | n_jobs: {args.n_jobs} | n_trials: {args.n_trials}")
    log.info("=" * 70)

    # ── Load all feature matrices ────────────────────────────────────────────
    log.info("\nLoading feature matrices …")
    cids_f9,    X_f9,    _ = load_npz(str(data_dir / "feature_blocks" / "F9_PyDescC_Full.npz"))
    cids_f1,    X_f1,    _ = load_npz(str(data_dir / "feature_blocks" / "F1_rdkit_chiral_fps.npz"))
    map4c_path = data_dir / "feature_blocks" / "F10_MAP4C.npz"
    if not map4c_path.exists():
        log.error(f"F10_MAP4C.npz not found at {map4c_path}")
        log.error("Run compute_map4c.py first!")
        sys.exit(1)
    cids_m4,    X_m4,    _ = load_npz(str(map4c_path))
    log.info(f"  F9  : {X_f9.shape}")
    log.info(f"  F1  : {X_f1.shape}")
    log.info(f"  MAP4C: {X_m4.shape}")

    folds_df = pd.read_csv(str(data_dir / "cohort" / "family_folds.csv"))

    # ── Build pair delta matrices ────────────────────────────────────────────
    log.info("\nBuilding pair-difference matrices …")
    features = {
        "f9":    (cids_f9, X_f9),
        "f1":    (cids_f1, X_f1),
        "map4c": (cids_m4, X_m4),
    }
    meta_df, delta_mats = build_pair_deltas(
        pairs_path=str(data_dir / "cohort" / "pairs_used.csv"),
        features=features,
        log=log,
    )

    data = {
        "meta_df":    meta_df,
        "delta_mats": delta_mats,
        "folds_df":   folds_df,
    }

    # ── Phase 1 ─────────────────────────────────────────────────────────────
    phase1_results, all_preds, lb_p1 = None, None, None
    if args.mode in ["phase1", "all"]:
        phase1_results, all_preds, lb_p1 = phase1_combinations(
            data, args, ckpt_dir, results_dir_p1, log)

    # ── Phase 2 ─────────────────────────────────────────────────────────────
    optuna_result, optuna_pred, best_params = None, None, None
    if args.mode in ["phase2", "all"] and not args.skip_optuna:
        if lb_p1 is None:
            log.error("Phase 1 must run before Phase 2 (use --mode all)")
            sys.exit(1)

        best_row = lb_p1.iloc[0]
        best_variant = best_row["variant"]
        best_combo   = COMBINATIONS[best_variant]
        best_auroc   = best_row["AUROC_fold10"]

        if best_auroc >= BASELINE["AUROC_target"]:
            log.info(f"\n🎯 Target already achieved ({best_auroc:.4f} ≥ 0.80) — skipping Optuna.")
        else:
            log.info(f"\n  Best Phase 1: {best_variant} | AUROC fold≥10={best_auroc:.4f}")
            log.info(f"  Gap to target: {BASELINE['AUROC_target'] - best_auroc:.4f}")
            if best_auroc >= 0.74:
                optuna_result, optuna_pred, best_params = phase2_optuna(
                    best_variant, best_combo, data, args,
                    os.path.join(ckpt_dir, "tuned"), results_dir_opt, log)
            else:
                log.warning(
                    f"  Best AUROC {best_auroc:.4f} < 0.74 — "
                    "MAP4C combinations may not help. Skipping Optuna.")

    # ── Phase 3 — Bootstrap CI ───────────────────────────────────────────────
    ci = None
    if args.mode in ["phase3", "all"]:
        # Use tuned model if available, else best phase1 model
        if optuna_pred is not None:
            final_pred  = optuna_pred
            final_label = f"{lb_p1.iloc[0]['variant']}_optuna"
        elif all_preds is not None and lb_p1 is not None:
            final_label = lb_p1.iloc[0]["variant"]
            final_pred  = all_preds[final_label]
        else:
            log.error("No predictions available for bootstrap.")
            sys.exit(1)

        ci = phase3_bootstrap(
            meta_df=meta_df,
            best_pred=final_pred,
            best_label=final_label,
            results_dir=results_dir_p1,
            log=log,
        )

    # ── Final report ─────────────────────────────────────────────────────────
    if phase1_results:
        write_final_report(
            phase1_results=phase1_results,
            optuna_result=optuna_result,
            ci=ci,
            best_label=(lb_p1.iloc[0]["variant"] if lb_p1 is not None else ""),
            results_dir=results_dir_p1,
            log=log,
        )

    log.info("\n" + "=" * 70)
    log.info("ALL DONE")
    log.info(f"  Phase 1 leaderboard → {results_dir_p1}/leaderboard_final.csv")
    if optuna_result:
        log.info(f"  Optuna best params → {results_dir_opt}/best_params.json")
    if ci:
        log.info(f"  Bootstrap CI → {results_dir_p1}/bootstrap_ci.json")
    log.info("=" * 70)


if __name__ == "__main__":
    main()
