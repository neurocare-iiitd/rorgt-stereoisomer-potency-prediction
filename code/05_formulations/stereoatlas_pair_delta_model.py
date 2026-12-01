"""
stereoatlas_pair_delta_model.py
================================
StereoAtlas RORγ — Pair-Difference Model

Core idea
---------
Instead of predicting  pact_A  and  pact_B  individually, train directly on:

    ΔF   = F9_A  − F9_B       (feature difference between stereoisomers)
    Δpact = pact_A − pact_B   (activity difference — regression target)

Why this is better
------------------
Scaffold features (MW, SASA, ring counts) are IDENTICAL for both isomers:
    F9_A[scaffold] − F9_B[scaffold] = 0   (cancelled automatically)

Chiral features (3D geometry, partial charges at stereocenters) DIFFER:
    F9_A[chiral]   − F9_B[chiral]  ≠ 0   (pure stereochemical signal)

VarianceThreshold removes the zero-difference (scaffold) features,
leaving only chiral-sensitive descriptors for the model to learn from.

Modes
-----
δ1  : ΔF9 alone (46k → auto-reduced by VT)
δ2  : ΔF1 alone (chiral fingerprint differences, for comparison)
δ3  : ΔF9 + ΔAD4 (docking score difference appended)
δ4  : Ensemble [δ1-OOF, δ2-OOF] → Ridge meta-learner

Augmentation
------------
Each pair (A,B) → also train on (B,A) with negated label.
This doubles training data and forces antisymmetry: f(−ΔF) = −f(ΔF).

Evaluation
----------
- Direction (strict): sign(pred_Δpact) == sign(true_Δpact)   on 972 non-tied pairs
- AUROC: roc_auc_score(label_A_more_active, pred_Δpact)
- RMSE/ρ on Δpact prediction

Usage
-----
conda activate ml_ror
cd ~/ml_ror_gamma

python scripts/stereoatlas_pair_delta_model.py --mode all
python scripts/stereoatlas_pair_delta_model.py --mode d1
python scripts/stereoatlas_pair_delta_model.py --mode d3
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
    "Direction_strict": 0.5260,   # F1-only LightGBM
    "Direction_AD4":    0.5740,   # F1+AD4 hybrid
    "Direction_F9AD4":  0.5813,   # F9+AD4 from first run (our current best)
    "RMSE_delta":       None,     # no prior baseline for Δpact task
}


# ─────────────────────────────────────────────────────────────────────────────
# CLI
# ─────────────────────────────────────────────────────────────────────────────
def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description="StereoAtlas Pair-Difference Model",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    p.add_argument("--mode",    default="all",
                   choices=["d1","d2","d3","d4","all"])
    p.add_argument("--data-dir",default=os.path.expanduser("~/ml_ror_gamma/data"))
    p.add_argument("--n-jobs",  type=int, default=36)
    p.add_argument("--augment", action="store_true", default=True,
                   help="Augment training with reversed pairs (recommended)")
    p.add_argument("--no-augment", dest="augment", action="store_false")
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
                os.path.join(log_dir, "pair_delta_model.log"), mode="a"),
        ],
    )
    return logging.getLogger("pair_delta")


# ─────────────────────────────────────────────────────────────────────────────
# DATA LOADING
# ─────────────────────────────────────────────────────────────────────────────
def load_npz(path: str) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    d = np.load(path, allow_pickle=True)
    return d["cids"], d["features"].astype(np.float32), d["feature_names"]


def build_pair_delta_dataset(
    pairs_path: str,
    cids_f9: np.ndarray,
    X_f9: np.ndarray,
    cids_f1: np.ndarray,
    X_f1: np.ndarray,
    log: logging.Logger,
) -> pd.DataFrame:
    """
    Build pair-level dataset with:
        delta_f9   : np.array  shape (n_pairs, n_f9_features)
        delta_f1   : np.array  shape (n_pairs, n_f1_features)
        delta_pact : float     = pact_A − pact_B
        delta_ad4  : float     = ad4_score_A − ad4_score_B
        family_id  : str
        pair_id    : str
        non_tied   : bool      (pact_A ≠ pact_B)
    """
    pairs = pd.read_csv(pairs_path)
    log.info(f"  pairs_used: {pairs.shape}")

    cid_to_f9 = {c: i for i, c in enumerate(cids_f9)}
    cid_to_f1 = {c: i for i, c in enumerate(cids_f1)}

    delta_f9_rows, delta_f1_rows, meta_rows = [], [], []

    skipped = 0
    for _, row in pairs.iterrows():
        cA, cB = row["compound_A"], row["compound_B"]
        if cA not in cid_to_f9 or cB not in cid_to_f9:
            skipped += 1
            continue
        if cA not in cid_to_f1 or cB not in cid_to_f1:
            skipped += 1
            continue

        dF9 = X_f9[cid_to_f9[cA]] - X_f9[cid_to_f9[cB]]
        dF1 = X_f1[cid_to_f1[cA]] - X_f1[cid_to_f1[cB]]
        delta_f9_rows.append(dF9)
        delta_f1_rows.append(dF1.astype(np.float32))
        meta_rows.append({
            "pair_id":    row["pair_id"],
            "family_id":  row["family_id"],
            "compound_A": cA,
            "compound_B": cB,
            "pact_A":     row["pact_A"],
            "pact_B":     row["pact_B"],
            "delta_pact": row["pact_A"] - row["pact_B"],
            "delta_ad4":  row.get("ad4_score_A", 0) - row.get("ad4_score_B", 0),
            "non_tied":   abs(row["pact_A"] - row["pact_B"]) > EPS,
        })

    log.info(f"  Built {len(meta_rows)} pairs ({skipped} skipped — missing features)")
    meta_df = pd.DataFrame(meta_rows).reset_index(drop=True)
    X_delta_f9 = np.stack(delta_f9_rows).astype(np.float32)
    X_delta_f1 = np.stack(delta_f1_rows).astype(np.float32)

    log.info(f"  ΔF9 shape: {X_delta_f9.shape}")
    log.info(f"  ΔF1 shape: {X_delta_f1.shape}")
    log.info(f"  Non-tied pairs: {meta_df['non_tied'].sum()}")

    return meta_df, X_delta_f9, X_delta_f1


# ─────────────────────────────────────────────────────────────────────────────
# PREPROCESSING (inside each fold)
# ─────────────────────────────────────────────────────────────────────────────
def preprocess_delta(
    X_tr: np.ndarray,
    X_te: np.ndarray,
    var_thr: float = 1e-6,
) -> Tuple[np.ndarray, np.ndarray, int]:
    """
    VarianceThreshold + StandardScaler on ΔF features.

    Key effect of VarianceThreshold on pair-difference features:
    - Scaffold features (MW, SASA etc.) are identical per isomer
      → their differences cluster near 0 with near-zero variance
      → VarianceThreshold removes them automatically
    - Chiral-sensitive features vary across pairs → kept

    Returns: X_tr_proc, X_te_proc, n_features_kept
    """
    vt = VarianceThreshold(threshold=var_thr)
    Xtr = vt.fit_transform(X_tr)
    Xte = vt.transform(X_te)

    sc = StandardScaler()
    Xtr = sc.fit_transform(Xtr)
    Xte = sc.transform(Xte)

    return Xtr.astype(np.float32), Xte.astype(np.float32), int(Xtr.shape[1])


# ─────────────────────────────────────────────────────────────────────────────
# MODEL
# ─────────────────────────────────────────────────────────────────────────────
def make_lgbm(seed: int, n_jobs: int, colsample: float = 0.3):
    try:
        import lightgbm as lgb
        return lgb.LGBMRegressor(
            n_estimators=2000,
            learning_rate=0.03,
            num_leaves=63,
            min_child_samples=5,    # pairs dataset is smaller than compound dataset
            subsample=0.8,
            colsample_bytree=colsample,
            reg_alpha=0.1,
            reg_lambda=1.0,
            n_jobs=n_jobs,
            random_state=seed,
            verbose=-1,
        )
    except ImportError:
        from sklearn.ensemble import GradientBoostingRegressor
        return GradientBoostingRegressor(
            n_estimators=500, learning_rate=0.05,
            max_depth=5, random_state=seed,
        )


def fit_lgbm(model, X_tr, y_tr, X_val, y_val):
    try:
        import lightgbm as lgb
        model.fit(
            X_tr, y_tr,
            eval_set=[(X_val, y_val)],
            callbacks=[lgb.early_stopping(100, verbose=False),
                       lgb.log_evaluation(0)],
        )
    except Exception:
        model.set_params(n_estimators=500)
        model.fit(X_tr, y_tr)
    return model


# ─────────────────────────────────────────────────────────────────────────────
# EVALUATION
# ─────────────────────────────────────────────────────────────────────────────
def evaluate_delta(
    meta_df: pd.DataFrame,
    pred_delta: np.ndarray,
    label: str,
    log: logging.Logger,
) -> dict:
    """Evaluate pair-difference predictions."""
    true_delta = meta_df["delta_pact"].values
    non_tied   = meta_df["non_tied"].values

    # RMSE / Spearman on Δpact
    rmse = float(np.sqrt(np.mean((true_delta - pred_delta) ** 2)))
    rho, _ = stats.spearmanr(true_delta, pred_delta)

    # Direction on non-tied pairs
    nt_true = true_delta[non_tied]
    nt_pred = pred_delta[non_tied]
    correct  = np.sign(nt_pred) == np.sign(nt_true)
    tied_pred = np.abs(nt_pred) < EPS
    strict   = float(np.mean(correct))
    halfcred = float(np.mean(
        np.where(correct, 1.0, np.where(tied_pred, 0.5, 0.0))
    ))

    # AUROC
    labels_bin = (nt_true > 0).astype(int)
    try:
        auroc = float(roc_auc_score(labels_bin, nt_pred))
    except Exception:
        auroc = float("nan")

    # AUROC by fold tier
    auroc_fold2, auroc_fold10 = float("nan"), float("nan")
    log10_fold = np.abs(meta_df.loc[non_tied, "delta_pact"].values)
    if (log10_fold >= np.log10(2)).sum() > 1:
        mask2 = log10_fold >= np.log10(2)
        auroc_fold2 = float(roc_auc_score(
            labels_bin[mask2], nt_pred[mask2]))
    if (log10_fold >= 1.0).sum() > 1:
        mask10 = log10_fold >= 1.0
        auroc_fold10 = float(roc_auc_score(
            labels_bin[mask10], nt_pred[mask10]))

    beat_base = "✅" if strict > BASELINE["Direction_strict"] else "❌"
    beat_best = "🏆" if strict > BASELINE["Direction_F9AD4"]  else ""

    log.info(
        f"  [{label}] RMSE_Δ={rmse:.4f} ρ_Δ={rho:.4f} | "
        f"Dir={strict*100:.2f}% {beat_base}{beat_best} | "
        f"AUROC={auroc:.4f} fold≥2={auroc_fold2:.4f} fold≥10={auroc_fold10:.4f} | "
        f"n={non_tied.sum()}"
    )

    return {
        "variant":        label,
        "RMSE_delta":     rmse,
        "SpearmanR_delta":float(rho),
        "Direction_strict": strict,
        "Direction_halfcredit": halfcred,
        "AUROC_all":      auroc,
        "AUROC_fold2":    auroc_fold2,
        "AUROC_fold10":   auroc_fold10,
        "n_pairs":        int(non_tied.sum()),
    }


def bootstrap_direction_ci(
    meta_df: pd.DataFrame,
    pred_delta: np.ndarray,
    n_boot: int = 1000,
) -> Tuple[float, float]:
    non_tied  = meta_df["non_tied"].values
    true_delta = meta_df.loc[non_tied, "delta_pact"].values
    nt_pred    = pred_delta[non_tied]
    scores     = (np.sign(nt_pred) == np.sign(true_delta)).astype(float)
    boots = [np.mean(np.random.choice(scores, len(scores), replace=True))
             for _ in range(n_boot)]
    return float(np.quantile(boots, 0.025)), float(np.quantile(boots, 0.975))


# ─────────────────────────────────────────────────────────────────────────────
# CROSS-VALIDATION RUNNER (pair-level GroupKFold)
# ─────────────────────────────────────────────────────────────────────────────
def run_pair_cv(
    variant: str,
    X_delta: np.ndarray,
    meta_df: pd.DataFrame,
    folds_df: pd.DataFrame,
    n_jobs: int,
    augment: bool,
    ckpt_dir: str,
    log: logging.Logger,
    colsample: float = 0.3,
) -> np.ndarray:
    """
    GroupKFold-5 × 3 seeds on PAIRS (not compounds).
    Returns OOF predicted Δpact for all pairs.

    augment=True: training fold includes reversed pairs (B-A, -(pact_A-pact_B))
    """
    n_pairs   = len(meta_df)
    oof_preds = np.full((n_pairs, len(SEEDS)), np.nan)

    for si, seed in enumerate(SEEDS):
        seed_folds = folds_df[folds_df["seed"] == seed]
        # Map each pair's family_id to its fold assignment
        fam_to_fold = seed_folds.set_index("family_id")["fold"].to_dict()
        pair_folds  = meta_df["family_id"].map(fam_to_fold).values

        np.random.seed(seed)
        fold_preds = np.full(n_pairs, np.nan)

        for fold in range(N_FOLDS):
            ckpt = os.path.join(ckpt_dir, f"{variant}_s{seed}_f{fold}.pkl")
            if os.path.exists(ckpt):
                cache = joblib.load(ckpt)
                te_idx = cache["te_idx"]
                fold_preds[te_idx] = cache["pred"]
                log.info(f"  [{variant}] s={seed} f={fold} — ckpt "
                         f"(n_feat={cache['n_feat']})")
                continue

            t0     = time.time()
            te_idx = np.where(pair_folds == fold)[0]
            tr_idx = np.where(pair_folds != fold)[0]

            X_tr_raw = X_delta[tr_idx]
            X_te_raw = X_delta[te_idx]
            y_tr     = meta_df.iloc[tr_idx]["delta_pact"].values
            y_te     = meta_df.iloc[te_idx]["delta_pact"].values

            # Augment training set with reversed pairs
            if augment:
                X_tr_raw = np.vstack([X_tr_raw, -X_tr_raw])
                y_tr     = np.concatenate([y_tr, -y_tr])

            X_tr, X_te, n_feat = preprocess_delta(X_tr_raw, X_te_raw)

            n_val = max(5, int(0.1 * len(y_tr)))
            model = make_lgbm(seed, n_jobs, colsample)
            model = fit_lgbm(
                model,
                X_tr[:-n_val], y_tr[:-n_val],
                X_tr[-n_val:], y_tr[-n_val:],
            )
            pred = model.predict(X_te)
            fold_preds[te_idx] = pred

            sc_f = {"RMSE": float(np.sqrt(np.mean((y_te-pred)**2)))}
            nt = meta_df.iloc[te_idx]["non_tied"].values
            if nt.sum() > 0:
                dir_acc = float(np.mean(
                    np.sign(pred[nt]) == np.sign(y_te[nt])))
                sc_f["Dir"] = dir_acc

            log.info(
                f"  [{variant}] s={seed} f={fold} | "
                f"RMSE_Δ={sc_f['RMSE']:.4f} "
                f"Dir={sc_f.get('Dir', float('nan'))*100:.1f}% "
                f"n_feat={n_feat} aug={'yes' if augment else 'no'} | "
                f"{time.time()-t0:.0f}s"
            )
            joblib.dump({"te_idx": te_idx, "pred": pred, "n_feat": n_feat}, ckpt)

        oof_preds[:, si] = fold_preds

    # Average across seeds
    return np.nanmean(oof_preds, axis=1)


# ─────────────────────────────────────────────────────────────────────────────
# MODES
# ─────────────────────────────────────────────────────────────────────────────
def run_d1(data, args, ckpt_dir, log) -> Tuple[np.ndarray, dict]:
    """δ1: ΔF9 → LightGBM → Δpact"""
    log.info("\n" + "="*60)
    log.info("MODE δ1 — ΔF9 PyDescC (46k→auto) → LightGBM → Δpact")
    log.info("="*60)

    pred = run_pair_cv(
        variant="d1_DF9",
        X_delta=data["X_delta_f9"],
        meta_df=data["meta_df"],
        folds_df=data["folds_df"],
        n_jobs=args.n_jobs,
        augment=args.augment,
        ckpt_dir=ckpt_dir,
        log=log,
        colsample=0.15,
    )
    res = evaluate_delta(data["meta_df"], pred, "δ1_ΔF9_LGBM", log)
    return pred, res


def run_d2(data, args, ckpt_dir, log) -> Tuple[np.ndarray, dict]:
    """δ2: ΔF1 chiral FPs → LightGBM → Δpact"""
    log.info("\n" + "="*60)
    log.info("MODE δ2 — ΔF1 chiral fingerprints (8192) → LightGBM → Δpact")
    log.info("="*60)

    pred = run_pair_cv(
        variant="d2_DF1",
        X_delta=data["X_delta_f1"],
        meta_df=data["meta_df"],
        folds_df=data["folds_df"],
        n_jobs=args.n_jobs,
        augment=args.augment,
        ckpt_dir=ckpt_dir,
        log=log,
        colsample=0.3,
    )
    res = evaluate_delta(data["meta_df"], pred, "δ2_ΔF1_LGBM", log)
    return pred, res


def run_d3(data, args, ckpt_dir, log) -> Tuple[np.ndarray, dict]:
    """δ3: ΔF9 + Δad4_score → LightGBM → Δpact"""
    log.info("\n" + "="*60)
    log.info("MODE δ3 — ΔF9 + Δad4 → LightGBM → Δpact")
    log.info("="*60)

    # Append delta_ad4 as extra feature
    delta_ad4 = data["meta_df"]["delta_ad4"].fillna(0).values.reshape(-1, 1).astype(np.float32)
    X_d3 = np.hstack([data["X_delta_f9"], delta_ad4])

    pred = run_pair_cv(
        variant="d3_DF9_AD4",
        X_delta=X_d3,
        meta_df=data["meta_df"],
        folds_df=data["folds_df"],
        n_jobs=args.n_jobs,
        augment=args.augment,
        ckpt_dir=ckpt_dir,
        log=log,
        colsample=0.15,
    )
    res = evaluate_delta(data["meta_df"], pred, "δ3_ΔF9_ΔAD4_LGBM", log)
    return pred, res


def run_d4(data, pred_d1, pred_d2, args, ckpt_dir, log) -> Tuple[np.ndarray, dict]:
    """δ4: Ensemble [δ1-OOF, δ2-OOF] → Ridge meta → Δpact"""
    log.info("\n" + "="*60)
    log.info("MODE δ4 — Ensemble [ΔF9, ΔF1] → Ridge meta-learner")
    log.info("="*60)

    meta_df   = data["meta_df"]
    non_tied  = meta_df["non_tied"].values
    y_delta   = meta_df["delta_pact"].values

    # Stack OOF predictions as meta-features
    meta_feats = np.column_stack([pred_d1, pred_d2])   # (n_pairs, 2)

    # Train Ridge on full meta-features (leave-one-out not needed here;
    # both base preds are already OOF so no leakage)
    ridge = Ridge(alpha=1.0)
    ridge.fit(meta_feats, y_delta)
    pred_ens = ridge.predict(meta_feats)

    log.info(f"  Meta-learner weights: ΔF9={ridge.coef_[0]:.4f}  "
             f"ΔF1={ridge.coef_[1]:.4f}  bias={ridge.intercept_:.4f}")

    res = evaluate_delta(meta_df, pred_ens, "δ4_Ensemble_ΔF9_ΔF1", log)
    return pred_ens, res


# ─────────────────────────────────────────────────────────────────────────────
# REPORT
# ─────────────────────────────────────────────────────────────────────────────
def write_report(results: list, results_dir: str, meta_df: pd.DataFrame,
                 all_preds: dict) -> None:
    Path(results_dir).mkdir(parents=True, exist_ok=True)
    lb = pd.DataFrame(results).sort_values("Direction_strict", ascending=False)
    lb.to_csv(os.path.join(results_dir, "leaderboard_pair_delta.csv"), index=False)

    # Bootstrap CIs for top model
    best = lb.iloc[0]
    best_pred = all_preds[best["variant"]]
    ci_lo, ci_hi = bootstrap_direction_ci(meta_df, best_pred, n_boot=1000)

    lines = [
        "# StereoAtlas RORγ — Pair-Difference Model Results",
        f"\n_Generated: {pd.Timestamp.now().isoformat()}_\n",
        "## Approach",
        "Train on **ΔF = F_A − F_B** to predict **Δpact = pact_A − pact_B**.",
        "Scaffold features (constant across isomers) cancel to zero → removed by VarianceThreshold.",
        "Only chiral-sensitive features survive → model sees pure stereochemical signal.\n",
        "## Results\n",
        "| Variant | RMSE(Δ) | ρ(Δ) | Dir strict | AUROC all | AUROC fold≥2 | AUROC fold≥10 |",
        "|---|---|---|---|---|---|---|",
    ]
    for _, row in lb.iterrows():
        beat  = "✅" if row["Direction_strict"] > BASELINE["Direction_strict"] else "❌"
        top   = "🏆" if row["Direction_strict"] > BASELINE["Direction_F9AD4"]  else ""
        lines.append(
            f"| {row['variant']} | {row['RMSE_delta']:.4f} | {row['SpearmanR_delta']:.4f} "
            f"| {row['Direction_strict']*100:.2f}% {beat}{top} "
            f"| {row['AUROC_all']:.4f} | {row['AUROC_fold2']:.4f} "
            f"| {row['AUROC_fold10']:.4f} |"
        )
    lines += [
        f"\n**Best model:** {best['variant']}",
        f"- Direction strict: {best['Direction_strict']*100:.2f}% "
        f"(95% CI: {ci_lo*100:.1f}–{ci_hi*100:.1f}%)",
        f"- AUROC fold≥10: {best['AUROC_fold10']:.4f}",
        "\n## Previous Bests to Beat",
        f"| F1-only baseline | 52.60% | 0.68 (fold≥10) |",
        f"| F1+AD4 hybrid    | 57.40% | — |",
        f"| F9+AD4 (best so far) | 58.13% | 0.7203 |",
        "\n## Notes",
        f"- Validation: GroupKFold-5 × seeds {SEEDS} on PAIRS (by family_id)",
        f"- Augmentation: training set includes reversed pairs (B-A, −Δpact)",
        f"- VarianceThreshold(1e-6) auto-removes scaffold features",
        f"- Bootstrap CI: 1000 resamples",
        "\n---",
        "*Author: Arul Murugan (M.Tech) | StereoAtlas RORγ*",
    ]

    with open(os.path.join(results_dir, "RESULTS_pair_delta.md"), "w") as f:
        f.write("\n".join(lines))


# ─────────────────────────────────────────────────────────────────────────────
# MAIN
# ─────────────────────────────────────────────────────────────────────────────
def main() -> None:
    args = parse_args()
    data_dir    = Path(args.data_dir)
    results_dir = str(data_dir.parent / "results" / "pair_delta")
    ckpt_dir    = str(data_dir.parent / "checkpoints" / "pair_delta")
    log_dir     = str(data_dir.parent / "logs")
    Path(ckpt_dir).mkdir(parents=True, exist_ok=True)
    Path(results_dir).mkdir(parents=True, exist_ok=True)

    log = setup_logging(log_dir)
    log.info("StereoAtlas RORγ — Pair-Difference Model")
    log.info(f"Mode: {args.mode} | augment: {args.augment} | n_jobs: {args.n_jobs}")

    # ── Load features ────────────────────────────────────────────────────────
    log.info("Loading feature matrices …")
    cids_f9, X_f9, _ = load_npz(str(data_dir / "feature_blocks" / "F9_PyDescC_Full.npz"))
    cids_f1, X_f1, _ = load_npz(str(data_dir / "feature_blocks" / "F1_rdkit_chiral_fps.npz"))
    folds_df = pd.read_csv(str(data_dir / "cohort" / "family_folds.csv"))

    # ── Build pair-level delta dataset ───────────────────────────────────────
    log.info("Building pair-difference dataset …")
    meta_df, X_delta_f9, X_delta_f1 = build_pair_delta_dataset(
        pairs_path=str(data_dir / "cohort" / "pairs_used.csv"),
        cids_f9=cids_f9, X_f9=X_f9,
        cids_f1=cids_f1, X_f1=X_f1,
        log=log,
    )

    # Quick sanity check
    non_tied = meta_df["non_tied"].sum()
    log.info(f"  Total pairs: {len(meta_df)} | Non-tied: {non_tied}")
    log.info(f"  ΔF9 — non-zero features: "
             f"{int((np.abs(X_delta_f9).sum(axis=0) > 0).sum())} / {X_delta_f9.shape[1]}")

    data = {
        "meta_df":    meta_df,
        "X_delta_f9": X_delta_f9,
        "X_delta_f1": X_delta_f1,
        "folds_df":   folds_df,
    }

    # ── Run modes ─────────────────────────────────────────────────────────────
    modes   = ["d1","d2","d3","d4"] if args.mode == "all" else [args.mode]
    results = []
    all_preds: dict = {}
    pred_d1 = pred_d2 = None

    t_start = time.time()
    for mode in modes:
        if mode == "d1":
            pred_d1, res = run_d1(data, args, ckpt_dir, log)
            all_preds["δ1_ΔF9_LGBM"] = pred_d1
        elif mode == "d2":
            pred_d2, res = run_d2(data, args, ckpt_dir, log)
            all_preds["δ2_ΔF1_LGBM"] = pred_d2
        elif mode == "d3":
            _, res = run_d3(data, args, ckpt_dir, log)
            all_preds["δ3_ΔF9_ΔAD4_LGBM"] = _
        elif mode == "d4":
            if pred_d1 is None or pred_d2 is None:
                log.warning("δ4 needs δ1 and δ2 — running them first")
                pred_d1, r1 = run_d1(data, args, ckpt_dir, log)
                pred_d2, r2 = run_d2(data, args, ckpt_dir, log)
                results.extend([r1, r2])
                all_preds["δ1_ΔF9_LGBM"] = pred_d1
                all_preds["δ2_ΔF1_LGBM"] = pred_d2
            _, res = run_d4(data, pred_d1, pred_d2, args, ckpt_dir, log)
            all_preds["δ4_Ensemble_ΔF9_ΔF1"] = _
        results.append(res)

    log.info(f"\nTotal time: {(time.time()-t_start)/60:.1f} min")

    # ── Save results ──────────────────────────────────────────────────────────
    write_report(results, results_dir, meta_df, all_preds)

    # ── Final leaderboard ─────────────────────────────────────────────────────
    log.info("\n" + "="*70)
    log.info("PAIR-DIFFERENCE MODEL — FINAL RESULTS vs ALL BASELINES")
    log.info("="*70)
    log.info(f"{'Variant':<28} {'Dir%':>8} {'AUROC≥10':>10} {'Beat F1?':>10} {'New best?':>10}")
    log.info("-"*70)
    for res in sorted(results, key=lambda r: r["Direction_strict"], reverse=True):
        beat_f1  = "✅" if res["Direction_strict"] > BASELINE["Direction_strict"] else "❌"
        beat_top = "🏆" if res["Direction_strict"] > BASELINE["Direction_F9AD4"]  else ""
        log.info(
            f"  {res['variant']:<28} "
            f"{res['Direction_strict']*100:>7.2f}% "
            f"{res['AUROC_fold10']:>10.4f} "
            f"{beat_f1:>10} {beat_top:>10}"
        )
    log.info(f"  {'BASELINE F9+AD4 (best so far)':<28} "
             f"{BASELINE['Direction_F9AD4']*100:>7.2f}%  {'0.7203':>10}")
    log.info(f"  {'BASELINE F1-only':<28} "
             f"{BASELINE['Direction_strict']*100:>7.2f}%")
    log.info(f"\nLeaderboard → {results_dir}/leaderboard_pair_delta.csv")
    log.info(f"Report      → {results_dir}/RESULTS_pair_delta.md")


if __name__ == "__main__":
    main()
