#!/usr/bin/env python3
"""
stereoatlas_d6_optuna.py
Optuna hyperparameter tuning on d6: ΔF9 + ΔMAP4C (best single model, never tuned)

Previous best (default params): AUROC fold≥10 = 0.7764
Goal: push to 0.785+ single model → re-ensemble → 0.80+

Validation: GroupKFold-5 × seeds [42,17,91] = 15 folds
            972 non-tied pairs, family_id grouping — SACRED.

NPZ schema (stereoatlas_final_push.py style): cids / features / feature_names
pairs_used.csv columns: compound_A, compound_B, pact_A, pact_B, family_id
delta_pact = pact_A - pact_B  (log10 units)
fold≥10 mask: |delta_pact| >= 1.0  (= log10(10))
"""
import argparse, json, logging, time, warnings
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats
from sklearn.feature_selection import VarianceThreshold
from sklearn.model_selection import GroupKFold
from sklearn.metrics import roc_auc_score
import lightgbm as lgb
import optuna

optuna.logging.set_verbosity(optuna.logging.WARNING)
warnings.filterwarnings("ignore")

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    datefmt="%Y-%m-%d %H:%M:%S",
)
log = logging.getLogger(__name__)

SEEDS   = [42, 17, 91]
N_FOLDS = 5
EPS     = 1e-8

PREV_BEST_SINGLE   = 0.7764
PREV_BEST_ENSEMBLE = 0.7909

# OOF files saved by stereoatlas_final_push.py (relative to project root)
PREV_OOF_FILES = {
    "delta_d6":  "checkpoints/map4c_delta/oof_delta_d6.npz",
    "delta_d23": "results/final_push/oof_d23_DF9_DF10_DF11_DVina.npz",
    "delta_d20": "results/final_push/oof_d20_DF9_DF11_DAD4_DVina.npz",
    "delta_d18": "results/final_push/oof_d18_DF9_DF3_DAD4_DVina.npz",
}


# ─────────────────────────────────────────────────────────────────────────────
def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--data-dir",  default="data")
    p.add_argument("--n-trials",  type=int, default=80)
    p.add_argument("--n-jobs",    type=int, default=36)
    p.add_argument("--out-dir",   default="results/d6_optuna")
    return p.parse_args()


# ─────────────────────────────────────────────────────────────────────────────
# Data loading
# ─────────────────────────────────────────────────────────────────────────────

def load_npz(path):
    """Auto-detect NPZ key schema."""
    d = np.load(path, allow_pickle=True)
    keys = list(d.keys())
    # Schema A: final_push style — cids / features
    if "features" in keys and "cids" in keys:
        return d["features"].astype(np.float32), d["cids"].astype(str)
    # Schema B: X / chembl_ids
    if "X" in keys and "chembl_ids" in keys:
        return d["X"].astype(np.float32), d["chembl_ids"].astype(str)
    # Schema C: bare savez arr_0 / arr_1
    if "arr_0" in keys:
        return d["arr_0"].astype(np.float32), d["arr_1"].astype(str)
    raise KeyError(f"Unknown NPZ schema. Keys: {keys}  file: {path}")


def load_data(data_dir):
    feat  = Path(data_dir) / "feature_blocks"
    bench = Path(data_dir) / "cohort"

    log.info("Loading F9 (PyDescC Full)…")
    X9, ids9 = load_npz(feat / "F9_PyDescC_Full.npz")
    log.info(f"  F9  shape: {X9.shape}")

    log.info("Loading F10 (MAP4C)…")
    X10, ids10 = load_npz(feat / "F10_MAP4C.npz")
    log.info(f"  F10 shape: {X10.shape}")

    # Align IDs if needed
    if not np.array_equal(ids9, ids10):
        log.warning("F9/F10 ID mismatch — re-aligning")
        common = sorted(set(ids9) & set(ids10))
        i9  = {c: i for i, c in enumerate(ids9)}
        i10 = {c: i for i, c in enumerate(ids10)}
        X9  = X9 [[i9[c]  for c in common]]
        X10 = X10[[i10[c] for c in common]]
        ids9 = np.array(common)

    X = np.hstack([X9, X10])
    log.info(f"  Combined shape: {X.shape}")

    pairs = pd.read_csv(bench / "pairs_used.csv")

    # Normalise column names → always use compound_A/B and delta_pact
    if "chembl_id_A" in pairs.columns:
        pairs = pairs.rename(columns={"chembl_id_A": "compound_A",
                                       "chembl_id_B": "compound_B"})
    if "delta_pact" not in pairs.columns:
        pairs["delta_pact"] = pairs["pact_A"] - pairs["pact_B"]

    pairs["non_tied"] = pairs["delta_pact"].abs() > EPS
    log.info(f"  Pairs: {len(pairs)}  non-tied: {pairs['non_tied'].sum()}")
    return X, ids9, pairs


# ─────────────────────────────────────────────────────────────────────────────
# Pair-delta construction
# ─────────────────────────────────────────────────────────────────────────────

def build_deltas(X, ids, pairs):
    id2i = {c: i for i, c in enumerate(ids)}
    rows, y, keep = [], [], []
    for idx, r in pairs.iterrows():
        ia = id2i.get(str(r["compound_A"]))
        ib = id2i.get(str(r["compound_B"]))
        if ia is None or ib is None:
            continue
        rows.append(X[ia] - X[ib])
        y.append(float(r["delta_pact"]))
        keep.append(idx)

    X_d = np.array(rows, dtype=np.float32)
    y_d = np.array(y,    dtype=np.float32)
    pairs_ok = pairs.loc[keep].reset_index(drop=True)
    log.info(f"  Pair-delta: {X_d.shape}  valid: {len(pairs_ok)}  non-tied: {pairs_ok['non_tied'].sum()}")
    return X_d, y_d, pairs_ok


# ─────────────────────────────────────────────────────────────────────────────
# Single-fold training  (n_jobs & random_state injected here, NOT in params)
# ─────────────────────────────────────────────────────────────────────────────

def train_fold(X_tr_raw, y_tr, X_va_raw, params, seed):
    X_tr_aug = np.vstack([X_tr_raw, -X_tr_raw])
    y_tr_aug = np.hstack([y_tr,     -y_tr])
    vt = VarianceThreshold(threshold=1e-6)
    X_tr_vt = vt.fit_transform(X_tr_aug)
    X_va_vt = vt.transform(X_va_raw)
    m = lgb.LGBMRegressor(**params, n_jobs=1, random_state=seed, verbosity=-1)
    m.fit(X_tr_vt, y_tr_aug)
    return m.predict(X_va_vt), X_tr_vt.shape[1]


# ─────────────────────────────────────────────────────────────────────────────
# Optuna objective  (seed=42, 5-fold only — fast)
# params dict must NOT contain n_jobs or random_state
# ─────────────────────────────────────────────────────────────────────────────

def make_objective(X_d, y_d, pairs_ok):
    grps   = pairs_ok["family_id"].values
    gkf    = GroupKFold(n_splits=N_FOLDS)
    dp     = pairs_ok["delta_pact"].values
    mask10 = np.abs(dp) >= 1.0   # fold≥10 in log10 units
    n      = len(pairs_ok)

    def objective(trial):
        params = {
            "num_leaves":        trial.suggest_int("num_leaves",        31,  255),
            "min_child_samples": trial.suggest_int("min_child_samples",  3,   50),
            "learning_rate":     trial.suggest_float("learning_rate",  0.01, 0.15, log=True),
            "colsample_bytree":  trial.suggest_float("colsample_bytree", 0.2, 1.0),
            "subsample":         trial.suggest_float("subsample",        0.5, 1.0),
            "reg_alpha":         trial.suggest_float("reg_alpha",      1e-3,  5.0, log=True),
            "reg_lambda":        trial.suggest_float("reg_lambda",     1e-3, 10.0, log=True),
            "n_estimators":      trial.suggest_int("n_estimators",      500, 3000),
        }
        oof = np.zeros(n)
        for tr_idx, va_idx in gkf.split(X_d, groups=grps):
            pred, _ = train_fold(X_d[tr_idx], y_d[tr_idx], X_d[va_idx], params, seed=42)
            oof[va_idx] = pred
        if mask10.sum() < 5:
            return 0.5
        return float(roc_auc_score((dp[mask10] > 0).astype(int), oof[mask10]))

    return objective


# ─────────────────────────────────────────────────────────────────────────────
# Full 15-fold CV  (verbose, all 3 seeds)
# ─────────────────────────────────────────────────────────────────────────────

def full_cv(params, X_d, y_d, pairs_ok, label="d6_optuna"):
    grps = pairs_ok["family_id"].values
    gkf  = GroupKFold(n_splits=N_FOLDS)
    dp   = pairs_ok["delta_pact"].values
    n    = len(pairs_ok)

    mask10   = np.abs(dp) >= 1.0          # fold≥10
    mask2    = np.abs(dp) >= np.log10(2)  # fold≥2
    non_tied = pairs_ok["non_tied"].values

    oof_seeds = []
    for seed in SEEDS:
        oof_s = np.zeros(n)
        for fi, (tr_idx, va_idx) in enumerate(gkf.split(X_d, groups=grps)):
            t0 = time.time()
            pred, nf = train_fold(X_d[tr_idx], y_d[tr_idx], X_d[va_idx], params, seed)
            oof_s[va_idx] = pred
            rmse  = float(np.sqrt(np.mean((pred - y_d[va_idx]) ** 2)))
            dir_f = float(np.mean(np.sign(pred) == np.sign(y_d[va_idx])))
            log.info(f"  [{label}] s={seed} f={fi} | "
                     f"RMSE={rmse:.4f} Dir={dir_f*100:.1f}% "
                     f"n_feat={nf} | {int(time.time()-t0)}s")
        oof_seeds.append(oof_s)

    oof = np.mean(oof_seeds, axis=0)

    def auc(mask):
        if mask.sum() < 5: return float("nan")
        return float(roc_auc_score((dp[mask] > 0).astype(int), oof[mask]))

    dir_acc  = float(np.mean(np.sign(oof[non_tied]) == np.sign(dp[non_tied])))
    auc_all  = auc(non_tied)
    auc2     = auc(mask2 & non_tied)
    auc10    = auc(mask10)
    rmse_v   = float(np.sqrt(np.mean((oof - y_d) ** 2)))
    rho      = float(stats.spearmanr(oof, y_d).correlation)

    log.info(f"  [{label}] Dir={dir_acc*100:.2f}%✅ "
             f"| AUROC={auc_all:.4f} fold≥2={auc2:.4f} fold≥10={auc10:.4f} "
             f"| RMSE={rmse_v:.4f} ρ={rho:.4f}")

    return oof, {"dir": dir_acc, "auc_all": auc_all, "auc2": auc2,
                 "auc10": auc10, "rmse": rmse_v, "rho": rho,
                 "n_pairs": int(non_tied.sum())}


# ─────────────────────────────────────────────────────────────────────────────
# Re-ensemble with previous OOF files
# ─────────────────────────────────────────────────────────────────────────────

def try_reensemble(new_oof, pairs_ok, project_root):
    dp       = pairs_ok["delta_pact"].values
    non_tied = pairs_ok["non_tied"].values
    mask10   = np.abs(dp) >= 1.0

    oof_bank = {"d6_optuna_NEW": new_oof}
    for name, rel in PREV_OOF_FILES.items():
        p = project_root / rel
        if p.exists():
            d   = np.load(p)
            key = "oof" if "oof" in d else list(d.keys())[0]
            oof_bank[name] = d[key]
            log.info(f"  Loaded {name} ← {p.name}")
        else:
            log.info(f"  Skipped {name} (not found)")

    if len(oof_bank) < 2:
        log.info("  Not enough OOFs — skipping ensemble")
        return None

    log.info(f"\n  Candidates: {list(oof_bank)}")
    individual = {}
    for name, oof_i in oof_bank.items():
        if mask10.sum() >= 5:
            a = float(roc_auc_score((dp[mask10] > 0).astype(int), oof_i[mask10]))
            individual[name] = a
            log.info(f"    {name:40s}  {a:.4f}")

    ranked   = sorted(individual, key=individual.get, reverse=True)
    best_auc = -1
    best_k   = 0

    for k in range(2, min(len(ranked) + 1, 7)):
        ens   = np.mean([oof_bank[n] for n in ranked[:k]], axis=0)
        dir_k = float(np.mean(np.sign(ens[non_tied]) == np.sign(dp[non_tied])))
        auc_k = float(roc_auc_score((dp[mask10] > 0).astype(int), ens[mask10]))
        flag  = "🏆 NEW BEST" if auc_k > PREV_BEST_ENSEMBLE else ""
        log.info(f"  Ensemble top-{k}: Dir={dir_k*100:.2f}% AUROC≥10={auc_k:.4f} {flag}")
        if auc_k > best_auc:
            best_auc, best_k = auc_k, k

    log.info(f"\n  Best ensemble: top-{best_k} → AUROC≥10={best_auc:.4f}")
    return best_auc


# ─────────────────────────────────────────────────────────────────────────────
# Main
# ─────────────────────────────────────────────────────────────────────────────

def main():
    args         = parse_args()
    out_dir      = Path(args.out_dir)
    project_root = Path.cwd()
    out_dir.mkdir(parents=True, exist_ok=True)

    log.info("=" * 70)
    log.info("stereoatlas_d6_optuna.py")
    log.info(f"  Features: ΔF9 + ΔMAP4C  |  n_trials={args.n_trials}  |  n_jobs={args.n_jobs}")
    log.info(f"  Prev best single: {PREV_BEST_SINGLE}  |  Prev best ensemble: {PREV_BEST_ENSEMBLE}")
    log.info(f"  Target: 0.8000 🎯")
    log.info("=" * 70)

    X, ids, pairs = load_data(args.data_dir)
    X_d, y_d, pairs_ok = build_deltas(X, ids, pairs)

    # ── PHASE 1: Optuna ──────────────────────────────────────────────────
    log.info("\n" + "=" * 70)
    log.info(f"PHASE 1 — Optuna ({args.n_trials} trials, n_jobs={args.n_jobs})")
    log.info("  Objective: AUROC fold≥10 | seed=42 | 5-fold GroupKFold")
    log.info("=" * 70)

    t0    = time.time()
    study = optuna.create_study(direction="maximize",
                                sampler=optuna.samplers.TPESampler(seed=42))
    study.optimize(make_objective(X_d, y_d, pairs_ok),
                   n_trials=args.n_trials,
                   n_jobs=args.n_jobs,
                   show_progress_bar=False)
    elapsed = (time.time() - t0) / 60

    best_params = dict(study.best_params)   # no n_jobs here — train_fold adds it
    log.info(f"  Optuna done in {elapsed:.1f} min")
    log.info(f"  Best AUROC≥10 (seed=42, 5-fold): {study.best_value:.4f}")
    log.info(f"  Best params: {best_params}")

    with open(out_dir / "best_params_d6_optuna.json", "w") as f:
        json.dump(best_params, f, indent=2)

    # ── PHASE 2: Full 15-fold CV ──────────────────────────────────────────
    log.info("\n" + "=" * 70)
    log.info("PHASE 2 — Full 15-fold CV (seeds 42/17/91) with best params")
    log.info("=" * 70)

    oof, metrics = full_cv(best_params, X_d, y_d, pairs_ok, label="d6_DF9_DMAP4C_optuna")

    np.savez(out_dir / "oof_d6_optuna.npz", oof=oof)
    pairs_ok[["compound_A","compound_B","delta_pact","family_id"]].assign(
        oof_pred=oof).to_csv(out_dir / "oof_d6_optuna.csv", index=False)
    log.info(f"  OOF saved → {out_dir}/oof_d6_optuna.csv")

    # ── PHASE 3: Re-ensemble ─────────────────────────────────────────────
    log.info("\n" + "=" * 70)
    log.info("PHASE 3 — Re-ensemble with d6_optuna + prev top models")
    log.info("=" * 70)
    best_ens = try_reensemble(oof, pairs_ok, project_root)

    # ── FINAL SUMMARY ─────────────────────────────────────────────────────
    log.info("\n" + "=" * 70)
    log.info("FINAL SUMMARY")
    log.info("=" * 70)
    log.info(f"  Prev best single   (d6 default)   {PREV_BEST_SINGLE:.4f}")
    log.info(f"  This run  single   (d6 optuna)     {metrics['auc10']:.4f}  "
             f"{'🏆 NEW SINGLE BEST' if metrics['auc10'] > PREV_BEST_SINGLE else ''}")
    log.info(f"  Prev best ensemble (top4)          {PREV_BEST_ENSEMBLE:.4f}")
    if best_ens:
        log.info(f"  This run  ensemble                {best_ens:.4f}  "
                 f"{'🏆 NEW ENSEMBLE BEST' if best_ens > PREV_BEST_ENSEMBLE else ''}")
    log.info(f"  Direction:  {metrics['dir']*100:.2f}%")
    log.info(f"  Target: 0.8000  |  Gap: {0.8 - metrics['auc10']:+.4f}")
    log.info("=" * 70)


if __name__ == "__main__":
    main()
