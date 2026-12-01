#!/usr/bin/env python3
"""
stereoatlas_formA_max.py  ·  Formulation-A MAXIMUM PUSH
=========================================================
Compound-level regression → pair-level direction / AUROC evaluation

ALGORITHM SWEEP (GroupKFold-5 × seeds [42,17,91] for every model):
  • LightGBM       — default params, all 6 feature combos
  • ExtraTrees     — all 6 feature combos  (fast, high diversity)
  • RandomForest   — top-3 combos by LGB AUROC
  • HistGradBoost  — top-3 combos (sklearn, native early-stopping)
  • LGB Optuna     — top-2 combos, multi-seed 3-fold objective (30 trials)
  • XGBoost        — best combo + ALL combo
  • CatBoost       — best combo (if installed)
  • Ridge meta     — stacks ALL OOF compound-pact predictions

Feature files (compound-level, concatenated before VT):
  F9   PyDescC Full       46 528
  F1   RDKit Chiral FP     8 192
  F10  MAP4C               1 024
  F11  ChiralDesc            666
  F2   USRCAT                 60
  F3   E3FP                1 024
  AD4  docking score           1   (from pairs_used.csv)

Validation:
  GroupKFold-5 × seeds [42, 17, 91]  (group = family_id, per compound)
  Both stereoforms of a pair share family_id → always co-occur in test fold
  Pair eval: 972 non-tied pairs, AUROC fold≥10 = primary metric

Usage:
  python scripts/stereoatlas_formA_max.py \\
      --data-dir ~/ml_ror_gamma/data \\
      [--n-optuna-trials 30] \\
      [--out-dir results/formA_max]
"""
import argparse, json, logging, time, warnings
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.ensemble import (ExtraTreesRegressor, RandomForestRegressor,
                              HistGradientBoostingRegressor)
from sklearn.feature_selection import VarianceThreshold
from sklearn.linear_model import RidgeCV
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import GroupKFold
import lightgbm as lgb

warnings.filterwarnings("ignore")
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    datefmt="%Y-%m-%d %H:%M:%S",
)
log = logging.getLogger(__name__)

# ── Constants ────────────────────────────────────────────────────────────────
SEEDS       = [42, 17, 91]
N_SPLITS    = 5
FOLD10_THR  = 1.0            # log10 units → |Δpact| ≥ 1.0 = fold ≥ 10
FOLD2_THR   = np.log10(2)    # ≈ 0.301
EPS         = 1e-8

PREV_BEST_A = 0.7203         # Run-1 baseline  (F9+AD4 compound regression)
FORM_B_BEST = 0.7909         # Form-B ensemble best
TARGET      = 0.8000

# ── Feature-combo matrix ─────────────────────────────────────────────────────
COMBOS = {
    "fA1_F9":                  ["F9"],
    "fA2_F9_MAP4C":            ["F9", "F10"],
    "fA3_F9_F1_F11":           ["F9", "F1", "F11"],
    "fA4_F9_MAP4C_F1_F11":     ["F9", "F10", "F1", "F11"],
    "fA5_ALL":                 ["F9", "F10", "F1", "F11", "F2", "F3"],
    "fA6_noF9":                ["F10", "F1", "F11", "F2", "F3"],
}

# ── Algorithm default params ─────────────────────────────────────────────────
LGB_DEFAULT = dict(
    n_estimators=800, learning_rate=0.05, num_leaves=63,
    min_child_samples=10, colsample_bytree=0.4, subsample=0.8,
    reg_alpha=0.05, reg_lambda=0.1, objective="regression", verbose=-1,
)

ET_PARAMS = dict(
    n_estimators=500, min_samples_leaf=5, max_features=0.1, n_jobs=36,
)

RF_PARAMS = dict(
    n_estimators=500, min_samples_leaf=5, max_features=0.1, n_jobs=36,
)

HGB_PARAMS = dict(
    max_iter=600, max_leaf_nodes=63, min_samples_leaf=10,
    learning_rate=0.05, l2_regularization=0.1,
    early_stopping=True, n_iter_no_change=30,
    random_state=42,
)

XGB_PARAMS = dict(
    n_estimators=1000, learning_rate=0.05, max_depth=6,
    min_child_weight=5, subsample=0.8, colsample_bytree=0.4,
    reg_alpha=0.05, reg_lambda=1.0,
    objective="reg:squarederror", tree_method="hist",
    device="cpu", verbosity=0, early_stopping_rounds=50,
)

# ── NPZ loader ───────────────────────────────────────────────────────────────
def npz_load(path):
    d = np.load(path, allow_pickle=True)   # allow_pickle=True: CIDs are stored as object arrays
    if "features" in d:
        return d["cids"].astype(str), d["features"].astype(np.float32)
    if "X" in d:
        return d["chembl_ids"].astype(str), d["X"].astype(np.float32)
    raise KeyError(f"Unknown NPZ schema at {path}: {list(d.keys())}")


def load_feature_store(data_dir: Path):
    fd = data_dir / "feature_blocks"
    specs = {
        "F9":  fd / "F9_PyDescC_Full.npz",
        "F1":  fd / "F1_rdkit_chiral_fps.npz",
        "F10": fd / "F10_MAP4C.npz",
        "F2":  fd / "F2_USRCAT.npz",
        "F3":  fd / "F3_E3FP.npz",
        "F11": fd / "F11_ChiralDesc.npz",
    }
    store = {}
    for name, path in specs.items():
        if path.exists():
            cids, X = npz_load(path)
            store[name] = {"cids": cids, "X": X}
            log.info(f"  Loaded {name}: {X.shape}")
        else:
            log.warning(f"  MISSING {name}: {path}")
    return store


# ── Build compound-level dataset ─────────────────────────────────────────────
def build_compound_ds(store, pairs_df, keys):
    """
    Returns X (n_cpd, n_feat), y (n_cpd,), cids (n_cpd,), groups (n_cpd,).
    AD4 score appended if present.  Keys not in store are silently skipped.
    Always sorted by CID so all combos return the same compound ordering.
    """
    cid2pact = {}; cid2fam = {}; cid2ad4 = {}
    for _, r in pairs_df.iterrows():
        for side in ("A", "B"):
            c = str(r[f"compound_{side}"])
            cid2pact[c] = float(r[f"pact_{side}"])
            cid2fam[c]  = r["family_id"]
            col = f"ad4_score_{side}"
            if col in pairs_df.columns:
                cid2ad4[c] = float(r[col])

    avail_keys = [k for k in keys if k in store]
    common = set(cid2pact.keys())
    for k in avail_keys:
        common &= set(store[k]["cids"])
    common = sorted(common)

    parts = []
    for k in avail_keys:
        idx = {c: i for i, c in enumerate(store[k]["cids"])}
        parts.append(store[k]["X"][[idx[c] for c in common]])
    if cid2ad4:
        parts.append(np.array([cid2ad4.get(c, 0.0) for c in common],
                               np.float32).reshape(-1, 1))

    X      = np.hstack(parts)
    y      = np.array([cid2pact[c] for c in common], np.float32)
    groups = np.array([cid2fam[c]  for c in common])
    log.info(f"  Dataset: {len(common)} cpds × {X.shape[1]} feat  (keys={avail_keys})")
    return X, y, np.array(common), groups


# ── Pair-level metrics ────────────────────────────────────────────────────────
def pair_metrics(cid2pred: dict, pairs_df: pd.DataFrame) -> dict:
    pd_, td_ = [], []
    for _, r in pairs_df.iterrows():
        cA, cB = str(r["compound_A"]), str(r["compound_B"])
        if cA in cid2pred and cB in cid2pred:
            pd_.append(cid2pred[cA] - cid2pred[cB])
            td_.append(float(r["pact_A"]) - float(r["pact_B"]))
    if not pd_:
        return {"direction": 0, "auroc_ge2": float("nan"), "auroc_ge10": float("nan")}
    pd_, td_ = np.array(pd_), np.array(td_)
    nt = np.abs(td_) > EPS
    dir_ = (np.sign(pd_[nt]) == np.sign(td_[nt])).mean() * 100

    def auc(mask):
        sub_pd, sub_td = pd_[nt][mask], td_[nt][mask]
        if len(sub_pd) < 5 or sub_td.nunique() < 2 if hasattr(sub_td, "nunique") else len(np.unique(sub_td > 0)) < 2:
            return float("nan")
        try:
            return roc_auc_score((sub_td > 0).astype(int), sub_pd)
        except Exception:
            return float("nan")

    log10f = np.abs(td_[nt])
    return {
        "n_pairs":   int(nt.sum()),
        "n_fold10":  int((log10f >= FOLD10_THR).sum()),
        "direction": dir_,
        "auroc_ge2": auc(log10f >= FOLD2_THR),
        "auroc_ge10": auc(log10f >= FOLD10_THR),
    }


# ── Generic CV dispatcher ─────────────────────────────────────────────────────
def generic_cv(X, y, groups, cids, pairs_df, make_model_fn,
               seeds=SEEDS, n_splits=N_SPLITS, tag="model",
               apply_vt=True):
    """
    Run GroupKFold-5 × seeds CV for any sklearn-compatible regressor.
    make_model_fn(seed) → fitted model with .predict()
    Returns (oof_avg, overall_metrics).
    """
    oof_sum = np.zeros(len(y))
    for seed in seeds:
        gkf      = GroupKFold(n_splits=n_splits)
        seed_oof = np.zeros(len(y))
        for fi, (tr, te) in enumerate(gkf.split(X, y, groups)):
            t0 = time.time()
            Xtr, Xte = X[tr], X[te]
            if apply_vt:
                vt  = VarianceThreshold(0.0)
                Xtr = vt.fit_transform(Xtr)
                Xte = vt.transform(Xte)
            model = make_model_fn(seed)
            model.fit(Xtr, y[tr])
            pred         = model.predict(Xte)
            seed_oof[te] = pred
            met = pair_metrics(dict(zip(cids[te], pred)), pairs_df)
            log.info(
                f"  [{tag}] s={seed} f={fi} | "
                f"Dir={met.get('direction', 0):.1f}%  "
                f"AUROC≥10={met.get('auroc_ge10', float('nan')):.4f}  "
                f"nfeat={Xtr.shape[1]}  {int(time.time()-t0)}s"
            )
        oof_sum += seed_oof
    oof_avg = oof_sum / len(seeds)
    overall = pair_metrics(dict(zip(cids, oof_avg)), pairs_df)
    log.info(
        f"  [{tag}] OOF  Dir={overall['direction']:.2f}%  "
        f"AUROC≥10={overall['auroc_ge10']:.4f}  AUROC≥2={overall['auroc_ge2']:.4f}"
    )
    return oof_avg, overall


# ── LightGBM CV (with early stopping) ────────────────────────────────────────
def lgb_cv(X, y, groups, cids, pairs_df, params,
           seeds=SEEDS, n_splits=N_SPLITS, tag="lgb", n_jobs=8):
    oof_sum = np.zeros(len(y))
    for seed in seeds:
        gkf = GroupKFold(n_splits=n_splits)
        seed_oof = np.zeros(len(y))
        for fi, (tr, te) in enumerate(gkf.split(X, y, groups)):
            t0 = time.time()
            vt   = VarianceThreshold(0.0)
            Xtr  = vt.fit_transform(X[tr]); Xte = vt.transform(X[te])
            m = lgb.LGBMRegressor(**params, n_jobs=n_jobs, random_state=seed)
            m.fit(Xtr, y[tr], eval_set=[(Xte, y[te])],
                  callbacks=[lgb.early_stopping(50, verbose=False),
                              lgb.log_evaluation(0)])
            pred = m.predict(Xte); seed_oof[te] = pred
            met = pair_metrics(dict(zip(cids[te], pred)), pairs_df)
            log.info(
                f"  [{tag}] s={seed} f={fi} | "
                f"Dir={met.get('direction',0):.1f}%  "
                f"AUROC≥10={met.get('auroc_ge10',float('nan')):.4f}  "
                f"nfeat={Xtr.shape[1]}  {int(time.time()-t0)}s"
            )
        oof_sum += seed_oof
    oof_avg = oof_sum / len(seeds)
    overall = pair_metrics(dict(zip(cids, oof_avg)), pairs_df)
    log.info(
        f"  [{tag}] OOF  Dir={overall['direction']:.2f}%  "
        f"AUROC≥10={overall['auroc_ge10']:.4f}  AUROC≥2={overall['auroc_ge2']:.4f}"
    )
    return oof_avg, overall


# ── XGBoost CV ───────────────────────────────────────────────────────────────
def xgb_cv(X, y, groups, cids, pairs_df, params,
           seeds=SEEDS, n_splits=N_SPLITS, tag="xgb"):
    try:
        import xgboost as xgb_mod
    except ImportError:
        log.warning("XGBoost not installed — skipping"); return None, {}
    oof_sum = np.zeros(len(y))
    for seed in seeds:
        gkf = GroupKFold(n_splits=n_splits)
        seed_oof = np.zeros(len(y))
        for fi, (tr, te) in enumerate(gkf.split(X, y, groups)):
            t0 = time.time()
            vt  = VarianceThreshold(0.0)
            Xtr = vt.fit_transform(X[tr]); Xte = vt.transform(X[te])
            m = xgb_mod.XGBRegressor(**params, random_state=seed, n_jobs=8)
            m.fit(Xtr, y[tr], eval_set=[(Xte, y[te])], verbose=False)
            pred = m.predict(Xte); seed_oof[te] = pred
            met = pair_metrics(dict(zip(cids[te], pred)), pairs_df)
            log.info(
                f"  [{tag}] s={seed} f={fi} | "
                f"Dir={met.get('direction',0):.1f}%  "
                f"AUROC≥10={met.get('auroc_ge10',float('nan')):.4f}  "
                f"{int(time.time()-t0)}s"
            )
        oof_sum += seed_oof
    oof_avg = oof_sum / len(seeds)
    overall = pair_metrics(dict(zip(cids, oof_avg)), pairs_df)
    log.info(
        f"  [{tag}] OOF  Dir={overall['direction']:.2f}%  "
        f"AUROC≥10={overall['auroc_ge10']:.4f}"
    )
    return oof_avg, overall


# ── CatBoost CV ──────────────────────────────────────────────────────────────
def catboost_cv(X, y, groups, cids, pairs_df,
                seeds=SEEDS, n_splits=N_SPLITS, tag="catboost"):
    try:
        from catboost import CatBoostRegressor
    except ImportError:
        log.warning("CatBoost not installed — skipping"); return None, {}
    CB_PARAMS = dict(
        iterations=1000, learning_rate=0.05, depth=6,
        l2_leaf_reg=3, colsample_bylevel=0.7,
        early_stopping_rounds=50, verbose=0, thread_count=8,
    )
    oof_sum = np.zeros(len(y))
    for seed in seeds:
        gkf = GroupKFold(n_splits=n_splits)
        seed_oof = np.zeros(len(y))
        for fi, (tr, te) in enumerate(gkf.split(X, y, groups)):
            t0 = time.time()
            vt  = VarianceThreshold(0.0)
            Xtr = vt.fit_transform(X[tr]); Xte = vt.transform(X[te])
            m = CatBoostRegressor(**CB_PARAMS, random_seed=seed)
            m.fit(Xtr, y[tr], eval_set=(Xte, y[te]))
            pred = m.predict(Xte); seed_oof[te] = pred
            met = pair_metrics(dict(zip(cids[te], pred)), pairs_df)
            log.info(
                f"  [{tag}] s={seed} f={fi} | "
                f"Dir={met.get('direction',0):.1f}%  "
                f"AUROC≥10={met.get('auroc_ge10',float('nan')):.4f}  "
                f"{int(time.time()-t0)}s"
            )
        oof_sum += seed_oof
    oof_avg = oof_sum / len(seeds)
    overall = pair_metrics(dict(zip(cids, oof_avg)), pairs_df)
    log.info(
        f"  [{tag}] OOF  Dir={overall['direction']:.2f}%  "
        f"AUROC≥10={overall['auroc_ge10']:.4f}"
    )
    return oof_avg, overall


# ── Optuna (multi-seed 3-fold LGB objective) ──────────────────────────────────
def run_optuna(X, y, groups, cids, pairs_df,
               n_trials=30, opt_seeds=(42, 17), opt_folds=3, tag="opt"):
    try:
        import optuna
        optuna.logging.set_verbosity(optuna.logging.WARNING)
    except ImportError:
        log.warning("Optuna not installed"); return LGB_DEFAULT.copy(), 0.0

    def objective(trial):
        p = dict(
            n_estimators      = trial.suggest_int("n_estimators", 200, 1500),
            num_leaves        = trial.suggest_int("num_leaves", 20, 150),
            min_child_samples = trial.suggest_int("min_child_samples", 5, 50),
            learning_rate     = trial.suggest_float("learning_rate", 0.01, 0.15, log=True),
            colsample_bytree  = trial.suggest_float("colsample_bytree", 0.25, 0.9),
            subsample         = trial.suggest_float("subsample", 0.5, 1.0),
            reg_alpha         = trial.suggest_float("reg_alpha", 1e-4, 2.0, log=True),
            reg_lambda        = trial.suggest_float("reg_lambda", 1e-4, 2.0, log=True),
            objective="regression", verbose=-1,
        )
        scores = []
        for seed in opt_seeds:
            gkf = GroupKFold(n_splits=opt_folds)
            oof = np.zeros(len(y))
            for tr, te in gkf.split(X, y, groups):
                vt  = VarianceThreshold(0.0)
                Xtr = vt.fit_transform(X[tr]); Xte = vt.transform(X[te])
                m   = lgb.LGBMRegressor(**p, n_jobs=4, random_state=seed)
                m.fit(Xtr, y[tr], eval_set=[(Xte, y[te])],
                      callbacks=[lgb.early_stopping(30, verbose=False),
                                  lgb.log_evaluation(0)])
                oof[te] = m.predict(Xte)
            met = pair_metrics(dict(zip(cids, oof)), pairs_df)
            v   = met.get("auroc_ge10", 0.0)
            scores.append(0.0 if np.isnan(v) else v)
        return float(np.mean(scores))

    study = optuna.create_study(direction="maximize",
                                sampler=optuna.samplers.TPESampler(seed=42))
    study.optimize(objective, n_trials=n_trials, n_jobs=1, show_progress_bar=False)
    best = study.best_params
    best.update({"objective": "regression", "verbose": -1})
    log.info(f"  [{tag}] best AUROC≥10={study.best_value:.4f}  params={best}")
    return best, study.best_value


# ── Ridge meta-ensemble ───────────────────────────────────────────────────────
def meta_ensemble(oof_store: dict, cid2pact: dict, pairs_df: pd.DataFrame):
    """
    oof_store: {tag: (cids_arr, oof_pact_arr)}
    All arrays that share the same cid set are aligned and stacked.
    RidgeCV learns optimal blend weights.
    """
    all_cids = sorted(set.intersection(*[set(c) for c, _ in oof_store.values()]))
    if len(all_cids) == 0:
        log.warning("  Meta-ensemble: no common compounds — using union with NaN fill")
        all_cids = sorted({c for cids, _ in oof_store.values() for c in cids})

    valid = [c for c in all_cids if c in cid2pact]
    y_meta = np.array([cid2pact[c] for c in valid])

    cols, tags = [], []
    for tag, (cids_arr, oof_arr) in oof_store.items():
        c2o = dict(zip(cids_arr, oof_arr))
        col = np.array([c2o.get(c, np.nan) for c in valid])
        col[np.isnan(col)] = np.nanmean(col)
        cols.append(col); tags.append(tag)

    Xmeta = np.column_stack(cols)
    log.info(f"  Meta OOF matrix: {Xmeta.shape}  n_models={len(tags)}")

    meta = RidgeCV(alphas=np.logspace(-3, 3, 13))
    meta.fit(Xmeta, y_meta)
    log.info(f"  Ridge alpha={meta.alpha_:.4f}")
    log.info(f"  Model weights: { {t: round(float(w),4) for t,w in zip(tags, meta.coef_)} }")

    meta_pred = meta.predict(Xmeta)
    met = pair_metrics(dict(zip(valid, meta_pred)), pairs_df)
    log.info(
        f"  [meta_ridge] OOF Dir={met['direction']:.2f}%  "
        f"AUROC≥10={met['auroc_ge10']:.4f}  AUROC≥2={met['auroc_ge2']:.4f}"
    )
    return met, dict(zip(tags, meta.coef_.tolist()))


# ── Leaderboard printer ───────────────────────────────────────────────────────
def print_lb(lb: list, title="LEADERBOARD"):
    df = pd.DataFrame(lb).sort_values("auroc_ge10", ascending=False)
    log.info("\n" + "=" * 75)
    log.info(f"  {title}")
    log.info("=" * 75)
    log.info(f"  {'Tag':<45} {'Dir%':>7} {'AUROC≥10':>10} {'AUROC≥2':>10}")
    log.info(f"  {'-'*72}")
    for _, r in df.iterrows():
        flag = " ←BEST" if r["tag"] == df.iloc[0]["tag"] else ""
        log.info(
            f"  {str(r['tag']):<45} {r['direction']:7.2f}%"
            f"  {r['auroc_ge10']:9.4f}  {r.get('auroc_ge2', float('nan')):9.4f}{flag}"
        )
    log.info(f"  {'── Baselines ──'}")
    log.info(f"  {'Prev best Form A (F9+AD4 Run-1)':<45} {'':>7}  {PREV_BEST_A:9.4f}")
    log.info(f"  {'Form B ensemble best':<45} {'':>7}  {FORM_B_BEST:9.4f}")
    log.info(f"  {'Target':<45} {'':>7}  {TARGET:9.4f}")
    log.info("=" * 75)
    return df


# ── Main ─────────────────────────────────────────────────────────────────────
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-dir",          required=True)
    ap.add_argument("--n-optuna-trials",   type=int, default=30)
    ap.add_argument("--out-dir",           default="results/formA_max")
    ap.add_argument("--skip-optuna",       action="store_true")
    ap.add_argument("--skip-xgb",          action="store_true")
    ap.add_argument("--skip-catboost",     action="store_true")
    args = ap.parse_args()

    data_dir = Path(args.data_dir).expanduser()
    out_dir  = Path(args.out_dir); out_dir.mkdir(parents=True, exist_ok=True)

    log.info("=" * 75)
    log.info("stereoatlas_formA_max.py — FORMULATION A: ALL ALGORITHMS MAX PUSH")
    log.info(f"  Prev Form A best : AUROC≥10 = {PREV_BEST_A}")
    log.info(f"  Form B best      : AUROC≥10 = {FORM_B_BEST}")
    log.info(f"  Target           : AUROC≥10 = {TARGET}")
    log.info("=" * 75)

    # Load data
    pairs_df = pd.read_csv(data_dir / "cohort/pairs_used.csv")
    if "compound_A" not in pairs_df.columns:
        pairs_df = pairs_df.rename(columns={"chembl_id_A": "compound_A",
                                            "chembl_id_B": "compound_B"})
    pairs_df["compound_A"] = pairs_df["compound_A"].astype(str)
    pairs_df["compound_B"] = pairs_df["compound_B"].astype(str)
    log.info(f"Pairs: {len(pairs_df)}")

    store = load_feature_store(data_dir)

    # Build cid2pact for meta-ensemble
    cid2pact = {}
    for _, r in pairs_df.iterrows():
        cid2pact[str(r["compound_A"])] = float(r["pact_A"])
        cid2pact[str(r["compound_B"])] = float(r["pact_B"])

    leaderboard = []
    oof_store   = {}   # tag → (cids_arr, oof_pact_arr)

    # ─────────────────────────────────────────────────────────────────────────
    # SWEEP 1 — LightGBM (default params) × all combos
    # ─────────────────────────────────────────────────────────────────────────
    log.info("\n" + "=" * 75)
    log.info("SWEEP 1 — LightGBM default × ALL combos")
    log.info("=" * 75)
    for combo, keys in COMBOS.items():
        tag = f"lgb_{combo}"
        log.info(f"\n── {tag}")
        X, y, cids, groups = build_compound_ds(store, pairs_df, keys)
        oof, met = lgb_cv(X, y, groups, cids, pairs_df, LGB_DEFAULT, tag=tag)
        leaderboard.append({"tag": tag, **met})
        oof_store[tag] = (cids, oof)

    lb1 = pd.DataFrame(leaderboard).sort_values("auroc_ge10", ascending=False)
    lb1.to_csv(out_dir / "sweep1_lgb.csv", index=False)
    print_lb(leaderboard, "SWEEP 1 — LGB default")

    # Rank combos for later sweeps
    combo_rank = lb1["tag"].str.replace("lgb_", "", regex=False).tolist()

    # ─────────────────────────────────────────────────────────────────────────
    # SWEEP 2 — ExtraTrees × all combos
    # ─────────────────────────────────────────────────────────────────────────
    log.info("\n" + "=" * 75)
    log.info("SWEEP 2 — ExtraTrees (n=500, max_features=0.1, n_jobs=36) × ALL combos")
    log.info("=" * 75)
    for combo, keys in COMBOS.items():
        tag = f"et_{combo}"
        log.info(f"\n── {tag}")
        X, y, cids, groups = build_compound_ds(store, pairs_df, keys)
        def make_et(seed, _p=ET_PARAMS):
            return ExtraTreesRegressor(**_p, random_state=seed)
        oof, met = generic_cv(X, y, groups, cids, pairs_df, make_et, tag=tag)
        leaderboard.append({"tag": tag, **met})
        oof_store[tag] = (cids, oof)

    lb2 = pd.DataFrame(leaderboard).sort_values("auroc_ge10", ascending=False)
    lb2.to_csv(out_dir / "sweep2_et.csv", index=False)
    print_lb(leaderboard, "SWEEP 1+2 — LGB + ExtraTrees")

    # ─────────────────────────────────────────────────────────────────────────
    # SWEEP 3 — RandomForest × top-3 combos
    # ─────────────────────────────────────────────────────────────────────────
    log.info("\n" + "=" * 75)
    log.info("SWEEP 3 — RandomForest (n=500, max_features=0.1, n_jobs=36) × top-3 combos")
    log.info("=" * 75)
    top3_combos = combo_rank[:3]
    for combo in top3_combos:
        if combo not in COMBOS:
            continue
        tag = f"rf_{combo}"
        log.info(f"\n── {tag}")
        X, y, cids, groups = build_compound_ds(store, pairs_df, COMBOS[combo])
        def make_rf(seed, _p=RF_PARAMS):
            return RandomForestRegressor(**_p, random_state=seed)
        oof, met = generic_cv(X, y, groups, cids, pairs_df, make_rf, tag=tag)
        leaderboard.append({"tag": tag, **met})
        oof_store[tag] = (cids, oof)

    lb3 = pd.DataFrame(leaderboard).sort_values("auroc_ge10", ascending=False)
    lb3.to_csv(out_dir / "sweep3_rf.csv", index=False)

    # ─────────────────────────────────────────────────────────────────────────
    # SWEEP 4 — HistGradientBoosting × top-3 combos
    # ─────────────────────────────────────────────────────────────────────────
    log.info("\n" + "=" * 75)
    log.info("SWEEP 4 — HistGradientBoosting (sklearn, native early-stop) × top-3 combos")
    log.info("=" * 75)
    for combo in top3_combos:
        if combo not in COMBOS:
            continue
        tag = f"hgb_{combo}"
        log.info(f"\n── {tag}")
        X, y, cids, groups = build_compound_ds(store, pairs_df, COMBOS[combo])
        def make_hgb(seed, _p=HGB_PARAMS):
            p2 = dict(_p); p2["random_state"] = seed
            return HistGradientBoostingRegressor(**p2)
        oof, met = generic_cv(X, y, groups, cids, pairs_df, make_hgb, tag=tag,
                              apply_vt=True)
        leaderboard.append({"tag": tag, **met})
        oof_store[tag] = (cids, oof)

    lb4 = pd.DataFrame(leaderboard).sort_values("auroc_ge10", ascending=False)
    lb4.to_csv(out_dir / "sweep4_hgb.csv", index=False)
    print_lb(leaderboard, "SWEEPS 1-4")

    # ─────────────────────────────────────────────────────────────────────────
    # SWEEP 5 — Optuna-tuned LGB × top-2 combos
    # ─────────────────────────────────────────────────────────────────────────
    if not args.skip_optuna:
        log.info("\n" + "=" * 75)
        log.info(f"SWEEP 5 — Optuna LGB ({args.n_optuna_trials} trials) × top-2 combos")
        log.info("=" * 75)
        top2_combos = combo_rank[:2]
        opt_params_saved = {}
        for combo in top2_combos:
            if combo not in COMBOS:
                continue
            log.info(f"\n── Optuna: {combo}")
            X, y, cids, groups = build_compound_ds(store, pairs_df, COMBOS[combo])
            opt_p, opt_val = run_optuna(X, y, groups, cids, pairs_df,
                                        n_trials=args.n_optuna_trials,
                                        tag=f"opt_{combo}")
            opt_params_saved[combo] = opt_p

            tag = f"lgb_opt_{combo}"
            log.info(f"\n── Full CV with Optuna params: {tag}")
            oof, met = lgb_cv(X, y, groups, cids, pairs_df, opt_p, tag=tag)
            leaderboard.append({"tag": tag, **met})
            oof_store[tag] = (cids, oof)

        with open(out_dir / "optuna_params_formA.json", "w") as f:
            json.dump(opt_params_saved, f, indent=2)
    else:
        log.info("\nSKIPPING Optuna")

    # ─────────────────────────────────────────────────────────────────────────
    # SWEEP 6 — XGBoost × best combo + ALL combo
    # ─────────────────────────────────────────────────────────────────────────
    if not args.skip_xgb:
        log.info("\n" + "=" * 75)
        log.info("SWEEP 6 — XGBoost × best combo + ALL combo")
        log.info("=" * 75)
        xgb_combos = list(dict.fromkeys([combo_rank[0], "fA5_ALL"]))
        for combo in xgb_combos:
            if combo not in COMBOS:
                continue
            tag = f"xgb_{combo}"
            log.info(f"\n── {tag}")
            X, y, cids, groups = build_compound_ds(store, pairs_df, COMBOS[combo])
            oof, met = xgb_cv(X, y, groups, cids, pairs_df, XGB_PARAMS, tag=tag)
            if oof is not None:
                leaderboard.append({"tag": tag, **met})
                oof_store[tag] = (cids, oof)
    else:
        log.info("\nSKIPPING XGBoost")

    # ─────────────────────────────────────────────────────────────────────────
    # SWEEP 7 — CatBoost × best combo
    # ─────────────────────────────────────────────────────────────────────────
    if not args.skip_catboost:
        log.info("\n" + "=" * 75)
        log.info("SWEEP 7 — CatBoost × best combo")
        log.info("=" * 75)
        combo = combo_rank[0]
        if combo in COMBOS:
            tag = f"catboost_{combo}"
            log.info(f"\n── {tag}")
            X, y, cids, groups = build_compound_ds(store, pairs_df, COMBOS[combo])
            oof, met = catboost_cv(X, y, groups, cids, pairs_df, tag=tag)
            if oof is not None:
                leaderboard.append({"tag": tag, **met})
                oof_store[tag] = (cids, oof)
    else:
        log.info("\nSKIPPING CatBoost")

    # ─────────────────────────────────────────────────────────────────────────
    # SWEEP 8 — Ridge meta-ensemble on ALL OOF predictions
    # ─────────────────────────────────────────────────────────────────────────
    log.info("\n" + "=" * 75)
    log.info(f"SWEEP 8 — Ridge meta-ensemble on {len(oof_store)} OOF predictions")
    log.info("=" * 75)

    if len(oof_store) >= 2:
        met_meta, coefs = meta_ensemble(oof_store, cid2pact, pairs_df)
        leaderboard.append({"tag": "fA_meta_ridge_ALL", **met_meta})
        with open(out_dir / "meta_coefs_formA.json", "w") as f:
            json.dump(coefs, f, indent=2)

        # Also try meta on top-5 OOF only (avoid noise from bad models)
        lb_now = pd.DataFrame(leaderboard).sort_values("auroc_ge10", ascending=False)
        top5_tags = [t for t in lb_now.iloc[:5]["tag"] if t in oof_store]
        if len(top5_tags) >= 2:
            top5_store = {t: oof_store[t] for t in top5_tags}
            met_top5, coefs_top5 = meta_ensemble(top5_store, cid2pact, pairs_df)
            met_top5_tagged = {"tag": "fA_meta_ridge_top5", **met_top5}
            leaderboard.append(met_top5_tagged)
            with open(out_dir / "meta_coefs_top5_formA.json", "w") as f:
                json.dump(coefs_top5, f, indent=2)
    else:
        log.warning("  Not enough OOF predictions for meta-ensemble")

    # ─────────────────────────────────────────────────────────────────────────
    # Final leaderboard
    # ─────────────────────────────────────────────────────────────────────────
    lb_final = pd.DataFrame(leaderboard).sort_values("auroc_ge10", ascending=False)
    lb_final.to_csv(out_dir / "leaderboard_formA_ALL.csv", index=False)
    print_lb(leaderboard, "FINAL LEADERBOARD — FORMULATION A  (ALL ALGORITHMS)")

    best = lb_final.iloc[0]
    log.info(f"\n🏆  BEST: {best['tag']}  AUROC≥10={best['auroc_ge10']:.4f}  Dir={best['direction']:.2f}%")
    if best["auroc_ge10"] >= TARGET:
        log.info("  ✅ TARGET 0.8000 ACHIEVED!")
    else:
        log.info(f"  Gap to target: {TARGET - best['auroc_ge10']:.4f}")


if __name__ == "__main__":
    main()
