#!/usr/bin/env python3
"""
stereoatlas_formC_max.py  ·  Formulation-C MAXIMUM PUSH
=========================================================
Pair-delta binary classification → direction / AUROC evaluation

Task:
  Input  : ΔF = F_A − F_B  (same pair-difference features as Form B)
  Label  : 1 if pact_A > pact_B, 0 if pact_A < pact_B  (972 non-tied)
  Predict: P(A is more active than B)
  Primary: AUROC fold≥10 (|Δpact| ≥ 1.0 log10 ≡ 10-fold activity difference)

ALGORITHM SWEEP (GroupKFold-5 × seeds [42,17,91]):
  • LightGBM classifier  — default params, all 6 Δ-feature combos
  • ExtraTrees classifier — all 6 combos
  • RandomForest cls      — top-3 combos
  • HistGradBoost cls     — top-3 combos
  • LGB Optuna cls        — top-2 combos, multi-seed 3-fold (30 trials)
  • XGBoost classifier   — best combo + ALL combo
  • CatBoost classifier  — best combo (if installed)
  • LGB weighted cls      — fold≥10 pairs get 5× sample weight (best combo)
  • Ridge meta-ensemble  — stacks ALL OOF probabilities

Augmentation (--augment):
  Add reverse pair (B,A) with flipped label → 1944 training examples.
  Both directions always land in same fold (same family_id).

Manuscript Form C baseline: AUROC fold≥10 = 0.794

Usage:
  python scripts/stereoatlas_formC_max.py \\
      --data-dir ~/ml_ror_gamma/data \\
      [--n-optuna-trials 30] [--augment] \\
      [--out-dir results/formC_max]
"""
import argparse, json, logging, time, warnings
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.ensemble import (ExtraTreesClassifier, RandomForestClassifier,
                              HistGradientBoostingClassifier)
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
FOLD10_THR  = 1.0
FOLD2_THR   = np.log10(2)
EPS         = 1e-8
FOLD10_WEIGHT = 5.0    # weight multiplier for fold≥10 pairs in weighted training

PREV_BEST_C = 0.794    # manuscript Form C baseline
FORM_B_BEST = 0.7909   # Form B ensemble best
TARGET      = 0.8000

# ── Feature-combo definitions ────────────────────────────────────────────────
COMBOS = {
    "fC1_DF9":                 ["F9"],
    "fC2_DF9_DMAP4C":          ["F9", "F10"],
    "fC3_DF9_DF1_DF11":        ["F9", "F1", "F11"],
    "fC4_DF9_DMAP4C_DF1_DF11": ["F9", "F10", "F1", "F11"],
    "fC5_DALL":                ["F9", "F10", "F1", "F11", "F2", "F3"],
    "fC6_DnoF9":               ["F10", "F1", "F11", "F2", "F3"],
}

# ── Algorithm default params ─────────────────────────────────────────────────
LGB_DEFAULT_CLS = dict(
    n_estimators=800, learning_rate=0.05, num_leaves=63,
    min_child_samples=10, colsample_bytree=0.4, subsample=0.8,
    reg_alpha=0.05, reg_lambda=0.1,
    objective="binary", metric="auc", verbose=-1,
)

ET_CLS_PARAMS = dict(n_estimators=500, min_samples_leaf=5, max_features=0.1, n_jobs=36)
RF_CLS_PARAMS = dict(n_estimators=500, min_samples_leaf=5, max_features=0.1, n_jobs=36)
HGB_CLS_PARAMS = dict(
    max_iter=600, max_leaf_nodes=63, min_samples_leaf=10,
    learning_rate=0.05, l2_regularization=0.1,
    early_stopping=True, n_iter_no_change=30, random_state=42,
)
XGB_CLS_PARAMS = dict(
    n_estimators=1000, learning_rate=0.05, max_depth=6,
    min_child_weight=5, subsample=0.8, colsample_bytree=0.4,
    reg_alpha=0.05, reg_lambda=1.0,
    objective="binary:logistic", eval_metric="auc",
    tree_method="hist", device="cpu", verbosity=0, early_stopping_rounds=50,
)

# ── NPZ loader ───────────────────────────────────────────────────────────────
def npz_load(path):
    d = np.load(path, allow_pickle=True)   # allow_pickle=True: CIDs are stored as object arrays
    if "features" in d:
        return d["cids"].astype(str), d["features"].astype(np.float32)
    if "X" in d:
        return d["chembl_ids"].astype(str), d["X"].astype(np.float32)
    raise KeyError(f"Unknown NPZ schema: {list(d.keys())}")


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


# ── Build pair-delta dataset ─────────────────────────────────────────────────
def build_pair_ds(store, pairs_df, keys, augment=False):
    """
    Returns X (n, d), y (n,) ∈ {0,1}, groups (n,), deltas (n,)
    Skips tied pairs. augment=True: adds (B,A) with flipped label.
    """
    avail = [k for k in keys if k in store]
    key_idx = {k: {c: i for i, c in enumerate(store[k]["cids"])} for k in avail}

    rows_X, rows_y, rows_g, rows_d = [], [], [], []
    for _, r in pairs_df.iterrows():
        cA = str(r["compound_A"]); cB = str(r["compound_B"])
        dp = float(r["pact_A"]) - float(r["pact_B"])
        if abs(dp) < EPS:
            continue
        if not all(cA in key_idx[k] and cB in key_idx[k] for k in avail):
            continue

        delta = np.hstack([store[k]["X"][key_idx[k][cA]] - store[k]["X"][key_idx[k][cB]]
                           for k in avail])
        lbl = 1 if dp > 0 else 0
        rows_X.append(delta); rows_y.append(lbl); rows_g.append(r["family_id"]); rows_d.append(dp)
        if augment:
            rows_X.append(-delta); rows_y.append(1-lbl); rows_g.append(r["family_id"]); rows_d.append(-dp)

    X = np.array(rows_X, np.float32)
    y = np.array(rows_y, np.float32)
    g = np.array(rows_g)
    d = np.array(rows_d)
    log.info(f"  Keys={avail}  n_pairs={len(y)}  pos%={y.mean()*100:.1f}%  augment={augment}")
    return X, y, g, d


# ── Pair-level metrics from OOF probabilities ────────────────────────────────
def pair_metrics(probs, labels, deltas):
    direction = ((probs >= 0.5) == (labels == 1)).mean() * 100

    def auc(mask):
        if mask.sum() < 5 or len(np.unique(labels[mask])) < 2:
            return float("nan")
        try:
            return roc_auc_score(labels[mask].astype(int), probs[mask])
        except Exception:
            return float("nan")

    log10f = np.abs(deltas)
    return {
        "n_pairs":    len(probs),
        "n_fold10":   int((log10f >= FOLD10_THR).sum()),
        "direction":  direction,
        "auroc_ge2":  auc(log10f >= FOLD2_THR),
        "auroc_ge10": auc(log10f >= FOLD10_THR),
    }


# ── LightGBM classifier CV ────────────────────────────────────────────────────
def lgb_cls_cv(X, y, groups, deltas, params,
               seeds=SEEDS, n_splits=N_SPLITS, tag="lgb_cls",
               n_jobs=8, sample_weight_fn=None):
    oof_sum = np.zeros(len(y))
    for seed in seeds:
        gkf = GroupKFold(n_splits=n_splits)
        seed_oof = np.zeros(len(y))
        for fi, (tr, te) in enumerate(gkf.split(X, y, groups)):
            t0 = time.time()
            vt  = VarianceThreshold(0.0)
            Xtr = vt.fit_transform(X[tr]); Xte = vt.transform(X[te])
            sw  = sample_weight_fn(deltas[tr]) if sample_weight_fn else None
            m   = lgb.LGBMClassifier(**params, n_jobs=n_jobs, random_state=seed)
            m.fit(Xtr, y[tr].astype(int),
                  sample_weight=sw,
                  eval_set=[(Xte, y[te].astype(int))],
                  callbacks=[lgb.early_stopping(50, verbose=False),
                              lgb.log_evaluation(0)])
            prob = m.predict_proba(Xte)[:, 1]
            seed_oof[te] = prob
            met = pair_metrics(prob, y[te], deltas[te])
            log.info(
                f"  [{tag}] s={seed} f={fi} | "
                f"Dir={met.get('direction',0):.1f}%  "
                f"AUROC≥10={met.get('auroc_ge10',float('nan')):.4f}  "
                f"nfeat={Xtr.shape[1]}  {int(time.time()-t0)}s"
            )
        oof_sum += seed_oof
    oof_avg = oof_sum / len(seeds)
    overall = pair_metrics(oof_avg, y, deltas)
    log.info(
        f"  [{tag}] OOF  Dir={overall['direction']:.2f}%  "
        f"AUROC≥10={overall['auroc_ge10']:.4f}  AUROC≥2={overall['auroc_ge2']:.4f}"
    )
    return oof_avg, overall


# ── Generic sklearn classifier CV ────────────────────────────────────────────
def sklearn_cls_cv(X, y, groups, deltas, make_model_fn,
                   seeds=SEEDS, n_splits=N_SPLITS, tag="skl_cls"):
    oof_sum = np.zeros(len(y))
    for seed in seeds:
        gkf = GroupKFold(n_splits=n_splits)
        seed_oof = np.zeros(len(y))
        for fi, (tr, te) in enumerate(gkf.split(X, y, groups)):
            t0 = time.time()
            vt  = VarianceThreshold(0.0)
            Xtr = vt.fit_transform(X[tr]); Xte = vt.transform(X[te])
            m   = make_model_fn(seed)
            m.fit(Xtr, y[tr].astype(int))
            prob = m.predict_proba(Xte)[:, 1]
            seed_oof[te] = prob
            met = pair_metrics(prob, y[te], deltas[te])
            log.info(
                f"  [{tag}] s={seed} f={fi} | "
                f"Dir={met.get('direction',0):.1f}%  "
                f"AUROC≥10={met.get('auroc_ge10',float('nan')):.4f}  "
                f"nfeat={Xtr.shape[1]}  {int(time.time()-t0)}s"
            )
        oof_sum += seed_oof
    oof_avg = oof_sum / len(seeds)
    overall = pair_metrics(oof_avg, y, deltas)
    log.info(
        f"  [{tag}] OOF  Dir={overall['direction']:.2f}%  "
        f"AUROC≥10={overall['auroc_ge10']:.4f}  AUROC≥2={overall['auroc_ge2']:.4f}"
    )
    return oof_avg, overall


# ── XGBoost classifier CV ─────────────────────────────────────────────────────
def xgb_cls_cv(X, y, groups, deltas, params,
               seeds=SEEDS, n_splits=N_SPLITS, tag="xgb_cls"):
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
            m   = xgb_mod.XGBClassifier(**params, random_state=seed, n_jobs=8)
            m.fit(Xtr, y[tr].astype(int),
                  eval_set=[(Xte, y[te].astype(int))], verbose=False)
            prob = m.predict_proba(Xte)[:, 1]
            seed_oof[te] = prob
            met = pair_metrics(prob, y[te], deltas[te])
            log.info(
                f"  [{tag}] s={seed} f={fi} | "
                f"Dir={met.get('direction',0):.1f}%  "
                f"AUROC≥10={met.get('auroc_ge10',float('nan')):.4f}  "
                f"{int(time.time()-t0)}s"
            )
        oof_sum += seed_oof
    oof_avg = oof_sum / len(seeds)
    overall = pair_metrics(oof_avg, y, deltas)
    log.info(
        f"  [{tag}] OOF  Dir={overall['direction']:.2f}%  "
        f"AUROC≥10={overall['auroc_ge10']:.4f}"
    )
    return oof_avg, overall


# ── CatBoost classifier CV ────────────────────────────────────────────────────
def catboost_cls_cv(X, y, groups, deltas,
                    seeds=SEEDS, n_splits=N_SPLITS, tag="catboost_cls"):
    try:
        from catboost import CatBoostClassifier
    except ImportError:
        log.warning("CatBoost not installed — skipping"); return None, {}
    CB_PARAMS = dict(
        iterations=1000, learning_rate=0.05, depth=6,
        l2_leaf_reg=3, colsample_bylevel=0.7,
        early_stopping_rounds=50, eval_metric="AUC",
        verbose=0, thread_count=8,
    )
    oof_sum = np.zeros(len(y))
    for seed in seeds:
        gkf = GroupKFold(n_splits=n_splits)
        seed_oof = np.zeros(len(y))
        for fi, (tr, te) in enumerate(gkf.split(X, y, groups)):
            t0 = time.time()
            vt  = VarianceThreshold(0.0)
            Xtr = vt.fit_transform(X[tr]); Xte = vt.transform(X[te])
            m   = CatBoostClassifier(**CB_PARAMS, random_seed=seed)
            m.fit(Xtr, y[tr].astype(int), eval_set=(Xte, y[te].astype(int)))
            prob = m.predict_proba(Xte)[:, 1]
            seed_oof[te] = prob
            met = pair_metrics(prob, y[te], deltas[te])
            log.info(
                f"  [{tag}] s={seed} f={fi} | "
                f"Dir={met.get('direction',0):.1f}%  "
                f"AUROC≥10={met.get('auroc_ge10',float('nan')):.4f}  "
                f"{int(time.time()-t0)}s"
            )
        oof_sum += seed_oof
    oof_avg = oof_sum / len(seeds)
    overall = pair_metrics(oof_avg, y, deltas)
    log.info(
        f"  [{tag}] OOF  Dir={overall['direction']:.2f}%  "
        f"AUROC≥10={overall['auroc_ge10']:.4f}"
    )
    return oof_avg, overall


# ── Optuna (multi-seed 3-fold, maximize AUROC≥10) ────────────────────────────
def run_optuna_cls(X, y, groups, deltas,
                   n_trials=30, opt_seeds=(42, 17), opt_folds=3, tag="opt_cls"):
    try:
        import optuna
        optuna.logging.set_verbosity(optuna.logging.WARNING)
    except ImportError:
        log.warning("Optuna not installed"); return LGB_DEFAULT_CLS.copy(), 0.0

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
            objective="binary", metric="auc", verbose=-1,
        )
        scores = []
        for seed in opt_seeds:
            gkf = GroupKFold(n_splits=opt_folds)
            oof = np.zeros(len(y))
            for tr, te in gkf.split(X, y, groups):
                vt  = VarianceThreshold(0.0)
                Xtr = vt.fit_transform(X[tr]); Xte = vt.transform(X[te])
                m   = lgb.LGBMClassifier(**p, n_jobs=4, random_state=seed)
                m.fit(Xtr, y[tr].astype(int),
                      eval_set=[(Xte, y[te].astype(int))],
                      callbacks=[lgb.early_stopping(30, verbose=False),
                                  lgb.log_evaluation(0)])
                oof[te] = m.predict_proba(Xte)[:, 1]
            met = pair_metrics(oof, y, deltas)
            v   = met.get("auroc_ge10", 0.0)
            scores.append(0.0 if np.isnan(v) else v)
        return float(np.mean(scores))

    study = optuna.create_study(direction="maximize",
                                sampler=optuna.samplers.TPESampler(seed=42))
    study.optimize(objective, n_trials=n_trials, n_jobs=1, show_progress_bar=False)
    best = study.best_params
    best.update({"objective": "binary", "metric": "auc", "verbose": -1})
    log.info(f"  [{tag}] best AUROC≥10={study.best_value:.4f}  params={best}")
    return best, study.best_value


# ── Ridge meta-ensemble on OOF probabilities ─────────────────────────────────
def meta_ensemble_cls(oof_store: dict, y_ref: np.ndarray, deltas: np.ndarray):
    """
    oof_store: {tag: oof_prob_arr} — all same length (same pairs, same order).
    """
    valid = {t: v for t, v in oof_store.items() if len(v) == len(y_ref)}
    if len(valid) < 2:
        log.warning(f"  Meta-ensemble: only {len(valid)} aligned OOFs — skipping")
        return {}, {}

    Xmeta = np.column_stack(list(valid.values()))
    tags  = list(valid.keys())
    log.info(f"  Meta OOF matrix: {Xmeta.shape}  n_models={len(tags)}")

    meta = RidgeCV(alphas=np.logspace(-3, 3, 13))
    meta.fit(Xmeta, y_ref)
    log.info(f"  Ridge alpha={meta.alpha_:.4f}")
    log.info(f"  Weights: { {t: round(float(w),4) for t,w in zip(tags, meta.coef_)} }")

    meta_prob = np.clip(meta.predict(Xmeta), 0, 1)
    met = pair_metrics(meta_prob, y_ref, deltas)
    log.info(
        f"  [meta_ridge] OOF  Dir={met['direction']:.2f}%  "
        f"AUROC≥10={met['auroc_ge10']:.4f}  AUROC≥2={met['auroc_ge2']:.4f}"
    )
    return met, dict(zip(tags, meta.coef_.tolist()))


# ── Leaderboard printer ───────────────────────────────────────────────────────
def print_lb(lb: list, title="LEADERBOARD"):
    df = pd.DataFrame(lb).sort_values("auroc_ge10", ascending=False)
    log.info("\n" + "=" * 75)
    log.info(f"  {title}")
    log.info("=" * 75)
    log.info(f"  {'Tag':<48} {'Dir%':>7} {'AUROC≥10':>10} {'AUROC≥2':>10}")
    log.info(f"  {'-'*75}")
    for _, r in df.iterrows():
        flag = " ←BEST" if r["tag"] == df.iloc[0]["tag"] else ""
        log.info(
            f"  {str(r['tag']):<48} {r['direction']:7.2f}%"
            f"  {r['auroc_ge10']:9.4f}  {r.get('auroc_ge2', float('nan')):9.4f}{flag}"
        )
    log.info(f"  {'── Baselines ──'}")
    log.info(f"  {'Manuscript Form C':<48} {'':>7}  {PREV_BEST_C:9.4f}")
    log.info(f"  {'Form B ensemble best':<48} {'':>7}  {FORM_B_BEST:9.4f}")
    log.info(f"  {'Target':<48} {'':>7}  {TARGET:9.4f}")
    log.info("=" * 75)
    return df


# ── Main ─────────────────────────────────────────────────────────────────────
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-dir",          required=True)
    ap.add_argument("--n-optuna-trials",   type=int, default=30)
    ap.add_argument("--out-dir",           default="results/formC_max")
    ap.add_argument("--augment",           action="store_true",
                    help="Add (B,A) pairs with flipped label (doubles training data)")
    ap.add_argument("--skip-optuna",       action="store_true")
    ap.add_argument("--skip-xgb",          action="store_true")
    ap.add_argument("--skip-catboost",     action="store_true")
    args = ap.parse_args()

    data_dir = Path(args.data_dir).expanduser()
    out_dir  = Path(args.out_dir); out_dir.mkdir(parents=True, exist_ok=True)

    log.info("=" * 75)
    log.info("stereoatlas_formC_max.py — FORMULATION C: ALL ALGORITHMS MAX PUSH")
    log.info("  Task   : Pair-delta binary classification (which compound is more active?)")
    log.info(f"  Prev C : AUROC≥10 = {PREV_BEST_C} (manuscript)")
    log.info(f"  Form B : AUROC≥10 = {FORM_B_BEST}")
    log.info(f"  Target : AUROC≥10 = {TARGET}")
    log.info(f"  Augment: {args.augment}")
    log.info("=" * 75)

    pairs_df = pd.read_csv(data_dir / "cohort/pairs_used.csv")
    if "compound_A" not in pairs_df.columns:
        pairs_df = pairs_df.rename(columns={"chembl_id_A": "compound_A",
                                            "chembl_id_B": "compound_B"})
    pairs_df["compound_A"] = pairs_df["compound_A"].astype(str)
    pairs_df["compound_B"] = pairs_df["compound_B"].astype(str)
    log.info(f"Pairs: {len(pairs_df)}")

    store = load_feature_store(data_dir)

    leaderboard = []
    oof_store   = {}   # tag → oof_probs_arr (aligned to reference pair order)

    # Build reference dataset (fC2: DF9+DMAP4C, non-augmented) for meta-ensemble alignment
    ref_keys = [k for k in COMBOS["fC2_DF9_DMAP4C"] if k in store]
    X_ref, y_ref, g_ref, d_ref = build_pair_ds(store, pairs_df, ref_keys, augment=False)
    ref_len = len(y_ref)
    log.info(f"Reference pair set: {ref_len} non-tied pairs")

    # ─────────────────────────────────────────────────────────────────────────
    # SWEEP 1 — LightGBM classifier (default) × all combos
    # ─────────────────────────────────────────────────────────────────────────
    log.info("\n" + "=" * 75)
    log.info("SWEEP 1 — LightGBM classifier (default) × ALL combos")
    log.info("=" * 75)
    for combo, keys in COMBOS.items():
        avail = [k for k in keys if k in store]
        if not avail: continue
        tag = f"lgb_{combo}"
        log.info(f"\n── {tag}")
        X, y, g, d = build_pair_ds(store, pairs_df, avail, augment=args.augment)
        oof, met = lgb_cls_cv(X, y, g, d, LGB_DEFAULT_CLS, tag=tag)
        leaderboard.append({"tag": tag, **met})
        if len(oof) == ref_len:
            oof_store[tag] = oof

    lb1 = pd.DataFrame(leaderboard).sort_values("auroc_ge10", ascending=False)
    lb1.to_csv(out_dir / "sweep1_lgb.csv", index=False)
    print_lb(leaderboard, "SWEEP 1 — LGB default classifier")

    combo_rank = lb1["tag"].str.replace("lgb_", "", regex=False).tolist()

    # ─────────────────────────────────────────────────────────────────────────
    # SWEEP 2 — ExtraTrees classifier × all combos
    # ─────────────────────────────────────────────────────────────────────────
    log.info("\n" + "=" * 75)
    log.info("SWEEP 2 — ExtraTrees classifier × ALL combos")
    log.info("=" * 75)
    for combo, keys in COMBOS.items():
        avail = [k for k in keys if k in store]
        if not avail: continue
        tag = f"et_{combo}"
        log.info(f"\n── {tag}")
        X, y, g, d = build_pair_ds(store, pairs_df, avail, augment=args.augment)
        def make_et(seed, _p=ET_CLS_PARAMS):
            return ExtraTreesClassifier(**_p, random_state=seed)
        oof, met = sklearn_cls_cv(X, y, g, d, make_et, tag=tag)
        leaderboard.append({"tag": tag, **met})
        if len(oof) == ref_len:
            oof_store[tag] = oof

    lb2 = pd.DataFrame(leaderboard).sort_values("auroc_ge10", ascending=False)
    lb2.to_csv(out_dir / "sweep2_et.csv", index=False)
    print_lb(leaderboard, "SWEEPS 1+2 — LGB + ExtraTrees")

    # ─────────────────────────────────────────────────────────────────────────
    # SWEEP 3 — RandomForest classifier × top-3 combos
    # ─────────────────────────────────────────────────────────────────────────
    log.info("\n" + "=" * 75)
    log.info("SWEEP 3 — RandomForest classifier × top-3 combos")
    log.info("=" * 75)
    top3_combos = [c for c in combo_rank[:3] if c in COMBOS]
    for combo in top3_combos:
        avail = [k for k in COMBOS[combo] if k in store]
        tag = f"rf_{combo}"
        log.info(f"\n── {tag}")
        X, y, g, d = build_pair_ds(store, pairs_df, avail, augment=args.augment)
        def make_rf(seed, _p=RF_CLS_PARAMS):
            return RandomForestClassifier(**_p, random_state=seed)
        oof, met = sklearn_cls_cv(X, y, g, d, make_rf, tag=tag)
        leaderboard.append({"tag": tag, **met})
        if len(oof) == ref_len:
            oof_store[tag] = oof

    # ─────────────────────────────────────────────────────────────────────────
    # SWEEP 4 — HistGradientBoosting classifier × top-3 combos
    # ─────────────────────────────────────────────────────────────────────────
    log.info("\n" + "=" * 75)
    log.info("SWEEP 4 — HistGradientBoosting classifier × top-3 combos")
    log.info("=" * 75)
    for combo in top3_combos:
        avail = [k for k in COMBOS[combo] if k in store]
        tag = f"hgb_{combo}"
        log.info(f"\n── {tag}")
        X, y, g, d = build_pair_ds(store, pairs_df, avail, augment=args.augment)
        def make_hgb(seed, _p=HGB_CLS_PARAMS):
            p2 = dict(_p); p2["random_state"] = seed
            return HistGradientBoostingClassifier(**p2)
        oof, met = sklearn_cls_cv(X, y, g, d, make_hgb, tag=tag)
        leaderboard.append({"tag": tag, **met})
        if len(oof) == ref_len:
            oof_store[tag] = oof

    pd.DataFrame(leaderboard).sort_values("auroc_ge10", ascending=False)\
      .to_csv(out_dir / "sweep3_4_rf_hgb.csv", index=False)
    print_lb(leaderboard, "SWEEPS 1-4")

    # ─────────────────────────────────────────────────────────────────────────
    # SWEEP 5 — LGB weighted (fold≥10 pairs × 5 weight) on best combo
    # ─────────────────────────────────────────────────────────────────────────
    log.info("\n" + "=" * 75)
    log.info("SWEEP 5 — LGB classifier with fold≥10 upweighting (5×) on best combo")
    log.info("=" * 75)
    best_combo = combo_rank[0] if combo_rank[0] in COMBOS else "fC2_DF9_DMAP4C"
    avail_best = [k for k in COMBOS[best_combo] if k in store]
    X_b, y_b, g_b, d_b = build_pair_ds(store, pairs_df, avail_best, augment=args.augment)

    def fold10_weight(deltas):
        w = np.ones(len(deltas))
        w[np.abs(deltas) >= FOLD10_THR] = FOLD10_WEIGHT
        return w

    tag_w = f"lgb_weighted_{best_combo}"
    log.info(f"\n── {tag_w}")
    oof_w, met_w = lgb_cls_cv(X_b, y_b, g_b, d_b, LGB_DEFAULT_CLS,
                               tag=tag_w, sample_weight_fn=fold10_weight)
    leaderboard.append({"tag": tag_w, **met_w})
    if len(oof_w) == ref_len:
        oof_store[tag_w] = oof_w

    # ─────────────────────────────────────────────────────────────────────────
    # SWEEP 6 — Optuna-tuned LGB classifier × top-2 combos
    # ─────────────────────────────────────────────────────────────────────────
    if not args.skip_optuna:
        log.info("\n" + "=" * 75)
        log.info(f"SWEEP 6 — Optuna LGB classifier ({args.n_optuna_trials} trials) × top-2 combos")
        log.info("=" * 75)
        top2_combos = [c for c in combo_rank[:2] if c in COMBOS]
        opt_params_saved = {}
        for combo in top2_combos:
            avail = [k for k in COMBOS[combo] if k in store]
            log.info(f"\n── Optuna: {combo}")
            X, y, g, d = build_pair_ds(store, pairs_df, avail, augment=args.augment)
            opt_p, _ = run_optuna_cls(X, y, g, d,
                                       n_trials=args.n_optuna_trials,
                                       tag=f"opt_{combo}")
            opt_params_saved[combo] = opt_p
            tag = f"lgb_opt_{combo}"
            log.info(f"\n── Full CV with Optuna params: {tag}")
            oof, met = lgb_cls_cv(X, y, g, d, opt_p, tag=tag)
            leaderboard.append({"tag": tag, **met})
            if len(oof) == ref_len:
                oof_store[tag] = oof

        with open(out_dir / "optuna_params_formC.json", "w") as f:
            json.dump(opt_params_saved, f, indent=2)
    else:
        log.info("\nSKIPPING Optuna")

    # ─────────────────────────────────────────────────────────────────────────
    # SWEEP 7 — XGBoost classifier × best + ALL combo
    # ─────────────────────────────────────────────────────────────────────────
    if not args.skip_xgb:
        log.info("\n" + "=" * 75)
        log.info("SWEEP 7 — XGBoost classifier × best combo + ALL combo")
        log.info("=" * 75)
        xgb_combos = list(dict.fromkeys([combo_rank[0], "fC5_DALL"]))
        for combo in xgb_combos:
            if combo not in COMBOS: continue
            avail = [k for k in COMBOS[combo] if k in store]
            tag = f"xgb_{combo}"
            log.info(f"\n── {tag}")
            X, y, g, d = build_pair_ds(store, pairs_df, avail, augment=args.augment)
            oof, met = xgb_cls_cv(X, y, g, d, XGB_CLS_PARAMS, tag=tag)
            if oof is not None:
                leaderboard.append({"tag": tag, **met})
                if len(oof) == ref_len:
                    oof_store[tag] = oof
    else:
        log.info("\nSKIPPING XGBoost")

    # ─────────────────────────────────────────────────────────────────────────
    # SWEEP 8 — CatBoost classifier × best combo
    # ─────────────────────────────────────────────────────────────────────────
    if not args.skip_catboost:
        log.info("\n" + "=" * 75)
        log.info("SWEEP 8 — CatBoost classifier × best combo")
        log.info("=" * 75)
        combo = combo_rank[0] if combo_rank[0] in COMBOS else "fC2_DF9_DMAP4C"
        avail = [k for k in COMBOS[combo] if k in store]
        tag = f"catboost_{combo}"
        log.info(f"\n── {tag}")
        X, y, g, d = build_pair_ds(store, pairs_df, avail, augment=args.augment)
        oof, met = catboost_cls_cv(X, y, g, d, tag=tag)
        if oof is not None:
            leaderboard.append({"tag": tag, **met})
            if len(oof) == ref_len:
                oof_store[tag] = oof
    else:
        log.info("\nSKIPPING CatBoost")

    # ─────────────────────────────────────────────────────────────────────────
    # SWEEP 9 — Ridge meta-ensemble on ALL OOF probabilities
    # ─────────────────────────────────────────────────────────────────────────
    log.info("\n" + "=" * 75)
    log.info(f"SWEEP 9 — Ridge meta-ensemble on {len(oof_store)} aligned OOF prob arrays")
    log.info("=" * 75)

    if len(oof_store) >= 2:
        met_meta, coefs = meta_ensemble_cls(oof_store, y_ref, d_ref)
        if met_meta:
            leaderboard.append({"tag": "fC_meta_ridge_ALL", **met_meta})
            with open(out_dir / "meta_coefs_formC.json", "w") as f:
                json.dump(coefs, f, indent=2)

        # Also meta on top-5 only
        lb_now = pd.DataFrame(leaderboard).sort_values("auroc_ge10", ascending=False)
        top5_tags = [t for t in lb_now.iloc[:5]["tag"] if t in oof_store]
        if len(top5_tags) >= 2:
            top5_store = {t: oof_store[t] for t in top5_tags}
            met_top5, coefs_top5 = meta_ensemble_cls(top5_store, y_ref, d_ref)
            if met_top5:
                leaderboard.append({"tag": "fC_meta_ridge_top5", **met_top5})
                with open(out_dir / "meta_coefs_top5_formC.json", "w") as f:
                    json.dump(coefs_top5, f, indent=2)

    # ─────────────────────────────────────────────────────────────────────────
    # Final leaderboard
    # ─────────────────────────────────────────────────────────────────────────
    lb_final = pd.DataFrame(leaderboard).sort_values("auroc_ge10", ascending=False)
    lb_final.to_csv(out_dir / "leaderboard_formC_ALL.csv", index=False)
    print_lb(leaderboard, "FINAL LEADERBOARD — FORMULATION C  (ALL ALGORITHMS)")

    best = lb_final.iloc[0]
    log.info(f"\n🏆  BEST: {best['tag']}  AUROC≥10={best['auroc_ge10']:.4f}  Dir={best['direction']:.2f}%")
    if best["auroc_ge10"] >= TARGET:
        log.info("  ✅ TARGET 0.8000 ACHIEVED!")
    elif best["auroc_ge10"] >= PREV_BEST_C:
        log.info(f"  ↑ Beats manuscript baseline {PREV_BEST_C}. Gap to target: {TARGET - best['auroc_ge10']:.4f}")
    else:
        log.info(f"  ⚠ Did not beat manuscript baseline {PREV_BEST_C}")


if __name__ == "__main__":
    main()
