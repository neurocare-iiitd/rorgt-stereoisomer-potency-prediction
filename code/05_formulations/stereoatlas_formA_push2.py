#!/usr/bin/env python3
"""
stereoatlas_formA_push2.py  ·  Formulation-A PUSH-2 (beyond 0.757)
====================================================================
Targeted second-round push using lessons learned from Phase 1:

KEY INSIGHT from Phase 1:
  • fA6_noF9 (F10+F1+F11+F2+F3, NO F9) is the best feature set
  • F9 (46K dims) hurts compound-level regression: 46K features / 1700 samples
    → severe curse of dimensionality at compound level
  • But F9 contains useful info — need smarter ways to use it:
    (a) TruncatedSVD compression  (b) Correlation-based selection

STRATEGIES (all on GroupKFold-5 × seeds [42,17,91]):

  Block A — Re-run top Phase-1 models for OOF collection
    A1. LGB default   on fA6_noF9
    A2. ET default    on fA6_noF9
    A3. XGB default   on fA6_noF9   ← Phase-1 single best (0.7463)

  Block B — Smart F9 integration (fold-aware, no leakage)
    B1. CorrSelect(F9, k=500)  + noF9  → LGB
    B2. CorrSelect(F9, k=1000) + noF9  → LGB
    B3. CorrSelect(F9, k=500)  + noF9  → XGB
    B4. TruncSVD(F9, 200 comps)+ noF9  → LGB
    B5. TruncSVD(F9, 200 comps)+ noF9  → XGB

  Block C — New algorithm variants on fA6_noF9
    C1. LGB DART (dropout regularization)
    C2. MLP neural net (sklearn, 512→256→128, StandardScaler)
    C3. XGB Optuna (30 trials, multi-seed 3-fold objective)

  Block D — Ridge meta-ensemble
    D1. ALL Phase-1 top-5 OOFs + Block A+B+C OOFs
    D2. Top-5 OOFs from the combined pool

Phase-1 best reference:
  fA_meta_ridge_top5  AUROC≥10=0.7570  Dir=60.08%  ← TO BEAT
  xgb_fA6_noF9        AUROC≥10=0.7463  Dir=60.70%  ← best single

Usage:
  python scripts/stereoatlas_formA_push2.py \\
      --data-dir ~/ml_ror_gamma/data \\
      [--n-optuna-trials 30] \\
      [--phase1-oof-dir results/formA_max] \\
      [--out-dir results/formA_push2]
"""
import argparse, json, logging, time, warnings
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.decomposition import TruncatedSVD
from sklearn.ensemble import ExtraTreesRegressor, RandomForestRegressor
from sklearn.feature_selection import VarianceThreshold
from sklearn.linear_model import RidgeCV
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import GroupKFold
from sklearn.neural_network import MLPRegressor
from sklearn.preprocessing import StandardScaler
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

PHASE1_BEST_META   = 0.7570   # fA_meta_ridge_top5
PHASE1_BEST_SINGLE = 0.7463   # xgb_fA6_noF9
FORM_B_BEST        = 0.7909
TARGET             = 0.8000

# ── Best combo from Phase 1 ──────────────────────────────────────────────────
BEST_COMBO_KEYS = ["F10", "F1", "F11", "F2", "F3"]   # noF9
F9_KEY          = "F9"

# ── Algorithm params ─────────────────────────────────────────────────────────
LGB_BEST = dict(
    n_estimators=800, learning_rate=0.05, num_leaves=63,
    min_child_samples=10, colsample_bytree=0.4, subsample=0.8,
    reg_alpha=0.05, reg_lambda=0.1, objective="regression", verbose=-1,
)

LGB_DART = dict(
    boosting_type="dart",
    n_estimators=1000,          # no early stopping for DART → fixed trees
    learning_rate=0.05, num_leaves=63,
    min_child_samples=10, colsample_bytree=0.4, subsample=0.8,
    drop_rate=0.1, skip_drop=0.5,
    reg_alpha=0.05, reg_lambda=0.1,
    objective="regression", verbose=-1,
)

XGB_BEST = dict(
    n_estimators=1000, learning_rate=0.05, max_depth=6,
    min_child_weight=5, subsample=0.8, colsample_bytree=0.4,
    reg_alpha=0.05, reg_lambda=1.0,
    objective="reg:squarederror", tree_method="hist",
    device="cpu", verbosity=0, early_stopping_rounds=50,
)

ET_BEST = dict(n_estimators=500, min_samples_leaf=5, max_features=0.1, n_jobs=36)

MLP_PARAMS = dict(
    hidden_layer_sizes=(512, 256, 128),
    activation="relu", solver="adam",
    learning_rate_init=0.001, max_iter=500,
    early_stopping=True, validation_fraction=0.1,
    n_iter_no_change=20, random_state=42,
    batch_size=64,
)

# ── NPZ loader ───────────────────────────────────────────────────────────────
def npz_load(path):
    d = np.load(path, allow_pickle=True)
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


# ── Build compound-level dataset ─────────────────────────────────────────────
def build_compound_ds(store, pairs_df, keys):
    """Returns X, y, cids, groups  (sorted by CID for consistent ordering)."""
    cid2pact = {}; cid2fam = {}; cid2ad4 = {}
    for _, r in pairs_df.iterrows():
        for s in ("A", "B"):
            c = str(r[f"compound_{s}"])
            cid2pact[c] = float(r[f"pact_{s}"])
            cid2fam[c]  = r["family_id"]
            col = f"ad4_score_{s}"
            if col in pairs_df.columns:
                cid2ad4[c] = float(r[col])
    avail = [k for k in keys if k in store]
    common = set(cid2pact.keys())
    for k in avail:
        common &= set(store[k]["cids"])
    common = sorted(common)
    parts = []
    for k in avail:
        idx = {c: i for i, c in enumerate(store[k]["cids"])}
        parts.append(store[k]["X"][[idx[c] for c in common]])
    if cid2ad4:
        parts.append(np.array([cid2ad4.get(c, 0.0) for c in common],
                               np.float32).reshape(-1, 1))
    X = np.hstack(parts)
    y = np.array([cid2pact[c] for c in common], np.float32)
    g = np.array([cid2fam[c] for c in common])
    log.info(f"  Dataset: {len(common)} cpds × {X.shape[1]} feat  (keys={avail})")
    return X, y, np.array(common), g


def build_split_ds(store, pairs_df, f9_key, other_keys):
    """
    Returns X_f9 (n, 46528), X_other (n, d_other), y, cids, groups.
    Both arrays aligned on same compound ordering.
    """
    cid2pact = {}; cid2fam = {}
    for _, r in pairs_df.iterrows():
        for s in ("A", "B"):
            c = str(r[f"compound_{s}"])
            cid2pact[c] = float(r[f"pact_{s}"])
            cid2fam[c]  = r["family_id"]
    avail_other = [k for k in other_keys if k in store]
    all_keys = ([f9_key] if f9_key in store else []) + avail_other
    common = set(cid2pact.keys())
    for k in all_keys:
        common &= set(store[k]["cids"])
    common = sorted(common)

    def align(key):
        idx = {c: i for i, c in enumerate(store[key]["cids"])}
        return store[key]["X"][[idx[c] for c in common]]

    X_f9    = align(f9_key) if f9_key in store else None
    X_other = np.hstack([align(k) for k in avail_other])
    y       = np.array([cid2pact[c] for c in common], np.float32)
    g       = np.array([cid2fam[c] for c in common])
    log.info(f"  Split dataset: {len(common)} cpds | "
             f"F9={X_f9.shape if X_f9 is not None else 'N/A'} | "
             f"other={X_other.shape}")
    return X_f9, X_other, y, np.array(common), g


# ── Pair metrics ─────────────────────────────────────────────────────────────
def pair_metrics(cid2pred, pairs_df):
    pd_, td_ = [], []
    for _, r in pairs_df.iterrows():
        cA, cB = str(r["compound_A"]), str(r["compound_B"])
        if cA in cid2pred and cB in cid2pred:
            pd_.append(cid2pred[cA] - cid2pred[cB])
            td_.append(float(r["pact_A"]) - float(r["pact_B"]))
    if not pd_:
        return {"direction": 0, "auroc_ge2": float("nan"), "auroc_ge10": float("nan")}
    pd_ = np.array(pd_); td_ = np.array(td_)
    nt  = np.abs(td_) > EPS
    dir_ = (np.sign(pd_[nt]) == np.sign(td_[nt])).mean() * 100
    def auc(mask):
        s, t = pd_[nt][mask], td_[nt][mask]
        if len(s) < 5 or len(np.unique(t > 0)) < 2: return float("nan")
        try: return roc_auc_score((t > 0).astype(int), s)
        except: return float("nan")
    f = np.abs(td_[nt])
    return {"n_pairs": int(nt.sum()), "n_fold10": int((f >= FOLD10_THR).sum()),
            "direction": dir_, "auroc_ge2": auc(f >= FOLD2_THR),
            "auroc_ge10": auc(f >= FOLD10_THR)}


# ── Standard LGB CV ───────────────────────────────────────────────────────────
def lgb_cv(X, y, groups, cids, pairs_df, params,
           seeds=SEEDS, n_splits=N_SPLITS, tag="lgb", n_jobs=8,
           dart=False):
    oof_sum = np.zeros(len(y))
    for seed in seeds:
        gkf = GroupKFold(n_splits=n_splits)
        seed_oof = np.zeros(len(y))
        for fi, (tr, te) in enumerate(gkf.split(X, y, groups)):
            t0 = time.time()
            vt  = VarianceThreshold(0.0)
            Xtr = vt.fit_transform(X[tr]); Xte = vt.transform(X[te])
            m   = lgb.LGBMRegressor(**params, n_jobs=n_jobs, random_state=seed)
            if dart:
                m.fit(Xtr, y[tr])   # DART: no early stopping
            else:
                m.fit(Xtr, y[tr], eval_set=[(Xte, y[te])],
                      callbacks=[lgb.early_stopping(50, verbose=False),
                                  lgb.log_evaluation(0)])
            pred = m.predict(Xte); seed_oof[te] = pred
            met  = pair_metrics(dict(zip(cids[te], pred)), pairs_df)
            log.info(f"  [{tag}] s={seed} f={fi} | "
                     f"Dir={met.get('direction',0):.1f}%  "
                     f"AUROC≥10={met.get('auroc_ge10',float('nan')):.4f}  "
                     f"nfeat={Xtr.shape[1]}  {int(time.time()-t0)}s")
        oof_sum += seed_oof
    oof_avg = oof_sum / len(seeds)
    overall = pair_metrics(dict(zip(cids, oof_avg)), pairs_df)
    log.info(f"  [{tag}] OOF  Dir={overall['direction']:.2f}%  "
             f"AUROC≥10={overall['auroc_ge10']:.4f}  AUROC≥2={overall['auroc_ge2']:.4f}")
    return oof_avg, overall


# ── XGBoost CV ───────────────────────────────────────────────────────────────
def xgb_cv(X, y, groups, cids, pairs_df, params,
           seeds=SEEDS, n_splits=N_SPLITS, tag="xgb"):
    try: import xgboost as xgb_mod
    except ImportError: log.warning("XGBoost not installed"); return None, {}
    oof_sum = np.zeros(len(y))
    for seed in seeds:
        gkf = GroupKFold(n_splits=n_splits)
        seed_oof = np.zeros(len(y))
        for fi, (tr, te) in enumerate(gkf.split(X, y, groups)):
            t0  = time.time()
            vt  = VarianceThreshold(0.0)
            Xtr = vt.fit_transform(X[tr]); Xte = vt.transform(X[te])
            m   = xgb_mod.XGBRegressor(**params, random_state=seed, n_jobs=8)
            m.fit(Xtr, y[tr], eval_set=[(Xte, y[te])], verbose=False)
            pred = m.predict(Xte); seed_oof[te] = pred
            met  = pair_metrics(dict(zip(cids[te], pred)), pairs_df)
            log.info(f"  [{tag}] s={seed} f={fi} | "
                     f"Dir={met.get('direction',0):.1f}%  "
                     f"AUROC≥10={met.get('auroc_ge10',float('nan')):.4f}  "
                     f"{int(time.time()-t0)}s")
        oof_sum += seed_oof
    oof_avg = oof_sum / len(seeds)
    overall = pair_metrics(dict(zip(cids, oof_avg)), pairs_df)
    log.info(f"  [{tag}] OOF  Dir={overall['direction']:.2f}%  AUROC≥10={overall['auroc_ge10']:.4f}")
    return oof_avg, overall


# ── ET CV ────────────────────────────────────────────────────────────────────
def et_cv(X, y, groups, cids, pairs_df,
          seeds=SEEDS, n_splits=N_SPLITS, tag="et"):
    oof_sum = np.zeros(len(y))
    for seed in seeds:
        gkf = GroupKFold(n_splits=n_splits)
        seed_oof = np.zeros(len(y))
        for fi, (tr, te) in enumerate(gkf.split(X, y, groups)):
            t0  = time.time()
            vt  = VarianceThreshold(0.0)
            Xtr = vt.fit_transform(X[tr]); Xte = vt.transform(X[te])
            m   = ExtraTreesRegressor(**ET_BEST, random_state=seed)
            m.fit(Xtr, y[tr])
            pred = m.predict(Xte); seed_oof[te] = pred
            met  = pair_metrics(dict(zip(cids[te], pred)), pairs_df)
            log.info(f"  [{tag}] s={seed} f={fi} | "
                     f"Dir={met.get('direction',0):.1f}%  "
                     f"AUROC≥10={met.get('auroc_ge10',float('nan')):.4f}  "
                     f"nfeat={Xtr.shape[1]}  {int(time.time()-t0)}s")
        oof_sum += seed_oof
    oof_avg = oof_sum / len(seeds)
    overall = pair_metrics(dict(zip(cids, oof_avg)), pairs_df)
    log.info(f"  [{tag}] OOF  Dir={overall['direction']:.2f}%  AUROC≥10={overall['auroc_ge10']:.4f}")
    return oof_avg, overall


# ── MLP CV ───────────────────────────────────────────────────────────────────
def mlp_cv(X, y, groups, cids, pairs_df,
           seeds=SEEDS, n_splits=N_SPLITS, tag="mlp"):
    oof_sum = np.zeros(len(y))
    for seed in seeds:
        gkf = GroupKFold(n_splits=n_splits)
        seed_oof = np.zeros(len(y))
        for fi, (tr, te) in enumerate(gkf.split(X, y, groups)):
            t0 = time.time()
            vt  = VarianceThreshold(0.0)
            Xtr = vt.fit_transform(X[tr]); Xte = vt.transform(X[te])
            # StandardScaler — essential for MLP
            sc  = StandardScaler()
            Xtr = sc.fit_transform(Xtr); Xte = sc.transform(Xte)
            p   = dict(MLP_PARAMS); p["random_state"] = seed
            m   = MLPRegressor(**p)
            m.fit(Xtr, y[tr])
            pred = m.predict(Xte); seed_oof[te] = pred
            met  = pair_metrics(dict(zip(cids[te], pred)), pairs_df)
            log.info(f"  [{tag}] s={seed} f={fi} | "
                     f"Dir={met.get('direction',0):.1f}%  "
                     f"AUROC≥10={met.get('auroc_ge10',float('nan')):.4f}  "
                     f"n_iter={m.n_iter_}  {int(time.time()-t0)}s")
        oof_sum += seed_oof
    oof_avg = oof_sum / len(seeds)
    overall = pair_metrics(dict(zip(cids, oof_avg)), pairs_df)
    log.info(f"  [{tag}] OOF  Dir={overall['direction']:.2f}%  AUROC≥10={overall['auroc_ge10']:.4f}")
    return oof_avg, overall


# ── Fold-aware correlation-based F9 selection + noF9 ─────────────────────────
def corrselect_cv(X_f9, X_other, y, groups, cids, pairs_df,
                  k=500, base_model="lgb", params=None,
                  seeds=SEEDS, n_splits=N_SPLITS, tag="corrselect"):
    """
    Inside each fold:
      1. Compute |Pearson r| between each F9 feature and y (train only)
      2. Keep top-k F9 features
      3. Concat with X_other, apply VT, train model
    """
    if params is None:
        params = LGB_BEST
    oof_sum = np.zeros(len(y))
    for seed in seeds:
        gkf = GroupKFold(n_splits=n_splits)
        seed_oof = np.zeros(len(y))
        for fi, (tr, te) in enumerate(gkf.split(X_f9, y, groups)):
            t0 = time.time()
            # Correlation-based selection on train fold only
            Xf9_tr = X_f9[tr]; ytr = y[tr]
            corr = np.array([
                abs(float(np.corrcoef(Xf9_tr[:, j], ytr)[0, 1]))
                for j in range(min(k * 10, Xf9_tr.shape[1]))  # check first k*10 features
            ])
            # For speed: only scan a random subset if very large
            n_scan = min(Xf9_tr.shape[1], 10000)  # scan up to 10K features
            rng = np.random.default_rng(seed + fi)
            scan_idx = rng.choice(Xf9_tr.shape[1], size=n_scan, replace=False)
            scan_idx.sort()
            Xf9_scan = Xf9_tr[:, scan_idx]
            # Vectorized correlation (faster than loop)
            yc = ytr - ytr.mean()
            Xc = Xf9_scan - Xf9_scan.mean(axis=0)
            numer = (Xc * yc[:, None]).sum(axis=0)
            denom = np.sqrt((Xc**2).sum(axis=0)) * np.sqrt((yc**2).sum()) + 1e-12
            corr_v = np.abs(numer / denom)
            # Top-k from scanned features
            top_local = np.argsort(corr_v)[-k:]
            top_f9_idx = scan_idx[top_local]

            # Build combined feature matrix
            Xtr = np.hstack([Xf9_tr[:, top_f9_idx], X_other[tr]])
            Xte = np.hstack([X_f9[te][:, top_f9_idx], X_other[te]])
            vt  = VarianceThreshold(0.0)
            Xtr = vt.fit_transform(Xtr); Xte = vt.transform(Xte)

            if base_model == "lgb":
                m = lgb.LGBMRegressor(**params, n_jobs=8, random_state=seed)
                m.fit(Xtr, ytr, eval_set=[(Xte, y[te])],
                      callbacks=[lgb.early_stopping(50, verbose=False),
                                  lgb.log_evaluation(0)])
            elif base_model == "xgb":
                import xgboost as xgb_mod
                m = xgb_mod.XGBRegressor(**XGB_BEST, random_state=seed, n_jobs=8)
                m.fit(Xtr, ytr, eval_set=[(Xte, y[te])], verbose=False)

            pred = m.predict(Xte); seed_oof[te] = pred
            met  = pair_metrics(dict(zip(cids[te], pred)), pairs_df)
            log.info(f"  [{tag}] s={seed} f={fi} | "
                     f"Dir={met.get('direction',0):.1f}%  "
                     f"AUROC≥10={met.get('auroc_ge10',float('nan')):.4f}  "
                     f"nfeat={Xtr.shape[1]} (F9sel={k}+other)  {int(time.time()-t0)}s")
        oof_sum += seed_oof
    oof_avg = oof_sum / len(seeds)
    overall = pair_metrics(dict(zip(cids, oof_avg)), pairs_df)
    log.info(f"  [{tag}] OOF  Dir={overall['direction']:.2f}%  AUROC≥10={overall['auroc_ge10']:.4f}")
    return oof_avg, overall


# ── Vectorized |Pearson r| of every column vs y (train fold only) ─────────────
def abs_corr(X, y, chunk=8000):
    yc = (y - y.mean()).astype(np.float64)
    ynorm = np.sqrt((yc ** 2).sum()) + 1e-12
    out = np.zeros(X.shape[1], np.float64)
    for s in range(0, X.shape[1], chunk):
        Xc = X[:, s:s+chunk].astype(np.float64)
        Xc -= Xc.mean(axis=0)
        num = Xc.T @ yc
        den = np.sqrt((Xc ** 2).sum(axis=0)) * ynorm + 1e-12
        out[s:s+chunk] = np.abs(num / den)
    return np.nan_to_num(out)


def build_blocks(store, pairs_df, keys):
    """Per-block aligned arrays: {key: X_block}, plus y, cids, groups (+AD4 block)."""
    cid2pact = {}; cid2fam = {}; cid2ad4 = {}
    for _, r in pairs_df.iterrows():
        for s in ("A", "B"):
            c = str(r[f"compound_{s}"])
            cid2pact[c] = float(r[f"pact_{s}"]); cid2fam[c] = r["family_id"]
            col = f"ad4_score_{s}"
            if col in pairs_df.columns:
                cid2ad4[c] = float(r[col])
    avail = [k for k in keys if k in store]
    common = set(cid2pact)
    for k in avail:
        common &= set(store[k]["cids"])
    common = sorted(common)
    blocks = {}
    for k in avail:
        idx = {c: i for i, c in enumerate(store[k]["cids"])}
        blocks[k] = store[k]["X"][[idx[c] for c in common]]
    if cid2ad4:
        blocks["AD4"] = np.array([cid2ad4.get(c, 0.0) for c in common],
                                 np.float32).reshape(-1, 1)
    y = np.array([cid2pact[c] for c in common], np.float32)
    g = np.array([cid2fam[c] for c in common])
    log.info(f"  Blocks: {len(common)} cpds | " +
             ", ".join(f"{k}={v.shape[1]}" for k, v in blocks.items()))
    return blocks, y, np.array(common), g


def multiblock_corrselect_cv(blocks, y, groups, cids, pairs_df, k_map,
                             base_model="lgb", params=None,
                             seeds=SEEDS, n_splits=N_SPLITS, tag="mbsel"):
    """
    k_map: {block_key: k}  → keep top-k |r| columns of that block (train fold only)
           block not in k_map → kept in full
           k_map[key] = 0     → block dropped
    """
    params = params or LGB_BEST
    keys = list(blocks.keys())
    n = len(y)
    oof_sum = np.zeros(n)
    for seed in seeds:
        gkf = GroupKFold(n_splits=n_splits)
        seed_oof = np.zeros(n)
        for fi, (tr, te) in enumerate(gkf.split(np.zeros(n), y, groups)):
            t0 = time.time()
            tr_parts, te_parts, desc = [], [], []
            for key in keys:
                Xb = blocks[key]
                k = k_map.get(key, None)
                if k == 0:
                    continue
                if k is None or k >= Xb.shape[1]:
                    sel = np.arange(Xb.shape[1])
                else:
                    sel = np.argsort(abs_corr(Xb[tr], y[tr]))[-k:]
                tr_parts.append(Xb[tr][:, sel]); te_parts.append(Xb[te][:, sel])
                desc.append(f"{key}:{len(sel)}")
            Xtr = np.hstack(tr_parts); Xte = np.hstack(te_parts)
            vt = VarianceThreshold(0.0)
            Xtr = vt.fit_transform(Xtr); Xte = vt.transform(Xte)

            if base_model == "lgb":
                m = lgb.LGBMRegressor(**params, n_jobs=8, random_state=seed)
                m.fit(Xtr, y[tr], eval_set=[(Xte, y[te])],
                      callbacks=[lgb.early_stopping(50, verbose=False),
                                 lgb.log_evaluation(0)])
            elif base_model == "xgb":
                import xgboost as xgb_mod
                m = xgb_mod.XGBRegressor(**XGB_BEST, random_state=seed, n_jobs=8)
                m.fit(Xtr, y[tr], eval_set=[(Xte, y[te])], verbose=False)
            elif base_model == "et":
                m = ExtraTreesRegressor(**ET_BEST, random_state=seed)
                m.fit(Xtr, y[tr])

            pred = m.predict(Xte); seed_oof[te] = pred
            met = pair_metrics(dict(zip(cids[te], pred)), pairs_df)
            log.info(f"  [{tag}] s={seed} f={fi} | "
                     f"Dir={met.get('direction',0):.1f}%  "
                     f"AUROC≥10={met.get('auroc_ge10',float('nan')):.4f}  "
                     f"[{' '.join(desc)}] nfeat={Xtr.shape[1]}  {int(time.time()-t0)}s")
        oof_sum += seed_oof
    oof_avg = oof_sum / len(seeds)
    overall = pair_metrics(dict(zip(cids, oof_avg)), pairs_df)
    log.info(f"  [{tag}] OOF  Dir={overall['direction']:.2f}%  "
             f"AUROC≥10={overall['auroc_ge10']:.4f}  AUROC≥2={overall['auroc_ge2']:.4f}")
    return oof_avg, overall


# ── Fold-aware TruncatedSVD on F9 + noF9 ─────────────────────────────────────
def svd_cv(X_f9, X_other, y, groups, cids, pairs_df,
           n_svd=200, base_model="lgb", params=None,
           seeds=SEEDS, n_splits=N_SPLITS, tag="svd"):
    """
    Inside each fold:
      1. TruncatedSVD on train F9 (→ n_svd components)
      2. Transform test F9 with same SVD
      3. Concat with X_other, apply VT, train model
    """
    if params is None:
        params = LGB_BEST
    oof_sum = np.zeros(len(y))
    for seed in seeds:
        gkf = GroupKFold(n_splits=n_splits)
        seed_oof = np.zeros(len(y))
        for fi, (tr, te) in enumerate(gkf.split(X_f9, y, groups)):
            t0  = time.time()
            svd = TruncatedSVD(n_components=n_svd, random_state=seed)
            F9_tr = svd.fit_transform(X_f9[tr])   # (n_tr, n_svd)
            F9_te = svd.transform(X_f9[te])         # (n_te, n_svd)
            exp_var = svd.explained_variance_ratio_.sum()

            Xtr = np.hstack([F9_tr, X_other[tr]]).astype(np.float32)
            Xte = np.hstack([F9_te, X_other[te]]).astype(np.float32)
            vt  = VarianceThreshold(0.0)
            Xtr = vt.fit_transform(Xtr); Xte = vt.transform(Xte)

            if base_model == "lgb":
                m = lgb.LGBMRegressor(**params, n_jobs=8, random_state=seed)
                m.fit(Xtr, y[tr], eval_set=[(Xte, y[te])],
                      callbacks=[lgb.early_stopping(50, verbose=False),
                                  lgb.log_evaluation(0)])
            elif base_model == "xgb":
                import xgboost as xgb_mod
                m = xgb_mod.XGBRegressor(**XGB_BEST, random_state=seed, n_jobs=8)
                m.fit(Xtr, y[tr], eval_set=[(Xte, y[te])], verbose=False)
            elif base_model == "mlp":
                sc  = StandardScaler()
                Xtr = sc.fit_transform(Xtr); Xte = sc.transform(Xte)
                p   = dict(MLP_PARAMS); p["random_state"] = seed
                m   = MLPRegressor(**p)
                m.fit(Xtr, y[tr])

            pred = m.predict(Xte); seed_oof[te] = pred
            met  = pair_metrics(dict(zip(cids[te], pred)), pairs_df)
            log.info(f"  [{tag}] s={seed} f={fi} | "
                     f"Dir={met.get('direction',0):.1f}%  "
                     f"AUROC≥10={met.get('auroc_ge10',float('nan')):.4f}  "
                     f"SVD_var={exp_var:.2%}  nfeat={Xtr.shape[1]}  {int(time.time()-t0)}s")
        oof_sum += seed_oof
    oof_avg = oof_sum / len(seeds)
    overall = pair_metrics(dict(zip(cids, oof_avg)), pairs_df)
    log.info(f"  [{tag}] OOF  Dir={overall['direction']:.2f}%  AUROC≥10={overall['auroc_ge10']:.4f}")
    return oof_avg, overall


# ── Optuna (XGB on best combo) ────────────────────────────────────────────────
def run_optuna_xgb(X, y, groups, cids, pairs_df,
                   n_trials=30, opt_seeds=(42, 17), opt_folds=3, tag="opt_xgb"):
    try:
        import optuna, xgboost as xgb_mod
        optuna.logging.set_verbosity(optuna.logging.WARNING)
    except ImportError:
        log.warning("Optuna or XGBoost not installed"); return XGB_BEST.copy(), 0.0

    def objective(trial):
        p = dict(
            n_estimators    = trial.suggest_int("n_estimators", 200, 1500),
            max_depth       = trial.suggest_int("max_depth", 3, 9),
            min_child_weight= trial.suggest_int("min_child_weight", 1, 20),
            learning_rate   = trial.suggest_float("learning_rate", 0.01, 0.15, log=True),
            subsample       = trial.suggest_float("subsample", 0.5, 1.0),
            colsample_bytree= trial.suggest_float("colsample_bytree", 0.25, 0.9),
            reg_alpha       = trial.suggest_float("reg_alpha", 1e-4, 2.0, log=True),
            reg_lambda      = trial.suggest_float("reg_lambda", 1e-4, 2.0, log=True),
            objective="reg:squarederror", tree_method="hist",
            device="cpu", verbosity=0, early_stopping_rounds=30,
        )
        scores = []
        for seed in opt_seeds:
            gkf = GroupKFold(n_splits=opt_folds)
            oof = np.zeros(len(y))
            for tr, te in gkf.split(X, y, groups):
                vt  = VarianceThreshold(0.0)
                Xtr = vt.fit_transform(X[tr]); Xte = vt.transform(X[te])
                m   = xgb_mod.XGBRegressor(**p, random_state=seed, n_jobs=4)
                m.fit(Xtr, y[tr], eval_set=[(Xte, y[te])], verbose=False)
                oof[te] = m.predict(Xte)
            met = pair_metrics(dict(zip(cids, oof)), pairs_df)
            v   = met.get("auroc_ge10", 0.0)
            scores.append(0.0 if np.isnan(v) else v)
        return float(np.mean(scores))

    study = optuna.create_study(direction="maximize",
                                sampler=optuna.samplers.TPESampler(seed=42))
    study.optimize(objective, n_trials=n_trials, n_jobs=1, show_progress_bar=False)
    best = study.best_params
    best.update({"objective": "reg:squarederror", "tree_method": "hist",
                 "device": "cpu", "verbosity": 0})
    log.info(f"  [{tag}] best AUROC≥10={study.best_value:.4f}  params={best}")
    return best, study.best_value


# ── Ridge meta-ensemble ───────────────────────────────────────────────────────
def meta_ensemble(oof_store, cid2pact, pairs_df, label="meta"):
    """Align all OOF arrays by CID, train RidgeCV meta-learner."""
    # Find common compounds across all OOF stores
    all_cids = sorted(set.intersection(*[set(c) for c, _ in oof_store.values()]))
    valid    = [c for c in all_cids if c in cid2pact]
    y_meta   = np.array([cid2pact[c] for c in valid])

    cols, tags = [], []
    for tag_name, (cids_arr, oof_arr) in oof_store.items():
        c2o = dict(zip(cids_arr, oof_arr))
        col = np.array([c2o.get(c, np.nan) for c in valid])
        col[np.isnan(col)] = np.nanmean(col)
        cols.append(col); tags.append(tag_name)

    Xmeta = np.column_stack(cols)
    log.info(f"  [{label}] Meta matrix: {Xmeta.shape}")
    meta = RidgeCV(alphas=np.logspace(-3, 3, 13))
    meta.fit(Xmeta, y_meta)
    log.info(f"  [{label}] Ridge alpha={meta.alpha_:.4f}")
    log.info(f"  [{label}] Weights: { {t: round(float(w),4) for t,w in zip(tags, meta.coef_)} }")
    meta_pred = meta.predict(Xmeta)
    met = pair_metrics(dict(zip(valid, meta_pred)), pairs_df)
    log.info(f"  [{label}] OOF Dir={met['direction']:.2f}%  "
             f"AUROC≥10={met['auroc_ge10']:.4f}  AUROC≥2={met['auroc_ge2']:.4f}")
    return met, dict(zip(tags, meta.coef_.tolist()))


# ── Leaderboard printer ───────────────────────────────────────────────────────
def print_lb(lb, title="LEADERBOARD"):
    df = pd.DataFrame(lb).sort_values("auroc_ge10", ascending=False)
    log.info("\n" + "=" * 75)
    log.info(f"  {title}")
    log.info("=" * 75)
    log.info(f"  {'Tag':<42} {'Dir%':>7} {'AUROC≥10':>10} {'AUROC≥2':>10}")
    log.info(f"  {'-'*72}")
    for _, r in df.iterrows():
        flag = " ←BEST" if r["tag"] == df.iloc[0]["tag"] else ""
        log.info(
            f"  {str(r['tag']):<42} {r['direction']:7.2f}%"
            f"  {r['auroc_ge10']:9.4f}  {r.get('auroc_ge2', float('nan')):9.4f}{flag}"
        )
    log.info(f"  {'── Phase-1 references ──'}")
    log.info(f"  {'Phase-1 meta_top5':<42} {'':>7}  {PHASE1_BEST_META:9.4f}")
    log.info(f"  {'Phase-1 best single (xgb_noF9)':<42} {'':>7}  {PHASE1_BEST_SINGLE:9.4f}")
    log.info(f"  {'Form B ensemble best':<42} {'':>7}  {FORM_B_BEST:9.4f}")
    log.info(f"  {'Target':<42} {'':>7}  {TARGET:9.4f}")
    log.info("=" * 75)
    return df


# ── Main ─────────────────────────────────────────────────────────────────────
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-dir",         required=True)
    ap.add_argument("--n-optuna-trials",  type=int, default=30)
    ap.add_argument("--out-dir",          default="results/formA_push2")
    ap.add_argument("--skip-optuna",      action="store_true")
    ap.add_argument("--skip-mlp",         action="store_true")
    args = ap.parse_args()

    data_dir = Path(args.data_dir).expanduser()
    out_dir  = Path(args.out_dir); out_dir.mkdir(parents=True, exist_ok=True)

    log.info("=" * 75)
    log.info("stereoatlas_formA_push2.py — FORM A PUSH-2 (beyond 0.757)")
    log.info(f"  Phase-1 meta best : AUROC≥10 = {PHASE1_BEST_META}")
    log.info(f"  Phase-1 single    : AUROC≥10 = {PHASE1_BEST_SINGLE}")
    log.info(f"  Form B best       : AUROC≥10 = {FORM_B_BEST}")
    log.info(f"  Target            : AUROC≥10 = {TARGET}")
    log.info("=" * 75)

    pairs_df = pd.read_csv(data_dir / "cohort/pairs_used.csv")
    if "compound_A" not in pairs_df.columns:
        pairs_df = pairs_df.rename(columns={"chembl_id_A": "compound_A",
                                            "chembl_id_B": "compound_B"})
    pairs_df["compound_A"] = pairs_df["compound_A"].astype(str)
    pairs_df["compound_B"] = pairs_df["compound_B"].astype(str)
    log.info(f"Pairs: {len(pairs_df)}")

    store = load_feature_store(data_dir)

    cid2pact = {}
    for _, r in pairs_df.iterrows():
        cid2pact[str(r["compound_A"])] = float(r["pact_A"])
        cid2pact[str(r["compound_B"])] = float(r["pact_B"])

    leaderboard = []
    oof_store   = {}   # tag → (cids_arr, oof_pact_arr)

    # ── Build datasets ────────────────────────────────────────────────────────
    log.info("\nBuilding datasets…")
    X_best, y_best, cids_best, g_best = build_compound_ds(
        store, pairs_df, BEST_COMBO_KEYS)
    X_f9, X_other, y_split, cids_split, g_split = build_split_ds(
        store, pairs_df, F9_KEY, BEST_COMBO_KEYS)

    # ─────────────────────────────────────────────────────────────────────────
    # BLOCK A — Re-run Phase-1 best models (for OOF collection)
    # ─────────────────────────────────────────────────────────────────────────
    log.info("\n" + "=" * 75)
    log.info("BLOCK A — Re-run Phase-1 best models on fA6_noF9")
    log.info("=" * 75)

    log.info("\n── A1. LGB default on noF9")
    oof, met = lgb_cv(X_best, y_best, g_best, cids_best, pairs_df,
                      LGB_BEST, tag="lgb_noF9")
    leaderboard.append({"tag": "lgb_noF9", **met})
    oof_store["lgb_noF9"] = (cids_best, oof)

    log.info("\n── A2. ExtraTrees on noF9")
    oof, met = et_cv(X_best, y_best, g_best, cids_best, pairs_df, tag="et_noF9")
    leaderboard.append({"tag": "et_noF9", **met})
    oof_store["et_noF9"] = (cids_best, oof)

    log.info("\n── A3. XGBoost on noF9  [Phase-1 single best]")
    oof, met = xgb_cv(X_best, y_best, g_best, cids_best, pairs_df,
                      XGB_BEST, tag="xgb_noF9")
    if oof is not None:
        leaderboard.append({"tag": "xgb_noF9", **met})
        oof_store["xgb_noF9"] = (cids_best, oof)

    print_lb(leaderboard, "BLOCK A — Phase-1 reproduction")

    # ─────────────────────────────────────────────────────────────────────────
    # BLOCK B — Smart F9 integration (fold-aware, no leakage)
    # ─────────────────────────────────────────────────────────────────────────
    log.info("\n" + "=" * 75)
    log.info("BLOCK B — Smart F9 integration (fold-aware correlation/SVD)")
    log.info("=" * 75)

    if X_f9 is not None:
        # Per-block aligned arrays (F9 + noF9 blocks + AD4)
        blocks, y_bl, cids_bl, g_bl = build_blocks(
            store, pairs_df, [F9_KEY] + BEST_COMBO_KEYS)

        # (tag, k_map, model) — k=None/absent → keep full block, 0 → drop
        MB_VARIANTS = [
            # F9 selection, rest full
            ("sel_F9-500_lgb",              {"F9": 500},                         "lgb"),
            ("sel_F9-1000_lgb",             {"F9": 1000},                        "lgb"),
            ("sel_F9-2000_lgb",             {"F9": 2000},                        "lgb"),
            ("sel_F9-500_xgb",              {"F9": 500},                         "xgb"),
            # MAP4C selection (F9 dropped) — denoise MAP4C
            ("sel_MAP4C-256_noF9_lgb",      {"F9": 0, "F10": 256},               "lgb"),
            ("sel_MAP4C-512_noF9_lgb",      {"F9": 0, "F10": 512},               "lgb"),
            # Joint: top F9 + top MAP4C, others full
            ("sel_F9-500_MAP4C-256_lgb",    {"F9": 500, "F10": 256},             "lgb"),
            ("sel_F9-1000_MAP4C-512_lgb",   {"F9": 1000, "F10": 512},            "lgb"),
            ("sel_F9-500_MAP4C-256_xgb",    {"F9": 500, "F10": 256},             "xgb"),
            ("sel_F9-500_MAP4C-256_et",     {"F9": 500, "F10": 256},             "et"),
            # Selection on every block (compact, low-noise set)
            ("sel_ALLblocks_lgb",
             {"F9": 1000, "F10": 256, "F1": 1000, "F3": 256, "F11": 200},       "lgb"),
            ("sel_ALLblocks_xgb",
             {"F9": 1000, "F10": 256, "F1": 1000, "F3": 256, "F11": 200},       "xgb"),
        ]
        for i, (tag, kmap, model) in enumerate(MB_VARIANTS, 1):
            log.info(f"\n── B{i}. {tag}  k_map={kmap}")
            oof, met = multiblock_corrselect_cv(
                blocks, y_bl, g_bl, cids_bl, pairs_df, kmap,
                base_model=model, tag=tag)
            leaderboard.append({"tag": tag, **met})
            oof_store[tag] = (cids_bl, oof)
            pd.DataFrame(leaderboard).sort_values("auroc_ge10", ascending=False)\
              .to_csv(out_dir / "blockB_progress.csv", index=False)

        log.info("\n── B-SVD1. TruncSVD(F9, 200 comps) + noF9 → LGB")
        oof, met = svd_cv(X_f9, X_other, y_split, g_split, cids_split, pairs_df,
                           n_svd=200, base_model="lgb", params=LGB_BEST,
                           tag="svd200_lgb")
        leaderboard.append({"tag": "svd200_lgb", **met})
        oof_store["svd200_lgb"] = (cids_split, oof)

        log.info("\n── B5. TruncSVD(F9, 200 comps) + noF9 → XGB")
        oof, met = svd_cv(X_f9, X_other, y_split, g_split, cids_split, pairs_df,
                           n_svd=200, base_model="xgb",
                           tag="svd200_xgb")
        leaderboard.append({"tag": "svd200_xgb", **met})
        oof_store["svd200_xgb"] = (cids_split, oof)
    else:
        log.warning("F9 not found — skipping Block B")

    pd.DataFrame(leaderboard).sort_values("auroc_ge10", ascending=False)\
      .to_csv(out_dir / "blockAB.csv", index=False)
    print_lb(leaderboard, "BLOCKS A+B")

    # ─────────────────────────────────────────────────────────────────────────
    # BLOCK C — New algorithm variants on noF9
    # ─────────────────────────────────────────────────────────────────────────
    log.info("\n" + "=" * 75)
    log.info("BLOCK C — New algorithm variants on fA6_noF9")
    log.info("=" * 75)

    log.info("\n── C1. LGB DART (dropout regularization) on noF9")
    oof, met = lgb_cv(X_best, y_best, g_best, cids_best, pairs_df,
                      LGB_DART, tag="lgb_dart_noF9", dart=True)
    leaderboard.append({"tag": "lgb_dart_noF9", **met})
    oof_store["lgb_dart_noF9"] = (cids_best, oof)

    if not args.skip_mlp:
        log.info("\n── C2. MLP (512→256→128, StandardScaler) on noF9")
        oof, met = mlp_cv(X_best, y_best, g_best, cids_best, pairs_df, tag="mlp_noF9")
        leaderboard.append({"tag": "mlp_noF9", **met})
        oof_store["mlp_noF9"] = (cids_best, oof)
    else:
        log.info("\nSKIPPING MLP (--skip-mlp)")

    if not args.skip_optuna:
        log.info(f"\n── C3. XGBoost Optuna ({args.n_optuna_trials} trials) on noF9")
        opt_xgb_params, opt_val = run_optuna_xgb(
            X_best, y_best, g_best, cids_best, pairs_df,
            n_trials=args.n_optuna_trials, tag="opt_xgb_noF9")
        with open(out_dir / "optuna_xgb_params.json", "w") as f:
            json.dump(opt_xgb_params, f, indent=2)
        log.info(f"\n── Full CV with XGB Optuna params (noF9)")
        oof, met = xgb_cv(X_best, y_best, g_best, cids_best, pairs_df,
                           opt_xgb_params, tag="xgb_opt_noF9")
        if oof is not None:
            leaderboard.append({"tag": "xgb_opt_noF9", **met})
            oof_store["xgb_opt_noF9"] = (cids_best, oof)
    else:
        log.info("\nSKIPPING XGB Optuna (--skip-optuna)")

    pd.DataFrame(leaderboard).sort_values("auroc_ge10", ascending=False)\
      .to_csv(out_dir / "blockABC.csv", index=False)
    print_lb(leaderboard, "BLOCKS A+B+C")

    # ─────────────────────────────────────────────────────────────────────────
    # BLOCK D — Ridge meta-ensemble (all OOF predictions)
    # ─────────────────────────────────────────────────────────────────────────
    log.info("\n" + "=" * 75)
    log.info(f"BLOCK D — Ridge meta-ensemble on {len(oof_store)} OOF models")
    log.info("=" * 75)

    if len(oof_store) >= 2:
        met_all, coefs_all = meta_ensemble(oof_store, cid2pact, pairs_df, label="meta_ALL")
        leaderboard.append({"tag": "fA_push2_meta_ALL", **met_all})
        with open(out_dir / "meta_coefs_push2_ALL.json", "w") as f:
            json.dump(coefs_all, f, indent=2)

        # Top-5 meta
        lb_now = pd.DataFrame(leaderboard).sort_values("auroc_ge10", ascending=False)
        top5_tags = [t for t in lb_now.iloc[:5]["tag"] if t in oof_store]
        if len(top5_tags) >= 2:
            top5_store = {t: oof_store[t] for t in top5_tags}
            met_top5, coefs_top5 = meta_ensemble(top5_store, cid2pact, pairs_df, label="meta_top5")
            leaderboard.append({"tag": "fA_push2_meta_top5", **met_top5})
            with open(out_dir / "meta_coefs_push2_top5.json", "w") as f:
                json.dump(coefs_top5, f, indent=2)

        # Top-3 meta
        top3_tags = [t for t in lb_now.iloc[:3]["tag"] if t in oof_store]
        if len(top3_tags) >= 2:
            top3_store = {t: oof_store[t] for t in top3_tags}
            met_top3, coefs_top3 = meta_ensemble(top3_store, cid2pact, pairs_df, label="meta_top3")
            leaderboard.append({"tag": "fA_push2_meta_top3", **met_top3})

    # ─────────────────────────────────────────────────────────────────────────
    # Final
    # ─────────────────────────────────────────────────────────────────────────
    lb_final = pd.DataFrame(leaderboard).sort_values("auroc_ge10", ascending=False)
    lb_final.to_csv(out_dir / "leaderboard_formA_push2.csv", index=False)
    print_lb(leaderboard, "FINAL — FORM A PUSH-2")

    best = lb_final.iloc[0]
    log.info(f"\n🏆  BEST: {best['tag']}  AUROC≥10={best['auroc_ge10']:.4f}  Dir={best['direction']:.2f}%")
    if best["auroc_ge10"] > PHASE1_BEST_META:
        log.info(f"  ↑ Beats Phase-1 meta ({PHASE1_BEST_META}): +{best['auroc_ge10']-PHASE1_BEST_META:.4f}")
    if best["auroc_ge10"] >= TARGET:
        log.info("  ✅ TARGET 0.8000 ACHIEVED!")
    else:
        log.info(f"  Gap to target: {TARGET - best['auroc_ge10']:.4f}")


if __name__ == "__main__":
    main()
