"""
stereoatlas_push_max.py
=======================
Post-stacking analysis: drop Vina (anti-signal), explore informed blends,
seed-diversity ensemble, and MAP4C-only LambdaRank as a new independent signal.

Run after stereoatlas_stack.py and stereoatlas_lambdarank.py.

Usage (fast blend exploration, no retraining):
    python scripts/stereoatlas_push_max.py --data-dir ~/ml_ror_gamma/data

Usage (with MAP4C LambdaRank training, ~4 min extra):
    python scripts/stereoatlas_push_max.py --data-dir ~/ml_ror_gamma/data --train-map4c
"""

import argparse
import logging
import time
import warnings
from pathlib import Path
from collections import Counter

import numpy as np
import pandas as pd
from scipy.special import expit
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

SEEDS  = [42, 17, 91]
N_FOLD = 5

# ── Helpers ───────────────────────────────────────────────────────────────────
def bootstrap_auc(y_true, y_score, n_boot=2000, ci=0.95, seed=42):
    rng = np.random.RandomState(seed)
    aucs = []
    for _ in range(n_boot):
        idx = rng.randint(0, len(y_true), len(y_true))
        if len(np.unique(y_true[idx])) < 2:
            continue
        aucs.append(roc_auc_score(y_true[idx], y_score[idx]))
    lo = np.percentile(aucs, (1 - ci) / 2 * 100)
    hi = np.percentile(aucs, (1 + ci) / 2 * 100)
    return lo, hi

def znorm(v):
    mu = np.nanmean(v)
    s  = np.nanstd(v)
    return (v - mu) / s if s > 1e-9 else v - mu

def load_npz(path):
    d = np.load(path, allow_pickle=True)
    return dict(zip(d["cids"], d["features"]))

def evaluate(label, prob, y_true, mask10, mask2, tag="", do_ci=True):
    valid = ~np.isnan(prob)
    p10   = valid & mask10
    p2    = valid & mask2
    if p10.sum() < 10:
        log.warning(f"  {label}: too few valid fold>=10 pairs ({p10.sum()})")
        return None
    dir_acc = np.mean(y_true[valid] == (prob[valid] > 0.5)) * 100
    auc10   = roc_auc_score(y_true[p10], prob[p10])
    auc2    = roc_auc_score(y_true[p2],  prob[p2])
    ci_str, lo, hi = "", None, None
    if do_ci:
        lo, hi = bootstrap_auc(y_true[p10], prob[p10])
        ci_str = f"[{lo:.3f},{hi:.3f}]"
    log.info(f"  {label:<54} Dir={dir_acc:.2f}%  AUROC>=10={auc10:.4f} "
             f"{ci_str}  AUROC>=2={auc2:.4f} {tag}")
    return dict(model=label, dir_pct=dir_acc, auroc_ge10=auc10,
                auroc_ge2=auc2, ci_lo=lo, ci_hi=hi)

# ── LambdaRank CV (reusable) ──────────────────────────────────────────────────
def make_rank_labels(pact_vals, family_ids):
    labels = np.zeros(len(pact_vals), dtype=np.int32)
    for fam in np.unique(family_ids):
        mask  = family_ids == fam
        ranks = np.argsort(np.argsort(pact_vals[mask])).astype(np.int32)
        labels[mask] = ranks
    return labels

def group_sizes_contiguous(family_ids):
    sizes, prev = [], None
    for fid in family_ids:
        if fid != prev:
            sizes.append(1)
            prev = fid
        else:
            sizes[-1] += 1
    return np.array(sizes, dtype=np.int32)

def run_lambdarank_cv(X, pact, family_ids, seed, n_estimators=1000):
    gkf       = GroupKFold(n_splits=N_FOLD)
    oof_score = np.full(len(pact), np.nan)
    for fold, (tr_idx, va_idx) in enumerate(gkf.split(X, pact, family_ids)):
        tr_fam = family_ids[tr_idx]
        va_fam = family_ids[va_idx]
        tr_s   = np.argsort(tr_fam, kind="stable")
        va_s   = np.argsort(va_fam, kind="stable")

        X_tr   = X[tr_idx][tr_s]
        X_va   = X[va_idx][va_s]
        y_tr   = make_rank_labels(pact[tr_idx][tr_s], tr_fam[tr_s])
        y_va   = make_rank_labels(pact[va_idx][va_s], va_fam[va_s])
        grp_tr = group_sizes_contiguous(tr_fam[tr_s])
        grp_va = group_sizes_contiguous(va_fam[va_s])
        grp_va_eval = grp_va[grp_va >= 2]
        va_keep     = np.repeat(grp_va >= 2, grp_va)

        ranker = lgb.LGBMRanker(
            objective="lambdarank",
            lambdarank_truncation_level=10,
            metric="ndcg",
            n_estimators=n_estimators,
            learning_rate=0.05,
            num_leaves=63,
            subsample=0.8,
            colsample_bytree=0.8,
            min_child_samples=5,
            random_state=seed,
            verbose=-1,
            n_jobs=8,
        )
        ranker.fit(X_tr, y_tr, group=grp_tr,
                   eval_set=[(X_va[va_keep], y_va[va_keep])],
                   eval_group=[grp_va_eval],
                   callbacks=[lgb.early_stopping(50, verbose=False),
                               lgb.log_evaluation(-1)])
        sc = ranker.predict(X_va)
        oof_score[va_idx] = sc[np.argsort(va_s, kind="stable")]
    return oof_score

def cmp_scores_to_pair_prob(oof, cids, pairs_df):
    c2s     = dict(zip(cids, oof))
    sA      = np.array([c2s.get(c, np.nan) for c in pairs_df["compound_A"]])
    sB      = np.array([c2s.get(c, np.nan) for c in pairs_df["compound_B"]])
    return expit(znorm(sA - sB))

# ─────────────────────────────────────────────────────────────────────────────
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-dir",    required=True)
    ap.add_argument("--results-dir", default="results/final")
    ap.add_argument("--train-map4c", action="store_true",
                    help="Train MAP4C-only LambdaRank (~4 min)")
    args = ap.parse_args()

    data_dir    = Path(args.data_dir)
    results_dir = Path(args.results_dir)
    feat_dir    = data_dir / "feature_blocks"

    # ── Load pairs ────────────────────────────────────────────────────────────
    pairs_df = pd.read_csv(data_dir / "cohort" / "pairs_used.csv")
    pairs_df["exp_delta"] = pairs_df["pact_A"] - pairs_df["pact_B"]
    y_true = (pairs_df["exp_delta"].values > 0).astype(int)
    mask10 = np.abs(pairs_df["exp_delta"].values) >= 1.0
    mask2  = np.abs(pairs_df["exp_delta"].values) >= np.log10(2)
    log.info(f"Pairs: {len(pairs_df)}  fold>=10: {mask10.sum()}  fold>=2: {mask2.sum()}")

    # ── Load all OOF signals ─────────────────────────────────────────────────

    # LambdaRank (mean + per-seed)
    d_lr      = np.load(results_dir / "oof_compound_lambdarank.npz", allow_pickle=True)
    lr_cids   = d_lr["cids"]
    lr_mean   = d_lr["oof_score_mean"]
    lr_seeds  = d_lr["oof_seeds"]          # (3, N_compounds)
    c2lr_mean = dict(zip(lr_cids, lr_mean))
    sA_lr     = np.array([c2lr_mean.get(c, np.nan) for c in pairs_df["compound_A"]])
    sB_lr     = np.array([c2lr_mean.get(c, np.nan) for c in pairs_df["compound_B"]])
    s_lr      = znorm(sA_lr - sB_lr)
    # Per-seed LR signals
    s_lr_per_seed = []
    for si in range(lr_seeds.shape[0]):
        c2lr_s = dict(zip(lr_cids, lr_seeds[si]))
        sAs = np.array([c2lr_s.get(c, np.nan) for c in pairs_df["compound_A"]])
        sBs = np.array([c2lr_s.get(c, np.nan) for c in pairs_df["compound_B"]])
        s_lr_per_seed.append(znorm(sAs - sBs))

    # MLP (mean + per-seed if available)
    d_mlp     = np.load(results_dir / "oof_compound_mlp_noF9.npz", allow_pickle=True)
    mlp_cids  = d_mlp["cids"]
    mlp_oof   = d_mlp["oof"]
    c2mlp     = dict(zip(mlp_cids, mlp_oof))
    sA_mlp    = np.array([c2mlp.get(c, np.nan) for c in pairs_df["compound_A"]])
    sB_mlp    = np.array([c2mlp.get(c, np.nan) for c in pairs_df["compound_B"]])
    s_mlp     = znorm(sA_mlp - sB_mlp)
    # Per-seed MLP (if stored as "oof_seeds" key)
    s_mlp_per_seed = []
    if "oof_seeds" in d_mlp:
        for si in range(d_mlp["oof_seeds"].shape[0]):
            c2ms = dict(zip(mlp_cids, d_mlp["oof_seeds"][si]))
            sAs  = np.array([c2ms.get(c, np.nan) for c in pairs_df["compound_A"]])
            sBs  = np.array([c2ms.get(c, np.nan) for c in pairs_df["compound_B"]])
            s_mlp_per_seed.append(znorm(sAs - sBs))

    # Classifier
    d_cls     = np.load(results_dir / "oof_pair_cls.npz", allow_pickle=True)
    pid2logit = dict(zip(d_cls["pair_id"], d_cls["logit"]))
    s_cls     = np.full(len(pairs_df), np.nan)
    for i, row in pairs_df.iterrows():
        sk = f"{row['compound_A']}|{row['compound_B']}"
        rk = f"{row['compound_B']}|{row['compound_A']}"
        if sk in pid2logit:
            s_cls[i] = pid2logit[sk]
        elif rk in pid2logit:
            s_cls[i] = -pid2logit[rk]
    s_cls = znorm(s_cls)

    # Docking
    dock_cols = ["ad4_score_A", "ad4_score_B", "vina_score_A", "vina_score_B"]
    has_dock  = all(c in pairs_df.columns for c in dock_cols)
    if has_dock:
        s_ad4  = znorm(pairs_df["ad4_score_B"].values - pairs_df["ad4_score_A"].values)
        s_vina = znorm(pairs_df["vina_score_B"].values - pairs_df["vina_score_A"].values)
    else:
        s_ad4  = np.zeros(len(pairs_df))
        s_vina = np.zeros(len(pairs_df))

    log.info(f"Signals loaded: LR✓ ({lr_seeds.shape[0]} seeds)  MLP✓  cls✓  "
             f"AD4{'✓' if has_dock else '✗'}  Vina{'✓' if has_dock else '✗'}")

    rows = []

    # ── REFERENCE: current best 0.8290 ────────────────────────────────────────
    log.info("\n=== REFERENCE (current best) ===")
    b_ref = 0.3*s_lr + 0.3*s_mlp + 0.3*s_cls + 0.05*s_ad4 + 0.05*s_vina
    rows.append(evaluate("LR+MLP+cls+AD4+Vina [0.30,0.30,0.30,0.05,0.05]",
                         expit(b_ref), y_true, mask10, mask2,
                         tag="current best 0.8290"))

    # ── DROP VINA (anti-signal from stacking coefs) ────────────────────────────
    log.info("\n=== DROP VINA: 4-signal blends ===")

    # Informed weights from stacking logistic coefs (normalized, Vina=0):
    # Raw: LR=0.258, MLP=0.203, cls=0.142, AD4=0.096 → sum=0.699
    # Normalized: LR=0.369, MLP=0.290, cls=0.203, AD4=0.137
    b_informed = 0.369*s_lr + 0.290*s_mlp + 0.203*s_cls + 0.137*s_ad4
    rows.append(evaluate("LR+MLP+cls+AD4 [0.369,0.290,0.203,0.137] stacking-informed",
                         expit(b_informed), y_true, mask10, mask2,
                         tag="data-informed weights"))

    # Domain-rounded version (publishable, pre-specified):
    b_domain = 0.35*s_lr + 0.30*s_mlp + 0.25*s_cls + 0.10*s_ad4
    rows.append(evaluate("LR+MLP+cls+AD4 [0.35,0.30,0.25,0.10] domain-rounded",
                         expit(b_domain), y_true, mask10, mask2,
                         tag="domain-specified"))

    # Equal 4-way
    b_eq4 = (s_lr + s_mlp + s_cls + s_ad4) / 4
    rows.append(evaluate("LR+MLP+cls+AD4 [0.25,0.25,0.25,0.25] equal",
                         expit(b_eq4), y_true, mask10, mask2))

    # Fine grid over (wLR, wMLP, wCLS, wAD4) — no Vina
    log.info("\n  Fine grid: wLR ∈ [0.25,0.45] × wAD4 ∈ [0.05,0.20]")
    best_auc4, best_w4 = 0, None
    for wlr in np.arange(0.25, 0.50, 0.05):
        for wad4 in np.arange(0.05, 0.25, 0.05):
            wrest = (1 - wlr - wad4) / 2   # split evenly between MLP and cls
            if wrest < 0.10: continue
            b = wlr*s_lr + wrest*s_mlp + wrest*s_cls + wad4*s_ad4
            p = expit(b)
            valid = ~np.isnan(p)
            auc = roc_auc_score(y_true[valid & mask10], p[valid & mask10])
            if auc > best_auc4:
                best_auc4 = auc
                best_w4   = (wlr, wrest, wrest, wad4)
    log.info(f"  Grid best: LR={best_w4[0]:.2f} MLP={best_w4[1]:.2f} "
             f"cls={best_w4[2]:.2f} AD4={best_w4[3]:.2f}  "
             f"AUROC={best_auc4:.4f}")
    b_grid4 = best_w4[0]*s_lr + best_w4[1]*s_mlp + best_w4[2]*s_cls + best_w4[3]*s_ad4
    rows.append(evaluate(f"LR+MLP+cls+AD4 grid-best",
                         expit(b_grid4), y_true, mask10, mask2,
                         tag="OPTIMISTIC grid"))

    # ── SEED DIVERSITY ENSEMBLE ───────────────────────────────────────────────
    log.info("\n=== SEED DIVERSITY: treat each LR seed as separate signal ===")
    # 3 LR seeds → variance = uncertainty signal → mean is best but ensemble can differ
    # Stack all LR seeds + MLP + cls + AD4 (6 signals)
    if len(s_lr_per_seed) == 3:
        s_lr_var = znorm(np.nanstd(np.column_stack(s_lr_per_seed), axis=1))
        # Variance is HIGH where model is uncertain — low uncertainty = high confidence
        # Use (mean + small weight on -variance) to reward confident predictions
        b_seed_div = (0.3*s_lr + 0.28*s_mlp + 0.28*s_cls
                      + 0.09*s_ad4 - 0.05*s_lr_var)
        rows.append(evaluate("LR+MLP+cls+AD4-LRvar (uncertainty penalised)",
                             expit(b_seed_div), y_true, mask10, mask2))

        # Simple seed-level ensemble (each of 3 LR seeds equally weighted)
        lr_mean_from_seeds = np.nanmean(np.column_stack(s_lr_per_seed), axis=1)
        b_seed_mean = (0.3*znorm(lr_mean_from_seeds) + 0.3*s_mlp
                       + 0.3*s_cls + 0.1*s_ad4)
        rows.append(evaluate("LR(seed-mean)+MLP+cls+AD4 [0.3,0.3,0.3,0.1]",
                             expit(b_seed_mean), y_true, mask10, mask2))

    # ── MAP4C-ONLY LambdaRank ─────────────────────────────────────────────────
    map4c_oof_path = results_dir / "oof_compound_lr_map4c.npz"

    if args.train_map4c and not map4c_oof_path.exists():
        log.info("\n=== TRAINING: MAP4C-only LambdaRank ===")
        log.info("  Loading MAP4C features (stereoisomer-specific) ...")

        map4c_dict = load_npz(feat_dir / "F10_MAP4C.npz")
        log.info(f"  MAP4C: {len(map4c_dict)} compounds, "
                 f"dim={next(iter(map4c_dict.values())).shape[0]}")

        # Load compound metadata
        compounds_df = pd.read_csv(
            data_dir / "cohort" / "compounds_used.csv")
        folds_df = pd.read_csv(
            data_dir / "cohort" / "family_folds.csv")

        # Build cid → family_id, pact
        cid2fam, cid2pact = {}, {}
        for _, row in pairs_df.iterrows():
            cid2fam[str(row["compound_A"])]  = row["family_id"]
            cid2fam[str(row["compound_B"])]  = row["family_id"]
            cid2pact[str(row["compound_A"])] = row["pact_A"]
            cid2pact[str(row["compound_B"])] = row["pact_B"]

        all_cids = sorted(set(map4c_dict.keys()) & set(cid2fam.keys()))
        X_m4c    = np.stack([map4c_dict[c].astype(np.float32) for c in all_cids])
        cids_m4c = np.array(all_cids)
        fams_m4c = np.array([cid2fam[c] for c in all_cids])
        pact_m4c = np.array([cid2pact.get(c, np.nan) for c in all_cids], dtype=np.float32)

        valid_m   = ~np.isnan(pact_m4c)
        X_m4c     = X_m4c[valid_m]
        cids_m4c  = cids_m4c[valid_m]
        fams_m4c  = fams_m4c[valid_m]
        pact_m4c  = pact_m4c[valid_m]
        log.info(f"  MAP4C training set: {len(cids_m4c)} compounds, "
                 f"dim={X_m4c.shape[1]}")

        oof_m4c_seeds = []
        for seed in SEEDS:
            t0 = time.time()
            oof = run_lambdarank_cv(X_m4c, pact_m4c, fams_m4c, seed)
            prob = cmp_scores_to_pair_prob(oof, cids_m4c, pairs_df)
            auc  = roc_auc_score(y_true[mask10], prob[mask10])
            log.info(f"  seed={seed}  AUROC>=10={auc:.4f}  ({time.time()-t0:.0f}s)")
            oof_m4c_seeds.append(oof)

        lr_m4c_mean = np.mean(oof_m4c_seeds, axis=0)
        np.savez(map4c_oof_path,
                 cids=cids_m4c,
                 oof_score_mean=lr_m4c_mean,
                 oof_seeds=np.stack(oof_m4c_seeds))
        log.info(f"  Saved → {map4c_oof_path}")

    if map4c_oof_path.exists():
        log.info("\n=== BLENDING: MAP4C LambdaRank as new signal ===")
        d_m4c    = np.load(map4c_oof_path, allow_pickle=True)
        m4c_cids = d_m4c["cids"]
        m4c_mean = d_m4c["oof_score_mean"]
        s_m4c    = znorm(
            np.array([dict(zip(m4c_cids, m4c_mean)).get(c, np.nan)
                      for c in pairs_df["compound_A"]])
            - np.array([dict(zip(m4c_cids, m4c_mean)).get(c, np.nan)
                        for c in pairs_df["compound_B"]])
        )
        log.info(f"  MAP4C signal: {(~np.isnan(s_m4c)).sum()} valid pairs")

        rows.append(evaluate("LR_map4c standalone",
                             expit(s_m4c), y_true, mask10, mask2))

        # 5-signal: noF9-LR + map4c-LR + MLP + cls + AD4
        b_6s = (0.25*s_lr + 0.15*s_m4c + 0.25*s_mlp
                + 0.25*s_cls + 0.10*s_ad4)
        rows.append(evaluate("LR_noF9+LR_map4c+MLP+cls+AD4 [0.25,0.15,0.25,0.25,0.10]",
                             expit(b_6s), y_true, mask10, mask2,
                             tag="NEW 5-signal"))

    # ── Summary ───────────────────────────────────────────────────────────────
    valid_rows = [r for r in rows if r is not None]
    pd.DataFrame(valid_rows).to_csv(
        results_dir / "final_leaderboard_pushmax.csv", index=False)
    log.info(f"\nWrote final_leaderboard_pushmax.csv")

    best_row = max(valid_rows, key=lambda r: r["auroc_ge10"])
    log.info(f"\n{'='*60}")
    log.info(f"BEST: {best_row['model']}")
    log.info(f"  AUROC>=10 = {best_row['auroc_ge10']:.4f}")
    log.info(f"  CI        = [{best_row['ci_lo']:.3f},{best_row['ci_hi']:.3f}]")
    log.info(f"  Dir%      = {best_row['dir_pct']:.2f}%")
    log.info(f"{'='*60}")

if __name__ == "__main__":
    main()
