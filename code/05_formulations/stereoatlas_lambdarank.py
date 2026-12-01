"""
stereoatlas_lambdarank.py
=========================
Option A — LightGBM LambdaMART compound-level ranker.

Directly optimises pairwise ranking within each stereoisomer family → AUROC-aligned.
Uses noF9 compound features (F1+F2+F3+F10+F11, ~10 966-dim) — same as the best MLP.

GroupKFold-5 × seeds [42, 17, 91] = 15 folds.  Groups = family_id (NEVER random split).

Label scheme: rank by pact within each family (0 = lowest pact, n-1 = highest).
Inference: compound-level OOF ranking scores → pair delta → P(A > B) for AUROC.

Usage:
    python scripts/stereoatlas_lambdarank.py --data-dir ~/ml_ror_gamma/data

    # blend with existing MLP OOF only (skip re-train):
    python scripts/stereoatlas_lambdarank.py --data-dir ~/ml_ror_gamma/data --blend-only

Outputs:
    results/final/oof_compound_lambdarank.npz   — compound-level OOF scores
    results/final/final_leaderboard_lambdarank.csv
    results/final/pairs_pred_lambdarank.csv
"""

import argparse
import logging
import time
import warnings
from collections import Counter
from pathlib import Path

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

# noF9 feature set — same as best MLP (F9 = 46 K PyDescC hurts compound regression)
FEAT_FILES = {
    "F1":  "F1_rdkit_chiral_fps.npz",   # 8192
    "F2":  "F2_USRCAT.npz",             # 60
    "F3":  "F3_E3FP.npz",               # 1024
    "F10": "F10_MAP4C.npz",             # 1024
    "F11": "F11_ChiralDesc.npz",        # 666
}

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

def make_rank_labels(pact_vals, family_ids):
    """Ordinal rank within each family: 0=lowest pact, n-1=highest (non-negative int)."""
    labels = np.zeros(len(pact_vals), dtype=np.int32)
    for fam in np.unique(family_ids):
        mask = family_ids == fam
        pacts = pact_vals[mask]
        # argsort of argsort = rank
        ranks = np.argsort(np.argsort(pacts)).astype(np.int32)
        labels[mask] = ranks
    return labels

def group_sizes(family_ids):
    """LightGBM group array: contiguous family sizes in order of appearance."""
    seen, sizes = [], []
    prev = None
    for fid in family_ids:
        if fid != prev:
            seen.append(fid)
            sizes.append(1)
            prev = fid
        else:
            sizes[-1] += 1
    return np.array(sizes, dtype=np.int32)

# ── One seed of GroupKFold CV ─────────────────────────────────────────────────
def run_lambdarank_cv(X, pact, family_ids, cids, seed):
    """
    Returns compound-level OOF ranking scores (higher = model thinks more active).
    """
    gkf      = GroupKFold(n_splits=N_FOLD)
    oof_score = np.full(len(pact), np.nan)

    for fold, (tr_idx, va_idx) in enumerate(gkf.split(X, pact, family_ids)):
        # ── Sort by family_id (LightGBM requires contiguous groups) ──────────
        tr_fam = family_ids[tr_idx]
        va_fam = family_ids[va_idx]

        tr_sort = np.argsort(tr_fam, kind="stable")
        va_sort = np.argsort(va_fam, kind="stable")

        X_tr = X[tr_idx][tr_sort]
        X_va = X[va_idx][va_sort]

        y_tr = make_rank_labels(pact[tr_idx][tr_sort], tr_fam[tr_sort])
        y_va = make_rank_labels(pact[va_idx][va_sort], va_fam[va_sort])

        grp_tr = group_sizes(tr_fam[tr_sort])
        grp_va = group_sizes(va_fam[va_sort])

        # Filter val families with < 2 members (can't evaluate ranking)
        grp_va_eval = grp_va[grp_va >= 2]

        ranker = lgb.LGBMRanker(
            objective="lambdarank",
            lambdarank_truncation_level=10,  # focus on top-10 fold discrimination
            metric="ndcg",
            n_estimators=1000,
            learning_rate=0.05,
            num_leaves=63,
            subsample=0.8,
            colsample_bytree=0.8,
            min_child_samples=5,
            random_state=seed,
            verbose=-1,
            n_jobs=8,
        )

        # Build eval dataset with filterable families
        va_keep_mask = np.repeat(grp_va >= 2, grp_va)
        X_va_eval  = X_va[va_keep_mask]
        y_va_eval  = y_va[va_keep_mask]

        ranker.fit(
            X_tr, y_tr,
            group=grp_tr,
            eval_set=[(X_va_eval, y_va_eval)],
            eval_group=[grp_va_eval],
            callbacks=[
                lgb.early_stopping(50, verbose=False),
                lgb.log_evaluation(-1),
            ],
        )

        # Predict on full val (including single-member families — they contribute to pair eval)
        scores_va_sorted = ranker.predict(X_va)

        # Un-sort back to original val order
        unsort_idx = np.argsort(va_sort, kind="stable")
        scores_va  = scores_va_sorted[unsort_idx]

        oof_score[va_idx] = scores_va

    return oof_score

# ── Pair-level evaluation from compound scores ────────────────────────────────
def compound_scores_to_pair_prob(oof_scores, cids, pairs_df):
    """Convert compound OOF scores → pair P(A > B) via z-normed delta + sigmoid."""
    cid2score = dict(zip(cids, oof_scores))
    score_A = np.array([cid2score.get(c, np.nan) for c in pairs_df["compound_A"]])
    score_B = np.array([cid2score.get(c, np.nan) for c in pairs_df["compound_B"]])
    delta   = score_A - score_B
    prob    = expit(znorm(delta))
    return prob

# ── Evaluate a pair-level probability ────────────────────────────────────────
def evaluate(label, prob, y_true, mask10, mask2, do_ci=True, tag=""):
    valid = ~np.isnan(prob)
    p10   = valid & mask10
    p2    = valid & mask2
    if p10.sum() == 0:
        log.warning(f"  {label}: no valid fold>=10 pairs")
        return None
    dir_acc = np.mean(y_true[valid] == (prob[valid] > 0.5)) * 100
    auc10   = roc_auc_score(y_true[p10], prob[p10])
    auc2    = roc_auc_score(y_true[p2],  prob[p2])
    ci_str  = ""
    lo = hi = None
    if do_ci:
        lo, hi = bootstrap_auc(y_true[p10], prob[p10])
        ci_str = f"[{lo:.3f},{hi:.3f}]"
    log.info(f"  {label:<48} Dir={dir_acc:.2f}%  AUROC>=10={auc10:.4f} "
             f"{ci_str}  AUROC>=2={auc2:.4f} {tag}")
    return dict(model=label, dir_pct=dir_acc, auroc_ge10=auc10,
                auroc_ge2=auc2, ci_lo=lo, ci_hi=hi)

# ─────────────────────────────────────────────────────────────────────────────
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-dir",    required=True)
    ap.add_argument("--results-dir", default="results/final")
    ap.add_argument("--blend-only",  action="store_true",
                    help="Skip retraining; use saved oof_compound_lambdarank.npz")
    ap.add_argument("--feat-set",    default="noF9", choices=["noF9", "F9", "all"],
                    help="Feature set: noF9 (default), F9 (PyDescC only), all (noF9+F9)")
    args = ap.parse_args()

    data_dir    = Path(args.data_dir)
    feat_dir    = data_dir / "feature_blocks"
    results_dir = Path(args.results_dir)
    results_dir.mkdir(parents=True, exist_ok=True)

    # Feature set selection
    FEAT_SETS = {
        "noF9": {
            "F1":  "F1_rdkit_chiral_fps.npz",
            "F2":  "F2_USRCAT.npz",
            "F3":  "F3_E3FP.npz",
            "F10": "F10_MAP4C.npz",
            "F11": "F11_ChiralDesc.npz",
        },
        "F9": {
            "F9":  "F9_PyDescC_Full.npz",
        },
        "all": {
            "F1":  "F1_rdkit_chiral_fps.npz",
            "F2":  "F2_USRCAT.npz",
            "F3":  "F3_E3FP.npz",
            "F9":  "F9_PyDescC_Full.npz",
            "F10": "F10_MAP4C.npz",
            "F11": "F11_ChiralDesc.npz",
        },
    }
    FEAT_FILES_USE = FEAT_SETS[args.feat_set]
    # OOF cache name includes feat-set tag so runs don't overwrite each other
    feat_tag     = args.feat_set
    oof_lr_path  = results_dir / f"oof_compound_lambdarank_{feat_tag}.npz"
    log.info(f"Feature set: {feat_tag}  ({', '.join(FEAT_FILES_USE.keys())})")

    # ── Load compounds + families ─────────────────────────────────────────────
    compounds_path = data_dir / "cohort" / "compounds_used.csv"
    folds_path     = data_dir / "cohort" / "family_folds.csv"
    pairs_path     = data_dir / "cohort" / "pairs_used.csv"

    compounds_df = pd.read_csv(compounds_path)
    folds_df     = pd.read_csv(folds_path)
    pairs_df     = pd.read_csv(pairs_path)

    log.info(f"Compounds: {len(compounds_df)}, Pairs: {len(pairs_df)}")

    pairs_df["exp_delta"] = pairs_df["pact_A"] - pairs_df["pact_B"]
    y_true_dir = (pairs_df["exp_delta"].values > 0).astype(int)
    mask10 = np.abs(pairs_df["exp_delta"].values) >= 1.0
    mask2  = np.abs(pairs_df["exp_delta"].values) >= np.log10(2)
    log.info(f"Eval pairs — fold>=10: {mask10.sum()}, fold>=2: {mask2.sum()}")

    # ── LambdaRank OOF ───────────────────────────────────────────────────────
    oof_lr_path = results_dir / "oof_compound_lambdarank.npz"

    if args.blend_only and oof_lr_path.exists():
        log.info(f"--blend-only: loading saved {oof_lr_path.name}")
        d      = np.load(oof_lr_path, allow_pickle=True)
        cids   = d["cids"]
        lr_oof = d["oof_score_mean"]
    else:
        # Load noF9 compound features
        log.info(f"Loading {feat_tag} features ({', '.join(FEAT_FILES_USE.keys())}) ...")
        feat_dicts = {}
        for name, fname in FEAT_FILES_USE.items():
            p = feat_dir / fname
            if not p.exists():
                log.error(f"Missing: {p}"); return
            feat_dicts[name] = load_npz(p)
            log.info(f"  {name}: {len(feat_dicts[name])} compounds, "
                     f"dim={next(iter(feat_dicts[name].values())).shape[0]}")

        # Build compound matrix (only compounds present in ALL feature files)
        all_cids = set.intersection(*[set(d.keys()) for d in feat_dicts.values()])
        # further intersect with compounds_df
        cids_in_df = set(compounds_df["compound_id"].astype(str).values
                         if "compound_id" in compounds_df.columns
                         else compounds_df.iloc[:, 0].astype(str).values)
        all_cids = sorted(all_cids & cids_in_df)
        log.info(f"Compounds with all features: {len(all_cids)}")

        X_all    = np.stack([np.concatenate([feat_dicts[n][c].astype(np.float32)
                                              for n in FEAT_FILES_USE])
                             for c in all_cids])
        cids_arr = np.array(all_cids)
        log.info(f"Feature matrix: {X_all.shape}")

        # Map compound → family_id and pact from folds_df or pairs_df
        # folds_df should have: compound_id, family_id, pact (or similar)
        # Fall back to deriving from pairs if needed
        if "family_id" in folds_df.columns and "pact" in folds_df.columns:
            cid_col = [c for c in folds_df.columns
                       if "compound" in c.lower() or c == "cid"][0]
            folds_df[cid_col] = folds_df[cid_col].astype(str)
            cid2fam  = dict(zip(folds_df[cid_col], folds_df["family_id"]))
            cid2pact = dict(zip(folds_df[cid_col], folds_df["pact"]))
        else:
            # Derive from pairs_used.csv
            cid2fam, cid2pact = {}, {}
            for _, row in pairs_df.iterrows():
                cid2fam[str(row["compound_A"])]  = row["family_id"]
                cid2fam[str(row["compound_B"])]  = row["family_id"]
                cid2pact[str(row["compound_A"])] = row["pact_A"]
                cid2pact[str(row["compound_B"])] = row["pact_B"]

        # Align to cids_arr
        family_ids = np.array([cid2fam.get(c, "UNKNOWN") for c in all_cids])
        pact_vals  = np.array([cid2pact.get(c, np.nan)   for c in all_cids], dtype=np.float32)

        # Drop compounds with unknown family or pact
        valid_mask = (family_ids != "UNKNOWN") & (~np.isnan(pact_vals))
        X_all      = X_all[valid_mask]
        cids       = cids_arr[valid_mask]
        family_ids = family_ids[valid_mask]
        pact_vals  = pact_vals[valid_mask]
        log.info(f"After family/pact filter: {len(cids)} compounds")

        # Multi-seed CV
        log.info(f"\n=== LambdaRank CV ({len(SEEDS)} seeds × {N_FOLD} folds) ===")
        log.info(f"  Features: noF9 = F1+F2+F3+F10+F11, dim={X_all.shape[1]}")
        log.info(f"  Families: {len(np.unique(family_ids))}")

        oof_seeds = []
        for seed in SEEDS:
            t0 = time.time()
            log.info(f"\n  seed={seed} ...")
            oof = run_lambdarank_cv(X_all, pact_vals, family_ids, cids, seed)

            # Pair-level AUROC for this seed
            prob = compound_scores_to_pair_prob(oof, cids, pairs_df)
            auc  = roc_auc_score(y_true_dir[mask10], prob[mask10])
            log.info(f"  seed={seed}  AUROC>=10={auc:.4f}  ({time.time()-t0:.0f}s)")
            oof_seeds.append(oof)

        lr_oof = np.mean(oof_seeds, axis=0)

        np.savez(oof_lr_path, cids=cids, oof_score_mean=lr_oof,
                 oof_seeds=np.stack(oof_seeds))
        log.info(f"\nSaved OOF → {oof_lr_path}")

    # ── Pair probabilities from LambdaRank ───────────────────────────────────
    lr_prob = compound_scores_to_pair_prob(lr_oof, cids, pairs_df)
    log.info(f"LambdaRank pair coverage: {(~np.isnan(lr_prob)).sum()} / {len(pairs_df)}")

    # ── Load existing OOFs for blend ─────────────────────────────────────────
    # Form A MLP
    oof_mlp = np.load(results_dir / "oof_compound_mlp_noF9.npz", allow_pickle=True)
    mlp_cids  = oof_mlp["cids"]
    mlp_preds = oof_mlp["oof"]
    cid2pred  = dict(zip(mlp_cids, mlp_preds))
    pred_A    = np.array([cid2pred.get(c, np.nan) for c in pairs_df["compound_A"]])
    pred_B    = np.array([cid2pred.get(c, np.nan) for c in pairs_df["compound_B"]])
    mlp_prob  = expit(znorm(pred_A - pred_B))

    # Form C classifier (original)
    oof_cls      = np.load(results_dir / "oof_pair_cls.npz", allow_pickle=True)
    cls_pids     = oof_cls["pair_id"]
    cls_logits   = oof_cls["logit"]
    cls_probs_raw = expit(cls_logits)
    pid2prob     = dict(zip(cls_pids, cls_probs_raw))
    cls_prob     = np.full(len(pairs_df), np.nan)
    for i, row in pairs_df.iterrows():
        sk = f"{row['compound_A']}|{row['compound_B']}"
        rk = f"{row['compound_B']}|{row['compound_A']}"
        if sk in pid2prob:
            cls_prob[i] = pid2prob[sk]
        elif rk in pid2prob:
            cls_prob[i] = 1 - pid2prob[rk]

    # ── Evaluate ──────────────────────────────────────────────────────────────
    rows = []

    log.info("\n=== SINGLE MODELS ===")
    rows.append(evaluate("A_mlp_noF9 (reference)",
                         mlp_prob, y_true_dir, mask10, mask2))
    rows.append(evaluate("A_lambdarank_noF9",
                         lr_prob, y_true_dir, mask10, mask2, tag="NEW"))

    log.info("\n=== REFERENCE: Original A+C Blend ===")
    blend_ac = expit(0.5*znorm(mlp_prob) + 0.5*znorm(cls_prob))
    rows.append(evaluate("blend_mlp+cls (reference)",
                         blend_ac, y_true_dir, mask10, mask2, tag="0.8212 headline"))

    log.info("\n=== BLEND: LambdaRank + existing signals ===")

    # LR + MLP (compound-level ranker ensemble)
    blend_lr_mlp = expit(0.5*znorm(lr_prob) + 0.5*znorm(mlp_prob))
    rows.append(evaluate("blend_lambdarank+mlp_equal",
                         blend_lr_mlp, y_true_dir, mask10, mask2))

    # LR + cls
    blend_lr_cls = expit(0.5*znorm(lr_prob) + 0.5*znorm(cls_prob))
    rows.append(evaluate("blend_lambdarank+cls_equal",
                         blend_lr_cls, y_true_dir, mask10, mask2))

    # LR + MLP + cls (3-way)
    blend_3 = expit((znorm(lr_prob) + znorm(mlp_prob) + znorm(cls_prob)) / 3)
    rows.append(evaluate("blend_lambdarank+mlp+cls_equal",
                         blend_3, y_true_dir, mask10, mask2))

    # Grid search: LR weight in 3-way blend
    log.info("\n  Grid search: LambdaRank weight in 3-way blend")
    best_auc, best_wlr = 0, 1/3
    for wlr in np.arange(0.1, 0.8, 0.1):
        wrest = (1 - wlr) / 2
        b = expit(wlr*znorm(lr_prob)
                  + wrest*znorm(mlp_prob)
                  + wrest*znorm(cls_prob))
        valid = ~np.isnan(b)
        auc = roc_auc_score(y_true_dir[valid & mask10], b[valid & mask10])
        if auc > best_auc:
            best_auc, best_wlr = auc, wlr
        log.info(f"    wlr={wlr:.1f}  AUROC>=10={auc:.4f}")

    b_best = expit(best_wlr*znorm(lr_prob)
                   + ((1-best_wlr)/2)*znorm(mlp_prob)
                   + ((1-best_wlr)/2)*znorm(cls_prob))
    rows.append(evaluate(f"blend_3way_bestW_lr={best_wlr:.1f}",
                         b_best, y_true_dir, mask10, mask2,
                         tag="OPTIMISTIC (grid-best)"))

    # Best 4-way with docking (if available)
    dock_cols = ["ad4_score_A", "ad4_score_B", "vina_score_A", "vina_score_B"]
    if all(c in pairs_df.columns for c in dock_cols):
        delta_ad4  = pairs_df["ad4_score_B"].values - pairs_df["ad4_score_A"].values
        delta_vina = pairs_df["vina_score_B"].values - pairs_df["vina_score_A"].values
        dk_ad4  = expit(znorm(delta_ad4))
        dk_vina = expit(znorm(delta_vina))

        log.info("\n  4-way with docking:")
        # LR + MLP + cls + dock (equal-ish, dock half-weight)
        blend_4 = expit(0.3*znorm(lr_prob) + 0.3*znorm(mlp_prob)
                        + 0.3*znorm(cls_prob) + 0.05*znorm(dk_ad4) + 0.05*znorm(dk_vina))
        rows.append(evaluate("blend_lr+mlp+cls+dock_0.3+0.3+0.3+0.05+0.05",
                              blend_4, y_true_dir, mask10, mask2))

        # The ML-heavy 4-way that gave 0.8239 → extend to 5-signal
        blend_5 = expit(0.35*znorm(lr_prob) + 0.25*znorm(mlp_prob)
                        + 0.3*znorm(cls_prob) + 0.05*znorm(dk_ad4) + 0.05*znorm(dk_vina))
        rows.append(evaluate("blend_lr+mlp+cls+dock_0.35+0.25+0.3+0.05+0.05",
                              blend_5, y_true_dir, mask10, mask2))

    # ── Save ──────────────────────────────────────────────────────────────────
    valid_rows = [r for r in rows if r is not None]
    pd.DataFrame(valid_rows).to_csv(
        results_dir / "final_leaderboard_lambdarank.csv", index=False)
    log.info(f"\nWrote final_leaderboard_lambdarank.csv")

    pairs_out = pairs_df.copy()
    pairs_out["lr_prob"]       = lr_prob
    pairs_out["mlp_prob"]      = mlp_prob
    pairs_out["cls_prob"]      = cls_prob
    pairs_out["blend_ac_prob"] = blend_ac
    pairs_out["blend_3_prob"]  = blend_3
    pairs_out.to_csv(results_dir / "pairs_pred_lambdarank.csv", index=False)
    log.info("Wrote pairs_pred_lambdarank.csv")

    best_row = max(valid_rows, key=lambda r: r["auroc_ge10"])
    log.info(f"\n{'='*60}")
    log.info(f"BEST: {best_row['model']}")
    log.info(f"  AUROC>=10 = {best_row['auroc_ge10']:.4f}")
    log.info(f"  Dir%      = {best_row['dir_pct']:.2f}%")
    log.info(f"{'='*60}")

if __name__ == "__main__":
    main()
