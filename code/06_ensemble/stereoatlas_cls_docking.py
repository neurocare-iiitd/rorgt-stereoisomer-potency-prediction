"""
stereoatlas_cls_docking.py
==========================
Option B — Form C Pair Classifier with Docking Δ features injected.
Retrains LightGBM pair-delta classifier with 2 extra docking features:
  delta_ad4  = ad4_score_B  - ad4_score_A   (positive → A binds better)
  delta_vina = vina_score_B - vina_score_A  (positive → A binds better)
Then blends with Form A MLP OOF using the saved oof_compound_mlp_noF9.npz.

Usage:
    # Full retrain + blend (default):
    python scripts/stereoatlas_cls_docking.py --data-dir ~/ml_ror_gamma/data

    # Blend only (uses saved oof_pair_cls_dock.npz):
    python scripts/stereoatlas_cls_docking.py --data-dir ~/ml_ror_gamma/data --blend-only

Outputs:
    results/final/oof_pair_cls_dock.npz
    results/final/final_leaderboard_cls_dock.csv
    results/final/pairs_pred_cls_dock.csv
"""

import argparse
import logging
import time
import numpy as np
import pandas as pd
from pathlib import Path
from scipy import stats
from sklearn.model_selection import GroupKFold
from sklearn.metrics import roc_auc_score
import lightgbm as lgb
import warnings
warnings.filterwarnings("ignore")

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    datefmt="%Y-%m-%d %H:%M:%S",
)
log = logging.getLogger(__name__)

SEEDS  = [42, 17, 91]
N_FOLD = 5

# ── Bootstrap CI ─────────────────────────────────────────────────────────────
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

# ── Z-score normalise (NaN-safe) ─────────────────────────────────────────────
def znorm(v):
    mu = np.nanmean(v)
    s  = np.nanstd(v)
    return (v - mu) / s if s > 1e-9 else v - mu

# ── Load NPZ feature file ─────────────────────────────────────────────────────
def load_npz(path):
    d = np.load(path, allow_pickle=True)
    cids = d["cids"]
    feats = d["features"]
    return dict(zip(cids, feats))

# ── Antisymmetric pair features ───────────────────────────────────────────────
def make_pair_features(pairs_df, feat_dict, dock_feats=None):
    """
    For each pair (A, B):
      delta_feat = feat_A - feat_B   (antisymmetric)
    Label: 1 if pact_A > pact_B
    """
    rows, labels, valid_mask = [], [], []
    for i, row in pairs_df.iterrows():
        fa = feat_dict.get(row["compound_A"])
        fb = feat_dict.get(row["compound_B"])
        if fa is None or fb is None:
            valid_mask.append(False)
            continue
        delta = fa.astype(float) - fb.astype(float)
        rows.append(delta)
        labels.append(1 if row["pact_A"] > row["pact_B"] else 0)
        valid_mask.append(True)

    X = np.stack(rows)          # (N_valid, D)
    y = np.array(labels)        # (N_valid,)
    valid_idx = pairs_df.index[valid_mask].tolist()

    if dock_feats is not None:
        # dock_feats: (len(pairs_df), 2) — already delta, align to valid
        vm_arr = np.array(valid_mask)
        X = np.hstack([X, dock_feats[vm_arr]])
        log.info(f"  Feature matrix with docking: {X.shape}")
    else:
        log.info(f"  Feature matrix (no docking): {X.shape}")

    return X, y, valid_idx

# ── Train/evaluate one seed+fold split ───────────────────────────────────────
def run_cv(X, y, groups, seed):
    gkf = GroupKFold(n_splits=N_FOLD)
    oof_prob = np.full(len(y), np.nan)

    for fold, (tr_idx, va_idx) in enumerate(gkf.split(X, y, groups)):
        X_tr, y_tr = X[tr_idx], y[tr_idx]
        X_va, y_va = X[va_idx], y[va_idx]

        model = lgb.LGBMClassifier(
            n_estimators=500,
            learning_rate=0.05,
            num_leaves=31,
            subsample=0.8,
            colsample_bytree=0.8,
            min_child_samples=5,
            random_state=seed,
            verbose=-1,
            n_jobs=4,
        )
        model.fit(
            X_tr, y_tr,
            eval_set=[(X_va, y_va)],
            callbacks=[lgb.early_stopping(50, verbose=False),
                       lgb.log_evaluation(-1)],
        )
        oof_prob[va_idx] = model.predict_proba(X_va)[:, 1]

    return oof_prob

# ─────────────────────────────────────────────────────────────────────────────
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-dir",    required=True)
    ap.add_argument("--results-dir", default="results/final")
    ap.add_argument("--blend-only",  action="store_true",
                    help="Skip retraining; use saved oof_pair_cls_dock.npz")
    args = ap.parse_args()

    data_dir    = Path(args.data_dir)
    results_dir = Path(args.results_dir)
    results_dir.mkdir(parents=True, exist_ok=True)

    feat_dir = data_dir / "feature_blocks"

    # ── Load pairs ────────────────────────────────────────────────────────────
    pairs_path = data_dir / "cohort" / "pairs_used.csv"
    pairs_df   = pd.read_csv(pairs_path)
    log.info(f"Loaded {len(pairs_df)} pairs")
    pairs_df["exp_delta"] = pairs_df["pact_A"] - pairs_df["pact_B"]
    y_true_dir = (pairs_df["exp_delta"].values > 0).astype(int)

    mask10 = np.abs(pairs_df["exp_delta"].values) >= 1.0
    mask2  = np.abs(pairs_df["exp_delta"].values) >= np.log10(2)
    log.info(f"Evaluation pairs: fold>=10: {mask10.sum()}, fold>=2: {mask2.sum()}")

    # ── Docking delta features ────────────────────────────────────────────────
    dock_cols = ["ad4_score_A", "ad4_score_B", "vina_score_A", "vina_score_B"]
    has_dock  = all(c in pairs_df.columns for c in dock_cols)
    if has_dock:
        delta_ad4  = (pairs_df["ad4_score_B"].values
                      - pairs_df["ad4_score_A"].values)   # more neg = better → flip
        delta_vina = (pairs_df["vina_score_B"].values
                      - pairs_df["vina_score_A"].values)
        # z-normalise before injecting so they don't dominate descriptor range
        dock_arr = np.stack([
            (delta_ad4  - delta_ad4.mean())  / (delta_ad4.std()  + 1e-9),
            (delta_vina - delta_vina.mean()) / (delta_vina.std() + 1e-9),
        ], axis=1)  # shape (N_pairs, 2)
        log.info(f"Docking Δ features: AD4 Δ  mean={delta_ad4.mean():.3f}  "
                 f"Vina Δ mean={delta_vina.mean():.3f}")
    else:
        log.warning(f"Docking columns missing from pairs_used.csv. "
                    f"Running WITHOUT docking Δ features.")
        dock_arr = None

    # ── Form A MLP OOF (compound-level) ──────────────────────────────────────
    oof_mlp_path = results_dir / "oof_compound_mlp_noF9.npz"
    if not oof_mlp_path.exists():
        log.error("oof_compound_mlp_noF9.npz not found. Run stereoatlas_final_c_blend.py first.")
        return

    oof_mlp  = np.load(oof_mlp_path, allow_pickle=True)
    mlp_cids = oof_mlp["cids"]
    mlp_pred = oof_mlp["oof"]           # OOF predicted pact
    cid2pred = dict(zip(mlp_cids, mlp_pred))

    pred_A   = np.array([cid2pred.get(c, np.nan) for c in pairs_df["compound_A"]])
    pred_B   = np.array([cid2pred.get(c, np.nan) for c in pairs_df["compound_B"]])
    mlp_delta = pred_A - pred_B
    mlp_prob  = 1 / (1 + np.exp(-znorm(mlp_delta)))

    # ── Form C classifier with docking Δ ─────────────────────────────────────
    oof_cls_dock_path = results_dir / "oof_pair_cls_dock.npz"

    if args.blend_only and oof_cls_dock_path.exists():
        log.info("--blend-only: loading saved oof_pair_cls_dock.npz")
        d = np.load(oof_cls_dock_path, allow_pickle=True)
        cls_probs_all = d["probs_mean"]
        pair_valid_idx = list(d["pair_valid_idx"])
    else:
        # Feature set: fC3 = DF9 + DF1 + DF11 (pair-delta descriptors)
        # Load compound-level features
        feat_files = {
            "F9":  feat_dir / "F9_PyDescC_Full.npz",
            "F1":  feat_dir / "F1_rdkit_chiral_fps.npz",
            "F11": feat_dir / "F11_ChiralDesc.npz",
        }
        log.info("Loading descriptor features for fC3 (F9+F1+F11) ...")
        feat_dicts = {}
        for name, fpath in feat_files.items():
            if not fpath.exists():
                log.error(f"Feature file not found: {fpath}")
                return
            feat_dicts[name] = load_npz(fpath)
            log.info(f"  {name}: {len(feat_dicts[name])} compounds loaded")

        # Concatenate compound features → compound-level combined dict
        all_cids = set(feat_dicts["F9"].keys())
        comb_dict = {}
        for cid in all_cids:
            parts = []
            skip = False
            for name in ["F9", "F1", "F11"]:
                v = feat_dicts[name].get(cid)
                if v is None:
                    skip = True; break
                parts.append(v.astype(np.float32))
            if not skip:
                comb_dict[cid] = np.concatenate(parts)

        log.info(f"Combined fC3 dict: {len(comb_dict)} compounds, "
                 f"dim={next(iter(comb_dict.values())).shape[0]}")

        # Build pair feature matrix (antisymmetric deltas)
        # IMPORTANT: filter tied pairs (pact_A == pact_B) — ambiguous labels corrupt training
        non_tied_mask = np.abs(pairs_df["exp_delta"].values) > 0
        pairs_train_df = pairs_df[non_tied_mask].copy().reset_index(drop=False)
        log.info(f"Non-tied pairs for training: {non_tied_mask.sum()} / {len(pairs_df)}")

        X_pair, y_pair, pair_valid_local = make_pair_features(
            pairs_train_df, comb_dict,
            dock_feats=dock_arr[non_tied_mask] if dock_arr is not None else None
        )
        # Map local indices back to original pairs_df indices
        pair_valid_idx = [pairs_train_df.loc[li, "index"] for li in pair_valid_local]

        # Group array aligned to valid pairs
        family_arr = pairs_train_df.loc[pair_valid_local, "family_id"].values

        # Multi-seed CV
        log.info(f"\n=== Training Form C+Docking Classifier "
                 f"({len(SEEDS)} seeds × {N_FOLD} folds) ===")
        probs_seeds = []
        for seed in SEEDS:
            t0 = time.time()
            probs = run_cv(X_pair, y_pair, family_arr, seed)
            probs_seeds.append(probs)
            auc = roc_auc_score(
                y_true_dir[pair_valid_idx][mask10[pair_valid_idx]],
                probs[mask10[pair_valid_idx]]
            )
            log.info(f"  seed={seed}  AUROC>=10={auc:.4f}  ({time.time()-t0:.0f}s)")

        cls_probs_all = np.mean(probs_seeds, axis=0)  # (N_valid_pairs,)

        # Save OOF cache
        np.savez(
            oof_cls_dock_path,
            probs_mean=cls_probs_all,
            pair_valid_idx=np.array(pair_valid_idx),
        )
        log.info(f"Saved OOF cache → {oof_cls_dock_path}")

    # Align cls+dock probs to full pairs_df
    cls_dock_prob_full = np.full(len(pairs_df), np.nan)
    for arr_i, df_i in enumerate(pair_valid_idx):
        cls_dock_prob_full[df_i] = cls_probs_all[arr_i]

    valid_both = (~np.isnan(mlp_prob)) & (~np.isnan(cls_dock_prob_full))
    log.info(f"Pairs with both MLP + cls+dock scores: {valid_both.sum()}")

    # ── Evaluate ──────────────────────────────────────────────────────────────
    rows = []

    def eval_model(label, prob, tag="", do_ci=True):
        # filter NaN (tied pairs not scored by cls)
        valid = ~np.isnan(prob)
        p10   = valid & mask10
        p2    = valid & mask2
        if p10.sum() == 0:
            log.warning(f"  {label}: no valid fold>=10 pairs — skipping")
            return None
        dir_acc = np.mean(y_true_dir[valid] == (prob[valid] > 0.5)) * 100
        auc10   = roc_auc_score(y_true_dir[p10], prob[p10])
        auc2    = roc_auc_score(y_true_dir[p2],  prob[p2])
        ci_str  = ""
        lo = hi = None
        if do_ci:
            lo, hi = bootstrap_auc(y_true_dir[p10], prob[p10])
            ci_str = f"[{lo:.3f},{hi:.3f}]"
        log.info(f"  {label:<46} Dir={dir_acc:.2f}%  AUROC>=10={auc10:.4f} "
                 f"{ci_str}  AUROC>=2={auc2:.4f} {tag}")
        return dict(model=label, dir_pct=dir_acc, auroc_ge10=auc10,
                    auroc_ge2=auc2, ci_lo=lo, ci_hi=hi)

    log.info("\n=== SINGLE MODELS ===")
    rows.append(eval_model("A_mlp_noF9", mlp_prob))
    rows.append(eval_model("C_cls_dock (fC3+AD4Δ+VinΔ)", cls_dock_prob_full))

    log.info("\n=== BLEND: MLP + Classifier+Docking ===")
    # Equal weight
    b_eq = 0.5*znorm(mlp_prob) + 0.5*znorm(cls_dock_prob_full)
    p_eq = 1/(1+np.exp(-b_eq))
    rows.append(eval_model("blend_mlp+cls_dock_equal", p_eq, tag="HEADLINE"))

    # Grid search over MLP weight
    log.info("\n  Grid search blend weight:")
    best_auc, best_wmlp = 0, 0.5
    for wmlp in np.arange(0.1, 1.0, 0.1):
        wcls = 1 - wmlp
        b  = wmlp*znorm(mlp_prob) + wcls*znorm(cls_dock_prob_full)
        bp = 1/(1+np.exp(-b))
        auc = roc_auc_score(y_true_dir[mask10], bp[mask10])
        if auc > best_auc:
            best_auc, best_wmlp = auc, wmlp
        log.info(f"    wmlp={wmlp:.1f}  AUROC>=10={auc:.4f}")

    b_best = best_wmlp*znorm(mlp_prob) + (1-best_wmlp)*znorm(cls_dock_prob_full)
    p_best = 1/(1+np.exp(-b_best))
    rows.append(eval_model(f"blend_mlp+cls_dock_bestW={best_wmlp:.1f}",
                            p_best, tag="OPTIMISTIC (grid-best)"))

    # ── Reference: original A+C blend ─────────────────────────────────────────
    oof_cls_path = results_dir / "oof_pair_cls.npz"
    if oof_cls_path.exists():
        log.info("\n=== REFERENCE: Original A+C Blend (no docking) ===")
        oof_cls = np.load(oof_cls_path, allow_pickle=True)
        cls_pair_ids_ref = oof_cls["pair_id"]
        cls_logits_ref   = oof_cls["logit"]
        cls_probs_ref    = 1 / (1 + np.exp(-cls_logits_ref))
        # Align: try string key compA__compB, then integer index
        cls_orig_full = np.full(len(pairs_df), np.nan)
        pid2prob_ref  = dict(zip(cls_pair_ids_ref, cls_probs_ref))
        pid_set_ref   = set(cls_pair_ids_ref)
        use_str_ref   = len(pid_set_ref) > 0 and isinstance(next(iter(pid_set_ref)), str)
        for i, row in pairs_df.iterrows():
            sk = f"{row['compound_A']}|{row['compound_B']}"
            rk = f"{row['compound_B']}|{row['compound_A']}"
            if use_str_ref and sk in pid2prob_ref:
                cls_orig_full[i] = pid2prob_ref[sk]
            elif use_str_ref and rk in pid2prob_ref:
                cls_orig_full[i] = 1 - pid2prob_ref[rk]
            elif i in pid2prob_ref:
                cls_orig_full[i] = pid2prob_ref[i]
        b_ref = 0.5*znorm(mlp_prob) + 0.5*znorm(cls_orig_full)
        rows.append(eval_model("blend_mlp+cls_original (reference)",
                               1/(1+np.exp(-b_ref)), tag="original 0.8212"))

    # ── Save outputs ──────────────────────────────────────────────────────────
    lb_df = pd.DataFrame([r for r in rows if r is not None])
    lb_path = results_dir / "final_leaderboard_cls_dock.csv"
    lb_df.to_csv(lb_path, index=False)
    log.info(f"\nWrote {lb_path}")

    pairs_out = pairs_df.copy()
    pairs_out["mlp_prob"]          = mlp_prob
    pairs_out["cls_dock_prob"]     = cls_dock_prob_full
    pairs_out["blend_eq_prob"]     = p_eq
    pairs_out["blend_best_prob"]   = p_best
    pairs_out["blend_correct"]     = (p_eq > 0.5).astype(int) == y_true_dir
    pairs_out.to_csv(results_dir / "pairs_pred_cls_dock.csv", index=False)
    log.info("Wrote pairs_pred_cls_dock.csv")

    best_row = max(rows, key=lambda r: r["auroc_ge10"])
    log.info(f"\n{'='*60}")
    log.info(f"BEST: {best_row['model']}")
    log.info(f"  AUROC>=10 = {best_row['auroc_ge10']:.4f}")
    log.info(f"  Dir%      = {best_row['dir_pct']:.2f}%")
    log.info(f"{'='*60}")

if __name__ == "__main__":
    main()
