"""
stereoatlas_stack.py
====================
Nested Ridge / Logistic meta-learner stacking over all OOF signals.

Level-0 OOF signals (all pre-computed, no leakage):
  1. LambdaRank noF9     — compound-level OOF ranking score
  2. MLP noF9            — compound-level OOF regression
  3. Form C classifier   — pair-level OOF logit
  4. AD4 docking Δ       — physics signal (no training needed)
  5. Vina docking Δ      — physics signal

Meta-learner: Logistic Regression with L2 (GroupKFold-5 inner CV for C tuning).
Evaluation: GroupKFold-5 outer loop (same groups = family_id). Fully nested.

Usage:
    python scripts/stereoatlas_stack.py --data-dir ~/ml_ror_gamma/data

Optional 6th signal (if Form B OOF exists):
    python scripts/stereoatlas_stack.py --data-dir ~/ml_ror_gamma/data --use-formb
"""

import argparse
import logging
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.special import expit
from sklearn.linear_model import LogisticRegressionCV, RidgeClassifierCV
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import GroupKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

warnings.filterwarnings("ignore")
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    datefmt="%Y-%m-%d %H:%M:%S",
)
log = logging.getLogger(__name__)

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

def evaluate(label, prob, y_true, mask10, mask2, tag="", do_ci=True):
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
    log.info(f"  {label:<52} Dir={dir_acc:.2f}%  AUROC>=10={auc10:.4f} "
             f"{ci_str}  AUROC>=2={auc2:.4f} {tag}")
    return dict(model=label, dir_pct=dir_acc, auroc_ge10=auc10,
                auroc_ge2=auc2, ci_lo=lo, ci_hi=hi)

# ─────────────────────────────────────────────────────────────────────────────
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-dir",    required=True)
    ap.add_argument("--results-dir", default="results/final")
    ap.add_argument("--use-formb",   action="store_true",
                    help="Add Form B OOF as 6th signal (if oof_pair_formb.npz exists)")
    args = ap.parse_args()

    data_dir    = Path(args.data_dir)
    results_dir = Path(args.results_dir)

    # ── Load pairs ────────────────────────────────────────────────────────────
    pairs_df = pd.read_csv(data_dir / "cohort" / "pairs_used.csv")
    log.info(f"Loaded {len(pairs_df)} pairs")
    pairs_df["exp_delta"] = pairs_df["pact_A"] - pairs_df["pact_B"]
    y_true   = (pairs_df["exp_delta"].values > 0).astype(int)
    mask10   = np.abs(pairs_df["exp_delta"].values) >= 1.0
    mask2    = np.abs(pairs_df["exp_delta"].values) >= np.log10(2)
    groups   = pairs_df["family_id"].values   # for GroupKFold
    log.info(f"Non-tied pairs: fold>=10: {mask10.sum()}, fold>=2: {mask2.sum()}")

    # ── Signal 1: LambdaRank OOF ──────────────────────────────────────────────
    lr_path = results_dir / "oof_compound_lambdarank.npz"
    if not lr_path.exists():
        log.error("oof_compound_lambdarank.npz not found. Run stereoatlas_lambdarank.py first.")
        return
    d_lr      = np.load(lr_path, allow_pickle=True)
    lr_cids   = d_lr["cids"]
    lr_scores = d_lr["oof_score_mean"]
    cid2lr    = dict(zip(lr_cids, lr_scores))
    lr_delta  = np.array([cid2lr.get(c, np.nan) for c in pairs_df["compound_A"]]) \
              - np.array([cid2lr.get(c, np.nan) for c in pairs_df["compound_B"]])
    s_lr      = znorm(lr_delta)
    log.info(f"Signal 1 LambdaRank: {(~np.isnan(s_lr)).sum()} valid pairs")

    # ── Signal 2: MLP OOF ────────────────────────────────────────────────────
    mlp_path = results_dir / "oof_compound_mlp_noF9.npz"
    if not mlp_path.exists():
        log.error("oof_compound_mlp_noF9.npz not found.")
        return
    d_mlp     = np.load(mlp_path, allow_pickle=True)
    mlp_cids  = d_mlp["cids"]
    mlp_preds = d_mlp["oof"]
    cid2mlp   = dict(zip(mlp_cids, mlp_preds))
    mlp_delta = np.array([cid2mlp.get(c, np.nan) for c in pairs_df["compound_A"]]) \
              - np.array([cid2mlp.get(c, np.nan) for c in pairs_df["compound_B"]])
    s_mlp     = znorm(mlp_delta)
    log.info(f"Signal 2 MLP:        {(~np.isnan(s_mlp)).sum()} valid pairs")

    # ── Signal 3: Form C classifier OOF ──────────────────────────────────────
    cls_path = results_dir / "oof_pair_cls.npz"
    if not cls_path.exists():
        log.error("oof_pair_cls.npz not found.")
        return
    d_cls       = np.load(cls_path, allow_pickle=True)
    cls_pids    = d_cls["pair_id"]
    cls_logits  = d_cls["logit"]
    pid2logit   = dict(zip(cls_pids, cls_logits))
    cls_sig     = np.full(len(pairs_df), np.nan)
    for i, row in pairs_df.iterrows():
        sk = f"{row['compound_A']}|{row['compound_B']}"
        rk = f"{row['compound_B']}|{row['compound_A']}"
        if sk in pid2logit:
            cls_sig[i] = pid2logit[sk]
        elif rk in pid2logit:
            cls_sig[i] = -pid2logit[rk]   # flip sign (not prob, raw logit)
    s_cls = znorm(cls_sig)
    log.info(f"Signal 3 Classifier: {(~np.isnan(s_cls)).sum()} valid pairs")

    # ── Signals 4 & 5: Docking ────────────────────────────────────────────────
    dock_cols = ["ad4_score_A", "ad4_score_B", "vina_score_A", "vina_score_B"]
    has_dock  = all(c in pairs_df.columns for c in dock_cols)
    if has_dock:
        delta_ad4  = pairs_df["ad4_score_B"].values - pairs_df["ad4_score_A"].values
        delta_vina = pairs_df["vina_score_B"].values - pairs_df["vina_score_A"].values
        s_ad4  = znorm(delta_ad4)
        s_vina = znorm(delta_vina)
        log.info(f"Signal 4 AD4 Δ:      {(~np.isnan(s_ad4)).sum()} valid pairs")
        log.info(f"Signal 5 Vina Δ:     {(~np.isnan(s_vina)).sum()} valid pairs")
    else:
        log.warning("Docking columns not found — skipping signals 4 & 5")
        s_ad4  = np.full(len(pairs_df), np.nan)
        s_vina = np.full(len(pairs_df), np.nan)

    # ── Signal 6: Form B OOF (optional) ──────────────────────────────────────
    s_formb = np.full(len(pairs_df), np.nan)
    formb_paths = [
        results_dir / "oof_pair_formb.npz",
        results_dir / "oof_compound_formb.npz",
        results_dir.parent / "formB" / "oof_pair.npz",
    ]
    if args.use_formb:
        for p in formb_paths:
            if p.exists():
                log.info(f"Found Form B OOF: {p}")
                d_b = np.load(p, allow_pickle=True)
                log.info(f"  Keys: {list(d_b.keys())}")
                # try to extract signal — handle flexibly
                if "logit" in d_b:
                    pids_b = d_b.get("pair_id", d_b.get("pair_ids", None))
                    if pids_b is not None:
                        pid2b = dict(zip(pids_b, d_b["logit"]))
                        for i, row in pairs_df.iterrows():
                            sk = f"{row['compound_A']}|{row['compound_B']}"
                            rk = f"{row['compound_B']}|{row['compound_A']}"
                            if sk in pid2b:
                                s_formb[i] = pid2b[sk]
                            elif rk in pid2b:
                                s_formb[i] = -pid2b[rk]
                        s_formb = znorm(s_formb)
                        log.info(f"Signal 6 Form B:     {(~np.isnan(s_formb)).sum()} valid pairs")
                break

    # ── Assemble meta-feature matrix ──────────────────────────────────────────
    signals     = [s_lr, s_mlp, s_cls, s_ad4, s_vina]
    sig_names   = ["LR", "MLP", "cls", "AD4", "Vina"]
    if (~np.isnan(s_formb)).sum() > 100:
        signals.append(s_formb)
        sig_names.append("FormB")

    X_meta = np.column_stack(signals)  # (N_pairs, N_signals)
    log.info(f"\nMeta-feature matrix: {X_meta.shape}  signals={sig_names}")

    # Keep only rows where ALL signals are valid
    valid_all = np.all(~np.isnan(X_meta), axis=1)
    # Also keep rows where at least signals 1-3 are valid (impute dock with 0)
    valid_ml  = np.all(~np.isnan(X_meta[:, :3]), axis=1)

    # For dock signals, fill NaN with 0 (mean-impute in z-score space)
    X_meta_imp = X_meta.copy()
    for j in range(X_meta_imp.shape[1]):
        nan_mask = np.isnan(X_meta_imp[:, j])
        X_meta_imp[nan_mask, j] = 0.0

    log.info(f"Pairs with all signals valid: {valid_all.sum()}")
    log.info(f"Pairs with ML signals valid (dock imputed): {valid_ml.sum()}")

    rows = []

    # ── Reference: equal-weight z-score blend (our current 0.8281 baseline) ──
    log.info("\n=== REFERENCE: Equal-weight blend (current best) ===")
    b_ref   = np.nansum(X_meta[:, :5] * np.array([0.3, 0.3, 0.3, 0.05, 0.05]),
                        axis=1)
    valid_r = ~np.isnan(b_ref)
    b_ref[~valid_r] = np.nan
    rows.append(evaluate("LR+MLP+cls+dock_equal (0.3,0.3,0.3,0.05,0.05)",
                         expit(b_ref), y_true, mask10, mask2,
                         tag="current best 0.8281"))

    # ── Strategy 1: Nested LogisticRegression CV meta-learner ─────────────────
    log.info("\n=== NESTED STACKING: Logistic Regression CV meta-learner ===")
    Cs = np.logspace(-4, 2, 15)
    gkf = GroupKFold(n_splits=N_FOLD)

    # Full nested CV: train meta-learner on 4 folds, predict on 5th
    oof_logistic = np.full(len(pairs_df), np.nan)
    fold_coefs   = []

    for fold, (tr_idx, va_idx) in enumerate(gkf.split(X_meta_imp, y_true, groups)):
        X_tr, y_tr = X_meta_imp[tr_idx], y_true[tr_idx]
        X_va       = X_meta_imp[va_idx]

        meta = LogisticRegressionCV(
            Cs=Cs,
            cv=GroupKFold(n_splits=4).split(X_tr, y_tr,
                                             groups[tr_idx]),
            penalty="l2",
            solver="lbfgs",
            max_iter=1000,
            random_state=42,
        )
        meta.fit(X_tr, y_tr)
        oof_logistic[va_idx] = meta.predict_proba(X_va)[:, 1]
        fold_coefs.append(meta.coef_[0])
        log.info(f"  fold {fold}: best_C={meta.C_[0]:.4f}  "
                 f"coefs={dict(zip(sig_names, meta.coef_[0].round(3)))}")

    log.info(f"  Mean coefs: {dict(zip(sig_names, np.mean(fold_coefs, axis=0).round(3)))}")
    rows.append(evaluate("nested_LogisticCV_stack",
                         oof_logistic, y_true, mask10, mask2,
                         tag="HONEST nested CV", do_ci=True))

    # ── Strategy 2: Ridge Classifier CV (faster, similar to Logistic) ─────────
    log.info("\n=== NESTED STACKING: Ridge Classifier CV ===")
    oof_ridge = np.full(len(pairs_df), np.nan)
    alphas    = np.logspace(-3, 5, 20)

    for fold, (tr_idx, va_idx) in enumerate(gkf.split(X_meta_imp, y_true, groups)):
        X_tr, y_tr = X_meta_imp[tr_idx], y_true[tr_idx]
        X_va       = X_meta_imp[va_idx]

        meta = Pipeline([
            ("scaler", StandardScaler()),
            ("ridge",  RidgeClassifierCV(alphas=alphas, cv=5)),
        ])
        meta.fit(X_tr, y_tr)
        # RidgeClassifier doesn't give probabilities; use decision function
        scores = meta.decision_function(X_va)
        oof_ridge[va_idx] = expit(znorm(scores) * 2)  # scale then sigmoid

    rows.append(evaluate("nested_RidgeCV_stack",
                         oof_ridge, y_true, mask10, mask2,
                         tag="HONEST nested CV", do_ci=True))

    # ── Strategy 3: Signal combination with held-out weight optimisation ───────
    log.info("\n=== NESTED WEIGHT OPTIMISATION (per-fold weight tuning) ===")
    # For each outer fold: tune weights on remaining 4 folds, apply to held-out fold
    oof_nestedW = np.full(len(pairs_df), np.nan)
    fold_weights = []

    weight_grid = []
    for wlr in [0.2, 0.3, 0.4]:
        for wmlp in [0.2, 0.3, 0.4]:
            for wcls in [0.2, 0.3, 0.4]:
                if abs(wlr + wmlp + wcls - 1.0) < 0.15:  # allow some slack
                    weight_grid.append((wlr, wmlp, wcls,
                                        (1-wlr-wmlp-wcls)/2,
                                        (1-wlr-wmlp-wcls)/2))

    for fold, (tr_idx, va_idx) in enumerate(gkf.split(X_meta_imp, y_true, groups)):
        X_tr_s   = X_meta_imp[tr_idx]
        y_tr_s   = y_true[tr_idx]
        mask10_tr = mask10[tr_idx]

        best_w, best_auc = weight_grid[0], 0
        for w in weight_grid:
            wv = np.array(w[:len(sig_names)])
            wv = wv / wv.sum()
            b  = X_tr_s @ wv
            p  = expit(znorm(b))
            if mask10_tr.sum() < 5:
                continue
            auc = roc_auc_score(y_tr_s[mask10_tr], p[mask10_tr])
            if auc > best_auc:
                best_auc, best_w = auc, w

        fold_weights.append(best_w)
        wv = np.array(best_w[:len(sig_names)])
        wv = wv / wv.sum()
        b_va = X_meta_imp[va_idx] @ wv
        oof_nestedW[va_idx] = expit(znorm(b_va))

    log.info(f"  Per-fold best weights:")
    for f, w in enumerate(fold_weights):
        log.info(f"    fold {f}: LR={w[0]:.2f} MLP={w[1]:.2f} "
                 f"cls={w[2]:.2f} AD4={w[3]:.2f} Vina={w[4]:.2f}")

    rows.append(evaluate("nested_weight_opt",
                         oof_nestedW, y_true, mask10, mask2,
                         tag="HONEST nested weight tuning", do_ci=True))

    # ── Ensemble the meta-learners themselves ──────────────────────────────────
    log.info("\n=== META-ENSEMBLE (average all honest stackers) ===")
    meta_ens = np.nanmean(np.column_stack([
        oof_logistic, oof_ridge, oof_nestedW
    ]), axis=1)
    rows.append(evaluate("meta_ensemble_logistic+ridge+nestedW",
                         meta_ens, y_true, mask10, mask2,
                         tag="HONEST", do_ci=True))

    # ── Save ──────────────────────────────────────────────────────────────────
    valid_rows = [r for r in rows if r is not None]
    pd.DataFrame(valid_rows).to_csv(
        results_dir / "final_leaderboard_stack.csv", index=False)
    log.info(f"\nWrote final_leaderboard_stack.csv")

    pairs_out = pairs_df.copy()
    pairs_out["s_lr"]           = expit(s_lr)
    pairs_out["s_mlp"]          = expit(s_mlp)
    pairs_out["s_cls"]          = expit(s_cls)
    pairs_out["s_ad4"]          = expit(s_ad4) if has_dock else np.nan
    pairs_out["s_vina"]         = expit(s_vina) if has_dock else np.nan
    pairs_out["stack_logistic"] = oof_logistic
    pairs_out["stack_ridge"]    = oof_ridge
    pairs_out["stack_nestedW"]  = oof_nestedW
    pairs_out["stack_ensemble"] = meta_ens
    pairs_out.to_csv(results_dir / "pairs_pred_stack.csv", index=False)
    log.info("Wrote pairs_pred_stack.csv")

    best_row = max(valid_rows, key=lambda r: r["auroc_ge10"])
    log.info(f"\n{'='*60}")
    log.info(f"BEST: {best_row['model']}")
    log.info(f"  AUROC>=10 = {best_row['auroc_ge10']:.4f}")
    log.info(f"  Dir%      = {best_row['dir_pct']:.2f}%")
    log.info(f"{'='*60}")

if __name__ == "__main__":
    main()
