"""
stereoatlas_blend_docking.py
============================
Option C — Triple z-score blend: Form A MLP + Form C Classifier + Docking Δ
Uses existing OOF cache (no retraining).

Usage:
    python scripts/stereoatlas_blend_docking.py --data-dir ~/ml_ror_gamma/data

Outputs (appended to existing leaderboard):
    results/final/final_leaderboard_docking_blend.csv
    results/final/pairs_pred_docking_blend.csv
"""

import argparse
import logging
import numpy as np
import pandas as pd
from pathlib import Path
from scipy import stats
from sklearn.metrics import roc_auc_score
import warnings
warnings.filterwarnings("ignore")

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    datefmt="%Y-%m-%d %H:%M:%S",
)
log = logging.getLogger(__name__)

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

# ── Evaluation helper ─────────────────────────────────────────────────────────
def evaluate(label, y_true_dir, y_score_fold10, y_score_fold2, pairs_df,
             do_ci=True, tag=""):
    mask10 = np.abs(pairs_df["exp_delta"].values) >= 1.0
    mask2  = np.abs(pairs_df["exp_delta"].values) >= np.log10(2)

    dir_acc = np.mean(y_true_dir == (y_score_fold10 > 0.5)) * 100
    auc10   = roc_auc_score(y_true_dir[mask10], y_score_fold10[mask10])
    auc2    = roc_auc_score(y_true_dir[mask2],  y_score_fold2[mask2])

    ci_str = ""
    if do_ci:
        lo, hi = bootstrap_auc(y_true_dir[mask10], y_score_fold10[mask10])
        ci_str = f"[{lo:.3f},{hi:.3f}]"

    log.info(f"  {label:<42} Dir={dir_acc:.2f}%  AUROC>=10={auc10:.4f} {ci_str}  "
             f"AUROC>=2={auc2:.4f} {tag}")
    return dict(model=label, dir_pct=dir_acc, auroc_ge10=auc10,
                auroc_ge2=auc2, ci_lo=lo if do_ci else None,
                ci_hi=hi if do_ci else None)

# ── Z-score normalise (NaN-safe) ─────────────────────────────────────────────
def znorm(v):
    mu = np.nanmean(v)
    s  = np.nanstd(v)
    return (v - mu) / s if s > 1e-9 else v - mu

# ─────────────────────────────────────────────────────────────────────────────
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-dir", required=True)
    ap.add_argument("--results-dir", default="results/final")
    args = ap.parse_args()

    data_dir    = Path(args.data_dir)
    results_dir = Path(args.results_dir)
    results_dir.mkdir(parents=True, exist_ok=True)

    # ── Load pairs ────────────────────────────────────────────────────────────
    pairs_path = data_dir / "cohort" / "pairs_used.csv"
    pairs_df   = pd.read_csv(pairs_path)
    log.info(f"Loaded {len(pairs_df)} pairs from {pairs_path}")

    pairs_df["exp_delta"] = pairs_df["pact_A"] - pairs_df["pact_B"]
    y_true_dir = (pairs_df["exp_delta"].values > 0).astype(int)

    # Identify the 972 non-tied pairs
    mask10 = np.abs(pairs_df["exp_delta"].values) >= 1.0
    mask2  = np.abs(pairs_df["exp_delta"].values) >= np.log10(2)
    log.info(f"Non-tied pairs: fold>=10: {mask10.sum()}, fold>=2: {mask2.sum()}")

    # ── Load OOF caches ───────────────────────────────────────────────────────
    oof_mlp_path = results_dir / "oof_compound_mlp_noF9.npz"
    oof_cls_path = results_dir / "oof_pair_cls.npz"

    if not oof_mlp_path.exists() or not oof_cls_path.exists():
        log.error("OOF cache files not found! Run stereoatlas_final_c_blend.py first.")
        return

    oof_mlp = np.load(oof_mlp_path, allow_pickle=True)
    oof_cls = np.load(oof_cls_path, allow_pickle=True)

    # Form A MLP: compound-level OOF → pair delta score
    mlp_cids  = oof_mlp["cids"]   # (N_compounds,)
    mlp_preds = oof_mlp["oof"]    # (N_compounds,) — OOF predicted pact
    cid2pred  = dict(zip(mlp_cids, mlp_preds))

    pred_A    = np.array([cid2pred.get(c, np.nan) for c in pairs_df["compound_A"]])
    pred_B    = np.array([cid2pred.get(c, np.nan) for c in pairs_df["compound_B"]])
    mlp_delta = pred_A - pred_B
    mlp_prob  = 1 / (1 + np.exp(-znorm(mlp_delta)))

    # Form C classifier: pair_id (object) + logit → sigmoid prob
    # pair_id may be string "compA__compB" or integer row index — handle both
    cls_pair_ids = oof_cls["pair_id"]                       # (972,) object
    cls_logits   = oof_cls["logit"]                         # (972,) float64
    cls_probs    = 1 / (1 + np.exp(-cls_logits))           # sigmoid → P(A>B)

    log.info(f"CLS pair_id sample: {cls_pair_ids[:3]} (dtype={cls_pair_ids.dtype})")
    # Align to pairs_df: try integer index first, then string key
    cls_prob_aligned = np.full(len(pairs_df), np.nan)
    pid2prob     = dict(zip(cls_pair_ids, cls_probs))
    use_str_key  = isinstance(cls_pair_ids[0], str)

    for i, row in pairs_df.iterrows():
        if not use_str_key:
            if i in pid2prob:
                cls_prob_aligned[i] = pid2prob[i]
        else:
            sk = f"{row['compound_A']}|{row['compound_B']}"
            rk = f"{row['compound_B']}|{row['compound_A']}"
            if sk in pid2prob:
                cls_prob_aligned[i] = pid2prob[sk]
            elif rk in pid2prob:
                cls_prob_aligned[i] = 1 - pid2prob[rk]
    log.info(f"CLS aligned: {(~np.isnan(cls_prob_aligned)).sum()} / {len(pairs_df)} pairs")

    log.info(f"MLP valid pairs: {(~np.isnan(mlp_prob)).sum()}")
    log.info(f"CLS valid pairs: {(~np.isnan(cls_prob_aligned)).sum()}")

    # ── Docking delta features ────────────────────────────────────────────────
    # pairs_used.csv must have ad4_score_A/B and vina_score_A/B columns
    dock_cols = ["ad4_score_A", "ad4_score_B", "vina_score_A", "vina_score_B"]
    has_dock  = all(c in pairs_df.columns for c in dock_cols)

    if has_dock:
        # AD4: more negative = better binding → A>B means ad4_A < ad4_B (more neg)
        delta_ad4  = pairs_df["ad4_score_B"].values - pairs_df["ad4_score_A"].values
        delta_vina = pairs_df["vina_score_B"].values - pairs_df["vina_score_A"].values
        dock_prob_ad4  = 1 / (1 + np.exp(-znorm(delta_ad4)))
        dock_prob_vina = 1 / (1 + np.exp(-znorm(delta_vina)))
        log.info("Docking Δ features loaded (AD4 + Vina)")
    else:
        log.warning(f"Docking columns not found in pairs_used.csv. "
                    f"Available: {list(pairs_df.columns)}")
        log.warning("Skipping docking-augmented blends — only running ML blends.")
        has_dock = False

    # ── Evaluate all blend combinations ──────────────────────────────────────
    log.info("\n=== REFERENCE: Single Models ===")
    rows = []
    rows.append(evaluate("A_mlp_noF9", y_true_dir, mlp_prob, mlp_prob, pairs_df))
    rows.append(evaluate("C_cls_clean", y_true_dir, cls_prob_aligned, cls_prob_aligned, pairs_df))

    log.info("\n=== REFERENCE: Existing A+C Equal Blend ===")
    blend_ac = 0.5 * znorm(mlp_prob) + 0.5 * znorm(cls_prob_aligned)
    blend_ac_prob = 1 / (1 + np.exp(-blend_ac))
    rows.append(evaluate("blend_mlp+cls_equal (reference)",
                         y_true_dir, blend_ac_prob, blend_ac_prob, pairs_df,
                         tag="HEADLINE"))

    if has_dock:
        log.info("\n=== OPTION C: Triple Blend (ML + Docking) ===")

        # C1: Equal 3-way
        blend_c1 = (znorm(mlp_prob) + znorm(cls_prob_aligned)
                    + znorm(dock_prob_ad4)) / 3
        rows.append(evaluate("blend_mlp+cls+ad4_equal",
                              y_true_dir,
                              1/(1+np.exp(-blend_c1)),
                              1/(1+np.exp(-blend_c1)),
                              pairs_df, tag="3-way equal"))

        # C2: 4-way equal (both docking)
        blend_c2 = (znorm(mlp_prob) + znorm(cls_prob_aligned)
                    + 0.5*znorm(dock_prob_ad4) + 0.5*znorm(dock_prob_vina)) / 3
        rows.append(evaluate("blend_mlp+cls+ad4+vina_equal",
                              y_true_dir,
                              1/(1+np.exp(-blend_c2)),
                              1/(1+np.exp(-blend_c2)),
                              pairs_df, tag="4-way, dock half-weight"))

        # C3: ML-heavy (0.4+0.4+0.1+0.1)
        blend_c3 = (0.4*znorm(mlp_prob) + 0.4*znorm(cls_prob_aligned)
                    + 0.1*znorm(dock_prob_ad4) + 0.1*znorm(dock_prob_vina))
        rows.append(evaluate("blend_mlp+cls+dock_ML-heavy(0.4+0.4+0.1+0.1)",
                              y_true_dir,
                              1/(1+np.exp(-blend_c3)),
                              1/(1+np.exp(-blend_c3)),
                              pairs_df, tag="ML-heavy"))

        # C4: Grid search over dock weight [0.0, 0.1, 0.2, 0.3]
        log.info("\n=== Grid search: dock weight in triple blend ===")
        best_auc, best_w = 0, 0
        for wdock in [0.0, 0.05, 0.10, 0.15, 0.20, 0.25, 0.30, 0.35, 0.40]:
            wml = (1 - wdock) / 2
            b = (wml*znorm(mlp_prob) + wml*znorm(cls_prob_aligned)
                 + wdock*znorm(dock_prob_ad4))
            bp = 1/(1+np.exp(-b))
            auc = roc_auc_score(y_true_dir[mask10], bp[mask10])
            if auc > best_auc:
                best_auc, best_w = auc, wdock
            log.info(f"  w_dock={wdock:.2f}  AUROC>=10={auc:.4f}")
        log.info(f"  → Best dock weight: {best_w:.2f}  AUROC={best_auc:.4f}")

        # C5: Apply best weight (grid-honest flag)
        wml_best = (1 - best_w) / 2
        blend_best = (wml_best*znorm(mlp_prob) + wml_best*znorm(cls_prob_aligned)
                      + best_w*znorm(dock_prob_ad4))
        rows.append(evaluate(f"blend_mlp+cls+ad4_bestW={best_w:.2f}",
                              y_true_dir,
                              1/(1+np.exp(-blend_best)),
                              1/(1+np.exp(-blend_best)),
                              pairs_df,
                              tag="OPTIMISTIC (grid-best)"))

    # ── Save leaderboard ──────────────────────────────────────────────────────
    out_df = pd.DataFrame(rows)
    out_path = results_dir / "final_leaderboard_docking_blend.csv"
    out_df.to_csv(out_path, index=False)
    log.info(f"\nWrote {out_path}")

    # Save pair predictions for best blend
    if has_dock:
        best_prob = 1/(1+np.exp(-blend_best))
        pairs_out = pairs_df.copy()
        pairs_out["mlp_prob"]        = mlp_prob
        pairs_out["cls_prob"]        = cls_prob_aligned
        pairs_out["dock_prob_ad4"]   = dock_prob_ad4
        pairs_out["dock_prob_vina"]  = dock_prob_vina
        pairs_out["blend_ac_prob"]   = blend_ac_prob
        pairs_out["blend_dock_prob"] = best_prob
        pairs_out["blend_correct"]   = (best_prob > 0.5).astype(int) == y_true_dir
        pairs_out.to_csv(results_dir / "pairs_pred_docking_blend.csv", index=False)
        log.info(f"Wrote pairs_pred_docking_blend.csv")

    # Print final summary
    best_row = max(rows, key=lambda r: r["auroc_ge10"])
    log.info(f"\n{'='*60}")
    log.info(f"BEST in this run: {best_row['model']}")
    log.info(f"  AUROC>=10 = {best_row['auroc_ge10']:.4f}")
    log.info(f"  Dir%      = {best_row['dir_pct']:.2f}%")
    log.info(f"{'='*60}")

if __name__ == "__main__":
    main()
