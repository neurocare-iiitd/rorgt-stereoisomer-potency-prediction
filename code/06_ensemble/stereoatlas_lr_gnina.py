"""
stereoatlas_lr_gnina.py
=======================
LambdaRank with noF9 + GNINA CNNaffinity features.

Adds gnina_cnn_affinity and gnina_max_cnn_affinity as compound-level features
alongside the existing noF9 feature set (F1+F2+F3+F10+F11).
Missing GNINA scores (~10% of compounds) are mean-imputed.

Usage:
    python scripts/stereoatlas_lr_gnina.py --data-dir ~/ml_ror_gamma/data \
        --gnina-csv /path/to/gnina_features.csv

Outputs:
    results/final/oof_compound_lr_gnina.npz
    results/final/final_leaderboard_lr_gnina.csv
"""

import argparse, logging, time, warnings
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.special import expit
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import GroupKFold
import lightgbm as lgb

warnings.filterwarnings("ignore")
logging.basicConfig(level=logging.INFO,
                    format="%(asctime)s [%(levelname)s] %(message)s",
                    datefmt="%Y-%m-%d %H:%M:%S")
log = logging.getLogger(__name__)

SEEDS  = [42, 17, 91]
N_FOLD = 5
FEAT_FILES = {
    "F1":  "F1_rdkit_chiral_fps.npz",
    "F2":  "F2_USRCAT.npz",
    "F3":  "F3_E3FP.npz",
    "F10": "F10_MAP4C.npz",
    "F11": "F11_ChiralDesc.npz",
}

# ── Helpers ───────────────────────────────────────────────────────────────────
def bootstrap_auc(y_true, y_score, n_boot=2000, seed=42):
    rng = np.random.RandomState(seed)
    aucs = []
    for _ in range(n_boot):
        idx = rng.randint(0, len(y_true), len(y_true))
        if len(np.unique(y_true[idx])) < 2: continue
        aucs.append(roc_auc_score(y_true[idx], y_score[idx]))
    return np.percentile(aucs, 2.5), np.percentile(aucs, 97.5)

def znorm(v):
    mu, s = np.nanmean(v), np.nanstd(v)
    return (v - mu) / s if s > 1e-9 else v - mu

def load_npz(path):
    d = np.load(path, allow_pickle=True)
    return dict(zip(d["cids"], d["features"]))

def make_rank_labels(pact_vals, family_ids):
    labels = np.zeros(len(pact_vals), dtype=np.int32)
    for fam in np.unique(family_ids):
        mask  = family_ids == fam
        labels[mask] = np.argsort(np.argsort(pact_vals[mask])).astype(np.int32)
    return labels

def group_sizes_contiguous(family_ids):
    sizes, prev = [], None
    for fid in family_ids:
        if fid != prev: sizes.append(1); prev = fid
        else: sizes[-1] += 1
    return np.array(sizes, dtype=np.int32)

def run_lambdarank_cv(X, pact, family_ids, seed):
    gkf = GroupKFold(n_splits=N_FOLD)
    oof = np.full(len(pact), np.nan)
    for fold, (tr_idx, va_idx) in enumerate(gkf.split(X, pact, family_ids)):
        tr_fam, va_fam = family_ids[tr_idx], family_ids[va_idx]
        tr_s = np.argsort(tr_fam, kind="stable")
        va_s = np.argsort(va_fam, kind="stable")
        X_tr = X[tr_idx][tr_s]; X_va = X[va_idx][va_s]
        y_tr = make_rank_labels(pact[tr_idx][tr_s], tr_fam[tr_s])
        y_va = make_rank_labels(pact[va_idx][va_s], va_fam[va_s])
        g_tr = group_sizes_contiguous(tr_fam[tr_s])
        g_va = group_sizes_contiguous(va_fam[va_s])
        g_va_e = g_va[g_va >= 2]
        va_keep = np.repeat(g_va >= 2, g_va)
        ranker = lgb.LGBMRanker(
            objective="lambdarank", lambdarank_truncation_level=10,
            metric="ndcg", n_estimators=1000, learning_rate=0.05,
            num_leaves=63, subsample=0.8, colsample_bytree=0.8,
            min_child_samples=5, random_state=seed, verbose=-1, n_jobs=8)
        ranker.fit(X_tr, y_tr, group=g_tr,
                   eval_set=[(X_va[va_keep], y_va[va_keep])],
                   eval_group=[g_va_e],
                   callbacks=[lgb.early_stopping(50, verbose=False),
                               lgb.log_evaluation(-1)])
        sc = ranker.predict(X_va)
        oof[va_idx] = sc[np.argsort(va_s, kind="stable")]
    return oof

def cmp_to_pair_prob(oof, cids, pairs_df):
    c2s = dict(zip(cids, oof))
    sA  = np.array([c2s.get(c, np.nan) for c in pairs_df["compound_A"]])
    sB  = np.array([c2s.get(c, np.nan) for c in pairs_df["compound_B"]])
    return expit(znorm(sA - sB))

def evaluate(label, prob, y, mask10, mask2, tag=""):
    valid = ~np.isnan(prob)
    p10 = valid & mask10; p2 = valid & mask2
    if p10.sum() < 10: return None
    dir_acc = np.mean(y[valid] == (prob[valid] > 0.5)) * 100
    auc10   = roc_auc_score(y[p10], prob[p10])
    auc2    = roc_auc_score(y[p2],  prob[p2])
    lo, hi  = bootstrap_auc(y[p10], prob[p10])
    log.info(f"  {label:<50} Dir={dir_acc:.2f}%  AUROC>=10={auc10:.4f} "
             f"[{lo:.3f},{hi:.3f}]  AUROC>=2={auc2:.4f} {tag}")
    return dict(model=label, dir_pct=dir_acc, auroc_ge10=auc10,
                auroc_ge2=auc2, ci_lo=lo, ci_hi=hi)

# ─────────────────────────────────────────────────────────────────────────────
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-dir",    required=True)
    ap.add_argument("--gnina-csv",   required=True, help="Path to gnina_features.csv")
    ap.add_argument("--results-dir", default="results/final")
    ap.add_argument("--blend-only",  action="store_true")
    args = ap.parse_args()

    data_dir    = Path(args.data_dir)
    results_dir = Path(args.results_dir)
    feat_dir    = data_dir / "feature_blocks"
    results_dir.mkdir(parents=True, exist_ok=True)

    # ── Pairs + labels ───────────────────────────────────────────────────────
    pairs_df = pd.read_csv(data_dir / "cohort" / "pairs_used.csv")
    pairs_df["exp_delta"] = pairs_df["pact_A"] - pairs_df["pact_B"]
    y_true = (pairs_df["exp_delta"].values > 0).astype(int)
    mask10 = np.abs(pairs_df["exp_delta"].values) >= 1.0
    mask2  = np.abs(pairs_df["exp_delta"].values) >= np.log10(2)
    log.info(f"Pairs: {len(pairs_df)}  fold>=10: {mask10.sum()}  fold>=2: {mask2.sum()}")

    # ── GNINA features ───────────────────────────────────────────────────────
    gnina = pd.read_csv(args.gnina_csv).set_index("compound_id")
    log.info(f"GNINA: {len(gnina)} compounds")
    # Use the two best correlating columns: max_cnn_affinity (r=0.32), cnn_affinity (r=0.29)
    gnina_cols = ["gnina_cnn_affinity", "gnina_max_cnn_affinity"]
    gnina_means = {c: gnina[c].mean() for c in gnina_cols}
    log.info(f"GNINA means for imputation: {gnina_means}")

    oof_path = results_dir / "oof_compound_lr_gnina.npz"

    if args.blend_only and oof_path.exists():
        log.info("--blend-only: loading cached OOF")
        d = np.load(oof_path, allow_pickle=True)
        cids, lr_oof = d["cids"], d["oof_score_mean"]
    else:
        # ── Load noF9 compound features ───────────────────────────────────
        log.info("Loading noF9 features ...")
        feat_dicts = {}
        for name, fname in FEAT_FILES.items():
            fd = load_npz(feat_dir / fname)
            feat_dicts[name] = fd
            log.info(f"  {name}: {len(fd)} compounds  dim={next(iter(fd.values())).shape[0]}")

        # Compound metadata
        cid2fam, cid2pact = {}, {}
        for _, row in pairs_df.iterrows():
            for side in [("compound_A","pact_A"), ("compound_B","pact_B")]:
                cid2fam[str(row[side[0]])]  = row["family_id"]
                cid2pact[str(row[side[0]])] = row[side[1]]

        all_cids = sorted(set.intersection(*[set(d.keys()) for d in feat_dicts.values()])
                          & set(cid2fam.keys()))
        log.info(f"Compounds with all noF9 features: {len(all_cids)}")

        # Build feature matrix: noF9 + GNINA
        X_list, cids_valid, fams, pacts = [], [], [], []
        gnina_missing = 0
        for cid in all_cids:
            if np.isnan(cid2pact.get(cid, np.nan)): continue
            # noF9
            noF9 = np.concatenate([feat_dicts[n][cid].astype(np.float32)
                                    for n in FEAT_FILES])
            # GNINA: impute with column mean if missing
            gnina_feats = []
            for col in gnina_cols:
                if cid in gnina.index and not np.isnan(gnina.loc[cid, col]):
                    gnina_feats.append(float(gnina.loc[cid, col]))
                else:
                    gnina_feats.append(float(gnina_means[col]))
                    gnina_missing += 1 if col == gnina_cols[0] else 0
            feat_vec = np.concatenate([noF9, np.array(gnina_feats, dtype=np.float32)])
            X_list.append(feat_vec)
            cids_valid.append(cid)
            fams.append(cid2fam[cid])
            pacts.append(cid2pact[cid])

        X          = np.stack(X_list)
        cids       = np.array(cids_valid)
        family_ids = np.array(fams)
        pact_vals  = np.array(pacts, dtype=np.float32)
        log.info(f"Feature matrix: {X.shape}  "
                 f"(noF9={X.shape[1]-2}, GNINA=2)  "
                 f"missing GNINA (imputed): {gnina_missing}/{len(cids)}")

        # ── Multi-seed LambdaRank CV ──────────────────────────────────────
        log.info(f"\n=== LambdaRank+GNINA CV ({len(SEEDS)} seeds × {N_FOLD} folds) ===")
        oof_seeds = []
        for seed in SEEDS:
            t0  = time.time()
            oof = run_lambdarank_cv(X, pact_vals, family_ids, seed)
            prob = cmp_to_pair_prob(oof, cids, pairs_df)
            auc  = roc_auc_score(y_true[mask10], prob[mask10])
            log.info(f"  seed={seed}  AUROC>=10={auc:.4f}  ({time.time()-t0:.0f}s)")
            oof_seeds.append(oof)

        lr_oof = np.mean(oof_seeds, axis=0)
        np.savez(oof_path, cids=cids, oof_score_mean=lr_oof,
                 oof_seeds=np.stack(oof_seeds))
        log.info(f"Saved → {oof_path}")

    # ── Pair probabilities ────────────────────────────────────────────────────
    lr_gnina_prob = cmp_to_pair_prob(lr_oof, cids, pairs_df)
    log.info(f"LR+GNINA coverage: {(~np.isnan(lr_gnina_prob)).sum()} / {len(pairs_df)} pairs")

    # ── Load existing OOF signals ─────────────────────────────────────────────
    # noF9 LambdaRank
    lr_noF9_path = results_dir / "oof_compound_lambdarank_noF9.npz"
    if not lr_noF9_path.exists():
        lr_noF9_path = results_dir / "oof_compound_lambdarank.npz"
    d_lr     = np.load(lr_noF9_path, allow_pickle=True)
    c2lr     = dict(zip(d_lr["cids"], d_lr["oof_score_mean"]))
    sA_lr    = np.array([c2lr.get(c, np.nan) for c in pairs_df["compound_A"]])
    sB_lr    = np.array([c2lr.get(c, np.nan) for c in pairs_df["compound_B"]])
    lr_prob  = expit(znorm(sA_lr - sB_lr))

    # MLP
    d_mlp    = np.load(results_dir / "oof_compound_mlp_noF9.npz", allow_pickle=True)
    c2mlp    = dict(zip(d_mlp["cids"], d_mlp["oof"]))
    sA_mlp   = np.array([c2mlp.get(c, np.nan) for c in pairs_df["compound_A"]])
    sB_mlp   = np.array([c2mlp.get(c, np.nan) for c in pairs_df["compound_B"]])
    mlp_prob = expit(znorm(sA_mlp - sB_mlp))

    # Classifier
    d_cls    = np.load(results_dir / "oof_pair_cls.npz", allow_pickle=True)
    pid2logit = dict(zip(d_cls["pair_id"], d_cls["logit"]))
    cls_sig  = np.full(len(pairs_df), np.nan)
    for i, row in pairs_df.iterrows():
        sk = f"{row['compound_A']}|{row['compound_B']}"
        rk = f"{row['compound_B']}|{row['compound_A']}"
        if sk in pid2logit:   cls_sig[i] =  pid2logit[sk]
        elif rk in pid2logit: cls_sig[i] = -pid2logit[rk]
    cls_prob = expit(znorm(cls_sig))

    # Docking (AD4 + Vina)
    has_dock = all(c in pairs_df.columns for c in
                   ["ad4_score_A","ad4_score_B","vina_score_A","vina_score_B"])
    if has_dock:
        s_ad4  = znorm(pairs_df["ad4_score_B"].values - pairs_df["ad4_score_A"].values)
        s_vina = znorm(pairs_df["vina_score_B"].values - pairs_df["vina_score_A"].values)
    else:
        s_ad4 = s_vina = np.zeros(len(pairs_df))

    # ── Check diversity vs noF9 LR ────────────────────────────────────────────
    valid_both = (~np.isnan(lr_gnina_prob)) & (~np.isnan(lr_prob))
    pearson_r  = float(np.corrcoef(
        znorm(lr_gnina_prob[valid_both]),
        znorm(lr_prob[valid_both]))[0, 1])
    log.info(f"\nPearson r(LR+GNINA vs LR_noF9): {pearson_r:.4f}  "
             f"(lower = more independent = more blend value)")

    # ── Evaluate ──────────────────────────────────────────────────────────────
    rows = []
    log.info("\n=== SINGLE MODELS ===")
    rows.append(evaluate("LR_noF9 (reference)",    lr_prob,       y_true, mask10, mask2))
    rows.append(evaluate("LR_noF9+GNINA (new)",    lr_gnina_prob, y_true, mask10, mask2, tag="NEW"))
    rows.append(evaluate("MLP_noF9 (reference)",   mlp_prob,      y_true, mask10, mask2))
    rows.append(evaluate("cls_fC3 (reference)",    cls_prob,      y_true, mask10, mask2))

    log.info("\n=== REFERENCE: 5-signal blend (0.8290) ===")
    b_ref = (0.3*znorm(lr_prob)  + 0.3*znorm(mlp_prob)
           + 0.3*znorm(cls_prob) + 0.05*s_ad4 + 0.05*s_vina)
    rows.append(evaluate("LR+MLP+cls+AD4+Vina (current best)",
                         expit(b_ref), y_true, mask10, mask2, tag="0.8290"))

    log.info("\n=== BLENDS: swap/add LR+GNINA ===")
    # Replace noF9-LR with GNINA-LR
    b_swap = (0.3*znorm(lr_gnina_prob) + 0.3*znorm(mlp_prob)
            + 0.3*znorm(cls_prob) + 0.05*s_ad4 + 0.05*s_vina)
    rows.append(evaluate("LR_gnina+MLP+cls+AD4+Vina (swap)",
                         expit(b_swap), y_true, mask10, mask2))

    # Average both LR signals → single compound-level signal
    lr_avg    = 0.5*znorm(lr_prob) + 0.5*znorm(lr_gnina_prob)
    b_avg_lr  = (0.3*lr_avg + 0.3*znorm(mlp_prob)
               + 0.3*znorm(cls_prob) + 0.05*s_ad4 + 0.05*s_vina)
    rows.append(evaluate("LR_avg(noF9+GNINA)+MLP+cls+AD4+Vina (average)",
                         expit(b_avg_lr), y_true, mask10, mask2))

    # 6-signal: add LR+GNINA as NEW signal (split weight)
    b_6s = (0.25*znorm(lr_prob)       + 0.10*znorm(lr_gnina_prob)
          + 0.30*znorm(mlp_prob)      + 0.25*znorm(cls_prob)
          + 0.05*s_ad4 + 0.05*s_vina)
    rows.append(evaluate("6sig: LR_noF9+LR_gnina+MLP+cls+AD4+Vina [0.25,0.10,0.30,0.25,0.05,0.05]",
                         expit(b_6s), y_true, mask10, mask2))

    # Grid: sweep gnina-LR weight in 6-signal blend
    log.info("\n  Grid: gnina-LR addition weight in 6-signal blend")
    best_auc6, best_wg = 0, 0
    for wg in np.arange(0.0, 0.30, 0.05):
        w_rest = (1 - wg) / 3   # split remainder equally among LR/MLP/cls
        wdock  = 0.05
        tot    = 3*w_rest + wg + 2*wdock
        wn     = w_rest/tot; wgn = wg/tot; wml = w_rest/tot
        wcl    = w_rest/tot; wad = wdock/tot; wvi = wdock/tot
        b = (wn*znorm(lr_prob)       + wgn*znorm(lr_gnina_prob)
           + wml*znorm(mlp_prob)     + wcl*znorm(cls_prob)
           + wad*s_ad4 + wvi*s_vina)
        p = expit(b)
        valid = ~np.isnan(p)
        auc = roc_auc_score(y_true[valid & mask10], p[valid & mask10])
        if auc > best_auc6: best_auc6, best_wg = auc, wg
        log.info(f"    w_gnina_lr={wg:.2f}  AUROC>=10={auc:.4f}")

    log.info(f"  → best gnina-LR weight: {best_wg:.2f}  AUROC={best_auc6:.4f}")

    # ── Save ──────────────────────────────────────────────────────────────────
    valid_rows = [r for r in rows if r is not None]
    pd.DataFrame(valid_rows).to_csv(
        results_dir / "final_leaderboard_lr_gnina.csv", index=False)
    log.info(f"\nWrote final_leaderboard_lr_gnina.csv")

    best = max(valid_rows, key=lambda r: r["auroc_ge10"])
    log.info(f"\n{'='*60}")
    log.info(f"BEST: {best['model']}")
    log.info(f"  AUROC>=10 = {best['auroc_ge10']:.4f}  [{best['ci_lo']:.3f},{best['ci_hi']:.3f}]")
    log.info(f"  Dir%      = {best['dir_pct']:.2f}%")
    log.info(f"  vs current best (0.8290): "
             f"{'IMPROVEMENT' if best['auroc_ge10'] > 0.8290 else 'no improvement'}")
    log.info(f"{'='*60}")

if __name__ == "__main__":
    main()
