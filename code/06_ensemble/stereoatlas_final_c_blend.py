#!/usr/bin/env python3
"""
stereoatlas_final_c_blend.py  ·  STAGE 1 (table row "c"): Form A x Form C blend
=============================================================================
Idea: two different views of the same pair (A, B):
  (1) compound-level MLP (Form A, mlp_noF9)  -> score  s_mlp = pred(A) - pred(B)
  (2) pair-delta classifier (Form C, LGB)    -> score  s_cls = logit P(A > B)
Blend z-scored scores. Also blends in any extra compound-level OOF models found
in <out-dir>/oof_compound_*.npz (written by the GNN / ChemLM scripts), so this
script is re-run LAST (cheap, cached) to produce the final leaderboard.

LEAKAGE NOTE (important)
  Older Form-C / Form-A tree scripts early-stopped LightGBM on the TEST fold
  (eval_set=test), which is optimistic. The classifier here uses a FIXED number
  of trees and no test-fold information. Weight selection is reported 3 ways:
    * equal weights (pre-specified, headline)
    * nested-w : w chosen on the other folds, applied to the held-out fold
    * best-w   : best on the grid (optimistic, for reference only)

Outputs (default results/final/):
  oof_compound_mlp_noF9.npz     compound OOF (cached)
  oof_pair_cls.npz              pair-level classifier OOF (cached)
  final_leaderboard.csv         all single models + blends (Dir%, AUROC>=10, >=2, CI)
  pairs_pred_final.csv          per-pair predictions (for professor / manuscript)
  compounds_pred_final.csv      per-compound predictions of each compound model

Usage:
  python scripts/stereoatlas_final_c_blend.py --data-dir ~/ml_ror_gamma/data
  python scripts/stereoatlas_final_c_blend.py --data-dir ... --smoke     # quick test
  python scripts/stereoatlas_final_c_blend.py --data-dir ... --blend-only
"""
import argparse, glob, logging, sys, time, warnings
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.feature_selection import VarianceThreshold
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import GroupKFold
import lightgbm as lgb

# stereoatlas_formA_push2 lives in code/05_formulations, not beside this file;
# add both so the script runs from the package without setting PYTHONPATH.
_HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(_HERE))
sys.path.insert(0, str(_HERE.parent / "05_formulations"))
import stereoatlas_formA_push2 as p2          # reuse loaders + MLP CV (identical to 0.7913 run)

warnings.filterwarnings("ignore")
log = logging.getLogger("final_c_blend")

SEEDS      = [42, 17, 91]
EPS        = 1e-8
FOLD10_THR = 1.0
FOLD2_THR  = float(np.log10(2))
CLS_KEYS   = ["F9", "F1", "F11"]          # best Form-C delta set (fC3)
MLP_KEYS   = p2.BEST_COMBO_KEYS           # F10,F1,F11,F2,F3 (noF9)
FOLD10_W   = 5.0

CLS_PARAMS = dict(n_estimators=400, learning_rate=0.04, num_leaves=31,
                  min_child_samples=10, colsample_bytree=0.3, subsample=0.8,
                  subsample_freq=1, reg_lambda=1.0, objective="binary", verbose=-1)


# ── data ─────────────────────────────────────────────────────────────────────
def load_pairs(data_dir):
    df = pd.read_csv(data_dir / "cohort/pairs_used.csv")
    if "compound_A" not in df.columns:
        df = df.rename(columns={"chembl_id_A": "compound_A", "chembl_id_B": "compound_B"})
    df["compound_A"] = df["compound_A"].astype(str)
    df["compound_B"] = df["compound_B"].astype(str)
    df["dp"] = df["pact_A"].astype(float) - df["pact_B"].astype(float)
    return df


def nontied(df):
    return df[df["dp"].abs() > EPS].reset_index(drop=True)


def build_delta(store, nt, keys):
    keys = [k for k in keys if k in store]
    idx = {k: {c: i for i, c in enumerate(store[k]["cids"])} for k in keys}
    ok = np.array([all(a in idx[k] and b in idx[k] for k in keys)
                   for a, b in zip(nt.compound_A, nt.compound_B)])
    sub = nt[ok].reset_index(drop=True)
    parts = []
    for k in keys:
        ia = [idx[k][c] for c in sub.compound_A]
        ib = [idx[k][c] for c in sub.compound_B]
        parts.append(store[k]["X"][ia] - store[k]["X"][ib])
    D = np.hstack(parts).astype(np.float32)
    log.info(f"  pair-delta keys={keys}  X={D.shape}  pairs kept={len(sub)}/{len(nt)}")
    return D, sub


# ── metrics ──────────────────────────────────────────────────────────────────
def metrics(score, dp):
    lab = (dp > 0).astype(int)
    f = np.abs(dp)
    out = {"n_pairs": len(dp), "direction": float(((score > 0) == (lab == 1)).mean() * 100)}
    for name, thr in (("auroc_ge10", FOLD10_THR), ("auroc_ge2", FOLD2_THR)):
        m = f >= thr
        out[name] = float(roc_auc_score(lab[m], score[m])) if m.sum() >= 5 and len(np.unique(lab[m])) == 2 else float("nan")
    return out


def family_bootstrap(score, dp, fam, n_boot=1000, seed=0):
    rng = np.random.default_rng(seed)
    ufam = np.unique(fam)
    idx_of = {f: np.where(fam == f)[0] for f in ufam}
    lab = (dp > 0).astype(int)
    m10 = np.abs(dp) >= FOLD10_THR
    vals = []
    for _ in range(n_boot):
        pick = rng.choice(ufam, len(ufam), replace=True)
        ii = np.concatenate([idx_of[f] for f in pick])
        ii = ii[m10[ii]]
        if len(np.unique(lab[ii])) == 2:
            vals.append(roc_auc_score(lab[ii], score[ii]))
    return (float(np.quantile(vals, 0.025)), float(np.quantile(vals, 0.975))) if vals else (np.nan, np.nan)


# ── model 1: compound MLP (cached) ───────────────────────────────────────────
def get_mlp_oof(store, pairs, out_dir, force):
    f = out_dir / "oof_compound_mlp_noF9.npz"
    if f.exists() and not force:
        d = np.load(f, allow_pickle=True)
        log.info(f"  cached: {f.name}")
        return d["cids"].astype(str), d["oof"]
    X, y, cids, g = p2.build_compound_ds(store, pairs, MLP_KEYS)
    oof, met = p2.mlp_cv(X, y, g, cids, pairs, tag="mlp_noF9")
    np.savez(f, cids=cids, oof=oof, y=y)
    return cids, oof


# ── model 2: pair classifier, clean (fixed trees, antisymmetrised) ───────────
def get_cls_oof(store, nt, out_dir, n_jobs, force, n_est):
    f = out_dir / "oof_pair_cls.npz"
    if f.exists() and not force:
        d = np.load(f, allow_pickle=True)
        log.info(f"  cached: {f.name}")
        return d["pair_id"].astype(str), d["logit"], d["fold"]
    D, sub = build_delta(store, nt, CLS_KEYS)
    lab = (sub.dp.values > 0).astype(int)
    fam = sub.family_id.values
    absdp = np.abs(sub.dp.values)
    folds = np.full(len(sub), -1)
    for fi, (_, te) in enumerate(GroupKFold(5).split(D, lab, fam)):
        folds[te] = fi
    prob_sum = np.zeros(len(sub))
    params = dict(CLS_PARAMS); params["n_estimators"] = n_est
    for seed in SEEDS:
        for fi in range(5):
            t0 = time.time()
            tr = np.where(folds != fi)[0]; te = np.where(folds == fi)[0]
            Xtr = np.vstack([D[tr], -D[tr]])
            ytr = np.concatenate([lab[tr], 1 - lab[tr]])
            w = np.where(np.concatenate([absdp[tr], absdp[tr]]) >= FOLD10_THR, FOLD10_W, 1.0)
            vt = VarianceThreshold(0.0)
            Xtr = vt.fit_transform(Xtr)
            m = lgb.LGBMClassifier(**params, n_jobs=n_jobs, random_state=seed)
            m.fit(Xtr, ytr, sample_weight=w)
            p_fwd = m.predict_proba(vt.transform(D[te]))[:, 1]
            p_rev = m.predict_proba(vt.transform(-D[te]))[:, 1]
            prob_sum[te] += (p_fwd + (1 - p_rev)) / 2
            met = metrics(np.log(np.clip(p_fwd, 1e-6, 1 - 1e-6) / np.clip(1 - p_fwd, 1e-6, 1)), sub.dp.values[te])
            log.info(f"  [cls] s={seed} f={fi} Dir={met['direction']:.1f}% AUROC>=10={met['auroc_ge10']:.4f} "
                     f"nfeat={Xtr.shape[1]} {int(time.time()-t0)}s")
    p = np.clip(prob_sum / len(SEEDS), 1e-6, 1 - 1e-6)
    lg = np.log(p / (1 - p))
    pid = (sub.compound_A + "|" + sub.compound_B).values
    np.savez(f, pair_id=pid, logit=lg, fold=folds)
    return pid, lg, folds


# ── blending ─────────────────────────────────────────────────────────────────
def zs(x):
    return x / (np.std(x) + 1e-12)


def nested_w(zA, zB, dp, folds, grid):
    """choose w on the other folds, apply to held-out fold -> honest estimate"""
    lab = (dp > 0).astype(int); m10 = np.abs(dp) >= FOLD10_THR
    out = np.zeros(len(dp)); chosen = []
    for fi in np.unique(folds):
        tr = (folds != fi) & m10
        best_w, best = 0.5, -1
        for w in grid:
            s = w * zA[tr] + (1 - w) * zB[tr]
            a = roc_auc_score(lab[tr], s) if len(np.unique(lab[tr])) == 2 else 0
            if a > best: best, best_w = a, w
        te = folds == fi
        out[te] = best_w * zA[te] + (1 - best_w) * zB[te]
        chosen.append(best_w)
    return out, chosen


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-dir", required=True)
    ap.add_argument("--out-dir", default="results/final")
    ap.add_argument("--n-jobs", type=int, default=16)
    ap.add_argument("--n-estimators", type=int, default=400)
    ap.add_argument("--force", action="store_true", help="ignore cached OOF files")
    ap.add_argument("--blend-only", action="store_true", help="use cached OOF only")
    ap.add_argument("--smoke", action="store_true", help="fast sanity run (1 seed, no F9)")
    a = ap.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s",
                        datefmt="%Y-%m-%d %H:%M:%S")
    global SEEDS, CLS_KEYS
    out_dir = Path(a.out_dir); out_dir.mkdir(parents=True, exist_ok=True)
    if a.smoke:
        SEEDS = [42]; CLS_KEYS = ["F1", "F11"]; a.n_estimators = 40; a.force = True
        p2.MLP_PARAMS["max_iter"] = 30
        out_dir = out_dir / "smoke"; out_dir.mkdir(parents=True, exist_ok=True)
        p2.SEEDS[:] = [42]
    data_dir = Path(a.data_dir).expanduser()

    pairs = load_pairs(data_dir)
    nt_all = nontied(pairs)
    store = {} if a.blend_only else p2.load_feature_store(data_dir)

    # --- models ---
    if a.blend_only:
        d = np.load(out_dir / "oof_compound_mlp_noF9.npz", allow_pickle=True)
        mcids, moof = d["cids"].astype(str), d["oof"]
        d = np.load(out_dir / "oof_pair_cls.npz", allow_pickle=True)
        pid, clogit, pfold = d["pair_id"].astype(str), d["logit"], d["fold"]
    else:
        log.info("\n── Form A compound MLP (noF9)")
        mcids, moof = get_mlp_oof(store, pairs, out_dir, a.force)
        log.info("\n── Form C pair classifier (clean, antisymmetrised)")
        pid, clogit, pfold = get_cls_oof(store, nt_all, out_dir, a.n_jobs, a.force, a.n_estimators)

    # align everything on the pairs the classifier covers
    key = nt_all.compound_A + "|" + nt_all.compound_B
    sub = nt_all[key.isin(set(pid))].copy()
    sub["pid"] = sub.compound_A + "|" + sub.compound_B
    order = {p: i for i, p in enumerate(pid)}
    sub = sub.sort_values("pid", key=lambda s: s.map(order)).reset_index(drop=True)
    dp = sub.dp.values; fam = sub.family_id.values

    comp_pred = {"mlp_noF9": dict(zip(mcids, moof))}
    for f in sorted(glob.glob(str(out_dir / "oof_compound_*.npz"))):
        tag = Path(f).stem.replace("oof_compound_", "")
        if tag in comp_pred: continue
        d = np.load(f, allow_pickle=True)
        comp_pred[tag] = dict(zip(d["cids"].astype(str), d["oof"]))
    log.info(f"compound models available: {list(comp_pred)}")

    def pair_score(tag):
        c = comp_pred[tag]
        return np.array([c.get(x, np.nan) - c.get(y, np.nan) for x, y in zip(sub.compound_A, sub.compound_B)])

    scores = {f"A_{t}": pair_score(t) for t in comp_pred}
    scores["C_cls_clean"] = clogit
    valid = ~np.any(np.isnan(np.vstack(list(scores.values()))), axis=0)
    log.info(f"pairs with all scores: {valid.sum()}/{len(valid)}")
    sub = sub[valid].reset_index(drop=True); dp = dp[valid]; fam = fam[valid]; pfold = pfold[valid]
    scores = {k: v[valid] for k, v in scores.items()}
    Z = {k: zs(v) for k, v in scores.items()}

    rows = []
    def add(tag, s, note=""):
        m = metrics(s, dp); lo, hi = family_bootstrap(s, dp, fam)
        rows.append({"tag": tag, **m, "ci_lo": lo, "ci_hi": hi, "note": note})
        log.info(f"  {tag:42s} Dir={m['direction']:.2f}%  AUROC>=10={m['auroc_ge10']:.4f} "
                 f"[{lo:.3f},{hi:.3f}]  AUROC>=2={m['auroc_ge2']:.4f} {note}")

    log.info("\n=== SINGLE MODELS ===")
    for k, v in scores.items(): add(k, v)

    grid = np.round(np.arange(0, 1.0001, 0.1), 2)
    log.info("\n=== BLEND: Form A MLP x Form C classifier ===")
    zA, zC = Z["A_mlp_noF9"], Z["C_cls_clean"]
    add("blend_mlp+cls_equal", 0.5 * zA + 0.5 * zC, "HEADLINE (pre-specified)")
    sn, ch = nested_w(zA, zC, dp, pfold, grid)
    add("blend_mlp+cls_nestedW", sn, f"honest, w per fold={ch}")
    best = max(grid, key=lambda w: metrics(w * zA + (1 - w) * zC, dp)["auroc_ge10"])
    add(f"blend_mlp+cls_bestW={best}", best * zA + (1 - best) * zC, "OPTIMISTIC (grid-best)")

    comp_tags = [k for k in Z if k.startswith("A_")]
    if len(comp_tags) > 1:
        log.info("\n=== BLEND: all compound models (+ classifier) ===")
        add("blend_allCompound_equal", np.mean([Z[k] for k in comp_tags], 0), "equal weights")
        add("blend_allCompound+cls_equal", np.mean([Z[k] for k in Z], 0), "equal weights, all")
        for k in comp_tags:
            if k != "A_mlp_noF9":
                add(f"blend_mlp+{k}_equal", 0.5 * zA + 0.5 * Z[k], "pairwise equal")

    lb = pd.DataFrame(rows).sort_values("auroc_ge10", ascending=False)
    lb.to_csv(out_dir / "final_leaderboard.csv", index=False)

    # --- per-pair / per-compound exports ---
    pp = pd.DataFrame({"family": sub.family_id, "id_a": sub.compound_A, "id_b": sub.compound_B,
                       "pa": sub.pact_A, "pb": sub.pact_B, "exp_delta": dp})
    for k, v in scores.items(): pp[f"pred_delta_{k}"] = v
    best_row = lb[lb.note.str.contains("HEADLINE")].iloc[0]
    pp["blend_equal_score"] = 0.5 * zA + 0.5 * zC
    pp["blend_correct"] = (np.sign(pp.blend_equal_score) == np.sign(pp.exp_delta))
    pp.to_csv(out_dir / "pairs_pred_final.csv", index=False)

    cids = sorted(set().union(*[set(v) for v in comp_pred.values()]))
    cp = pd.DataFrame({"compound_id": cids})
    c2pact = {}
    for _, r in pairs.iterrows():
        c2pact[r.compound_A] = r.pact_A; c2pact[r.compound_B] = r.pact_B
    cp["pact"] = cp.compound_id.map(c2pact)
    for t, d in comp_pred.items(): cp[f"pred_pact_{t}"] = cp.compound_id.map(d)
    cp.to_csv(out_dir / "compounds_pred_final.csv", index=False)
    log.info(f"\nWrote {out_dir}/final_leaderboard.csv, pairs_pred_final.csv, compounds_pred_final.csv")
    log.info(f"Headline blend (equal weights): AUROC>=10 = {best_row.auroc_ge10:.4f}")


if __name__ == "__main__":
    main()
