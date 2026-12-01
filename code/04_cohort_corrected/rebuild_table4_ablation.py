#!/usr/bin/env python3
"""Formulation A feature-block ablation, rebuilt from saved ground truth.
LightGBM, GroupKFold-5 x 3 seeds, corrected compound-label cohort,
using the SAVED fold assignment in cohort/family_folds.csv.
Reports three summary conventions:
  C1 per-fold mean (+/-SD) | C2 per-seed pooled, averaged | C3 seed-averaged OOF
"""
import csv, json, sys, time
from pathlib import Path
import numpy as np
from scipy import stats
from sklearn.feature_selection import VarianceThreshold
import lightgbm as lgb

ROOT, OUT = Path(sys.argv[1]), Path(sys.argv[2])
OUT.mkdir(parents=True, exist_ok=True)
SEEDS = [42, 17, 91]
LGB_PARAMS = dict(n_estimators=300, learning_rate=0.05, num_leaves=31, verbose=-1)

def metrics(y, p):
    y, p = np.asarray(y, float), np.asarray(p, float)
    return dict(n=len(y),
                RMSE=float(np.sqrt(((y - p) ** 2).mean())),
                R2=float(1 - ((y - p) ** 2).sum() / ((y - y.mean()) ** 2).sum()),
                Pearson=float(stats.pearsonr(y, p)[0]),
                Spearman=float(stats.spearmanr(y, p).statistic))

rows = list(csv.DictReader(open(ROOT / "cohort/compounds_used.csv")))
cohort = [r for r in rows if r["eligible"] == "True"]
cid2y = {r["compound_id"]: float(r["pact"]) for r in cohort}
cid2fam = {r["compound_id"]: r["family_id"] for r in cohort}
print(f"cohort {len(cohort)} SD={np.std(list(cid2y.values()), ddof=1):.4f}", flush=True)

folds = {(int(r["seed"]), r["family_id"]): int(r["fold"])
         for r in csv.DictReader(open(ROOT / "cohort/family_folds.csv"))}

BLOCKS = {"F1": "feature_blocks/F1_rdkit_chiral_fps.npz", "F2": "feature_blocks/F2_USRCAT.npz",
          "F3": "feature_blocks/F3_E3FP.npz", "F5": "feature_blocks/F5_AtomPair3D.npz",
          "F10": "feature_blocks/F10_MAP4C.npz", "F11": "feature_blocks/F11_ChiralDesc.npz"}
store = {}
for k, rel in BLOCKS.items():
    d = np.load(ROOT / rel, allow_pickle=True)
    store[k] = {"cids": [str(c) for c in d["cids"]], "X": d["features"]}

have = [set(store[k]["cids"]) for k in store]
cids = sorted(c for c in cid2y if all(c in h for h in have))
y = np.array([cid2y[c] for c in cids]); fam = np.array([cid2fam[c] for c in cids])
print(f"n={len(cids)}", flush=True)

def build(keys):
    out = []
    for k in keys:
        idx = {c: i for i, c in enumerate(store[k]["cids"])}
        out.append(store[k]["X"][[idx[c] for c in cids]])
    return np.hstack(out)

SETS = [("F1 only (stereo Morgan)", ["F1"]),
        ("F1+F5 (+ AtomPair3D)", ["F1", "F5"]),
        ("F1+F3 (+ E3FP)", ["F1", "F3"]),
        ("noF9 (F1+F2+F3+F10+F11)", ["F1", "F2", "F3", "F10", "F11"]),
        ("F10 only (MAP4C)", ["F10"])]

results = []
for label, keys in SETS:
    t0 = time.time(); X = build(keys)
    per_fold, oofs = [], {}
    for seed in SEEDS:
        oof = np.full(len(y), np.nan)
        for f in range(5):
            te = np.array([folds.get((seed, g), -1) == f for g in fam])
            tr = np.array([folds.get((seed, g), -1) not in (f, -1) for g in fam])
            if te.sum() == 0: continue
            vt = VarianceThreshold(0.0)
            Xtr, Xte = vt.fit_transform(X[tr]), vt.transform(X[te])
            m = lgb.LGBMRegressor(**LGB_PARAMS, random_state=seed, n_jobs=-1)
            m.fit(Xtr, y[tr]); pred = m.predict(Xte)
            oof[te] = pred; per_fold.append(metrics(y[te], pred))
        oofs[seed] = oof
    ok = ~np.isnan(oofs[SEEDS[0]])
    c1 = {k: (float(np.mean([d[k] for d in per_fold])),
              float(np.std([d[k] for d in per_fold], ddof=1)))
          for k in ("RMSE", "R2", "Pearson", "Spearman")}
    ps = [metrics(y[ok], oofs[s][ok]) for s in SEEDS]
    c2 = {k: float(np.mean([d[k] for d in ps])) for k in ("RMSE","R2","Pearson","Spearman")}
    c3 = metrics(y[ok], np.mean([oofs[s][ok] for s in SEEDS], axis=0))
    results.append(dict(label=label, blocks=keys, dims=int(X.shape[1]),
                        n=int(ok.sum()), C1=c1, C2=c2, C3=c3))
    print(f"[{label}] dims={X.shape[1]} n={ok.sum()} | C1 rho={c1['Spearman'][0]:.4f}"
          f"+/-{c1['Spearman'][1]:.4f} RMSE={c1['RMSE'][0]:.4f} | C2 rho={c2['Spearman']:.4f}"
          f" RMSE={c2['RMSE']:.4f} | C3 rho={c3['Spearman']:.4f} RMSE={c3['RMSE']:.4f}"
          f" r={c3['Pearson']:.4f} R2={c3['R2']:.4f} ({time.time()-t0:.0f}s)", flush=True)
    json.dump(results, open(OUT / "table4_ablation.json", "w"), indent=2)

with open(OUT / "table4_ablation.csv", "w", newline="") as fh:
    w = csv.writer(fh)
    w.writerow(["feature_block","dims","n","C1_rho_mean","C1_rho_sd","C1_rmse_mean",
                "C1_rmse_sd","C2_rho","C2_rmse","C3_rho","C3_rmse","C3_pearson","C3_r2"])
    for r in results:
        w.writerow([r["label"], r["dims"], r["n"],
                    f"{r['C1']['Spearman'][0]:.4f}", f"{r['C1']['Spearman'][1]:.4f}",
                    f"{r['C1']['RMSE'][0]:.4f}", f"{r['C1']['RMSE'][1]:.4f}",
                    f"{r['C2']['Spearman']:.4f}", f"{r['C2']['RMSE']:.4f}",
                    f"{r['C3']['Spearman']:.4f}", f"{r['C3']['RMSE']:.4f}",
                    f"{r['C3']['Pearson']:.4f}", f"{r['C3']['R2']:.4f}"])
print("DONE", flush=True)
