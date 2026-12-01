"""Exact replica of the figA_oof_combined_1010 OOF pipeline; saves per-compound OOF CSV."""
import argparse
from pathlib import Path
import numpy as np, pandas as pd
from scipy.stats import spearmanr
from sklearn.model_selection import GroupKFold
from sklearn.preprocessing import StandardScaler
import lightgbm as lgb

# Paths are resolved from --data-dir / --results-dir, defaulting to the package layout,
# so the script runs from the release package without editing. Previously these were
# three absolute /home/saisaran25211/ paths.
_ap = argparse.ArgumentParser()
_ap.add_argument("--data-dir", default="data",
                 help="package data directory (contains cohort/ and feature_blocks/)")
_ap.add_argument("--results-dir", default="results/corrected_n1700",
                 help="directory the OOF CSV is written to")
_args, _ = _ap.parse_known_args()

DATA  = Path(_args.data_dir)
PAIRS = str(DATA / 'cohort' / 'pairs_used.csv')
F1    = str(DATA / 'feature_blocks' / 'F1_rdkit_chiral_fps.npz')
OUT   = str(Path(_args.results_dir) / 'oof_formA_lgb_1700.csv')
KEEP  = {"IC50", "Kd", "EC50", "Ki"}

df = pd.read_csv(PAIRS)
d = np.load(F1, allow_pickle=True)
F1_mat = d['features'].astype(np.float32)
all_cids = [str(c) for c in d['cids']]
cid_idx = {c: i for i, c in enumerate(all_cids)}

cpd_act, act_all, fam_map = {}, {}, {}
for _, r in df.iterrows():
    for cid in [str(r.compound_A), str(r.compound_B)]:
        cpd_act.setdefault(cid, r.activity_type)
        fam_map[cid] = r.family_id
    for cid, p in [(str(r.compound_A), r.pact_A), (str(r.compound_B), r.pact_B)]:
        act_all.setdefault(cid, []).append(p)
act_map = {c: float(np.nanmean(v)) for c, v in act_all.items() if any(np.isfinite(x) for x in v)}
cpds = [c for c in all_cids if np.isfinite(act_map.get(c, np.nan))]
y = np.array([act_map[c] for c in cpds])
grp = np.array([fam_map.get(c, c) for c in cpds])
X = F1_mat[[cid_idx[c] for c in cpds]]

recs = []
gkf = GroupKFold(n_splits=5)
for seed in [42, 17, 91]:
    rng = np.random.default_rng(seed)
    u = np.unique(grp)
    sm = {f: s for f, s in zip(u, rng.permutation(u))}
    gs = np.array([sm[g] for g in grp])
    for fi, (tr, te) in enumerate(gkf.split(y, groups=gs)):
        sc = StandardScaler()
        m = lgb.LGBMRegressor(n_estimators=300, learning_rate=0.05, num_leaves=31,
                              n_jobs=-1, random_state=42, verbose=-1)
        m.fit(sc.fit_transform(X[tr]), y[tr])
        yh = m.predict(sc.transform(X[te]))
        for i, idx in enumerate(te):
            recs.append({'cid': cpds[idx], 'y_true': y[idx], 'y_pred': yh[i]})
oof = pd.DataFrame(recs).groupby('cid')[['y_true', 'y_pred']].mean().reset_index()
oof['activity_type'] = oof['cid'].map(cpd_act)
oof = oof[oof.activity_type.isin(KEEP)].rename(columns={'cid': 'compound_id'})
rmse = np.sqrt(((oof.y_true - oof.y_pred) ** 2).mean())
print(f"n={len(oof)}  rho={spearmanr(oof.y_true, oof.y_pred)[0]:.3f}  RMSE={rmse:.3f}")
oof.to_csv(OUT, index=False)
print("saved", OUT)
