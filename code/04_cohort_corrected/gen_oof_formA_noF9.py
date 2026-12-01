import csv, json, sys
from pathlib import Path
import numpy as np
from scipy import stats
from sklearn.feature_selection import VarianceThreshold
import lightgbm as lgb
ROOT, OUT = Path(sys.argv[1]), Path(sys.argv[2]); OUT.mkdir(parents=True, exist_ok=True)
SEEDS=[42,17,91]; P=dict(n_estimators=300,learning_rate=0.05,num_leaves=31,verbose=-1)
rows=[r for r in csv.DictReader(open(ROOT/"cohort/compounds_used.csv")) if r["eligible"]=="True"]
y_=dict((r["compound_id"],float(r["pact"])) for r in rows)
fam_=dict((r["compound_id"],r["family_id"]) for r in rows)
act_=dict((r["compound_id"],r["activity_type"]) for r in rows)
nsc_=dict((r["compound_id"],len([x for x in r["stereo_variant"].split(",") if x.strip()])) for r in rows)
folds={(int(r["seed"]),r["family_id"]):int(r["fold"]) for r in csv.DictReader(open(ROOT/"cohort/family_folds.csv"))}
BL={"F1":"feature_blocks/F1_rdkit_chiral_fps.npz","F2":"feature_blocks/F2_USRCAT.npz","F3":"feature_blocks/F3_E3FP.npz",
    "F10":"feature_blocks/F10_MAP4C.npz","F11":"feature_blocks/F11_ChiralDesc.npz"}
store={k:(lambda d:{"cids":[str(c) for c in d["cids"]],"X":d["features"]})(np.load(ROOT/v,allow_pickle=True)) for k,v in BL.items()}
cids=sorted(c for c in y_ if all(c in set(store[k]["cids"]) for k in store))
y=np.array([y_[c] for c in cids]); fam=np.array([fam_[c] for c in cids])
X=np.hstack([store[k]["X"][[{c:i for i,c in enumerate(store[k]["cids"])}[c] for c in cids]] for k in ["F1","F2","F3","F10","F11"]])
print("X",X.shape,flush=True)
oofs=[]
for seed in SEEDS:
    o=np.full(len(y),np.nan)
    for f in range(5):
        te=np.array([folds.get((seed,g),-1)==f for g in fam]); tr=np.array([folds.get((seed,g),-1) not in (f,-1) for g in fam])
        vt=VarianceThreshold(0.0); Xtr,Xte=vt.fit_transform(X[tr]),vt.transform(X[te])
        m=lgb.LGBMRegressor(**P,random_state=seed,n_jobs=-1); m.fit(Xtr,y[tr]); o[te]=m.predict(Xte)
    oofs.append(o); print("seed",seed,"done",flush=True)
pred=np.mean(oofs,axis=0)
with open(OUT/"oof_formA_noF9_1707.csv","w",newline="") as fh:
    w=csv.writer(fh); w.writerow(["compound_id","family_id","activity_type","n_stereocenters","y_true","y_pred"])
    for i,c in enumerate(cids): w.writerow([c,fam_[c],act_[c],nsc_[c],f"{y[i]:.6f}",f"{pred[i]:.6f}"])
m=dict(n=len(y),RMSE=float(np.sqrt(((y-pred)**2).mean())),MAE=float(np.abs(y-pred).mean()),
       R2=float(1-((y-pred)**2).sum()/((y-y.mean())**2).sum()),
       Pearson=float(stats.pearsonr(y,pred)[0]),Spearman=float(stats.spearmanr(y,pred).statistic))
json.dump(m,open(OUT/"fig2_stats.json","w"),indent=2); print(m,flush=True)
