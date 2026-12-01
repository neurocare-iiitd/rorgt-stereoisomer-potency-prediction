"""
stereoatlas_lr_gnina_complete.py  -- NEW FILE, derived from scripts/stereoatlas_lr_gnina.py
Differences from the original (all deliberate, per audit brief):
  1. L_NOIMPUTE  : mean-imputation of GNINA removed; a missing value RAISES.
                   (original: scripts/stereoatlas_lr_gnina.py lines 187-194)
  2. L_FOLDS     : uses the SAVED family-fold assignment (cohort/family_folds.csv)
                   instead of a fresh GroupKFold. (original: line 77/79)
  3. L_BOOTSTRAP : 2000-resample bootstrap over FAMILIES, not over pairs.
                   (original: lines 45-52 resample pairs)
  4. L_DIR       : Dir% with ties at half credit, reported on all 1010 AND on the 187 fold>=10.
                   (original: line 114, hard >0.5 threshold, all-valid pairs only)
  5. L_WEIGHTS   : reports BOTH the script-native 0.30/0.30/0.30/0.05/0.05 weights and the
                   0.20-each weights named in the brief.
"""
import argparse, logging, warnings
from pathlib import Path
import numpy as np, pandas as pd
from scipy.special import expit
from sklearn.metrics import roc_auc_score
import lightgbm as lgb

warnings.filterwarnings("ignore")
logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s",
                    datefmt="%Y-%m-%d %H:%M:%S")
log = logging.getLogger(__name__)
SEEDS, N_FOLD = [42, 17, 91], 5
FEAT_FILES = {"F1":"F1_rdkit_chiral_fps.npz","F2":"F2_USRCAT.npz","F3":"F3_E3FP.npz",
              "F10":"F10_MAP4C.npz","F11":"F11_ChiralDesc.npz"}

def znorm(v):
    mu,s = np.nanmean(v), np.nanstd(v)
    return (v-mu)/s if s>1e-9 else v-mu

def load_npz(p):
    d=np.load(p,allow_pickle=True); return dict(zip(d["cids"],d["features"]))

def make_rank_labels(pact,fams):
    lab=np.zeros(len(pact),dtype=np.int32)
    for f in np.unique(fams):
        m=fams==f; lab[m]=np.argsort(np.argsort(pact[m])).astype(np.int32)
    return lab

def group_sizes_contiguous(fams):
    s,p=[],None
    for f in fams:
        if f!=p: s.append(1); p=f
        else: s[-1]+=1
    return np.array(s,dtype=np.int32)

# ---- L_BOOTSTRAP : resample FAMILIES ----------------------------------------
def bootstrap_auc_families(y, score, fam, n_boot=2000, seed=42):
    rng=np.random.RandomState(seed)
    ufam=np.unique(fam); idx_by={f:np.where(fam==f)[0] for f in ufam}
    out=[]
    for _ in range(n_boot):
        pick=rng.randint(0,len(ufam),len(ufam))
        idx=np.concatenate([idx_by[ufam[k]] for k in pick])
        if len(np.unique(y[idx]))<2: continue
        out.append(roc_auc_score(y[idx],score[idx]))
    return float(np.percentile(out,2.5)), float(np.percentile(out,97.5)), len(out)

# ---- L_DIR : ties at half credit --------------------------------------------
def dir_pct(y_delta, prob):
    pred_up = prob > 0.5
    correct = np.where(y_delta==0, 0.5, (y_delta>0)==pred_up).astype(float)
    return correct.mean()*100

def cmp_to_pair_prob(oof,cids,pairs):
    c2s=dict(zip(cids,oof))
    sA=np.array([c2s.get(c,np.nan) for c in pairs["compound_A"]])
    sB=np.array([c2s.get(c,np.nan) for c in pairs["compound_B"]])
    return expit(znorm(sA-sB))

def run_cv_saved_folds(X,pact,fams,seed,fold_map):
    """L_FOLDS: fold index comes from the saved family_folds.csv for this seed."""
    fold_of=np.array([fold_map[seed][f] for f in fams])
    oof=np.full(len(pact),np.nan)
    for fold in range(N_FOLD):
        va_idx=np.where(fold_of==fold)[0]; tr_idx=np.where(fold_of!=fold)[0]
        tr_fam,va_fam=fams[tr_idx],fams[va_idx]
        ts=np.argsort(tr_fam,kind="stable"); vs=np.argsort(va_fam,kind="stable")
        X_tr,X_va=X[tr_idx][ts],X[va_idx][vs]
        y_tr=make_rank_labels(pact[tr_idx][ts],tr_fam[ts])
        y_va=make_rank_labels(pact[va_idx][vs],va_fam[vs])
        g_tr=group_sizes_contiguous(tr_fam[ts]); g_va=group_sizes_contiguous(va_fam[vs])
        keep=np.repeat(g_va>=2,g_va)
        r=lgb.LGBMRanker(objective="lambdarank",lambdarank_truncation_level=10,metric="ndcg",
            n_estimators=1000,learning_rate=0.05,num_leaves=63,subsample=0.8,
            colsample_bytree=0.8,min_child_samples=5,random_state=seed,verbose=-1,n_jobs=8)
        r.fit(X_tr,y_tr,group=g_tr,eval_set=[(X_va[keep],y_va[keep])],
              eval_group=[g_va[g_va>=2]],
              callbacks=[lgb.early_stopping(50,verbose=False),lgb.log_evaluation(-1)])
        oof[va_idx]=r.predict(X_va)[np.argsort(vs,kind="stable")]
    return oof

ROWS=[]
def report(label, prob, y, ydelta, m10, fam, note=""):
    v=~np.isnan(prob)
    a10=roc_auc_score(y[v&m10],prob[v&m10]); a2=roc_auc_score(y[v&M2],prob[v&M2])
    lo,hi,nb=bootstrap_auc_families(y[v&m10],prob[v&m10],fam[v&m10])
    lo2,hi2,_=bootstrap_auc_families(y[v&M2],prob[v&M2],fam[v&M2])
    d_all=dir_pct(ydelta[v],prob[v]); d10=dir_pct(ydelta[v&m10],prob[v&m10])
    log.info(f"  {label:<46} AUROC>=10={a10:.4f} [{lo:.3f},{hi:.3f}]  "
             f"AUROC>=2={a2:.4f} [{lo2:.3f},{hi2:.3f}]  Dir_all={d_all:.2f}%  Dir_f10={d10:.2f}% {note}")
    ROWS.append(dict(model=label,auroc_ge10=a10,ci10_lo=lo,ci10_hi=hi,
                     auroc_ge2=a2,ci2_lo=lo2,ci2_hi=hi2,
                     dir_all_pct=d_all,dir_fold10_pct=d10,n_boot_used=nb,note=note))

def main():
    global M2
    ap=argparse.ArgumentParser()
    ap.add_argument("--data-dir",required=True); ap.add_argument("--gnina-csv",required=True)
    ap.add_argument("--results-dir",default="results/final_complete")
    a=ap.parse_args()
    dd=Path(a.data_dir); rd=Path(a.results_dir); fd=dd/"feature_blocks"
    rd.mkdir(parents=True,exist_ok=True)

    pairs=pd.read_csv(dd/"cohort"/"pairs_used.csv")
    pairs["exp_delta"]=pairs["pact_A"]-pairs["pact_B"]
    ydelta=pairs["exp_delta"].values
    y=(ydelta>0).astype(int)
    m10=np.abs(ydelta)>=1.0; M2=np.abs(ydelta)>=np.log10(2)
    fam=pairs["family_id"].values
    log.info(f"Pairs: {len(pairs)}  fold>=10: {m10.sum()}  fold>=2: {M2.sum()}  ties: {(ydelta==0).sum()}")

    ffo=pd.read_csv(dd/"cohort"/"family_folds.csv")
    fold_map={s:dict(zip(g.family_id,g.fold)) for s,g in ffo.groupby("seed")}
    log.info(f"Saved family folds: {len(fold_map)} seeds x {ffo.family_id.nunique()} families")

    gn=pd.read_csv(a.gnina_csv).set_index("compound_id")
    gcols=["gnina_cnn_affinity","gnina_max_cnn_affinity"]
    log.info(f"GNINA table: {len(gn)} compounds  (NO IMPUTATION - missing values will raise)")

    feats={n:load_npz(fd/f) for n,f in FEAT_FILES.items()}
    cid2fam,cid2pact={},{}
    for _,r in pairs.iterrows():
        for c,p in [("compound_A","pact_A"),("compound_B","pact_B")]:
            cid2fam[str(r[c])]=r["family_id"]; cid2pact[str(r[c])]=r[p]
    all_cids=sorted(set.intersection(*[set(d) for d in feats.values()])&set(cid2fam))
    log.info(f"Compounds with all noF9 features: {len(all_cids)}")

    X_l,cv,fv,pv=[],[],[],[]
    for cid in all_cids:
        if np.isnan(cid2pact.get(cid,np.nan)): continue
        noF9=np.concatenate([feats[n][cid].astype(np.float32) for n in FEAT_FILES])
        gf=[]
        for col in gcols:
            # ---- L_NOIMPUTE (replaces original lines 187-194) ----
            if cid not in gn.index or not np.isfinite(gn.loc[cid,col]):
                raise RuntimeError(f"NO-IMPUTE: missing {col} for {cid}; refusing to fill.")
            gf.append(float(gn.loc[cid,col]))
        X_l.append(np.concatenate([noF9,np.array(gf,dtype=np.float32)]))
        cv.append(cid); fv.append(cid2fam[cid]); pv.append(cid2pact[cid])
    X=np.stack(X_l); cids=np.array(cv); fams=np.array(fv); pact=np.array(pv,dtype=np.float32)
    log.info(f"Feature matrix: {X.shape} (noF9={X.shape[1]-2}, GNINA=2)  imputed: 0/{len(cids)}")

    log.info(f"\n=== LR_GNINA LambdaRank CV ({len(SEEDS)} seeds x {N_FOLD} saved folds) ===")
    oofs=[]
    for s in SEEDS:
        o=run_cv_saved_folds(X,pact,fams,s,fold_map)
        log.info(f"  seed={s}  AUROC>=10={roc_auc_score(y[m10],cmp_to_pair_prob(o,cids,pairs)[m10]):.4f}")
        oofs.append(o)
    lr_g=np.mean(oofs,axis=0)
    np.savez(rd/"oof_compound_lr_gnina_complete.npz",cids=cids,oof_score_mean=lr_g,oof_seeds=np.stack(oofs))
    p_g=cmp_to_pair_prob(lr_g,cids,pairs)

    d=np.load(Path("results/final")/"oof_compound_lambdarank_noF9.npz",allow_pickle=True)
    c2=dict(zip(d["cids"],d["oof_score_mean"]))
    p_lr=expit(znorm(np.array([c2.get(c,np.nan) for c in pairs.compound_A])
                    -np.array([c2.get(c,np.nan) for c in pairs.compound_B])))
    d=np.load(Path("results/final")/"oof_compound_mlp_noF9.npz",allow_pickle=True)
    c2=dict(zip(d["cids"],d["oof"]))
    p_mlp=expit(znorm(np.array([c2.get(c,np.nan) for c in pairs.compound_A])
                     -np.array([c2.get(c,np.nan) for c in pairs.compound_B])))
    d=np.load(Path("results/final")/"oof_pair_cls.npz",allow_pickle=True)
    pl=dict(zip(d["pair_id"],d["logit"])); cs=np.full(len(pairs),np.nan)
    for i,r in pairs.iterrows():
        sk=f"{r.compound_A}|{r.compound_B}"; rk=f"{r.compound_B}|{r.compound_A}"
        if sk in pl: cs[i]=pl[sk]
        elif rk in pl: cs[i]=-pl[rk]
    p_cls=expit(znorm(cs))
    s_ad4=znorm(pairs.ad4_score_B.values-pairs.ad4_score_A.values)
    s_vina=znorm(pairs.vina_score_B.values-pairs.vina_score_A.values)

    log.info("\n=== SINGLE SIGNALS ===")
    for lbl,p in [("LR_noF9",p_lr),("LR_noF9+GNINA (complete)",p_g),
                  ("MLP_noF9",p_mlp),("cls_fC3 (Form C XGB)",p_cls),
                  ("AD4 dScore",expit(s_ad4)),("Vina dScore",expit(s_vina))]:
        report(lbl,p,y,ydelta,m10,fam)

    # ---- L_WEIGHTS ----
    log.info("\n=== 5-SIGNAL ENSEMBLES, script-native weights 0.30/0.30/0.30/0.05/0.05 ===")
    report("GNINA blend  (LR_gnina+MLP+cls+AD4+Vina)",
           expit(0.3*znorm(p_g)+0.3*znorm(p_mlp)+0.3*znorm(p_cls)+0.05*s_ad4+0.05*s_vina),
           y,ydelta,m10,fam,"<<< MAIN")
    report("CONTROL no-GNINA (LR+MLP+cls+AD4+Vina)",
           expit(0.3*znorm(p_lr)+0.3*znorm(p_mlp)+0.3*znorm(p_cls)+0.05*s_ad4+0.05*s_vina),
           y,ydelta,m10,fam,"<<< CONTROL")
    log.info("\n=== 5-SIGNAL ENSEMBLES, brief's weights 0.20 each ===")
    report("GNINA blend  0.20 each",
           expit(0.2*(znorm(p_g)+znorm(p_mlp)+znorm(p_cls)+s_ad4+s_vina)),y,ydelta,m10,fam)
    report("CONTROL no-GNINA 0.20 each",
           expit(0.2*(znorm(p_lr)+znorm(p_mlp)+znorm(p_cls)+s_ad4+s_vina)),y,ydelta,m10,fam)

    log.info("\nBrier / RMSE_prob: NO CODE EXISTS in this pipeline -- not computed.")
    pd.DataFrame(ROWS).to_csv(rd/"final_leaderboard_lr_gnina_complete.csv",index=False)
    log.info(f"Saved -> {rd}/final_leaderboard_lr_gnina_complete.csv")

if __name__=="__main__": main()
