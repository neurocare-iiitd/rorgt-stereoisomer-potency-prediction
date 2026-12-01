"""Corrected-label, matched-cohort benchmark. Run with descriptor_env Python.

Never imports the historical pipeline (which executes fitting on import).
All learned operations use training families only. Original files are read-only.
"""
from pathlib import Path
import argparse
import hashlib
import json
import os
import time
import warnings

os.environ.setdefault('OMP_NUM_THREADS', '2')
os.environ.setdefault('OPENBLAS_NUM_THREADS', '1')
import numpy as np
import pandas as pd
import scipy
import sklearn
from scipy.stats import spearmanr, pearsonr
from sklearn.model_selection import GroupKFold
from sklearn.metrics import (r2_score, mean_absolute_error, root_mean_squared_error,
                             roc_auc_score, average_precision_score, matthews_corrcoef,
                             balanced_accuracy_score, confusion_matrix)
from lightgbm import LGBMRegressor
import lightgbm
from xgboost import XGBClassifier
import xgboost
from joblib import Parallel, delayed
from rdkit import Chem

ROOT = Path(__file__).resolve().parents[2]
OUT = Path(__file__).resolve().parent
SOURCE = Path('/Users/saisaran/Desktop/M.Tech_IP/ChemBL_SQL/All_species_v3/outputs')
SEEDS = [42, 17, 91]
VARIANTS = ['Dock_AD4', 'Dock_Vina', 'Dock_Consensus', 'ML_F1',
            'Hybrid_AD4', 'Hybrid_Vina', 'Hybrid_Both']
EPS = 1e-8
ALLOWED = ['IC50', 'Kd', 'Ki', 'EC50']


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def locate_dock(name):
    candidates = [ROOT / 'ML_model/JSS_documentation' / name,
                  Path('/Users/saisaran/Desktop') / name]
    return next(p for p in candidates if p.exists())


def prepare():
    paths = {
        'ad4': locate_dock('exp_vs_pred_ad4_full_merged.csv'),
        'vina': locate_dock('exp_vs_pred_vina_full_merged.csv'),
        'pairs': ROOT / 'ML_model/feature_blocks/pairs_ml.csv',
        'f1': ROOT / 'ML_model/feature_blocks/F1_rdkit_chiral_fps.npz',
        'metadata': SOURCE / 'descriptor_benchmark/Nuclear_receptor_ROR-gamma_CHEMBL1741186/DESCRIPTOR_INPUT.csv',
        'structures': SOURCE / 'all_pairs_analysis_full/verified_pairs_1029.csv',
    }
    ad, vi, pairs, meta = [pd.read_csv(paths[k]) for k in ['ad4', 'vina', 'pairs', 'metadata']]
    for df, key in [(ad, 'compound_id'), (vi, 'compound_id'), (meta, 'compound_chembl_id')]:
        assert not df[key].duplicated().any(), f'Duplicate IDs: {key}'
    assert meta.target_chembl_id.eq('CHEMBL1741186').all()
    assert not pairs.pair_id.duplicated().any()
    assert not pairs.apply(lambda r: '|'.join(sorted([r.compound_A, r.compound_B])), axis=1).duplicated().any()
    membership = pd.concat([pairs[['compound_A', 'family_id']].rename(columns={'compound_A':'compound_id'}),
                            pairs[['compound_B', 'family_id']].rename(columns={'compound_B':'compound_id'})])
    assert membership.groupby('compound_id').family_id.nunique().max() == 1
    fam = membership.drop_duplicates().set_index('compound_id').family_id
    dock = ad.merge(vi, on='compound_id', how='outer', suffixes=('_ad4', '_vina'), validate='one_to_one')
    overlap = dock.pact_ad4.notna() & dock.pact_vina.notna()
    assert np.allclose(dock.loc[overlap, 'pact_ad4'], dock.loc[overlap, 'pact_vina'], atol=1e-8, rtol=0)
    dock['pact'] = dock.pact_ad4.combine_first(dock.pact_vina)
    compound = meta.rename(columns={'compound_chembl_id':'compound_id'}).merge(dock, on='compound_id', how='left', validate='one_to_one')
    compound['family_id'] = compound.compound_id.map(fam)
    # Original families occasionally split the SAME achiral molecular graph.
    # Union whole original families before splitting. Uses structures only, never labels.
    compound['original_family_id'] = compound.family_id
    compound['flat_smiles'] = [Chem.MolToSmiles(Chem.MolFromSmiles(s),isomericSmiles=False)
                               for s in compound.canonical_smiles]
    parent = {f:f for f in compound.family_id.unique()}
    def find(f):
        while parent[f] != f:
            parent[f] = parent[parent[f]]
            f = parent[f]
        return f
    collision_groups = 0
    for _, sub in compound.groupby('flat_smiles'):
        families = sorted(sub.family_id.unique())
        if len(families)>1: collision_groups += 1
        for f in families[1:]:
            a,b = sorted([find(families[0]),find(f)])
            parent[b] = a
    family_map = {f:find(f) for f in parent}
    compound['family_id'] = compound.family_id.map(family_map)
    pairs['original_family_id'] = pairs.family_id
    pairs['family_id'] = pairs.family_id.map(family_map)
    pd.DataFrame({'original_family_id':list(family_map), 'family_id':list(family_map.values())}).to_csv(OUT/'family_group_mapping.csv',index=False)
    compound[['compound_id','original_family_id','family_id','canonical_smiles','flat_smiles']].to_csv(OUT/'structure_group_audit.csv',index=False)
    assert compound.groupby('flat_smiles').family_id.nunique().max()==1
    compound['source_mean_pact_assuming_nM'] = 9 - np.log10(compound.mean_activity_value.where(compound.mean_activity_value > 0))
    compound['label_matches_descriptor_mean'] = np.isclose(compound.pact, compound.source_mean_pact_assuming_nM, atol=1e-6, rtol=0)
    block = np.load(paths['f1'], allow_pickle=True)
    cids = block['cids'].astype(str)
    features = block['features'].astype(np.float32)
    assert len(np.unique(cids)) == len(cids) and features.shape == (len(cids), 8192)
    assert np.isfinite(features).all()
    idx = dict(zip(cids, range(len(cids))))
    compound['in_F1'] = compound.compound_id.isin(idx)
    compound['supported_endpoint'] = compound.activity_type.isin(ALLOWED)
    compound['both_scores_finite'] = np.isfinite(compound[['ad4_score', 'vina_score']]).all(axis=1)
    compound['eligible'] = compound.supported_endpoint & compound.both_scores_finite & np.isfinite(compound.pact) & compound.in_F1 & compound.family_id.notna()
    compound.to_csv(OUT / 'compound_audit.csv', index=False)
    comp = compound[compound.eligible].sort_values('compound_id').reset_index(drop=True)
    lookup = compound.set_index('compound_id')
    for side in ['A', 'B']:
        for col in ['pact', 'activity_type', 'eligible', 'label_matches_descriptor_mean', 'ad4_score', 'vina_score']:
            pairs[col+'_'+side] = pairs['compound_'+side].map(lookup[col])
    pairs['same_endpoint'] = pairs.activity_type_A.eq(pairs.activity_type_B)
    pairs['pair_metadata_endpoint_agrees'] = pairs.activity_type.eq(pairs.activity_type_A) & pairs.activity_type.eq(pairs.activity_type_B)
    pairs['eligible'] = pairs.eligible_A.fillna(False) & pairs.eligible_B.fillna(False) & pairs.same_endpoint & pairs.activity_units.eq('nM') & pairs.activity_type.isin(ALLOWED)
    pairs['y_delta'] = pairs.pact_A - pairs.pact_B
    pairs['y_fold2'] = (pairs.y_delta.abs() >= np.log10(2)).astype(int)
    pairs['y_fold10'] = (pairs.y_delta.abs() >= 1).astype(int)
    pairs['strict_metadata_subset'] = pairs.pair_metadata_endpoint_agrees & pairs.label_matches_descriptor_mean_A & pairs.label_matches_descriptor_mean_B
    pairs.to_csv(OUT / 'pair_audit.csv', index=False)
    pair = pairs[pairs.eligible].sort_values('pair_id').reset_index(drop=True)
    comp.to_csv(OUT / 'compounds_used.csv', index=False)
    pair.to_csv(OUT / 'pairs_used.csv', index=False)
    fa = features[[idx[c] for c in comp.compound_id]]
    fdelta = features[[idx[c] for c in pair.compound_A]] - features[[idx[c] for c in pair.compound_B]]
    score = comp[['ad4_score', 'vina_score']].to_numpy(dtype=np.float32)
    # Higher pActivity means stronger binding: favorable signed energy difference is B - A.
    ddelta = np.column_stack([pair.ad4_score_B-pair.ad4_score_A,
                             pair.vina_score_B-pair.vina_score_A]).astype(np.float32)
    folds = []
    for seed in SEEDS:
        splitter = GroupKFold(n_splits=5, shuffle=True, random_state=seed)
        for fold, (train, test) in enumerate(splitter.split(fa, groups=comp.family_id)):
            tf = set(comp.iloc[train].family_id)
            vf = set(comp.iloc[test].family_id)
            assert not tf & vf
            for family in sorted(vf):
                folds.append({'seed':seed, 'fold':fold, 'family_id':family})
    folds = pd.DataFrame(folds)
    folds.to_csv(OUT / 'family_folds.csv', index=False)
    manifest = {
        'created_utc': pd.Timestamp.now('UTC').isoformat(),
        'inputs': {k:{'path':str(p), 'sha256':sha(p)} for k,p in paths.items()},
        'script_sha256':sha(__file__),
        'versions':{'numpy':np.__version__, 'pandas':pd.__version__, 'scipy':scipy.__version__,
                    'sklearn':sklearn.__version__, 'lightgbm':lightgbm.__version__, 'xgboost':xgboost.__version__},
        'counts':{'original_compounds':len(compound), 'ad4':len(ad), 'vina':len(vi), 'both_docking':int(overlap.sum()),
                  'compounds_used':len(comp), 'families_A':comp.family_id.nunique(), 'pairs_used':len(pair),
                  'families_pairs':pair.family_id.nunique(), 'pairs_original':len(pairs),
                  'experimental_ties':int((pair.y_delta.abs()<=EPS).sum()),
                  'positive_delta':int((pair.y_delta>EPS).sum()), 'negative_delta':int((pair.y_delta<-EPS).sum()),
                  'strict_metadata_pairs':int(pair.strict_metadata_subset.sum()),
                  'compound_label_disagreements':int((~comp.label_matches_descriptor_mean).sum()),
                  'pair_endpoint_metadata_disagreements':int((~pair.pair_metadata_endpoint_agrees).sum())},
        'group_correction':{'achiral_graph_collisions':collision_groups,
                            'original_families':len(parent),'corrected_families_all':len(set(family_map.values()))},
        'seeds':SEEDS, 'n_splits':5, 'variants':VARIANTS, 'label_source':'pact supplied in agreeing AD4/Vina CSVs',
        'label_status':'Provisional compound-level activity; assay-level aggregation provenance unresolved.',
        'hyperparameters':{
            'A_B':{'class':'LGBMRegressor', 'n_estimators':300, 'learning_rate':0.05, 'num_leaves':31,
                   'min_child_samples':20, 'reg_alpha':0, 'reg_lambda':0, 'n_jobs':2,
                   'deterministic':True, 'force_col_wise':True},
            'C':{'class':'XGBClassifier','n_estimators':200,'learning_rate':0.05,'max_depth':5,
                 'tree_method':'hist','n_jobs':2,'scale_pos_weight':'n_negative / n_positive in training fold'}},
        'B_protocol':'Signed F1_A-F1_B; docking E_B-E_A. Train augment (x,y),(-x,-y); predict (f(x)-f(-x))/2.',
        'C_protocol':'Absolute pair differences; two labels abs(delta)>=log10(2) and >=1; classification threshold0.5.',
        'consensus':'Average of -energy z scores; mean and population SD fitted on training compounds only.',
        'excluded':'Absent/invalid docking or activity; unsupported endpoint; pairs with mixed endpoints or unsupported pair units.',
        'test_selection':'No tuning or model selection using held-out folds. Descriptive best observed is not independent validation.'
    }
    (OUT / 'manifest.json').write_text(json.dumps(manifest, indent=2))
    print(json.dumps(manifest['counts'], indent=2), flush=True)
    return comp, pair, fa, fdelta, score, ddelta, folds


def regression_metrics(y, pred, direction=False):
    y, pred = np.asarray(y), np.asarray(pred)
    with warnings.catch_warnings():
        warnings.simplefilter('ignore')
        result = {'n':len(y), 'RMSE':root_mean_squared_error(y,pred), 'MAE':mean_absolute_error(y,pred),
                  'R2':r2_score(y,pred), 'Pearson':pearsonr(y,pred).statistic if np.ptp(pred)>EPS else np.nan,
                  'Spearman':spearmanr(y,pred).statistic if np.ptp(pred)>EPS else np.nan}
    if direction:
        nonzero = np.abs(y)>EPS
        signed = np.where(np.abs(pred)<=EPS, 0, np.sign(pred))
        correct = np.where(signed==0, 0.5, signed==np.sign(y)).astype(float)
        result.update({'n_direction':int(nonzero.sum()), 'sign_accuracy':np.mean(correct[nonzero]),
                       'sign_accuracy_strict':np.mean((signed[nonzero]==np.sign(y[nonzero]))),
                       'prediction_tie_rate':np.mean(signed[nonzero]==0),
                       'majority_direction_fraction':max(np.mean(y[nonzero]>0),np.mean(y[nonzero]<0))})
        classes = [np.mean(correct[nonzero & (np.sign(y)==sgn)]) for sgn in [-1,1]]
        result['balanced_sign_accuracy'] = np.mean(classes)
    return result


def classification_metrics(y,pred):
    labels = np.asarray(pred)>=0.5
    tn,fp,fn,tp=confusion_matrix(y,labels,labels=[0,1]).ravel()
    return {'n':len(y),'prevalence':np.mean(y),'AUROC':roc_auc_score(y,pred) if len(np.unique(y))>1 else np.nan,
            'AP':average_precision_score(y,pred),'MCC':matthews_corrcoef(y,labels),
            'balanced_accuracy':balanced_accuracy_score(y,labels),'TN':tn,'FP':fp,'FN':fn,'TP':tp}


def select_features(variant, form, f, dock, mean, sd):
    d = (-dock-mean)/sd if form=='A' else dock/sd
    consensus = d.mean(axis=1,keepdims=True)
    raw = dock if form=='A' else dock/1.364
    if form.startswith('C'):
        raw, consensus = np.abs(raw),np.abs(consensus)
    if variant=='Dock_AD4': return raw[:,[0]]
    if variant=='Dock_Vina': return raw[:,[1]]
    if variant=='Dock_Consensus': return consensus
    if variant=='ML_F1': return f
    if variant=='Hybrid_AD4': return np.column_stack([f,raw[:,0]])
    if variant=='Hybrid_Vina': return np.column_stack([f,raw[:,1]])
    if variant=='Hybrid_Both': return np.column_stack([f,raw])
    raise ValueError(variant)


def fit_one(form,variant,data):
    comp,pair,fa,fdelta,score,ddelta,folds=data
    destination=OUT/'predictions'/f'{form}__{variant}.csv'
    if destination.exists():
        print('CHECKPOINT',form,variant,flush=True)
        return
    t=time.time()
    rows=comp if form=='A' else pair
    f=fa if form=='A' else fdelta if form=='B' else np.abs(fdelta)
    dock=score if form=='A' else ddelta
    target='pact' if form=='A' else 'y_delta' if form=='B' else 'y_fold'+form.split('_')[1]
    y=rows[target].to_numpy()
    all_oof=[]
    for seed in SEEDS:
        fm=folds[folds.seed.eq(seed)].set_index('family_id').fold
        rowfold=rows.family_id.map(fm).to_numpy()
        cfold=comp.family_id.map(fm).to_numpy()
        assert np.isfinite(rowfold).all()
        pred=np.full(len(rows),np.nan)
        for fold in range(5):
            tr,te=np.flatnonzero(rowfold!=fold),np.flatnonzero(rowfold==fold)
            assert not set(rows.iloc[tr].family_id)&set(rows.iloc[te].family_id)
            # Fit consensus transform on training compounds that actually participate in this task.
            if form=='A': train_c=cfold!=fold
            else:
                train_ids=set(pair.iloc[tr].compound_A)|set(pair.iloc[tr].compound_B)
                train_c=comp.compound_id.isin(train_ids).to_numpy()
                assert not np.any(train_c & (cfold==fold))
            mean=(-score[train_c]).mean(axis=0)
            sd=score[train_c].std(axis=0)
            sd=np.where(sd>EPS,sd,1)
            xtr=select_features(variant,form,f[tr],dock[tr],mean,sd)
            xte=select_features(variant,form,f[te],dock[te],mean,sd)
            if form in ['A','B']:
                model=LGBMRegressor(n_estimators=300,learning_rate=.05,num_leaves=31,n_jobs=2,
                                    random_state=seed,verbosity=-1,deterministic=True,force_col_wise=True)
                if form=='B':
                    model.fit(np.concatenate([xtr,-xtr]),np.concatenate([y[tr],-y[tr]]))
                    pred[te]=(model.predict(xte)-model.predict(-xte))/2
                    check=(model.predict(-xte)-model.predict(xte))/2
                    assert np.allclose(check,-pred[te],atol=1e-10)
                else:
                    model.fit(xtr,y[tr]);pred[te]=model.predict(xte)
            else:
                positive=y[tr].sum()
                assert positive>0 and positive<len(tr)
                model=XGBClassifier(n_estimators=200,learning_rate=.05,max_depth=5,n_jobs=2,
                                    tree_method='hist',random_state=seed,eval_metric='logloss',
                                    scale_pos_weight=(len(tr)-positive)/positive)
                model.fit(xtr,y[tr]);pred[te]=model.predict_proba(xte)[:,1]
            print(f'{form} {variant} seed={seed} fold={fold+1}/5 done ({time.time()-t:.1f}s)',flush=True)
        assert np.isfinite(pred).all()
        ids=rows.compound_id if form=='A' else rows.pair_id
        all_oof.append(pd.DataFrame({'form':form,'variant':variant,'seed':seed,'fold':rowfold,
                                    'row_id':ids,'family_id':rows.family_id,'y_true':y,'y_pred':pred}))
    pd.concat(all_oof).to_csv(destination,index=False)


def baselines(data):
    comp,pair,fa,fd,score,dd,folds=data
    out=[]
    for seed in SEEDS:
        fm=folds[folds.seed.eq(seed)].set_index('family_id').fold
        cf=comp.family_id.map(fm).to_numpy();pf=pair.family_id.map(fm).to_numpy()
        for form in ['A','B','C_2','C_10']:
            rows=comp if form=='A' else pair
            rf=cf if form=='A' else pf
            y=rows['pact' if form=='A' else 'y_delta' if form=='B' else 'y_fold'+form.split('_')[1]].to_numpy()
            preds={}
            names=['Mean_baseline'] if form=='A' else ['Zero_baseline','Majority_direction','Raw_AD4','Raw_Vina','Raw_Consensus'] if form=='B' else ['Prevalence_baseline']
            for name in names: preds[name]=np.zeros(len(rows))
            for fold in range(5):
                tr=rf!=fold;te=rf==fold
                if form=='A':preds[names[0]][te]=y[tr].mean()
                elif form.startswith('C'):preds[names[0]][te]=y[tr].mean()
                else:
                    preds['Majority_direction'][te]=1 if (y[tr]>EPS).sum()>=(y[tr]<-EPS).sum() else -1
                    preds['Raw_AD4'][te]=dd[te,0]/1.364
                    preds['Raw_Vina'][te]=dd[te,1]/1.364
                    train_ids=set(pair.loc[tr,'compound_A'])|set(pair.loc[tr,'compound_B'])
                    sd=score[comp.compound_id.isin(train_ids)].std(axis=0)
                    preds['Raw_Consensus'][te]=(dd[te]/sd).mean(axis=1)
            for name,pred in preds.items():
                out.append(pd.DataFrame({'form':form,'variant':name,'seed':seed,'fold':rf,
                    'row_id':rows.compound_id if form=='A' else rows.pair_id,
                    'family_id':rows.family_id,'y_true':y,'y_pred':pred}))
    pd.concat(out).to_csv(OUT/'baseline_predictions.csv',index=False)


def summarize():
    files=sorted((OUT/'predictions').glob('*.csv'))
    assert len(files)==4*len(VARIANTS), f'Incomplete: {len(files)} / {4*len(VARIANTS)}'
    df=pd.concat([pd.read_csv(p) for p in files]+[pd.read_csv(OUT/'baseline_predictions.csv')],ignore_index=True)
    pairs=pd.read_csv(OUT/'pairs_used.csv')
    # B from A: held-out individual predictions share the exact same family fold.
    derived=[]
    for (variant,seed),grp in df[df.form.eq('A') & df.variant.isin(VARIANTS)].groupby(['variant','seed']):
        lookup=grp.set_index('row_id')
        pred=pairs.compound_A.map(lookup.y_pred)-pairs.compound_B.map(lookup.y_pred)
        fold=pairs.compound_A.map(lookup.fold)
        assert np.array_equal(fold,pairs.compound_B.map(lookup.fold))
        derived.append(pd.DataFrame({'form':'B_from_A','variant':variant,'seed':seed,'fold':fold,
            'row_id':pairs.pair_id,'family_id':pairs.family_id,'y_true':pairs.y_delta,'y_pred':pred}))
    df=pd.concat([df]+derived,ignore_index=True)
    df.to_csv(OUT/'all_oof_predictions.csv',index=False)
    records=[]
    for level,keys in [('fold',['form','variant','seed','fold']),('repeat',['form','variant','seed'])]:
        for vals,g in df.groupby(keys):
            form=g.form.iloc[0]
            m=classification_metrics(g.y_true,g.y_pred) if form.startswith('C') else regression_metrics(g.y_true,g.y_pred,form.startswith('B'))
            # Raw energy-based rules are directional references, not calibrated pActivity regressors.
            if g.variant.iloc[0].startswith('Raw_'):
                for k in ['RMSE','MAE','R2']:m[k]=np.nan
            records.append({'level':level,**dict(zip(keys,vals)),**m})
    metrics=pd.DataFrame(records)
    metrics.to_csv(OUT/'metrics_fold_and_repeat.csv',index=False)
    agg=df.groupby(['form','variant','row_id','family_id'],as_index=False).agg(y_true=('y_true','first'),y_pred=('y_pred','mean'))
    agg.to_csv(OUT/'oof_mean_predictions.csv',index=False)
    ensemble=[]
    for (form,variant),g in agg.groupby(['form','variant']):
        m=classification_metrics(g.y_true,g.y_pred) if form.startswith('C') else regression_metrics(g.y_true,g.y_pred,form.startswith('B'))
        if variant.startswith('Raw_'):
            for k in ['RMSE','MAE','R2']:m[k]=np.nan
        ensemble.append({'form':form,'variant':variant,**m})
    pd.DataFrame(ensemble).to_csv(OUT/'metrics_oof_ensemble.csv',index=False)
    numeric=[c for c in metrics.select_dtypes('number').columns if c not in ['seed','fold','n','n_direction']]
    means=metrics[metrics.level.eq('repeat')].groupby(['form','variant'])[numeric].agg(['mean','std'])
    means.columns=['_'.join(c) for c in means.columns]
    means.reset_index().to_csv(OUT/'metrics_repeat_summary.csv',index=False)
    # Bootstrap families, not rows or repeated predictions as independent observations.
    # Main estimate averages correctness over three OOF repeats for each original pair.
    b=df[df.form.isin(['B','B_from_A'])].copy()
    b=b[b.y_true.abs()>EPS]
    b['correct']=np.where(b.y_pred.abs()<=EPS,.5,(np.sign(b.y_true)==np.sign(b.y_pred)).astype(float))
    averaged=b.groupby(['form','variant','row_id','family_id'],as_index=False).agg(correct=('correct','mean'))
    rng=np.random.default_rng(20261014)
    bootstrap=[]
    for form,g in averaged.groupby('form'):
        wide=g.pivot(index=['row_id','family_id'],columns='variant',values='correct')
        family_sums=wide.groupby('family_id').sum()
        family_n=wide.groupby('family_id').size().to_numpy()
        nfamily=len(family_sums)
        weights=rng.multinomial(nfamily,np.full(nfamily,1/nfamily),size=10000)
        draws=weights @ family_sums.to_numpy() / (weights @ family_n)[:,None]
        avg=wide.mean()
        for j,variant in enumerate(wide.columns):
            lo,hi=np.quantile(draws[:,j],[.025,.975])
            # Simultaneous conservative interval for three hybrid vs chance claims.
            blo,bhi=np.quantile(draws[:,j],[.05/6,1-.05/6])
            base=list(wide.columns).index('ML_F1')
            dlo,dhi=np.quantile(draws[:,j]-draws[:,base],[.025,.975])
            bootstrap.append({'form':form,'variant':variant,'n_pairs':len(wide),'n_families':nfamily,
                'sign_accuracy_repeat_mean':avg[variant],'ci95_low':lo,'ci95_high':hi,
                'hybrid_familywise_ci_low':blo,'hybrid_familywise_ci_high':bhi,
                'difference_vs_ML':avg[variant]-avg['ML_F1'],'difference_ci95_low':dlo,'difference_ci95_high':dhi})
    pd.DataFrame(bootstrap).to_csv(OUT/'direction_family_bootstrap.csv',index=False)
    # Prespecified diagnostic subgroups; no retraining or model selection.
    attributes=pairs.set_index('pair_id')
    diagnostic=[]
    for form in ['B','B_from_A']:
        for variant,g in df[df.form.eq(form)].groupby('variant'):
            masks={'all':np.ones(len(g),dtype=bool),
                   'gap_at_least_2fold':g.y_true.abs().ge(np.log10(2)).to_numpy(),
                   'gap_at_least_10fold':g.y_true.abs().ge(1).to_numpy(),
                   'strict_metadata_subset':g.row_id.map(attributes.strict_metadata_subset).to_numpy()}
            for endpoint in ALLOWED:
                masks['endpoint_'+endpoint]=g.row_id.map(attributes.activity_type_A).eq(endpoint).to_numpy()
            for subgroup,mask in masks.items():
                h=g[mask]
                if len(h) and (h.y_true.abs()>EPS).any():
                    mm=regression_metrics(h.y_true,h.y_pred,True)
                    if variant.startswith('Raw_'):
                        for k in ['RMSE','MAE','R2']:mm[k]=np.nan
                    diagnostic.append({'form':form,'variant':variant,'subgroup':subgroup,
                        'unique_pairs':h.row_id.nunique(),**mm})
    pd.DataFrame(diagnostic).to_csv(OUT/'direction_subgroups.csv',index=False)
    print('ALL FITS AND SUMMARIES COMPLETE',flush=True)


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('--jobs',type=int,default=2)
    parser.add_argument('--summarize-only',action='store_true')
    args=parser.parse_args()
    (OUT/'predictions').mkdir(exist_ok=True)
    if args.summarize_only:summarize()
    else:
        data=prepare()
        baselines(data)
        Parallel(n_jobs=args.jobs,backend='loky')(
            delayed(fit_one)(form,variant,data) for form in ['A','B','C_2','C_10'] for variant in VARIANTS)
        summarize()
