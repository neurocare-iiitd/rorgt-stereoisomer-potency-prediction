"""LazyPredict regression on the frozen corrected StereoAtlas cohort and folds.
Run with .venv/bin/python run_lazypredict.py; source inputs are never modified.
"""
import os
for key in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','VECLIB_MAXIMUM_THREADS','NUMEXPR_NUM_THREADS'):
    os.environ[key]='2'
os.environ.pop('MLFLOW_TRACKING_URI',None)
from pathlib import Path
import sys,json,time,hashlib,argparse,subprocess,signal,traceback
from concurrent.futures import ThreadPoolExecutor,as_completed
import numpy as np
import pandas as pd
from scipy.stats import spearmanr,pearsonr
from sklearn.metrics import mean_squared_error,r2_score,mean_absolute_error
from sklearn.model_selection import GroupKFold
from threadpoolctl import threadpool_limits
from lazypredict.Supervised import LazyRegressor
import importlib.metadata as metadata

HERE=Path(__file__).resolve().parent
BASE=HERE.parent/'cohort'
SEEDS=[42,17,91]
EPS=1e-8

def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def savejson(path,obj):
    tmp=Path(str(path)+'.tmp');tmp.write_text(json.dumps(obj,indent=2,default=str));tmp.replace(path)

def load_data():
    comp=pd.read_csv(BASE/'compounds_used.csv')
    pairs=pd.read_csv(BASE/'pairs_used.csv')
    folds=pd.read_csv(BASE/'family_folds.csv')
    features=HERE.parent/'feature_blocks/F1_rdkit_chiral_fps.npz'
    manifest=json.loads((BASE/'manifest.json').read_text())
    assert sha(features)==manifest['inputs']['f1']['sha256'],'F1 differs from original benchmark'
    z=np.load(features,allow_pickle=True);idx={str(c):i for i,c in enumerate(z['cids'])}
    x=z['features'][[idx[c] for c in comp.compound_id]].astype(np.float32)
    assert x.shape==(1707,8192) and len(pairs)==1010
    assert np.isfinite(x).all() and np.isfinite(comp.pact).all()
    assert not comp.compound_id.duplicated().any()
    assert set(folds.seed)==set(SEEDS)
    for seed in SEEDS:
        fm=folds[folds.seed==seed].set_index('family_id').fold
        assigned=comp.family_id.map(fm)
        assert assigned.notna().all() and set(assigned)==set(range(5))
        for fold in range(5):
            tr=assigned!=fold;te=~tr
            assert not set(comp.loc[tr,'family_id']) & set(comp.loc[te,'family_id'])
    return comp,pairs,folds,x

def metrics(y,p):
    return dict(RMSE=float(np.sqrt(mean_squared_error(y,p))),MAE=float(mean_absolute_error(y,p)),R2=float(r2_score(y,p)),Spearman=float(spearmanr(y,p).statistic) if np.ptp(p)>EPS else None,Pearson=float(pearsonr(y,p).statistic) if np.ptp(p)>EPS else None)

def worker(name,variant):
    start=time.monotonic(); dest=HERE/'runs'/f'{variant}__{name}';dest.mkdir(parents=True,exist_ok=True)
    comp,pairs,folds,x=load_data();y=comp.pact.to_numpy()
    if variant=='Hybrid_AD4':x=np.column_stack([x,comp.ad4_score.to_numpy(dtype=np.float32)])
    registry=dict(LazyRegressor()._get_estimator_list()); cls=registry[name]
    completed=[]; params_saved=json.loads((dest/'parameters.json').read_text()) if (dest/'parameters.json').exists() else []
    try:
        for seed in SEEDS:
            mapping=folds[folds.seed==seed].set_index('family_id').fold
            rf=comp.family_id.map(mapping).to_numpy()
            for fold in range(5):
                output=dest/f'pred_{seed}_{fold}.csv'
                if output.exists():
                    existing=pd.read_csv(output)
                    assert existing.compound_id.tolist()==comp.loc[rf==fold,'compound_id'].tolist()
                    assert np.allclose(existing.y_true,y[rf==fold])
                    completed.append(existing);continue
                tr=np.flatnonzero(rf!=fold);te=np.flatnonzero(rf==fold)
                defaults=cls().get_params(); overrides={}
                if 'n_jobs' in defaults:overrides['n_jobs']=2
                # Internal hyperparameter selection stays within training families.
                if 'cv' in defaults:
                    overrides['cv']=list(GroupKFold(n_splits=3).split(x[tr],y[tr],groups=comp.iloc[tr].family_id))
                def resource_bounded_model(**kw):
                    return cls(**{**overrides,**kw})
                resource_bounded_model.__name__=name
                resource_bounded_model.__module__=cls.__module__
                reg=LazyRegressor(regressors=[resource_bounded_model],verbose=0,ignore_warnings=False,predictions=True,random_state=seed,cv=None,tune=False,n_jobs=2)
                t=time.monotonic()
                with threadpool_limits(limits=2):
                    scores,predictions=reg.fit(x[tr],x[te],y[tr],y[te])
                if name not in predictions:
                    raise RuntimeError(str(reg.errors) or 'LazyPredict returned no predictions')
                pred=predictions[name].to_numpy()
                assert len(pred)==len(te) and np.isfinite(pred).all()
                record=comp.iloc[te][['compound_id','family_id']].copy()
                record['seed']=seed;record['fold']=fold;record['y_true']=y[te];record['y_pred']=pred
                record.to_csv(output,index=False);completed.append(record)
                scores.to_csv(dest/f'lazy_scores_{seed}_{fold}.csv')
                model=reg.models[name].named_steps['regressor']
                params_saved.append({'seed':seed,'fold':fold,'parameters':model.get_params(),'resource_overrides':{k:('GroupKFold-3 on training families' if k=='cv' else v) for k,v in overrides.items()}})
                savejson(dest/'parameters.json',params_saved)
                savejson(dest/'progress.json',{'folds_completed':len(completed),'elapsed_seconds':time.monotonic()-start,'last_fold_seconds':time.monotonic()-t})
                print(f'{variant} {name}: {len(completed)}/15 folds; {time.monotonic()-t:.1f}s last fold',flush=True)
                del reg,model,predictions
        oof=pd.concat(completed,ignore_index=True)
        assert len(oof)==len(comp)*3 and not oof.duplicated(['seed','compound_id']).any()
        oof.to_csv(dest/'oof_predictions.csv',index=False)
        repeats=[{'seed':seed,**metrics(g.y_true,g.y_pred)} for seed,g in oof.groupby('seed')]
        pd.DataFrame(repeats).to_csv(dest/'metrics_by_repeat.csv',index=False)
        status={'state':'complete','model':name,'variant':variant,'folds_completed':15,'seconds':time.monotonic()-start}
    except Exception as e:
        status={'state':'failed','model':name,'variant':variant,'folds_completed':len(completed),'seconds':time.monotonic()-start,'error':repr(e),'traceback':traceback.format_exc()}
    savejson(dest/'status.json',status)
    return status

def launch(name,variant,budget):
    dest=HERE/'runs'/f'{variant}__{name}';dest.mkdir(parents=True,exist_ok=True)
    status=dest/'status.json'
    if status.exists() and json.loads(status.read_text())['state']=='complete':return json.loads(status.read_text())
    start=time.monotonic()
    if status.exists():
        history=dest/'attempt_history.jsonl'
        with history.open('a') as h:h.write(status.read_text().replace('\n',' ')+'\n')
        status.unlink()
    with open(dest/'run.log','a') as log:
        log.write(f'\n--- Resumed attempt at {time.ctime()}, budget {budget}s ---\n');log.flush()
        process=subprocess.Popen([sys.executable,str(Path(__file__).resolve()),'--worker',name,'--variant',variant],stdout=log,stderr=subprocess.STDOUT,start_new_session=True,cwd=HERE)
        try:process.wait(timeout=budget)
        except subprocess.TimeoutExpired:
            os.killpg(process.pid,signal.SIGTERM)
            try:process.wait(timeout=5)
            except subprocess.TimeoutExpired:os.killpg(process.pid,signal.SIGKILL);process.wait()
            savejson(status,{'state':'timeout','model':name,'variant':variant,'folds_completed':len(list(dest.glob('pred_*.csv'))),'seconds':time.monotonic()-start,'error':f'Hard process budget of {budget}s reached; partial runs excluded from leaderboard.'})
    if not status.exists():savejson(status,{'state':'failed','model':name,'variant':variant,'error':f'Worker exited {process.returncode}; inspect run.log'})
    result=json.loads(status.read_text())
    print(json.dumps(result if result['state']!='failed' else {k:v for k,v in result.items() if k!='traceback'}),flush=True)
    return result

def summarize():
    leaderboard=[];statuses=[];pair_metrics=[]
    comp,pairs,folds,x=load_data()
    for dest in sorted((HERE/'runs').glob('*')):
        if not (dest/'status.json').exists():continue
        st=json.loads((dest/'status.json').read_text());statuses.append(st)
        if st['state']!='complete':continue
        m=pd.read_csv(dest/'metrics_by_repeat.csv');row={'variant':st['variant'],'model':st['model'],'folds':15,'seconds':st['seconds']}
        for metric in ['RMSE','MAE','R2','Spearman','Pearson']:
            row[metric]=m[metric].mean();row[metric+'_SD']=m[metric].std(ddof=1)
        leaderboard.append(row)
        oof=pd.read_csv(dest/'oof_predictions.csv')
        for seed,g in oof.groupby('seed'):
            lut=g.set_index('compound_id').y_pred
            pred=pairs.compound_A.map(lut)-pairs.compound_B.map(lut)
            y=pairs.y_delta.to_numpy();valid=np.abs(y)>EPS
            sign=np.where(np.abs(pred)<=EPS,0,np.sign(pred))
            pair_metrics.append({'variant':st['variant'],'model':st['model'],'seed':seed,'n_pairs':len(pairs),'n_direction':int(valid.sum()),'strict_accuracy':np.mean(sign[valid]==np.sign(y[valid])),'half_credit_accuracy':np.mean(np.where(sign[valid]==0,.5,sign[valid]==np.sign(y[valid]))),'tie_rate':np.mean(sign[valid]==0)})
    pd.DataFrame(statuses).to_csv(HERE/'model_status.csv',index=False)
    if not leaderboard:return
    rank=pd.DataFrame(leaderboard).sort_values(['variant','RMSE']);rank.to_csv(HERE/'leaderboard.csv',index=False)
    pd.DataFrame(pair_metrics).to_csv(HERE/'pair_direction_by_repeat.csv',index=False)
    pd.DataFrame(pair_metrics).groupby(['variant','model']).mean(numeric_only=True).drop(columns='seed').to_csv(HERE/'pair_direction_summary.csv')
    original=pd.read_csv(BASE/'Comparison_Summary.csv')
    comparisons=[]
    for variant,g in rank.groupby('variant'):
        baseline=original[original.method==('ML only (F1)' if variant=='ML_F1' else 'ML + AD4')].iloc[0]
        for _,r in g.iterrows():comparisons.append({**r.to_dict(),'custom_RMSE':baseline.A_RMSE,'custom_Spearman':baseline.A_Spearman,'custom_R2':baseline.A_R2,'RMSE_delta_vs_custom':r.RMSE-baseline.A_RMSE,'RMSE_reduction_percent':100*(baseline.A_RMSE-r.RMSE)/baseline.A_RMSE})
    pd.DataFrame(comparisons).to_csv(HERE/'comparison_with_custom.csv',index=False)

def main():
    ap=argparse.ArgumentParser();ap.add_argument('--worker');ap.add_argument('--models',nargs='+');ap.add_argument('--variant',default='ML_F1',choices=['ML_F1','Hybrid_AD4']);ap.add_argument('--seconds-per-model',type=int,default=240);ap.add_argument('--workers',type=int,default=2);ap.add_argument('--summarize',action='store_true');args=ap.parse_args()
    if args.worker:worker(args.worker,args.variant);return
    (HERE/'runs').mkdir(exist_ok=True)
    if args.summarize:summarize();return
    comp,pairs,folds,x=load_data();registry=dict(LazyRegressor()._get_estimator_list());names=args.models or list(registry)
    assert set(names)<=set(registry)
    paths=[BASE/'compounds_used.csv',BASE/'pairs_used.csv',BASE/'family_folds.csv',HERE.parent/'feature_blocks/F1_rdkit_chiral_fps.npz',BASE/'Comparison_Summary.csv']
    manifest={'task':'LazyPredict individual-compound regression; derived pair direction','cohort':{'compounds':len(comp),'pairs':len(pairs),'F1_features':x.shape[1],'families':comp.family_id.nunique()},'seeds':SEEDS,'folds_per_seed':5,'inputs':{str(p):sha(p) for p in paths},'versions':{k:metadata.version(k) for k in ['lazypredict','scikit-learn','numpy','pandas','lightgbm','xgboost']},'models':names,'variant':args.variant,'process_budget_seconds':args.seconds_per_model,'workers':args.workers,'preprocessing':'Unmodified LazyPredict numeric preprocessing, fitted on each training fold. No PCA or feature selection.','internal_cv':'Estimators with cv use GroupKFold-3 restricted to outer-training families.','scope':'Formulation A and B_from_A, not direct B or cliff classification.','source_code_sha256':sha(__file__),'interpretation':'Exploratory algorithm comparison on reused evaluation folds. Selecting the best model creates selection optimism; not independent validation.','upstream_caveats':'Exact cached F1 retained for comparability. Previous fingerprint-preparation and mixed-endpoint provenance limitations remain.'}
    savejson(HERE/f'manifest_{args.variant}.json',manifest)
    print(f'Benchmark {len(names)} models, {args.variant}, 1707 compounds, 8192 F1 bits, 15 saved folds',flush=True)
    with ThreadPoolExecutor(max_workers=args.workers) as executor:
        futures=[executor.submit(launch,name,args.variant,args.seconds_per_model) for name in names]
        for future in as_completed(futures):future.result();summarize()
    summarize()

if __name__=='__main__':main()
