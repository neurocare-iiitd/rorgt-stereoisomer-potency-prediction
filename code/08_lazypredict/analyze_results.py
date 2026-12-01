"""Audit completed LazyPredict OOF outputs and write the comparison report."""
import os
os.environ['MPLCONFIGDIR']=str(__import__('pathlib').Path(__file__).resolve().parent/'.mplconfig')
from pathlib import Path
import json
import numpy as np
import pandas as pd
from sklearn.metrics import mean_squared_error
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import run_lazypredict as run
H=Path(__file__).resolve().parent
saved_hashes=json.loads((H/'resume_checkpoint_hashes.json').read_text()) if (H/'resume_checkpoint_hashes.json').exists() else {}
for name,digest in saved_hashes.items():
    assert run.sha(H/name)==digest, f'Existing checkpoint changed: {name}'
manifest=json.loads((H/'manifest_ML_F1.json').read_text())
for name,digest in manifest['inputs'].items():
    assert run.sha(name)==digest, f'Original input changed: {name}'
run.savejson(H/'resume_integrity.json',{'preserved_checkpoint_files':len(saved_hashes),'all_original_inputs_unchanged':True})
run.summarize()
rank=pd.read_csv(H/'leaderboard.csv')
status=pd.read_csv(H/'model_status.csv')
comp,pairs,folds,x=run.load_data()
original=pd.read_csv(run.BASE/'all_oof_predictions.csv')
base_rows=pd.read_csv(run.BASE/'Comparison_Summary.csv')
checks=[]
for _,r in rank.iterrows():
    pred=pd.read_csv(H/'runs'/f'{r.variant}__{r.model}'/'oof_predictions.csv')
    for seed,g in pred.groupby('seed'):
        assert len(g)==len(comp) and not g.compound_id.duplicated().any()
        q=g.merge(comp[['compound_id','pact','family_id']],on='compound_id',suffixes=('','_source'),validate='one_to_one')
        assert np.allclose(q.y_true,q.pact,atol=1e-12,rtol=0)
        assert q.family_id.eq(q.family_id_source).all()
        fm=folds[folds.seed.eq(seed)].set_index('family_id').fold
        assert g.fold.eq(g.family_id.map(fm)).all()
        assert np.isfinite(g.y_pred).all()
    checks.append({'variant':r.variant,'model':r.model,'rows':len(pred),'valid':True})
json.dump(checks,open(H/'prediction_validation.json','w'),indent=2)
intervals=[]
for variant,g in rank.groupby('variant'):
    best=g.sort_values('RMSE').iloc[0]
    lazy=pd.read_csv(H/'runs'/f'{variant}__{best.model}'/'oof_predictions.csv')
    custom=original[(original.form=='A')&(original.variant==variant)]
    joined=lazy.merge(custom[['seed','row_id','y_true','y_pred']],left_on=['seed','compound_id'],right_on=['seed','row_id'],validate='one_to_one',suffixes=('_lazy','_custom'))
    assert len(joined)==5121 and np.allclose(joined.y_true_lazy,joined.y_true_custom)
    joined['se_lazy']=(joined.y_true_lazy-joined.y_pred_lazy)**2
    joined['se_custom']=(joined.y_true_custom-joined.y_pred_custom)**2
    # Resample families together across all three repeats; metric remains mean repeat RMSE.
    groups=sorted(joined.family_id.unique());agg=[]
    for seed in run.SEEDS:
        a=joined[joined.seed==seed].groupby('family_id').agg(lazy=('se_lazy','sum'),custom=('se_custom','sum'),n=('se_lazy','size')).reindex(groups)
        agg.append(a.to_numpy())
    agg=np.array(agg);rng=np.random.default_rng(20261021);delta=[]
    for _ in range(3000):
        ix=rng.integers(len(groups),size=len(groups));b=agg[:,ix,:].sum(axis=1)
        delta.append(float(np.mean(np.sqrt(b[:,0]/b[:,2])-np.sqrt(b[:,1]/b[:,2]))))
    lo,hi=np.quantile(delta,[.025,.975]);base=base_rows[base_rows.method==('ML only (F1)' if variant=='ML_F1' else 'ML + AD4')].iloc[0]
    intervals.append({'variant':variant,'model':best.model,'RMSE_delta':best.RMSE-base.A_RMSE,'conditional_CI_low':lo,'conditional_CI_high':hi,'families':len(groups),'bootstrap_replicates':3000,'note':'Conditional on the selected model; does not correct model-selection optimism.'})
pd.DataFrame(intervals).to_csv(H/'best_vs_custom_family_bootstrap.csv',index=False)
# Editable source tables accompany standalone scientific plots.
main=rank[rank.variant=='ML_F1'].sort_values('RMSE').head(12)
fig,ax=plt.subplots(figsize=(9,6));ax.barh(main.model[::-1],main.RMSE[::-1],color='#4078a0');base=float(base_rows[base_rows.method=='ML only (F1)'].A_RMSE.iloc[0]);ax.axvline(base,color='#a43d32',ls='--',label=f'Custom LightGBM = {base:.4f}');ax.set_xlabel('RMSE (pActivity units; lower is better)');ax.set_title('LazyPredict: exact saved family folds, corrected labels');ax.legend();fig.tight_layout();fig.savefig(H/'regression_comparison.png',dpi=180);plt.close(fig)
lines=['# LazyPredict results: StereoAtlas RORγ','','## Direct answer','']
for variant,g in rank.groupby('variant'):
    r=g.sort_values('RMSE').iloc[0];custom=base_rows[base_rows.method==('ML only (F1)' if variant=='ML_F1' else 'ML + AD4')].iloc[0];improve=100*(custom.A_RMSE-r.RMSE)/custom.A_RMSE
    lines += [f'**{variant}: {r.model}** has the lowest observed LazyPredict RMSE: **{r.RMSE:.4f}**, compared with **{custom.A_RMSE:.4f}** for the custom model ({improve:+.2f}% RMSE reduction). Spearman ρ = {r.Spearman:.4f}; R² = {r.R2:.4f}.','']
lines+=['## Protocol','','Same 1,707 compounds, corrected individual labels, cached 8,192-bit F1 features and 15 saved outer folds (five family folds × three seeds). Metrics average three pooled OOF evaluations. Default LazyPredict preprocessing is trained within each fold. Models with internal CV use training-family GroupKFold-3; CPU parallelism is capped at two threads. No PCA, feature selection or test-based automatic tuning was used.','','LazyPredict is a benchmarking wrapper: the comparison tests its algorithm defaults and preprocessing against the saved custom configuration.','','## Completed ML-only models','','| Model | RMSE | Spearman ρ | R² |','|---|---:|---:|---:|']
for _,r in rank[rank.variant=='ML_F1'].sort_values('RMSE').iterrows():lines.append(f'| {r.model} | {r.RMSE:.4f} | {r.Spearman:.4f} | {r.R2:.4f} |')
lines+=['','## Model completion','','Only complete 15-fold models enter the tables. Incomplete results are not compared on a smaller/easier subset.','']
for state,n in status.groupby('state').size().items():lines.append(f'- {state}: {n} model/configuration runs')
for _,r in status[status.state.ne('complete')].iterrows():
    lines.append(f"- {r['model']}: {r['state']}; {len(list((H/'runs'/str(r['variant']+'__'+r['model'])).glob('pred_*.csv')))}/15 folds saved.")
lines+=['','Runtime fields describe the most recent attempt, not cumulative runtime across resumes. Existing checkpoints were verified unchanged; original inputs and custom results match their saved hashes.','','See `model_status.csv` and the per-model `run.log` for exact compatibility errors and time limits. Some slow models were stopped by a resource budget, which is not evidence of poor predictive performance.','','## Pair-direction check','','These figures subtract individual-compound predictions (B_from_A); they are **not direct Formulation B training**. The denominator is the same 972 non-tied pairs.','']
pdsummary=pd.read_csv(H/'pair_direction_summary.csv');lines+=['| Variant | Best activity model | Strict direction | Half-credit ties | Predicted ties |','|---|---|---:|---:|---:|']
for variant,g in rank.groupby('variant'):
    best=g.sort_values('RMSE').iloc[0];d=pdsummary[(pdsummary.variant==variant)&(pdsummary.model==best.model)].iloc[0]
    lines.append(f'| {variant} | {best.model} | {100*d.strict_accuracy:.2f}% | {100*d.half_credit_accuracy:.2f}% | {100*d.tie_rate:.2f}% |')
lines+=['','Custom ML-only direction from individual predictions is 52.88%; custom ML+AD4 is 56.89%. A model selected for RMSE need not have the best pair-direction score.','','## Uncertainty and limitations','']
for v in intervals:lines.append(f"- {v['variant']}, {v['model']}: RMSE difference (LazyPredict minus custom) {v['RMSE_delta']:+.4f}; paired family-bootstrap 95% interval [{v['conditional_CI_low']:+.4f}, {v['conditional_CI_high']:+.4f}].")
lines+=['','These intervals are conditional on the selected model and do **not** correct for trying many algorithms. Reused benchmark folds provide exploratory evidence, not independent confirmation of superiority. Nested validation or an untouched external set is needed before claiming a general improvement.','','The original fingerprint-preparation discrepancy and mixed-endpoint label provenance limitations remain. This run preserves the original cached inputs for comparability. Direct signed-gap regression and LazyClassifier cliff classification were not run.','','## Files','','- `leaderboard.csv`, `comparison_with_custom.csv`: complete scores and deltas.','- `pair_direction_summary.csv`: derived pair-ranking scores.','- `best_vs_custom_family_bootstrap.csv`: conditional uncertainty estimates.','- `prediction_validation.json`: ID, label, fold and finite-prediction checks.','- `manifest_*.json`: inputs, hashes, versions and settings.','- `runs/`: fold predictions, native LazyPredict tables, parameters and logs.','- `regression_comparison.png`: main comparison figure.','','Reference: [LazyPredict](https://github.com/shankarpandala/lazypredict).']
(H/'RESULTS.md').write_text('\n'.join(lines)+'\n')
print('\n'.join(lines[:10]))
