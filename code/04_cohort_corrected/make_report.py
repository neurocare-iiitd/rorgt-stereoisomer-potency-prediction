"""Create scientific figures and a reproducible professor discussion report."""
from pathlib import Path
import os,json
P=Path(__file__).resolve().parent
os.environ.setdefault('MPLCONFIGDIR',str(P/'mpl_cache'))
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from sklearn.metrics import roc_curve,precision_recall_curve
from scipy.stats import pearsonr,spearmanr

M=json.loads((P/'manifest.json').read_text())
S=pd.read_csv(P/'metrics_repeat_summary.csv').set_index(['form','variant'])
CI=pd.read_csv(P/'direction_family_bootstrap.csv').set_index(['form','variant'])
STRICT=pd.read_csv(P/'strict_direction_family_bootstrap.csv').set_index(['form','variant'])
OOF=pd.read_csv(P/'oof_mean_predictions.csv')
SG=pd.read_csv(P/'direction_subgroups.csv')
C=pd.read_csv(P/'compounds_used.csv')
PA=pd.read_csv(P/'pairs_used.csv')
V=M['variants']
N={'Dock_AD4':'AD4 only','Dock_Vina':'Vina only','Dock_Consensus':'Consensus only','ML_F1':'ML only (F1)',
   'Hybrid_AD4':'ML + AD4','Hybrid_Vina':'ML + Vina','Hybrid_Both':'ML + AD4 + Vina',
   'Raw_AD4':'Raw AD4 direction','Raw_Vina':'Raw Vina direction','Raw_Consensus':'Raw consensus direction'}
COL=dict(zip(V,['#8495a7','#6a8190','#a4aab4','#2563a6','#df852b','#168b80','#9b4e92']))
plt.rcParams.update({'font.family':'DejaVu Sans','font.size':10,'axes.spines.top':False,'axes.spines.right':False,
                     'axes.titlesize':12,'axes.labelsize':10,'figure.facecolor':'white','savefig.facecolor':'white'})

def save(fig,name):
    fig.savefig(P/(name+'.png'),dpi=200,bbox_inches='tight')
    fig.savefig(P/(name+'.svg'),bbox_inches='tight')
    plt.close(fig)

def value(form,variant,metric):return S.loc[(form,variant),metric+'_mean']

# Overview: primary metric is mean of per-repeat pooled OOF metrics.
fig,ax=plt.subplots(1,3,figsize=(16,5.4),layout='constrained')
y=np.arange(len(V))
for axis,form,metric,title in [(ax[0],'A','RMSE','A: individual activity error'),(ax[2],'C_10','AUROC','C: detect ≥10-fold selectivity')]:
    vals=[value(form,v,metric) for v in V]
    axis.barh(y,vals,color=[COL[v] for v in V],height=.66)
    axis.set_yticks(y,[N[v] for v in V] if axis==ax[0] else [])
    axis.invert_yaxis();axis.set_title(title);axis.set_xlabel('RMSE (log units); lower is better' if form=='A' else 'AUROC; higher is better')
    axis.set_xlim(0,1.14 if form=='A' else 1.0)
    for i,val in enumerate(vals):axis.text(val+.012,i,f'{val:.3f}',va='center',fontsize=9)
b=CI.loc['B'].loc[V]
ax[1].errorbar(b.sign_accuracy_repeat_mean*100,y,
               xerr=np.vstack([(b.sign_accuracy_repeat_mean-b.ci95_low)*100,(b.ci95_high-b.sign_accuracy_repeat_mean)*100]),
               fmt='o',color='#263547',capsize=3)
ax[1].set_yticks(y,[]);ax[1].invert_yaxis();ax[1].axvline(50,color='#b7413e',ls='--')
ax[1].set_xlim(min(40,b.ci95_low.min()*100-3),max(65,b.ci95_high.max()*100+5))
ax[1].set_xlabel('Correct direction (%); 95% family bootstrap CI');ax[1].set_title('B: identify the stronger isomer')
fig.suptitle(f'ROR-γ matched benchmark | {len(C):,} compounds, {len(PA):,} pairs | GroupKFold 5 × 3 seeds',fontsize=15)
save(fig,'01_benchmark_overview')

fig,ax=plt.subplots(1,2,figsize=(14.5,6),layout='constrained')
for form,offset,label,marker,color in [('B',-.13,'Direct signed-pair model','o','#2563a6'),('B_from_A',.13,'Difference of individual predictions','s','#df852b')]:
    b=CI.loc[form].loc[V]
    ax[0].errorbar(b.sign_accuracy_repeat_mean*100,y+offset,
                  xerr=np.vstack([(b.sign_accuracy_repeat_mean-b.ci95_low)*100,(b.ci95_high-b.sign_accuracy_repeat_mean)*100]),
                  fmt=marker,color=color,capsize=2,label=label,markersize=5)
ax[0].set_yticks(y,[N[v] for v in V]);ax[0].invert_yaxis();ax[0].axvline(50,color='#b7413e',ls='--',label='50% chance')
ax[0].set_xlabel('Direction accuracy (%)');ax[0].set_title('Direct pair prediction versus individual predictions')
ax[0].legend(fontsize=8,loc='upper left',bbox_to_anchor=(0,-.13))
hybrids=V[-3:];b=CI.loc['B'].loc[hybrids]
ax[1].errorbar(b.difference_vs_ML*100,np.arange(3),
              xerr=np.vstack([(b.difference_vs_ML-b.difference_ci95_low)*100,(b.difference_ci95_high-b.difference_vs_ML)*100]),
              fmt='o',color='#168b80',capsize=4)
ax[1].set_yticks(np.arange(3),[N[v] for v in hybrids]);ax[1].invert_yaxis();ax[1].axvline(0,color='#b7413e',ls='--')
ax[1].set_xlabel('Improvement over ML only (percentage points)');ax[1].set_title('Paired comparison on the same held-out pairs')
fig.suptitle(f'Formulation B | {(PA.y_delta.abs()>1e-8).sum()} non-tied pairs | 10,000 family bootstrap resamples',fontsize=14)
save(fig,'02_direction_confidence')

fig,ax=plt.subplots(2,2,figsize=(11,10),layout='constrained')
for axis,variant in zip(ax.flat,['Dock_AD4','ML_F1','Hybrid_AD4','Hybrid_Both']):
    g=OOF[OOF.form.eq('A')&OOF.variant.eq(variant)]
    axis.scatter(g.y_true,g.y_pred,s=11,alpha=.3,color=COL[variant],rasterized=True)
    lo,hi=4,11
    axis.plot([lo,hi],[lo,hi],'k--',lw=1);axis.set_xlim(lo,hi);axis.set_ylim(lo,hi)
    axis.set_xlabel('Experimental pActivity');axis.set_ylabel('Predicted pActivity')
    axis.set_title(N[variant]);axis.text(.04,.95,f'OOF repeat-mean RMSE = {value("A",variant,"RMSE"):.3f}\nR² = {value("A",variant,"R2"):.3f}',transform=axis.transAxes,va='top',bbox={'facecolor':'white','alpha':.9,'edgecolor':'none'})
fig.suptitle('Individual prediction agreement | dots average three held-out predictions',fontsize=14)
save(fig,'03_individual_activity')

fig,ax=plt.subplots(2,2,figsize=(12,10),layout='constrained')
for row,form in enumerate(['C_2','C_10']):
    for variant in V:
        g=OOF[OOF.form.eq(form)&OOF.variant.eq(variant)]
        fpr,tpr,_=roc_curve(g.y_true,g.y_pred);precision,recall,_=precision_recall_curve(g.y_true,g.y_pred)
        ax[row,0].plot(fpr,tpr,color=COL[variant],label=N[variant],lw=1.6)
        ax[row,1].plot(recall,precision,color=COL[variant],lw=1.6)
    ax[row,0].plot([0,1],[0,1],'k--',lw=1)
    ax[row,1].axhline(g.y_true.mean(),color='black',ls='--',lw=1)
    for col in [0,1]:
        ax[row,col].set_xlim(0,1);ax[row,col].set_ylim(0,1.03)
    ax[row,0].set(title=f'≥{form.split("_")[1]}-fold selectivity: ROC',xlabel='False-positive rate',ylabel='True-positive rate')
    ax[row,1].set(title=f'≥{form.split("_")[1]}-fold selectivity: precision–recall',xlabel='Recall',ylabel='Precision')
ax[0,0].legend(fontsize=8,loc='lower right')
fig.suptitle('Selectivity cliffs | curves use OOF predictions averaged over the three repeats',fontsize=14)
save(fig,'04_selectivity_cliffs')

fig,ax=plt.subplots(1,2,figsize=(13,5.5),layout='constrained')
groups=['all','gap_at_least_2fold','gap_at_least_10fold','strict_metadata_subset']
labels=['All non-ties','Gap ≥2-fold','Gap ≥10-fold','Metadata-concordant']
for variant in ['ML_F1','Hybrid_AD4','Hybrid_Vina','Hybrid_Both']:
    g=SG[SG.form.eq('B')&SG.variant.eq(variant)].set_index('subgroup')
    vals=[g.loc[k,'sign_accuracy']*100 for k in groups]
    ax[0].plot(range(4),vals,'o-',label=N[variant],color=COL[variant])
ax[0].set_xticks(range(4),labels,rotation=15,ha='right');ax[0].axhline(50,color='gray',ls='--')
ax[0].set_ylabel('Direction accuracy (%)');ax[0].set_title('Prespecified subsets; same trained models');ax[0].legend(fontsize=8)
g=OOF[OOF.form.eq('B')&OOF.variant.eq('Hybrid_Both')]
correct=np.sign(g.y_true)==np.sign(g.y_pred)
ax[1].scatter(g.y_true,g.y_pred,s=16,c=np.where(correct,'#168b80','#be635c'),alpha=.45)
ax[1].axhline(0,color='gray',lw=1);ax[1].axvline(0,color='gray',lw=1)
ax[1].set_xlabel('Experimental pActivity(A) − pActivity(B)');ax[1].set_ylabel('Predicted difference')
ax[1].set_title('ML + both engines: direction and magnitude')
fig.suptitle('Formulation B diagnostics | subset results are exploratory, not separate validation',fontsize=14)
save(fig,'05_direction_diagnostics')

fig,ax=plt.subplots(1,2,figsize=(12,5),layout='constrained')
raw=[]
for axis,col,name in zip(ax,['ad4_score','vina_score'],['AD4','Vina']):
    r=pearsonr(C.pact,C[col]).statistic;rho=spearmanr(C.pact,C[col]).statistic
    raw.append({'engine':name,'n':len(C),'Pearson_r':r,'Spearman_rho':rho,'Pearson_r_squared':r*r})
    axis.scatter(C.pact,C[col],s=12,alpha=.32,color='#4184aa')
    z=np.polyfit(C.pact,C[col],1);x=np.array([C.pact.min(),C.pact.max()]);axis.plot(x,np.polyval(z,x),'k--')
    axis.text(.03,.97,f'n = {len(C)}\nr = {r:.3f}\nρ = {rho:.3f}\nr² = {r*r:.3f}',transform=axis.transAxes,va='top',bbox={'facecolor':'white','edgecolor':'none','alpha':.9})
    axis.set(title=name,xlabel='Experimental pActivity',ylabel='Docking score (kcal/mol)')
fig.suptitle('Raw docking association on the matched concentration-endpoint cohort',fontsize=14)
save(fig,'06_raw_docking_association')
pd.DataFrame(raw).to_csv(P/'raw_docking_correlations.csv',index=False)

def table(headers,rows):
    return '| '+' | '.join(headers)+' |\n| '+' | '.join(['---']*len(headers))+' |\n'+'\n'.join('| '+' | '.join(map(str,r))+' |' for r in rows)+'\n'

def fmt(x):return f'{x:.3f}'
def pct(x):return f'{100*x:.1f}%'
bestB=max(V[-3:],key=lambda v:value('B',v,'sign_accuracy'))
bestA=min(V,key=lambda v:value('A',v,'RMSE'))
bestC=max(V,key=lambda v:value('C_10',v,'AUROC'))
bb=CI.loc[('B',bestB)]
verdict=('exceeds 50% even under the conservative three-hybrid interval' if bb.hybrid_familywise_ci_low>.5 else
         'has a nominal 95% interval above 50%, but not the conservative interval accounting for three hybrids' if bb.ci95_low>.5 else
         'does not establish accuracy above 50%; its 95% interval includes or falls below chance')
rows=[]
for v in V:
    ci=CI.loc[('B',v)]
    rows.append([N[v],fmt(value('A',v,'RMSE')),fmt(value('A',v,'R2')),pct(value('B',v,'sign_accuracy')),
                 f'{pct(ci.ci95_low)}–{pct(ci.ci95_high)}',fmt(value('C_10',v,'AUROC')),fmt(value('C_10',v,'AP'))])
report=f'''# ROR-γ: corrected docking, ML and hybrid benchmark

Run date: {M['created_utc']}. Target: CHEMBL1741186.

**Main finding:** the strongest direct hybrid for Formulation B by observed direction accuracy is **{N[bestB]}**, at **{pct(bb.sign_accuracy_repeat_mean)}**, with a family-bootstrap 95% interval of **{pct(bb.ci95_low)}–{pct(bb.ci95_high)}**. It {verdict}. The best observed Formulation A RMSE is **{N[bestA]} ({value('A',bestA,'RMSE'):.3f} log units)**. The best observed ≥10-fold Formulation C AUROC is **{N[bestC]} ({value('C_10',bestC,'AUROC'):.3f})**. These are different objectives; there is no single best method across them by definition.

The five requested categories produce seven feature variants because docking-only includes AD4, Vina and consensus. All seven were evaluated with the same matched cohorts and family folds. **420 model fits completed**: 7 variants × 4 outcomes (A, B, C≥2, C≥10) × 5 folds × 3 seeds. The additional B-from-A comparison reuses held-out A predictions.

## Primary results

Numbers below are means of three per-repeat pooled out-of-fold metrics. They are not training scores, and are not metrics from an ensemble fitted to the entire dataset. Fold-level results, repeat standard deviations and separate metrics for averaging the three OOF predictions are provided in the CSV files. **Direction scores award half credit to a predicted tie and exclude experimental ties.** This is the expected accuracy of random tie-breaking. Strict accuracy (predicted ties count as failures) is also reported below; this distinction matters for ML-only.

{table(['Method','A RMSE ↓','A R² ↑','B direction ↑','B 95% CI','C≥10 AUROC ↑','C≥10 AP ↑'],rows)}

![Matched benchmark overview](01_benchmark_overview.png)

**Figure 1.** Left: shorter bars mean smaller individual-activity errors. Middle: points show the proportion of correctly ordered isomer pairs and lines show uncertainty after resampling whole families. The red vertical line is 50%. Right: longer bars indicate better discrimination of ≥10-fold activity differences. A method can rank cliffs well while failing to identify which member is stronger.

## What was corrected before fitting

1. **Individual targets:** the historical pipeline assigned both family extreme activities to both compounds, then averaged them. That produces a shared family target, not a compound-specific label. This run uses each compound's supplied `pact` from the AD4/Vina files. Their labels agree for all 1,723 common compounds.
2. **Signed targets:** the previous `delta_pA` was built from family min/max concentrations and was not oriented to the two compound IDs. This run sets ΔpActivity = pActivity(A) − pActivity(B). Positive means A is experimentally stronger. The old 49.7% cannot be used as a scientifically comparable baseline.
3. **Cliff labels:** this run defines ≥2-fold and ≥10-fold selectivity from |ΔpActivity| ≥ log10(2) and ≥1, respectively. It does not reuse family-extrema cliff labels.
4. **Family isolation:** four achiral molecular graphs appeared under multiple family IDs. Entire overlapping families were united using molecular structure only, before any splitting. There are {M['group_correction']['corrected_families_all']} groups among the original 1,735 compounds after this correction, {M['counts']['families_A']} in A, and {M['counts']['families_pairs']} represented in the pair cohort. Closely related analogues with different connectivity can still cross folds; this is a stereochemical-family split, not a broad scaffold or prospective split.

Original input data, features and historical model outputs were preserved. An interrupted preliminary run using the original family IDs is retained in `preliminary_original_groups` for provenance and is **not** included in any headline metric.

## Data and confirmed label provenance

AD4 supplies 1,723 compounds and Vina 1,733. All AD4 compounds are present in Vina. A common cohort prevents a method from appearing better simply because it was evaluated on easier compounds. The retained A cohort has **{len(C)} compounds**. The pair cohort has **{len(PA)} pairs**, with **{M['counts']['positive_delta']} positive**, **{M['counts']['negative_delta']} negative**, and **{M['counts']['experimental_ties']} tied** activity differences. The direction denominator is therefore **{M['counts']['positive_delta']+M['counts']['negative_delta']}**, not all 1,010 pairs.

The compound audit excludes absent docking scores and descriptor metadata labelled Efficacy, %max, Activity or Delta Tm, since these are not established molar potency endpoints. Pair analysis also excludes mixed endpoint types, missing pair units and unsupported pair endpoints. Exact exclusions are in `compound_audit.csv` and `pair_audit.csv`. Exclusion uses available metadata; it does not prove the supplied `pact` values were derived from those endpoints.

**The user confirmed the label provenance:** the supplied values were derived from ChEMBL IC50, Kd, EC50 or Ki measurements using pActivity = −log10(M) = 9−log10(nM), with the median across replicates of each compound's dominant assay type. The user explicitly authorized these labels for this corrected benchmark. This confirms the intended target definition; the run already used exactly these labels.

There are {M['counts']['compound_label_disagreements']} retained labels that differ from 9−log10(the older descriptor-input mean activity). Median versus mean aggregation or endpoint selection can explain differences, so these are **not automatically errors**. Also, {M['counts']['pair_endpoint_metadata_disagreements']} retained pairs have different endpoint annotations between old pair and compound metadata. The merged docking tables do not include assay IDs or dominant-endpoint annotations; the inclusion filters use the available older metadata conservatively. Reproducing the label aggregation and endpoint annotations from assay-level records remains a publication-level provenance check. IC50, EC50, Ki and Kd concern the same target but are not interchangeable assay measurements or all direct binding affinities.

A metadata-concordant subset of {M['counts']['strict_metadata_pairs']} pairs is reported separately. This means both compounds' supplied labels match the older means and their endpoint metadata agree with the pair record. It is a sensitivity analysis using the same trained models, not an independently retrained or assay-matched validation set. The old R/S text annotation discrepancy is not used to assign activities: compound IDs and structural fingerprints determine the benchmark joins.

## Exactly how the models were compared

**Features.** F1 is the existing 8,192-bit concatenation of four chiral circular fingerprints: ECFP6, ECFP4, FCFP6 and FCFP4, each 2,048 bits. No global feature selection, imputation or scaling was fitted. Tree models use the existing binary features directly.

**Feature provenance check:** reconstructing ECFP from hydrogen-added canonical SMILES and FCFP from the original SMILES exactly reproduced 939 of 1,735 cached F1 rows; 796 differed. Sampled mismatches were in the ECFP blocks. This may reflect the original molecule preparation, hydrogen handling, stereochemistry assignment or fingerprint-generation details. The benchmark intentionally retains the supplied F1 block for the requested comparison. It does not claim that every cached fingerprint has been independently reproduced from its canonical SMILES. Resolve this preparation discrepancy before claiming a fully standardized stereochemical feature pipeline. It is distinct from train/test family leakage.

For A, each compound contributes its F1 vector, raw docking score(s), or both. Docking consensus is the mean of the two negative-energy z scores, with each mean and standard deviation learned from training compounds only.

For B, ML uses F1(A)−F1(B). Docking uses energy(B)−energy(A), so a positive value suggests A binds more strongly. Single-engine differences are divided by 1.364 as a fixed numerical scaling only; this is **not** an assumption that a docking score is an exact binding free energy. Every training pair is augmented with its reversal (−x, −y). Predictions are antisymmetrized: [f(x)−f(−x)]/2. Thus swapping the isomers changes only the prediction sign. For C, features use absolute differences and the target is unchanged when members are swapped. The two-engine hybrid appends both docking differences; it does not select extra engineered terms after inspecting test performance.

**Algorithms.** All A/B variants use LightGBM regression: 300 estimators, learning rate 0.05, 31 leaves. All C variants use XGBoost classification: 200 estimators, learning rate 0.05, depth 5, with the negative/positive class ratio calculated in the training fold. All C hard classifications use the fixed probability threshold 0.5. Docking-only rows in the main table are supervised models with docking features only. Separate raw energy-ordering rules below show what docking predicts without learning an activity mapping.

**Why this model?** LightGBM and XGBoost were retained as fixed reference algorithms from the existing pipeline to isolate the effect of adding docking. They learn nonlinear relationships and interactions in tabular features. This run does not establish that they beat every alternative algorithm on the corrected labels. The historical model-selection results used problematic targets. A new algorithm-selection study should use an inner family-grouped loop for tuning and a separate outer loop or external set for evaluation. See the [LightGBM model documentation](https://lightgbm.readthedocs.io/en/stable/pythonapi/lightgbm.LGBMRegressor.html).

**Splits.** GroupKFold uses five folds with shuffling and seeds 42, 17 and 91. One family-to-fold map per seed is shared across all variants and formulations. Held-out labels are never used to fit transforms, class weights or models. There is no early stopping against a held-out test fold and no test-based hyperparameter selection. The [GroupKFold documentation](https://scikit-learn.org/stable/modules/generated/sklearn.model_selection.GroupKFold.html) describes its non-overlapping group constraint.

## Formulation A: individual compound predictions

'''
arows=[[N[v]]+[fmt(value('A',v,k)) for k in ['RMSE','MAE','R2','Pearson','Spearman']] for v in V]
report+=table(['Method','RMSE','MAE','R²','Pearson r','Spearman ρ'],arows)
report+=f'''
The training-mean baseline has RMSE **{value('A','Mean_baseline','RMSE'):.3f}**. For the best observed model, 10^RMSE is approximately **{10**value('A',bestA,'RMSE'):.2f}**. This gives the scale of error as a multiplicative factor in concentration; it is not a guarantee that each prediction falls within that factor. The prior claim of a universal 0.50-log-unit noise ceiling is not demonstrated by these data.

![Individual predictions](03_individual_activity.png)

**Figure 3.** Each point is a compound. The dashed diagonal means perfect numerical agreement. Vertical distance from it is prediction error. A cloud compressed toward the center indicates weak prediction of extremes. Dots average the three held-out predictions for readability; text annotations retain the primary per-repeat metric convention. Do not compare these numerical errors directly with kcal/mol docking scores.

## Formulation B: has docking overcome chance-level ordering?

'''
brows=[]
for v in V:
    ci=CI.loc[('B',v)]
    brows.append([N[v],pct(value('B',v,'sign_accuracy')),pct(value('B',v,'balanced_sign_accuracy')),
                  fmt(value('B',v,'RMSE')),fmt(value('B',v,'Spearman')),
                  f'{ci.difference_vs_ML*100:+.2f}',f'{ci.difference_ci95_low*100:+.2f} to {ci.difference_ci95_high*100:+.2f}'])
report+=table(['Method','Direction','Balanced direction','Δ RMSE','Δ Spearman','Gain vs ML (pp)','Paired gain 95% CI (pp)'],brows)
report+='\n'+table(['Method','Strict direction accuracy','Prediction tie rate'],[[N[v],pct(value('B',v,'sign_accuracy_strict')),pct(value('B',v,'prediction_tie_rate'))] for v in V])
strict=STRICT.loc[('B','Hybrid_AD4')]
report+=f'\nML-only returns a tied direct-pair prediction on 22.6% of non-tied experimental pairs. Its primary 54.9% score includes half credit for those ties; its strict accuracy is 43.6%. ML + AD4 gives essentially no tied predictions and has strict accuracy 56.1% (95% family-bootstrap CI {pct(strict.ci95_low)}–{pct(strict.ci95_high)}). Its strict gain over ML-only is {strict.difference_vs_ML*100:.1f} percentage points (95% CI {strict.difference_ci95_low*100:.1f}–{strict.difference_ci95_high*100:.1f}). Thus docking helps the direct model make a directional decision more often. The primary tie-adjusted paired improvement remains uncertain; the strict improvement is strongly affected by how abstentions are scored.\n'
report+=f'''
**Chance is not the only reference.** The observed non-tied pair orientation is imbalanced: {M['counts']['positive_delta']}/{M['counts']['positive_delta']+M['counts']['negative_delta']} favor the first member. A training-fold majority-direction rule achieves **{pct(value('B','Majority_direction','sign_accuracy'))}**. Balanced direction accuracy gives equal importance to positive and negative true differences. Predicting zero has RMSE **{value('B','Zero_baseline','RMSE'):.3f}** and no directional information.

Experimental differences with absolute value ≤10⁻⁸ are excluded from direction scoring. A predicted tie receives half credit in the primary score, equivalent to a random tie-break; a stricter zero-credit score and the prediction tie rate are also exported. Ties remain in regression and cliff metrics.

'''
report+=table(['Untrained ordering rule','Direction accuracy'],[[N[v],pct(value('B',v,'sign_accuracy'))] for v in ['Raw_AD4','Raw_Vina','Raw_Consensus']])
report+=f'''
The best hybrid's conservative interval, accounting for three hybrid-vs-chance claims, is **{pct(bb.hybrid_familywise_ci_low)}–{pct(bb.hybrid_familywise_ci_high)}**. Calling a result a breakthrough requires evidence beyond a point estimate slightly over 50%. Improvement over the ML-only baseline is a separate paired comparison.

Confidence intervals use 10,000 bootstrap resamples of entire corrected families. For each pair, correctness is first averaged across the three OOF repeats; repeated predictions are not counted as three independent experiments. These intervals describe uncertainty conditional on the fitted OOF predictions. They do not retrain models in every bootstrap and do not replace prospective validation. The conservative intervals use Bonferroni-adjusted percentile levels for the three hybrid comparisons. The paired hybrid-minus-ML intervals are nominal exploratory 95% intervals.

![Direction confidence intervals](02_direction_confidence.png)

**Figure 2.** Left: blue points are direct signed-pair regressors; orange points subtract the two individual A predictions. Error bars crossing 50% do not establish better-than-chance ordering. Right: gains above zero favor adding docking to ML, but an interval spanning zero does not establish improvement over ML-only.

'''
report+=table(['Method','Direct B, half-credit ties','From A, half-credit ties','From A, strict accuracy','From A, prediction ties'],[[N[v],pct(value('B',v,'sign_accuracy')),pct(value('B_from_A',v,'sign_accuracy')),pct(value('B_from_A',v,'sign_accuracy_strict')),pct(value('B_from_A',v,'prediction_tie_rate'))] for v in V])
report+='\nSubtracting individual predictions gives ML-only 57.2% with half-credit ties, but 52.9% strictly correct, with 8.6% tied predictions. The corresponding ML + AD4 results are 57.2% and 56.9%, with only 0.5% ties. Therefore, identify the tie convention whenever saying which method has the highest direction accuracy. For numerical difference prediction, ML-only from A has the lowest observed RMSE among these routes (0.817 log units).\n'
report+='''
There is no mathematical rule that individual isomer predictions must fail. Their difference is explicitly tested here. Likewise, ligand-only chiral fingerprints are not fundamentally incapable of learning stereoselectivity. A weak result can arise from targets, data size, feature representation, model choice or assay heterogeneity; it is not proof of the handoff's proposed “direction paradox.” Subtracting two prediction errors does not generally give √2 times the single-compound RMSE because the errors can be correlated.

![Direction diagnostic subsets](05_direction_diagnostics.png)

**Figure 5.** Left: accuracy is recalculated on larger activity gaps and on metadata-concordant pairs, using unchanged fitted models. These are different denominators, so they cannot be treated as independent tests or chosen post hoc to advertise a winner. Right: upper-right and lower-left quadrants have the correct predicted direction. Distance from the diagonal would describe magnitude error; a correct sign alone does not imply a correct fold difference.

## Formulation C: selectivity-cliff detection

'''
for form in ['C_2','C_10']:
    report+=f'### Activity difference ≥{form.split("_")[1]}-fold\n\n'
    report+=table(['Method','AUROC','Average precision','MCC at 0.5','Balanced accuracy'],[[N[v]]+[fmt(value(form,v,k)) for k in ['AUROC','AP','MCC','balanced_accuracy']] for v in V])
    report+=f'Positive prevalence: **{pct(value(form,"ML_F1","prevalence"))}**. This is the constant-score average-precision reference.\n\n'
report+='''
![Cliff ROC and precision–recall curves](04_selectivity_cliffs.png)

**Figure 4.** ROC plots sensitivity against false-positive rate across thresholds. Precision–recall plots show how many predicted cliffs are real as more real cliffs are recovered. Dashed precision lines indicate prevalence. Curves use averaged OOF scores, while the main tables average metrics calculated separately in each repeat; slight differences are expected. AP is scikit-learn average precision, not a trapezoidal approximation to the precision–recall area. Class weighting changes probabilities, so the 0.5 results are fixed operating-point comparisons, not proof of probability calibration. See the [average precision definition](https://scikit-learn.org/stable/modules/generated/sklearn.metrics.average_precision_score.html).

## Raw docking: how this relates to the earlier scatter plot

![Raw docking association](06_raw_docking_association.png)

**Figure 6.** More active compounds have larger pActivity, while more favorable docking energies are more negative. Thus a useful docking trend is negative on these axes. The weak trend can coexist with a wide spread: the score does not uniquely identify experimental activity. This plot uses the matched 1,707-compound cohort, so it differs slightly from the original 1,723-compound AD4 plot.

'''
report+=table(['Engine','n','Pearson r','Spearman ρ','r²'],[[r['engine'],r['n'],fmt(r['Pearson_r']),fmt(r['Spearman_rho']),fmt(r['Pearson_r_squared'])] for r in raw])
report+='''
The earlier graph's R²≈0.03 is the squared correlation (equivalently the in-sample R² of a single-predictor straight-line fit with an intercept). It is **not** the same as held-out predictive R² in the benchmark. Docking-only predictive R² may be negative after fitting on training families and testing on different families. A negative value means worse squared error than predicting the evaluated set's mean; the separately reported training-mean baseline is the deployable reference.

## Questions to answer to your professor

**What is Pearson r?** It measures linear association. Values near +1 mean points follow an increasing straight-line relationship; near −1, a decreasing one; near 0, little linear association. Strong correlation does not guarantee numerically accurate predictions: a systematically shifted or rescaled prediction can still correlate perfectly. [SciPy Pearson documentation](https://docs.scipy.org/doc/scipy/reference/generated/scipy.stats.pearsonr.html).

**What is Spearman ρ?** It is a correlation of ranks. It asks whether the more active compounds are generally placed above less active compounds. It tolerates a nonlinear monotonic relationship. Whole-dataset ranking does not demonstrate correct ordering within every stereoisomer pair. [SciPy Spearman documentation](https://docs.scipy.org/doc/scipy/reference/generated/scipy.stats.spearmanr.html).

**What is predictive R²?** R² = 1 − Σ(y−ŷ)² / Σ(y−ȳ)². One means perfect predictions; zero matches predicting the evaluated labels' mean; negative means worse. It is generally not Pearson r squared for arbitrary held-out predictions. [Scikit-learn R² documentation](https://scikit-learn.org/stable/modules/generated/sklearn.metrics.r2_score.html).

**What is RMSE?** RMSE = sqrt(mean((y−ŷ)²)). It measures numerical error in the target's units and gives large errors extra influence. Here A and B use log10 activity units. One log unit corresponds to a tenfold concentration change. Lower RMSE is better only when evaluated against the same target on the same samples.

**Why GroupKFold?** Closely related stereoisomers would make random row splitting optimistic. Every member of a corrected family stays in one held-out fold. Family grouping is necessary here but does not guarantee generalization to unfamiliar broader scaffolds, new assay conditions or new targets.

**Why not just use docking?** Its raw activity association is weak in these supplied data. The supervised docking-only tests assess whether a trained mapping helps on unseen families. A mechanistically plausible score is not automatically a quantitatively reliable activity predictor.

**Does the same target make the comparison fair?** It helps establish scope, but comparability also requires matching compounds, endpoint definitions, assay conditions, units, data splits and preprocessing. IC50 or EC50 is not automatically an equilibrium binding affinity. The label provenance must be resolved before making a biological claim.

**What would count as success for the hybrid?** Predefined held-out improvement over both ML-only and docking-only on the same samples, supported by uncertainty estimates, with validated labels. Greater than 50% alone is insufficient if a majority rule performs similarly or a confidence interval crosses chance.

**What should be done next?** Reproduce the user-confirmed median aggregation from assay records, reconcile the older endpoint annotations, and resolve the cached-F1 preparation discrepancy. Validate docking preparation provenance. Then repeat a fixed protocol on an assay-consistent set, tune any alternative models inside training folds, and validate the chosen method on an external or prospective family set. Adding interaction fingerprints or poses could be a later experiment; these results test scalar docking scores only.

## Reproducing and auditing the run

- `manifest.json`: input paths and SHA-256 hashes, package versions, fixed hyperparameters, cohort counts and protocol.
- `label_provenance.json`: the user's subsequent confirmation of compound-level median activities; supersedes the manifest's pre-run unresolved-provenance note.
- `family_folds.csv` and `family_group_mapping.csv`: exact held-out assignments and group corrections.
- `compounds_used.csv`, `pairs_used.csv`: corrected targets and retained cohort.
- `compound_audit.csv`, `pair_audit.csv`: inclusion flags and metadata disagreements.
- `all_oof_predictions.csv`: every original held-out prediction for every repeat, including baselines and B-from-A.
- `metrics_fold_and_repeat.csv`, `metrics_repeat_summary.csv`: all metrics by fold and repeat, then mean/SD across repeats.
- `metrics_oof_ensemble.csv`: separately labelled metrics after averaging OOF predictions.
- `direction_family_bootstrap.csv`, `direction_subgroups.csv`: uncertainty and sensitivity results.
- `strict_direction_family_bootstrap.csv`: secondary uncertainty analysis counting predicted ties as failures.
- `validation.json`, `fingerprint_regeneration_audit.csv`: implementation invariants and feature/structure checks.

Run `run_benchmark.py --jobs 2` in the descriptor environment. Per-variant prediction files act as checkpoints; use a fresh output directory or archive all existing predictions before changing inputs or protocol. Run `audit_fingerprint_reconstruction.py`, `strict_direction_analysis.py` and `validate_benchmark.py` after fitting, then `make_report.py` to rebuild this report and figures. No final all-data deployment model was fitted: this deliverable evaluates the requested methods.
'''
(P/'Benchmark_Report.md').write_text(report)
summary=[]
for v in V:
    ci=CI.loc[('B',v)]
    summary.append({'method':N[v], 'A_RMSE':value('A',v,'RMSE'), 'A_R2':value('A',v,'R2'),
        'A_Spearman':value('A',v,'Spearman'), 'B_strict_sign_accuracy':value('B',v,'sign_accuracy_strict'),
        'B_half_credit_tie_accuracy':value('B',v,'sign_accuracy'), 'B_CI95_low':ci.ci95_low,'B_CI95_high':ci.ci95_high,
        'B_tie_rate':value('B',v,'prediction_tie_rate'),'B_RMSE':value('B',v,'RMSE'),
        'C2_AUROC':value('C_2',v,'AUROC'),'C10_AUROC':value('C_10',v,'AUROC'),
        'C10_AP':value('C_10',v,'AP'),'C10_MCC':value('C_10',v,'MCC')})
pd.DataFrame(summary).to_csv(P/'Comparison_Summary.csv',index=False)
a=OOF[OOF.form.eq('A') & OOF.variant.isin(V)].pivot(index='row_id',columns='variant',values='y_pred')
C[['compound_id','family_id','activity_type','pact']].merge(a,left_on='compound_id',right_index=True).to_csv(P/'Individual_Compound_Predictions.csv',index=False)
print('Created Benchmark_Report.md and six PNG/SVG figures')
