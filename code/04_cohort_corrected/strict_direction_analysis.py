"""Secondary direction metric: predicted ties receive zero credit."""
from pathlib import Path
import numpy as np
import pandas as pd
P=Path(__file__).resolve().parent
d=pd.read_csv(P/'all_oof_predictions.csv')
d=d[d.form.isin(['B','B_from_A']) & (d.y_true.abs()>1e-8)].copy()
d['correct']=((np.sign(d.y_true)==np.sign(d.y_pred)) & (d.y_pred.abs()>1e-8)).astype(float)
a=d.groupby(['form','variant','row_id','family_id'],as_index=False).correct.mean()
rng=np.random.default_rng(20261014)
out=[]
for form,g in a.groupby('form'):
    w=g.pivot(index=['row_id','family_id'],columns='variant',values='correct')
    fs=w.groupby('family_id').sum(); fn=w.groupby('family_id').size().to_numpy()
    weights=rng.multinomial(len(fs),np.full(len(fs),1/len(fs)),size=10000)
    draws=weights @ fs.to_numpy()/(weights @ fn)[:,None]
    base=list(w.columns).index('ML_F1');avg=w.mean()
    for j,v in enumerate(w.columns):
        lo,hi=np.quantile(draws[:,j],[.025,.975]);dl,dh=np.quantile(draws[:,j]-draws[:,base],[.025,.975])
        out.append({'form':form,'variant':v,'strict_sign_accuracy':avg[v],'ci95_low':lo,'ci95_high':hi,
                    'difference_vs_ML':avg[v]-avg['ML_F1'],'difference_ci95_low':dl,'difference_ci95_high':dh})
pd.DataFrame(out).to_csv(P/'strict_direction_family_bootstrap.csv',index=False)
print(pd.DataFrame(out).query("variant=='Hybrid_AD4'").to_string(index=False))
