import csv, sys
import numpy as np, matplotlib
matplotlib.use("Agg"); import matplotlib.pyplot as plt
from scipy import stats
OOF, DOCK, OUT = sys.argv[1], sys.argv[2], sys.argv[3]
oof=list(csv.DictReader(open(OOF)))
ml=(np.array([float(r["y_true"]) for r in oof]), np.array([float(r["y_pred"]) for r in oof]))
keep={r["compound_id"] for r in oof}
dock=[r for r in csv.DictReader(open(DOCK)) if r["compound_id"] in keep]
def col(c):
    xs,ys=[],[]
    for r in dock:
        try: a,b=float(r["exp_pIC50"]), float(r[c])
        except: continue
        if np.isfinite(a) and np.isfinite(b): xs.append(a); ys.append(b)
    return np.array(xs), np.array(ys)
panels=[("(a) ML Model (LGB Form A)", ml),
        ("(b) GNINA", col("GNINA_converted_pIC50")),
        ("(c) AutoDock Vina", col("Vina_converted_pIC50")),
        ("(d) AutoDock 4 (AD4)", col("AD4_converted_pIC50"))]
plt.rcParams.update({"font.family":"DejaVu Serif","font.size":12})
fig,axes=plt.subplots(2,2,figsize=(8.9,8.8),dpi=425,sharex=True,sharey=True)
lo,hi=3.8,10.6
for ax,(title,(x,y)) in zip(axes.ravel(),panels):
    ax.plot([lo,hi],[lo,hi],"--",color="black",lw=1.4,zorder=2)
    ax.scatter(x,y,s=13,facecolors="none",edgecolors="#4B6FDA",linewidths=.8,alpha=.72,zorder=3)
    edges=np.arange(np.floor(x.min()*10)/10, x.max()+.1, .1)
    bx,by=[],[]
    idx=np.digitize(x,edges)
    for b in range(1,len(edges)+1):
        m=idx==b
        if m.sum()>=3: bx.append(x[m].mean()); by.append(y[m].mean())
    ax.plot(bx,by,"-o",color="#CC0000",lw=1.7,ms=2.6,zorder=4)
    ax.text(.035,.965,title,transform=ax.transAxes,va="top",ha="left",
            fontsize=12.5,fontweight="bold")
    s=(f"n = {len(x)}\nr = {stats.pearsonr(x,y)[0]:.3f}\n"
       f"ρ = {stats.spearmanr(x,y).statistic:.3f}\n"
       f"RMSE = {np.sqrt(((x-y)**2).mean()):.3f}")
    ax.text(.965,.035,s,transform=ax.transAxes,va="bottom",ha="right",fontsize=10.5,
            bbox=dict(boxstyle="square,pad=0.42",fc="white",ec="black",lw=.9),zorder=5)
    ax.set_xlim(lo,hi); ax.set_ylim(lo,hi)
    ax.set_xticks(range(4,11)); ax.set_yticks(range(4,11))
    ax.tick_params(labelsize=11,direction="in",top=True,right=True,length=4)
    ax.minorticks_on(); ax.tick_params(which="minor",direction="in",top=True,right=True,length=2)
for ax in axes[1]: ax.set_xlabel("Experimental pIC$_{50}$  [−log$_{10}$(M)]",fontsize=12.5,labelpad=6)
for ax in axes[:,0]: ax.set_ylabel("Predicted pIC$_{50}$  [−log$_{10}$(M)]",fontsize=12.5,labelpad=6)
fig.subplots_adjust(wspace=.04,hspace=.04,left=.095,right=.985,top=.985,bottom=.075)
fig.savefig(OUT,dpi=425,facecolor="white")
for t,(x,y) in panels:
    print(t,len(x),round(float(stats.spearmanr(x,y).statistic),4),round(float(stats.pearsonr(x,y)[0]),4),round(float(np.sqrt(((x-y)**2).mean())),4))
