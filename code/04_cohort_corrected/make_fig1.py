import csv, collections, sys
import numpy as np, matplotlib
matplotlib.use("Agg"); import matplotlib.pyplot as plt
rows=list(csv.DictReader(open(sys.argv[1])))
fam=collections.Counter(r["family_id"] for r in rows)
sz=collections.Counter(fam.values())
ks=sorted(sz)
nf=[sz[k] for k in ks]; nc=[sz[k]*k for k in ks]
plt.rcParams.update({"font.family":"DejaVu Sans","font.size":11})
fig,ax=plt.subplots(figsize=(7.0,5.1),dpi=425)
cols=["#4472C4","#ED7D31","#70AD47","#808080"]
bars=ax.bar(range(len(ks)),nf,color=[cols[i%4] for i in range(len(ks))],width=.62,zorder=3)
for i,(b,f,c) in enumerate(zip(bars,nf,nc)):
    ax.text(b.get_x()+b.get_width()/2, b.get_height()+22,
            f"{f:,} families\n{c:,} cpds", ha="center", va="bottom",
            fontsize=10.2, fontweight="bold", linespacing=1.35)
ax.set_xticks(range(len(ks))); ax.set_xticklabels([str(k) for k in ks], fontsize=11)
ax.set_xlabel("Tested stereoisomers per scaffold family (k)", fontsize=11.5, labelpad=7)
ax.set_ylabel("Number of scaffold families", fontsize=11.5, labelpad=7)
ax.set_title("RORγ: Stereoisomer coverage per scaffold family\n"
             f"({len(fam):,} families · 1,010 pairs · {len(rows):,} compounds)",
             fontsize=11.8, pad=11)
ax.set_ylim(0, max(nf)*1.26)
ax.grid(axis="y", color="0.88", lw=.8, zorder=0); ax.set_axisbelow(True)
for s in ("top","right"): ax.spines[s].set_visible(False)
fig.tight_layout(); fig.savefig(sys.argv[2], dpi=425, facecolor="white")
print("fig1", dict(zip(ks,nf)), len(fam), len(rows))
