import csv, json, sys
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Patch

rows = list(csv.DictReader(open(sys.argv[1])))
st = json.load(open(sys.argv[2]))
OUT = sys.argv[3]

y = np.array([float(r["y_true"]) for r in rows])
p = np.array([float(r["y_pred"]) for r in rows])
act = np.array([r["activity_type"] for r in rows])
nsc = np.array([int(r["n_stereocenters"]) for r in rows])

COL = {"IC50": "#4477AA", "Kd": "#EE6677", "EC50": "#228833", "Ki": "#AA3377"}
plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 13})
fig, ax = plt.subplots(figsize=(8.9, 8.3), dpi=425)

lo, hi = 3.45, 10.25
ax.fill_between([lo, hi], [lo - 0.5, hi - 0.5], [lo + 0.5, hi + 0.5],
                color="0.85", alpha=.55, zorder=1, lw=0)
ax.plot([lo, hi], [lo, hi], "-", color="black", lw=2.0, zorder=4)
m, b = np.polyfit(y, p, 1)
ax.plot([lo, hi], [m * lo + b, m * hi + b], "--", color="red", lw=2.0, zorder=5)

for a in ["IC50", "Kd", "EC50", "Ki"]:
    for mk, sel in (("o", nsc <= 1), ("s", nsc >= 2)):
        q = (act == a) & sel
        if q.sum():
            ax.scatter(y[q], p[q], c=COL[a], marker=mk, s=26, alpha=.78,
                       linewidths=0, zorder=3)

ax.set_xlim(lo, hi); ax.set_ylim(lo, hi)
ax.set_xticks(range(4, 11)); ax.set_yticks(range(4, 11))
ax.set_xlabel("Observed pActivity  [−log₁₀(M)]", fontsize=15, labelpad=8)
ax.set_ylabel("Predicted pActivity  [−log₁₀(M)]", fontsize=15, labelpad=8)
ax.grid(True, color="0.88", lw=.8, zorder=0)
ax.set_axisbelow(True)
for s in ax.spines.values():
    s.set_linewidth(1.1)
ax.tick_params(labelsize=14, length=5, width=1.1)

TITLE = ("Out-of-Fold Predictions: Formulation A (LGB)\n"
         f"GroupKFold-5 × 3 seeds [42, 17, 91]  |  1010 pairs  |  {st['n']:,} compounds")

txt = (f"n = {st['n']:,} compounds\n"
       f"Spearman ρ = {st['Spearman']:.3f}\n"
       f"Pearson  r  = {st['Pearson']:.3f}\n"
       f"RMSE = {st['RMSE']:.3f} log units\n"
       f"MAE  = {st['MAE']:.3f}\n"
       f"R²     = {st['R2']:.3f}")
ax.text(.028, .972, txt, transform=ax.transAxes, va="top", ha="left", fontsize=14,
        family="DejaVu Sans", zorder=6,
        bbox=dict(boxstyle="round,pad=0.45", fc="white", ec="black", lw=1.2))

h1 = [Patch(fc=COL[a], ec="none", label=a) for a in ["IC50", "Kd", "EC50", "Ki"]]
h1.append(Line2D([], [], marker="o", ls="none", color="black", ms=9, label="Enantiomer (1 SC)"))
h2 = [Line2D([], [], marker="s", ls="none", color="black", ms=9, label="Diastereomer (≥2 SC)"),
      Patch(fc="0.85", ec="none", label="±0.5 noise ceiling"),
      Line2D([], [], color="black", lw=2.0, label="Identity"),
      Line2D([], [], color="red", lw=2.0, ls="--", label="OLS fit")]
lg = ax.legend(handles=h1 + h2, loc="lower right", ncol=2, fontsize=11.8,
               frameon=True, borderpad=.7, labelspacing=.55, handletextpad=.7,
               columnspacing=1.6, framealpha=1)
lg.get_frame().set_edgecolor("black"); lg.get_frame().set_linewidth(1.1)
lg.set_zorder(7)

fig.tight_layout(rect=[0, 0, 1, 0.935])
fig.suptitle(TITLE, fontsize=15.2, fontweight="bold", y=0.988, va="top")
fig.savefig(OUT, dpi=425, facecolor="white")
print("wrote", OUT, st)
