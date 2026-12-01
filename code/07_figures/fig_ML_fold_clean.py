#!/usr/bin/env python3
import numpy as np, pandas as pd
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy import stats
from sklearn.metrics import cohen_kappa_score

P   = "/Users/saisaran/Desktop/M.tech_desc_fp/ML_model/figures/performance/"
CSV = P + "tables/pair_delta_from_FormA_OOF.csv"
OUT = P + "fig_ML_fold_clean"
XMAX, YMAX = 4.5, 0.6

plt.rcParams.update({"font.size": 11, "axes.spines.top": False, "axes.spines.right": False,
                     "axes.titleweight": "bold", "axes.titlesize": 12, "axes.labelsize": 11})

p = pd.read_csv(CSV).dropna(subset=["true_log10_fold", "pred_log10_fold"]).copy()
x, y = p.true_log10_fold.values, p.pred_log10_fold.values
n = len(p)

edges  = [0, np.log10(2), np.log10(5), 1.0, np.log10(50), np.inf]
names  = ["Equipotent", "Mild", "Moderate", "Strong", "Extreme"]
ranges = ["<2×", "2–5×", "5–10×", "10–50×", "≥50×"]
colors = ["#9e9e9e", "#26c6da", "#ecb62c", "#43a047", "#e53935"]
ce = pd.cut(x, edges, labels=False, right=False).astype(int)          # experimental class 0..4
sizes = np.bincount(ce, minlength=5)

# rank-matched ML classes (same class proportions as experiment)
cum = np.cumsum(sizes) / n
bound = np.round(cum[:-1] * n)
rk = pd.Series(y).rank(method="average").values
cp = (rk[:, None] > bound[None, :]).sum(1)

cm = np.zeros((5, 5), int)
for i, j in zip(ce, cp): cm[i, j] += 1
agree  = np.trace(cm) / n
chance = float(((sizes / n) ** 2).sum())
kappa  = cohen_kappa_score(ce, cp, weights="linear")
rho = stats.spearmanr(x, y).statistic; r = stats.pearsonr(x, y)[0]
kw  = stats.kruskal(*[y[ce == k] for k in range(5) if sizes[k] > 0]).pvalue
print(f"n={n} sizes={sizes.tolist()} rho={rho:.3f} r={r:.3f} KW p={kw:.2g} "
      f"agree={agree:.1%} chance={chance:.1%} kappa={kappa:.3f}")

fig, ax = plt.subplots(1, 3, figsize=(18, 5.8), constrained_layout=True,
                       gridspec_kw={"width_ratios": [1.25, 1, 0.9]})

# ---------------- A: scatter, coloured by experimental class
a = ax[0]
for k in range(5):
    m = ce == k
    a.scatter(x[m], y[m], s=26, alpha=0.6, color=colors[k], edgecolor="white", linewidth=0.3, zorder=2)
for k in range(5):
    m = ce == k
    if m.any():
        a.plot(np.median(x[m]), np.median(y[m]), "D", ms=11, mfc=colors[k], mec="k", mew=1.4, zorder=5)
for t, lab in zip(edges[1:-1], ranges[1:]):
    a.axvline(t, color="0.55", ls=":", lw=0.9, zorder=1)
    a.text(t + 0.03, YMAX * 0.985, lab, rotation=90, va="top", ha="left", fontsize=9, color="0.35")
a.set_xlim(0, XMAX); a.set_ylim(0, YMAX)
a.set_xlabel("Experimental fold difference  [log10(fold) = |pAct$_A$ − pAct$_B$|]")
a.set_ylabel("ML predicted fold difference  [log10 units]")
a.set_title("A  Predicted vs experimental fold\n(colour = experimental class, ◆ = class median)")
n_out = int((y > YMAX).sum())
a.text(0.98, 0.97, f"n = {n:,} pairs\nSpearman ρ = {rho:.3f}\nPearson r = {r:.3f}"
       + (f"\n{n_out} pairs above y-limit" if n_out else ""),
       transform=a.transAxes, ha="right", va="top", fontsize=10,
       bbox=dict(boxstyle="round,pad=0.4", fc="white", ec="0.6"))
a.grid(alpha=0.25)

# ---------------- B: ML predicted fold per experimental class
b = ax[1]
rng = np.random.default_rng(0)
for k in range(5):
    v = y[ce == k]
    if len(v) == 0: continue
    b.scatter(k + rng.uniform(-0.28, 0.28, len(v)), np.clip(v, 0, YMAX), s=8, alpha=0.25, color=colors[k], zorder=1)
    bp = b.boxplot(v, positions=[k], widths=0.5, patch_artist=True, showfliers=False, zorder=3)
    bp["boxes"][0].set(facecolor=colors[k], alpha=0.85, edgecolor="k")
    for key in ("whiskers", "caps"): [w.set_color("k") for w in bp[key]]
    bp["medians"][0].set_color("k"); bp["medians"][0].set_linewidth(2)
b.axhline(np.median(y), color="k", ls="--", lw=1, label=f"overall median = {np.median(y):.3f}")
b.set_xticks(range(5))
b.set_xticklabels([f"{nm}\n{rg}\nn={s}" for nm, rg, s in zip(names, ranges, sizes)], fontsize=9.5)
b.set_xlim(-0.6, 4.6); b.set_ylim(0, YMAX)
b.set_xlabel("Experimental stereoselectivity class")
b.set_ylabel("ML predicted fold difference  [log10 units]")
b.set_title("B  Does predicted fold rise with true selectivity?\n"
            f"(Kruskal–Wallis p = {kw:.2g})")
b.legend(loc="upper left", fontsize=9, frameon=False)
b.grid(alpha=0.25, axis="y")

# ---------------- C: rank-matched confusion matrix
c = ax[2]
rs = cm.sum(1, keepdims=True); norm = np.divide(cm, rs, out=np.zeros(cm.shape), where=rs > 0)
im = c.imshow(norm, cmap="Blues", vmin=0, vmax=max(0.6, norm.max()))
for i in range(5):
    for j in range(5):
        c.text(j, i, f"{cm[i, j]}\n{norm[i, j]:.0%}", ha="center", va="center", fontsize=10,
               color="white" if norm[i, j] > 0.4 else "black")
for axis_lbls in (c.set_xticks, c.set_yticks): axis_lbls(range(5))
c.set_xticklabels([f"{nm}\n{rg}" for nm, rg in zip(names, ranges)], fontsize=9)
c.set_yticklabels([f"{nm}\n{rg}" for nm, rg in zip(names, ranges)], fontsize=9)
for lbl, col in zip(c.get_xticklabels(), colors): lbl.set_bbox(dict(fc=col, alpha=0.35, ec="none", pad=3))
for lbl, col in zip(c.get_yticklabels(), colors): lbl.set_bbox(dict(fc=col, alpha=0.35, ec="none", pad=3))
c.set_xlabel("ML class (rank-matched to experimental class sizes)")
c.set_ylabel("Experimental class")
c.set_title(f"C  Class agreement\nexact {agree:.0%} (chance {chance:.0%}) | weighted κ {kappa:.2f}")
for s in c.spines.values(): s.set_visible(False)
c.tick_params(length=0)

fig.suptitle("Experimental vs ML-predicted fold difference between stereoisomers "
             "(Form A, GroupKFold-5 out-of-fold)", fontsize=13.5, fontweight="bold")
fig.savefig(OUT + ".png", dpi=300); fig.savefig(OUT + ".pdf")
print("saved", OUT + ".png/.pdf")
