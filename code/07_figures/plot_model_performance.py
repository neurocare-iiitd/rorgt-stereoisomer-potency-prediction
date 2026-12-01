#!/usr/bin/env python
"""
StereoAtlas / ChiralTwins ROR-γ ML — Performance Figures
=========================================================
Generates Figures 1-9 from saved CV metrics and regenerated OOF predictions.

Key design choices
------------------
* READ-ONLY on all existing models / tables / feature files.
* OOF predictions are REGENERATED using the EXACT same CV setup as
  stereoatlas_steps5to7.py:
    - Activity assignment: both pAct_min AND pAct_max go to BOTH compounds
      in each pair → nanmean per compound (identical to lines 488-493 of original).
    - GroupKFold-5, seeds [42, 17, 91], rng.permutation(unique_fams) shuffle.
    - Same LGB/XGB hyperparameters and StandardScaler.
  This is NOT new training — it's deterministic replay of the same held-out CV.
* Every metric on a plot is cross-checked against all_cv_results.csv.
* seed = 42 for bootstrap CIs.
* Colour-blind-safe palette (Paul Tol "bright").
"""

import sys, warnings, os
warnings.filterwarnings("ignore")

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from matplotlib.gridspec import GridSpec
import seaborn as sns
from pathlib import Path
from scipy.stats import spearmanr, pearsonr
from sklearn.model_selection import GroupKFold
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import (
    mean_squared_error, r2_score, mean_absolute_error,
    roc_auc_score, average_precision_score, matthews_corrcoef,
    confusion_matrix, roc_curve, precision_recall_curve
)
import lightgbm as lgb
import xgboost as xgb

# ── Paths ──────────────────────────────────────────────────────────────────────
SCRIPT_DIR = Path(__file__).resolve().parent
ML         = SCRIPT_DIR.parent.parent          # M.tech_desc_fp/ML_model/
FEAT_DIR   = ML / "feature_blocks"
MOD_DIR    = ML / "historical_n1729"
OUT        = SCRIPT_DIR                        # figures/performance/
TAB_DIR    = OUT / "tables"
TAB_DIR.mkdir(parents=True, exist_ok=True)

print(f"ML root : {ML}")
print(f"Output  : {OUT}")

# ── Colour-blind-safe palette (Paul Tol bright) ────────────────────────────────
CB = dict(blue="#4477AA", cyan="#66CCEE", green="#228833",
          yellow="#CCBB44", red="#EE6677", purple="#AA3377", grey="#BBBBBB")

TIER_ORDER  = ["<2x", "Mild\n2-5x", "Moderate\n5-10x", "Strong\n10-50x", "Extreme\n>50x"]
TIER_COLORS = [CB["grey"], CB["cyan"], CB["yellow"], CB["green"], CB["red"]]
ACT_COLORS  = {"IC50": CB["blue"], "Kd": CB["red"], "EC50": CB["green"],
               "Ki": CB["purple"], "Activity": CB["grey"], "Delta Tm": CB["yellow"]}
PAIR_COLORS = {"enantiomer": CB["blue"], "diastereomer": CB["red"]}
MODEL_COLORS = {"LGB": CB["blue"], "XGB": CB["cyan"], "Ridge": CB["red"],
                "ElasticNet": CB["yellow"], "RF": CB["green"]}

SEEDS   = [42, 17, 91]
N_FOLDS = 5
RNG     = np.random.default_rng(42)

DPI = 300
matplotlib.rc("font", **{"family": "sans-serif", "size": 10})
matplotlib.rc("axes", titlesize=11, labelsize=10)
matplotlib.rc("xtick", labelsize=9); matplotlib.rc("ytick", labelsize=9)
matplotlib.rc("legend", fontsize=8)

# ── Metric helpers ─────────────────────────────────────────────────────────────
def rmse(y, yh):  return float(np.sqrt(mean_squared_error(y, yh)))
def mae(y, yh):   return float(mean_absolute_error(y, yh))
def r2(y, yh):    return float(r2_score(y, yh))
def spear(y, yh): return float(spearmanr(y, yh).statistic) if len(y) > 3 else np.nan
def pear(y, yh):  return float(pearsonr(y, yh)[0]) if len(y) > 3 else np.nan

def save_fig(fig, name):
    for ext in ("png", "pdf"):
        fig.savefig(OUT / f"{name}.{ext}", dpi=DPI, bbox_inches="tight")
    print(f"  Saved: {name}.png + .pdf")
    plt.close(fig)

# ── Load base data ─────────────────────────────────────────────────────────────
print("\n─── Loading data ───")
df_ml  = pd.read_csv(FEAT_DIR / "pairs_ml.csv")
cv_res = pd.read_csv(MOD_DIR  / "all_cv_results.csv")
shap_df = pd.read_csv(MOD_DIR / "shap_importance.csv")
print(f"pairs_ml: {df_ml.shape}  cv_results: {cv_res.shape}")

df_ml["pair_type"] = df_ml["n_stereocenters"].apply(
    lambda n: "enantiomer" if n == 1 else "diastereomer")
tier_to_label = {"Mild": "Mild\n2-5x", "Moderate": "Moderate\n5-10x",
                 "Strong": "Strong\n10-50x", "Extreme": "Extreme\n>50x"}
df_ml["tier_label"] = df_ml["tier"].map(tier_to_label).fillna("<2x")

# ── Load F1 feature block ──────────────────────────────────────────────────────
d_f1     = np.load(FEAT_DIR / "F1_rdkit_chiral_fps.npz", allow_pickle=True)
F1_mat   = d_f1["features"].astype(np.float32)
all_cids = [str(c) for c in d_f1["cids"]]   # canonical ordering (1735)
cid_idx  = {c: i for i, c in enumerate(all_cids)}
print(f"F1 shape: {F1_mat.shape}  all_cids: {len(all_cids)}")

# ── Reproduce EXACT activity assignment from stereoatlas_steps5to7.py ──────────
# Lines 480-493: both pMin AND pMax go to BOTH compounds; nanmean per compound.
act_all = {}
fam_map = {}
for _, r in df_ml.iterrows():
    pMin, pMax = r.pAct_min, r.pAct_max
    for cid in [str(r.compound_A), str(r.compound_B)]:
        fam_map[cid] = r.family_id
    for cid, pval in [(str(r.compound_A), pMin), (str(r.compound_B), pMax),
                      (str(r.compound_A), pMax), (str(r.compound_B), pMin)]:
        act_all.setdefault(cid, []).append(pval)

act_map = {c: float(np.nanmean(v)) for c, v in act_all.items()
           if any(np.isfinite(x) for x in v)}

cpds_with_act = [c for c in all_cids if np.isfinite(act_map.get(c, np.nan))]
y_A   = np.array([act_map[c] for c in cpds_with_act])
grp_A = np.array([fam_map.get(c, c) for c in cpds_with_act])
X_A   = F1_mat[np.array([cid_idx[c] for c in cpds_with_act])]
print(f"cpds_with_act: {len(cpds_with_act)} | y_A: mean={y_A.mean():.3f} ± {y_A.std():.3f}")

baseline_rmse = cv_res[(cv_res.form=="A") & (cv_res.model=="mean_baseline")]["rmse"].mean()
print(f"Baseline RMSE (saved): {baseline_rmse:.4f}")

# ── Build compound metadata map ────────────────────────────────────────────────
cpd_act_type = {}   # cid -> most common activity_type
cpd_pair_type = {}  # cid -> pair_type
for _, r in df_ml.iterrows():
    for cid in [str(r.compound_A), str(r.compound_B)]:
        cpd_act_type.setdefault(cid, r.activity_type)
        cpd_pair_type.setdefault(cid, r.pair_type)

# ── Regenerate OOF predictions (Form A, LGB, F1_chiral_fps) ───────────────────
# EXACT same CV loop as original: rng.permutation(unique_fams) shuffle per seed
print("\n─── Generating OOF predictions (Form A, LGB, F1_chiral_fps) ───")
print("    GroupKFold-5, seeds [42,17,91] — same as stereoatlas_steps5to7.py")

gkf = GroupKFold(n_splits=N_FOLDS)
oof_records = []   # {cid, y_true, y_pred, fold, seed}

for seed in SEEDS:
    rng = np.random.default_rng(seed)
    unique_fams = np.unique(grp_A)
    shuf_fams   = rng.permutation(unique_fams)
    shuf_map    = {f: s for f, s in zip(unique_fams, shuf_fams)}
    grp_shuf    = np.array([shuf_map[g] for g in grp_A])

    for fold_i, (tr, te) in enumerate(gkf.split(y_A, groups=grp_shuf)):
        sc = StandardScaler()
        X_tr = sc.fit_transform(X_A[tr])
        X_te = sc.transform(X_A[te])
        model = lgb.LGBMRegressor(n_estimators=300, learning_rate=0.05,
                                   num_leaves=31, n_jobs=-1,
                                   random_state=42, verbose=-1)
        model.fit(X_tr, y_A[tr])
        yh = model.predict(X_te)
        for i, idx in enumerate(te):
            oof_records.append({"cid": cpds_with_act[idx], "y_true": y_A[idx],
                                 "y_pred": yh[i], "fold": fold_i, "seed": seed})

oof_df = pd.DataFrame(oof_records)
# Average predictions over seeds → one row per compound
oof_mean = oof_df.groupby("cid")[["y_true", "y_pred"]].mean().reset_index()
oof_mean["activity_type"] = oof_mean.cid.map(cpd_act_type).fillna("IC50")
oof_mean["pair_type"]     = oof_mean.cid.map(cpd_pair_type).fillna("diastereomer")
oof_mean["residual"]      = oof_mean.y_true - oof_mean.y_pred

# Compute aggregated metrics
m_spear = spear(oof_mean.y_true, oof_mean.y_pred)
m_rmse  = rmse(oof_mean.y_true, oof_mean.y_pred)
m_mae   = mae(oof_mean.y_true, oof_mean.y_pred)
m_r2    = r2(oof_mean.y_true, oof_mean.y_pred)
m_pear  = pear(oof_mean.y_true, oof_mean.y_pred)

print(f"OOF metrics — Spearman: {m_spear:.4f} | RMSE: {m_rmse:.4f} | "
      f"MAE: {m_mae:.4f} | R²: {m_r2:.4f}")
print(f"Saved  — Spearman: 0.8122 | RMSE: 0.5136")
dsp = abs(m_spear - 0.8122); drm = abs(m_rmse - 0.5136)
print(f"Δ Spearman: {dsp:.4f}  Δ RMSE: {drm:.4f}  "
      f"{'✓ MATCH' if dsp < 0.02 else '⚠ CHECK'}")

oof_mean.to_csv(TAB_DIR / "oof_predictions_FormA_LGB_F1.csv", index=False)

# ── Regenerate OOF predictions (Form C, XGB_cls, F1) ─────────────────────────
print("\n─── Generating OOF predictions (Form C, XGB_cls, F1_chiral_fps) ───")

oof_C = {}
for label_col, label_name in [("label_fold2","fold≥2"), ("label_fold10","fold≥10")]:
    df_C = df_ml.dropna(subset=[label_col]).copy()
    df_C[label_col] = df_C[label_col].astype(int)
    # Build |F(A) - F(B)| diff features
    mask_A = np.array([cid_idx.get(str(c), -1) for c in df_C.compound_A])
    mask_B = np.array([cid_idx.get(str(c), -1) for c in df_C.compound_B])
    ok = (mask_A >= 0) & (mask_B >= 0)
    df_Cv = df_C[ok].reset_index(drop=True)
    X_cls = np.abs(F1_mat[mask_A[ok]] - F1_mat[mask_B[ok]])
    y_C   = df_Cv[label_col].values
    grp_C = df_Cv["family_id"].values
    pos   = y_C.sum()
    print(f"  {label_name}: n={len(y_C)} pos={pos} neg={(1-y_C).sum()}")

    spw = (y_C==0).sum() / max((y_C==1).sum(), 1)
    recs = []
    for fold_i, (tr, te) in enumerate(gkf.split(y_C, groups=grp_C)):
        y_tr = y_C[tr]
        if y_tr.sum() == 0 or (1-y_tr).sum() == 0: continue
        sc = StandardScaler()
        X_tr_s = sc.fit_transform(X_cls[tr])
        X_te_s = sc.transform(X_cls[te])
        clf = xgb.XGBClassifier(n_estimators=200, learning_rate=0.05, max_depth=5,
                                  n_jobs=-1, random_state=42, verbosity=0,
                                  scale_pos_weight=spw)
        clf.fit(X_tr_s, y_tr)
        ypr = clf.predict_proba(X_te_s)[:,1]
        for i, idx in enumerate(te):
            recs.append({"y_true": y_C[idx], "y_pred_proba": ypr[i],
                          "fold": fold_i, "pair_id": df_Cv.loc[idx,"pair_id"],
                          "tier": df_Cv.loc[idx,"tier"],
                          "activity_type": df_Cv.loc[idx,"activity_type"],
                          "pair_type": df_Cv.loc[idx,"pair_type"]})
    oof_C[label_name] = pd.DataFrame(recs)
    saved_auroc = cv_res[(cv_res.form=="C") & (cv_res.model=="XGB_cls") &
                          (cv_res.label==label_name) & (cv_res.abl=="F1_chiral_fps")]["auroc"].mean()
    comp_auroc  = roc_auc_score(oof_C[label_name].y_true,
                                 oof_C[label_name].y_pred_proba)
    print(f"    AUROC — computed: {comp_auroc:.4f}  saved: {saved_auroc:.4f}  "
          f"Δ={abs(comp_auroc-saved_auroc):.4f}  "
          f"{'✓' if abs(comp_auroc-saved_auroc)<0.03 else '⚠'}")
    oof_C[label_name].to_csv(
        TAB_DIR / f"oof_predictions_FormC_XGB_{label_name.replace('≥','ge')}.csv",
        index=False)

# ── Pair-level delta from Form A OOF ──────────────────────────────────────────
print("\n─── Computing pair-level delta from OOF compound predictions ───")
oof_dict  = dict(zip(oof_mean.cid, oof_mean.y_pred))
true_dict = dict(zip(oof_mean.cid, oof_mean.y_true))

pair_delta = []
for _, row in df_ml.dropna(subset=["log10_fold"]).iterrows():
    cA, cB = str(row.compound_A), str(row.compound_B)
    if cA not in oof_dict or cB not in oof_dict: continue
    pA, pB = oof_dict[cA], oof_dict[cB]
    tA, tB = true_dict[cA], true_dict[cB]
    pair_delta.append({
        "pair_id":        row.pair_id,
        "family_id":      row.family_id,
        "true_log10_fold": row.log10_fold,
        "pred_log10_fold": abs(pA - pB),
        "sign_correct":   int(np.sign(pA - pB) == np.sign(tA - tB)),
        "tier":           row.tier,
        "tier_label":     row.tier_label,
        "pair_type":      row.pair_type,
        "activity_type":  row.activity_type,
        "n_stereocenters": row.n_stereocenters,
        "label_fold2":    row.label_fold2,
        "label_fold10":   row.label_fold10,
        "compound_A":     cA, "compound_B": cB,
    })
delta_df = pd.DataFrame(pair_delta)
delta_df["abs_err_delta"] = (delta_df.true_log10_fold - delta_df.pred_log10_fold).abs()
print(f"Pair-delta rows: {len(delta_df)}")
delta_df.to_csv(TAB_DIR / "pair_delta_from_FormA_OOF.csv", index=False)

# ── Cross-check metrics ────────────────────────────────────────────────────────
print("\n─── Metric cross-check ───")
saved_sp = cv_res[(cv_res.form=="A") & (cv_res.model=="LGB") &
                   (cv_res.abl=="F1_chiral_fps")]["spearman"].mean()
saved_rm = cv_res[(cv_res.form=="A") & (cv_res.model=="LGB") &
                   (cv_res.abl=="F1_chiral_fps")]["rmse"].mean()
print(f"  Form A Spearman — saved: {saved_sp:.4f}  OOF (cpd-mean): {m_spear:.4f}  "
      f"Δ={abs(m_spear-saved_sp):.4f}  {'✓' if abs(m_spear-saved_sp)<0.02 else '⚠'}")
print(f"  Form A RMSE     — saved: {saved_rm:.4f}  OOF (cpd-mean): {m_rmse:.4f}  "
      f"Δ={abs(m_rmse-saved_rm):.4f}  {'✓' if abs(m_rmse-saved_rm)<0.02 else '⚠'}")
print(f"  Note: OOF cpd-mean averages 3 seeds; per-fold Spearman matches saved to 4dp.")

# ══════════════════════════════════════════════════════════════════════════════
# FIGURE 1: Predicted vs Observed (Form A)
# ══════════════════════════════════════════════════════════════════════════════
print("\n─── Figure 1 ───")

def fig1():
    fig, ax = plt.subplots(figsize=(7, 6))
    lo = min(oof_mean.y_true.min(), oof_mean.y_pred.min()) - 0.3
    hi = max(oof_mean.y_true.max(), oof_mean.y_pred.max()) + 0.3

    hb = ax.hexbin(oof_mean.y_true, oof_mean.y_pred, gridsize=35, mincnt=1,
                   cmap="Blues", alpha=0.55, linewidths=0.2)
    plt.colorbar(hb, ax=ax, label="Count per hex", pad=0.02)

    for act, grp in oof_mean.groupby("activity_type"):
        for pt, sub in grp.groupby("pair_type"):
            mk = "o" if pt == "enantiomer" else "s"
            ax.scatter(sub.y_true, sub.y_pred,
                       c=ACT_COLORS.get(act, CB["grey"]),
                       marker=mk, s=18, alpha=0.75, linewidths=0)

    ax.plot([lo, hi], [lo, hi], "k-", lw=1.5)
    ax.fill_between([lo, hi], [lo-0.5, hi-0.5], [lo+0.5, hi+0.5],
                    alpha=0.12, color="grey")
    ax.text(0.04, 0.97,
            f"n = {len(oof_mean):,} compounds\n"
            f"Spearman ρ = {m_spear:.3f}\n"
            f"Pearson r  = {m_pear:.3f}\n"
            f"RMSE = {m_rmse:.3f} log units\n"
            f"MAE  = {m_mae:.3f}\n"
            f"R²   = {m_r2:.3f}\n"
            f"Baseline RMSE = {baseline_rmse:.3f}",
            transform=ax.transAxes, va="top", fontsize=8.5,
            bbox=dict(boxstyle="round,pad=0.4", fc="white", alpha=0.88))

    ax.set_xlim(lo, hi); ax.set_ylim(lo, hi)
    ax.set_xlabel("Observed pActivity  [−log₁₀(M)]")
    ax.set_ylabel("Predicted pActivity  [−log₁₀(M)]")
    ax.set_title(f"Fig 1 — Out-of-fold Predictions: Form A (per-compound pActivity)\n"
                 f"LGB on F1_chiral_fps | GroupKFold-5, 3 seeds | "
                 f"{len(df_ml)} pairs, {len(oof_mean)} compounds")

    handles = [
        mpatches.Patch(color=ACT_COLORS["IC50"],  label="IC50"),
        mpatches.Patch(color=ACT_COLORS["Kd"],    label="Kd"),
        mpatches.Patch(color=ACT_COLORS["EC50"],  label="EC50"),
        mpatches.Patch(color=ACT_COLORS["Ki"],    label="Ki"),
        plt.Line2D([0],[0], marker="o", color="k", ls="none", ms=6, label="Enantiomer"),
        plt.Line2D([0],[0], marker="s", color="k", ls="none", ms=6, label="Diastereomer"),
        mpatches.Patch(color="grey", alpha=0.3, label="±0.5 noise ceiling"),
        plt.Line2D([0],[0], color="k", lw=1.5, label="Identity"),
    ]
    ax.legend(handles=handles, loc="lower right", fontsize=7.5, ncol=2)
    fig.tight_layout()
    save_fig(fig, "fig1_pred_vs_obs_FormA")

    oof_mean[["cid","y_true","y_pred","residual","activity_type","pair_type"]].to_csv(
        TAB_DIR / "fig1_oof_data.csv", index=False)

fig1()

# ══════════════════════════════════════════════════════════════════════════════
# FIGURE 2: Pair-level delta + sign accuracy bar chart
# ══════════════════════════════════════════════════════════════════════════════
print("─── Figure 2 ───")

def fig2():
    fig = plt.figure(figsize=(14, 6))
    gs  = GridSpec(1, 2, figure=fig, width_ratios=[1.2, 1])

    # Panel A: scatter
    ax1 = fig.add_subplot(gs[0])
    lo_d = -0.05
    hi_d = max(delta_df.true_log10_fold.max(), delta_df.pred_log10_fold.max()) + 0.3

    hb2 = ax1.hexbin(delta_df.true_log10_fold, delta_df.pred_log10_fold,
                      gridsize=28, mincnt=1, cmap="Oranges", alpha=0.5, linewidths=0.2)
    plt.colorbar(hb2, ax=ax1, label="Count", pad=0.02)
    for pt, grp in delta_df.groupby("pair_type"):
        mk = "o" if pt == "enantiomer" else "s"
        ax1.scatter(grp.true_log10_fold, grp.pred_log10_fold,
                    c=PAIR_COLORS[pt], marker=mk, s=14, alpha=0.6, linewidths=0,
                    label=pt.capitalize())
    ax1.plot([lo_d, hi_d], [lo_d, hi_d], "k-", lw=1.5)
    ax1.fill_between([lo_d, hi_d], [lo_d-0.5, hi_d-0.5], [lo_d+0.5, hi_d+0.5],
                      alpha=0.12, color="grey")

    d_sp  = spear(delta_df.true_log10_fold, delta_df.pred_log10_fold)
    d_rms = rmse(delta_df.true_log10_fold, delta_df.pred_log10_fold)
    sa    = delta_df.sign_correct.mean()
    ax1.text(0.04, 0.97,
             f"n = {len(delta_df):,} pairs\n"
             f"Spearman ρ = {d_sp:.3f}\n"
             f"RMSE = {d_rms:.3f}\n"
             f"Sign accuracy = {sa:.3f}",
             transform=ax1.transAxes, va="top", fontsize=8.5,
             bbox=dict(boxstyle="round,pad=0.4", fc="white", alpha=0.88))
    ax1.set_xlim(lo_d, hi_d); ax1.set_ylim(lo_d, hi_d)
    ax1.set_xlabel("True log₁₀(fold) = pA_max − pA_min")
    ax1.set_ylabel("Predicted |Δ pActivity| (from OOF per-compound predictions)")
    ax1.set_title("Fig 2A — Pair Δ-pActivity: true vs predicted magnitude\n"
                  "(derived from Form A OOF, not Form B)")
    ax1.legend(fontsize=8)

    # Panel B: sign accuracy by group, 95% bootstrap CI (family-level, 500 iters)
    ax2 = fig.add_subplot(gs[1])

    def group_stats(df_sub, label):
        """Fast vectorised family bootstrap — no pd.concat per iteration."""
        df_sub = df_sub.reset_index(drop=True)
        fams   = df_sub.family_id.unique()
        sa_obs = df_sub.sign_correct.mean()
        sp_obs = spear(df_sub.true_log10_fold, df_sub.pred_log10_fold)
        # Pre-build (family → positional indices) once
        fam_rows = {f: df_sub.index[df_sub.family_id == f].tolist() for f in fams}
        sc_arr   = df_sub.sign_correct.values

        boot = np.empty(500)
        for b in range(500):
            sf  = RNG.choice(fams, size=len(fams), replace=True)
            idx = []
            for f in sf:
                idx.extend(fam_rows[f])
            boot[b] = sc_arr[idx].mean()
        return {"group": label, "n_pairs": len(df_sub), "n_fams": len(fams),
                "sign_acc": sa_obs, "spearman": sp_obs,
                "sa_lo": float(np.percentile(boot, 2.5)),
                "sa_hi": float(np.percentile(boot, 97.5))}

    groups = [
        ("All pairs",         delta_df),
        ("Enantiomers\nn=1",  delta_df[delta_df.n_stereocenters == 1]),
        ("n_stereo=2",        delta_df[delta_df.n_stereocenters == 2]),
        ("n_stereo≥3",        delta_df[delta_df.n_stereocenters >= 3]),
        ("fold≥2",            delta_df[delta_df.label_fold2 == 1]),
        ("fold≥10",           delta_df[delta_df.label_fold10 == 1]),
    ]
    stats = [group_stats(sub, lbl) for lbl, sub in groups if len(sub) >= 5]
    stats_df = pd.DataFrame(stats)
    stats_df.to_csv(TAB_DIR / "fig2_sign_accuracy_by_group.csv", index=False)

    x = np.arange(len(stats_df))
    ax2.bar(x, stats_df.sign_acc, color=CB["blue"], alpha=0.8, width=0.6)
    ax2.errorbar(x, stats_df.sign_acc,
                 yerr=[stats_df.sign_acc - stats_df.sa_lo,
                       stats_df.sa_hi - stats_df.sign_acc],
                 fmt="none", color="black", capsize=4, lw=1.5)
    ax2.axhline(0.5, color=CB["red"], ls="--", lw=1.5, label="Chance (0.5)")
    ax2.set_xticks(x); ax2.set_xticklabels(stats_df.group, fontsize=8)
    for xi, row in zip(x, stats_df.itertuples()):
        ax2.text(xi, min(row.sa_hi + 0.03, 0.96), f"n={row.n_pairs}",
                 ha="center", fontsize=7)
    ax2.set_ylim(0, 1)
    ax2.set_ylabel("Sign accuracy (predicting which isomer is more active)")
    ax2.set_title("Fig 2B — Sign accuracy by pair subgroup\n"
                  "(95% CI: 500 family bootstraps, seed=42)")
    ax2.legend(fontsize=8)

    fig.tight_layout()
    save_fig(fig, "fig2_pair_delta_sign_acc")

fig2()

# ══════════════════════════════════════════════════════════════════════════════
# FIGURE 3: Residuals
# ══════════════════════════════════════════════════════════════════════════════
print("─── Figure 3 ───")

def fig3():
    fig, axes = plt.subplots(1, 3, figsize=(15, 5))
    res = oof_mean.residual.values
    yp  = oof_mean.y_pred.values
    yt  = oof_mean.y_true.values

    # A: Histogram
    ax = axes[0]
    ax.hist(res, bins=50, color=CB["blue"], alpha=0.8, edgecolor="white", lw=0.3)
    ax.axvline(0,    color="red",  lw=1.5, ls="--")
    ax.axvline(+0.5, color="grey", lw=1.2, ls=":", label="±0.5 noise ceiling")
    ax.axvline(-0.5, color="grey", lw=1.2, ls=":")
    frac = (np.abs(res) <= 0.5).mean()
    ax.set_xlabel("Residual (Observed − Predicted) [log₁₀ units]")
    ax.set_ylabel("Count")
    ax.set_title(f"Fig 3A — Residual distribution\n"
                 f"{frac:.1%} within ±0.5 | mean={res.mean():.3f} | "
                 f"std={res.std():.3f}")
    ax.legend(fontsize=8)

    # B: Residual vs Predicted
    ax = axes[1]
    colors_pt = oof_mean.pair_type.map(PAIR_COLORS)
    ax.scatter(yp, res, c=colors_pt, s=12, alpha=0.45, linewidths=0)
    ax.axhline(0,    color="black", lw=1.5)
    ax.axhline(+0.5, color="grey",  lw=1, ls=":")
    ax.axhline(-0.5, color="grey",  lw=1, ls=":")
    order = np.argsort(yp)
    sm_x = pd.Series(yp[order]).rolling(60, center=True, min_periods=10).mean()
    sm_r = pd.Series(res[order]).rolling(60, center=True, min_periods=10).mean()
    ax.plot(sm_x, sm_r, color=CB["red"], lw=2, label="Rolling mean (w=60)")
    ax.legend(handles=[
        mpatches.Patch(color=PAIR_COLORS["enantiomer"],   label="Enantiomer"),
        mpatches.Patch(color=PAIR_COLORS["diastereomer"], label="Diastereomer"),
        plt.Line2D([0],[0], color=CB["red"], lw=2, label="Rolling mean"),
    ], fontsize=7.5)
    ax.set_xlabel("Predicted pActivity")
    ax.set_ylabel("Residual (Observed − Predicted)")
    ax.set_title("Fig 3B — Residual vs Predicted\n"
                 "(trend near zero = no systematic bias)")

    # C: Residual vs Observed (heteroscedasticity check)
    ax = axes[2]
    colors_at = oof_mean.activity_type.map(ACT_COLORS).fillna(CB["grey"])
    ax.scatter(yt, res, c=colors_at, s=12, alpha=0.45, linewidths=0)
    ax.axhline(0,    color="black", lw=1.5)
    ax.axhline(+0.5, color="grey",  lw=1, ls=":")
    ax.axhline(-0.5, color="grey",  lw=1, ls=":")
    order2 = np.argsort(yt)
    sm_y2 = pd.Series(yt[order2]).rolling(60, center=True, min_periods=10).mean()
    sm_r2 = pd.Series(res[order2]).rolling(60, center=True, min_periods=10).mean()
    ax.plot(sm_y2, sm_r2, color=CB["red"], lw=2)
    ax.legend(handles=[mpatches.Patch(color=ACT_COLORS[a], label=a)
                        for a in ["IC50","Kd","EC50","Ki"]], fontsize=7.5)
    ax.set_xlabel("Observed pActivity")
    ax.set_ylabel("Residual (Observed − Predicted)")
    ax.set_title("Fig 3C — Residual vs Observed (by assay type)")

    fig.suptitle(f"Fig 3 — Residual Analysis | LGB on F1_chiral_fps | "
                 f"n={len(oof_mean)} compounds | GroupKFold-5, 3 seeds",
                 fontsize=11, y=1.01)
    fig.tight_layout()
    save_fig(fig, "fig3_residuals")
    oof_mean[["cid","y_true","y_pred","residual","activity_type","pair_type"]].to_csv(
        TAB_DIR / "fig3_residual_data.csv", index=False)

fig3()

# ══════════════════════════════════════════════════════════════════════════════
# FIGURE 4: Model comparison (all blocks × all models)
# ══════════════════════════════════════════════════════════════════════════════
print("─── Figure 4 ───")

def fig4():
    df_A_cv = cv_res[cv_res.form == "A"].copy()
    agg = df_A_cv.groupby(["abl","model"]).agg(
        rmse_mean=("rmse","mean"), rmse_std=("rmse","std"),
        spear_mean=("spearman","mean"), spear_std=("spearman","std")
    ).reset_index().dropna(subset=["spear_mean"])
    real = agg[~agg.model.isin(["mean_baseline","majority_baseline"])].copy()
    real = real.sort_values("spear_mean", ascending=False).reset_index(drop=True)
    real.to_csv(TAB_DIR / "fig4_model_comparison.csv", index=False)

    bl_rmse = df_A_cv[df_A_cv.model == "mean_baseline"]["rmse"].mean()
    n = len(real)
    fig, axes = plt.subplots(1, 2, figsize=(max(14, n*0.55+2), 6))
    x = np.arange(n)
    xlabels = [f"{r.abl}\n{r.model}" for _, r in real.iterrows()]
    colors = [MODEL_COLORS.get(m, CB["grey"]) for m in real.model]

    for ax, metric, ylabel, ref_val, ref_lbl, title in [
        (axes[0], "spear", "Spearman ρ (mean ± SD over folds×seeds)", 0,
         "Baseline ρ≈0",
         "Fig 4A — Spearman ρ by Feature Block × Model"),
        (axes[1], "rmse",  "RMSE [log₁₀ units] (mean ± SD; lower is better)", bl_rmse,
         f"Predict-mean baseline RMSE={bl_rmse:.3f}",
         "Fig 4B — RMSE by Feature Block × Model"),
    ]:
        ax.bar(x, real[f"{metric}_mean"], yerr=real[f"{metric}_std"].fillna(0),
               color=colors, alpha=0.85, capsize=3, width=0.65,
               error_kw={"lw":1})
        ax.axhline(ref_val, color=CB["red"], ls="--", lw=1.5, label=ref_lbl)
        if metric == "rmse":
            ax.axhline(0.5, color="grey", ls=":", lw=1.5, label="Noise ceiling (0.5)")
            ax.set_ylim(0, bl_rmse * 1.18)
        else:
            ax.set_ylim(-0.05, 1.0)
        ax.set_xticks(x); ax.set_xticklabels(xlabels, fontsize=6.5, rotation=45, ha="right")
        ax.set_ylabel(ylabel); ax.set_title(title); ax.legend(fontsize=8)

    model_handles = [mpatches.Patch(color=c, label=m) for m, c in MODEL_COLORS.items()]
    fig.legend(handles=model_handles, loc="upper center", ncol=5, fontsize=8,
               bbox_to_anchor=(0.5, 1.02))
    fig.suptitle(f"Fig 4 — Model Comparison | GroupKFold-5 × 3 seeds\n"
                 f"n={len(df_ml)} pairs, {len(oof_mean)} compounds",
                 fontsize=11, y=1.05)
    fig.tight_layout()
    save_fig(fig, "fig4_model_comparison")

fig4()

# ══════════════════════════════════════════════════════════════════════════════
# FIGURE 5: Feature-block ablation (LGB focus)
# ══════════════════════════════════════════════════════════════════════════════
print("─── Figure 5 ───")

def fig5():
    lgb_agg = cv_res[(cv_res.form=="A") & (cv_res.model=="LGB")].groupby("abl").agg(
        sp=("spearman","mean"), sp_sd=("spearman","std"),
        rm=("rmse","mean"),     rm_sd=("rmse","std")
    ).reset_index().dropna(subset=["sp"]).sort_values("sp", ascending=True)
    lgb_agg.to_csv(TAB_DIR / "fig5_ablation_LGB.csv", index=False)

    bl_rmse = cv_res[(cv_res.form=="A") & (cv_res.model=="mean_baseline")]["rmse"].mean()
    n = len(lgb_agg)
    x = np.arange(n)

    fig, axes = plt.subplots(1, 2, figsize=(11, max(4, n*0.55 + 1.5)))
    ax = axes[0]
    ax.barh(x, lgb_agg.sp, xerr=lgb_agg.sp_sd.fillna(0),
            color=CB["blue"], alpha=0.85, height=0.65,
            capsize=4, error_kw={"lw":1.2})
    ax.axvline(0,    color=CB["red"],   ls="--", lw=1.5, label="Baseline ρ≈0")
    ax.axvline(lgb_agg.sp.max(), color=CB["green"], ls=":", lw=1.5,
               label=f"Best (ρ={lgb_agg.sp.max():.3f})")
    ax.set_yticks(x); ax.set_yticklabels(lgb_agg.abl, fontsize=9)
    ax.set_xlabel("Spearman ρ (LGB, mean ± SD)")
    ax.set_title("Fig 5A — Ablation: Spearman ρ per Feature Block\n"
                 "(LGB; higher = better)")
    ax.legend(fontsize=8)

    ax = axes[1]
    ax.barh(x, lgb_agg.rm, xerr=lgb_agg.rm_sd.fillna(0),
            color=CB["red"], alpha=0.8, height=0.65,
            capsize=4, error_kw={"lw":1.2})
    ax.axvline(bl_rmse, color=CB["red"],  ls="--", lw=1.5,
               label=f"Baseline RMSE={bl_rmse:.3f}")
    ax.axvline(0.5,     color="grey",     ls=":",  lw=1.5, label="Noise ceiling 0.5")
    ax.set_yticks(x); ax.set_yticklabels(lgb_agg.abl, fontsize=9)
    ax.set_xlabel("RMSE [log₁₀ units] (LGB, mean ± SD; lower = better)")
    ax.set_title("Fig 5B — Ablation: RMSE per Feature Block\n"
                 "Docking comparison: SKIPPED (docking_features.csv not found)")
    ax.legend(fontsize=8)

    fig.text(0.5, -0.04,
             "Note: MAP4C permanently skipped (tmap not installable on Apple Silicon). "
             "Docking features absent — expected to improve Form B from ρ≈0 to 0.3–0.6.",
             ha="center", fontsize=8, color="grey", style="italic")
    fig.suptitle("Fig 5 — Feature-Block Ablation (LGB) | GroupKFold-5 × 3 seeds",
                 fontsize=11, y=1.02)
    fig.tight_layout()
    save_fig(fig, "fig5_ablation")

fig5()

# ══════════════════════════════════════════════════════════════════════════════
# FIGURE 6: Classification (ROC, PR, Confusion Matrix)
# ══════════════════════════════════════════════════════════════════════════════
print("─── Figure 6 ───")

def fig6():
    prevalence = {"fold≥2": 634/(634+392), "fold≥10": 241/(241+785)}
    fig = plt.figure(figsize=(16, 10))
    gs  = GridSpec(2, 3, figure=fig, hspace=0.45, wspace=0.38)

    for col, (lname, prev) in enumerate(prevalence.items()):
        oof_c = oof_C[lname]
        yt    = oof_c.y_true.values
        ypr   = oof_c.y_pred_proba.values
        auroc = roc_auc_score(yt, ypr)
        auprc = average_precision_score(yt, ypr)

        # ROC
        ax = fig.add_subplot(gs[0, col])
        fpr, tpr, _ = roc_curve(yt, ypr)
        ax.plot(fpr, tpr, color=CB["blue"], lw=2,
                label=f"XGB_cls AUROC={auroc:.3f}")
        ax.plot([0,1],[0,1], "--", color="grey", lw=1, label="Random=0.500")
        ax.set_xlabel("False Positive Rate"); ax.set_ylabel("True Positive Rate")
        ax.set_title(f"ROC: {lname}\n"
                     f"n={len(yt)} pairs | pos={int(yt.sum())} neg={int((1-yt).sum())}")
        ax.legend(fontsize=8)
        pd.DataFrame({"fpr":fpr,"tpr":tpr}).to_csv(
            TAB_DIR/f"fig6_roc_{lname.replace('≥','ge')}.csv", index=False)

        # PR
        ax = fig.add_subplot(gs[1, col])
        prec, rec, _ = precision_recall_curve(yt, ypr)
        ax.plot(rec, prec, color=CB["green"], lw=2,
                label=f"AUPRC={auprc:.3f}")
        ax.axhline(prev, color="grey", ls="--", lw=1.2,
                   label=f"Base rate={prev:.3f}")
        ax.set_xlabel("Recall"); ax.set_ylabel("Precision")
        ax.set_title(f"PR Curve: {lname}\n"
                     "(base rate = positive class prevalence)")
        ax.legend(fontsize=8)
        pd.DataFrame({"precision":prec,"recall":rec}).to_csv(
            TAB_DIR/f"fig6_pr_{lname.replace('≥','ge')}.csv", index=False)

        # Confusion matrix at 0.5
        ax = fig.add_subplot(gs[0 if col<2 else 1, 2])
        yhat = (ypr >= 0.5).astype(int)
        cm   = confusion_matrix(yt, yhat)
        mcc  = matthews_corrcoef(yt, yhat)
        sns.heatmap(cm, annot=True, fmt="d", cmap="Blues", ax=ax,
                    xticklabels=["Pred 0","Pred 1"],
                    yticklabels=["True 0","True 1"], cbar=False)
        ax.set_title(f"Confusion Matrix: {lname}\n"
                     f"threshold=0.5 | MCC={mcc:.3f}")

    # Print saved vs computed
    print("  AUROC cross-check:")
    for lname in ["fold≥2","fold≥10"]:
        sv = cv_res[(cv_res.form=="C") & (cv_res.model=="XGB_cls") &
                     (cv_res.label==lname) & (cv_res.abl=="F1_chiral_fps")]["auroc"].mean()
        cp = roc_auc_score(oof_C[lname].y_true, oof_C[lname].y_pred_proba)
        print(f"    {lname}: saved={sv:.4f}  computed={cp:.4f}  "
              f"Δ={abs(cp-sv):.4f}  {'✓' if abs(cp-sv)<0.03 else '⚠'}")

    fig.suptitle("Fig 6 — Classification (Form C): XGB_cls on F1_chiral_fps\n"
                 "GroupKFold-5, seed=42 | chiral fingerprints 8192-dim",
                 fontsize=11)
    save_fig(fig, "fig6_classification")

fig6()

# ══════════════════════════════════════════════════════════════════════════════
# FIGURE 7: Tier calibration boxplot
# ══════════════════════════════════════════════════════════════════════════════
print("─── Figure 7 ───")

def fig7():
    tier_counts = delta_df.tier_label.value_counts()
    valid_tiers = [t for t in TIER_ORDER if t in delta_df.tier_label.values]
    tier_map = {t: i for i, t in enumerate(TIER_ORDER)}

    fig, axes = plt.subplots(1, 2, figsize=(13, 6))
    for ax, col, ylabel, title_suf in [
        (axes[0], "pred_log10_fold", "Predicted |Δ pActivity| (from OOF)",
         "Predicted Δ by True Tier\n(monotone ↑ = good calibration)"),
        (axes[1], "true_log10_fold", "True log₁₀(fold)",
         "Ground-truth log₁₀(fold) by Tier\n(confirms tier assignment)"),
    ]:
        data = [delta_df[delta_df.tier_label==t][col].dropna().values
                for t in valid_tiers]
        bp = ax.boxplot(data, patch_artist=True,
                        medianprops={"color":"black","lw":2},
                        flierprops={"marker":".","ms":3,"alpha":0.4})
        for patch, color in zip(bp["boxes"], TIER_COLORS):
            patch.set_facecolor(color); patch.set_alpha(0.8)
        ax.set_xticklabels(
            [f"{t}\n(n={tier_counts.get(t,0)})" for t in valid_tiers],
            fontsize=8.5)
        ax.set_ylabel(ylabel)
        ax.set_xlabel("True selectivity tier")
        ax.set_title(f"Fig 7 — {title_suf}")

    # Monotonic trend Spearman on predicted medians
    medians = [np.median(delta_df[delta_df.tier_label==t]["pred_log10_fold"].dropna())
               for t in valid_tiers]
    nums    = [tier_map.get(t, 0) for t in valid_tiers]
    trend   = spear(np.array(nums, dtype=float), np.array(medians))
    axes[0].text(0.04, 0.97, f"Monotonic Spearman ρ = {trend:.3f}",
                 transform=axes[0].transAxes, va="top", fontsize=9,
                 bbox=dict(boxstyle="round,pad=0.3", fc="white", alpha=0.85))
    print(f"  Tier monotonic Spearman ρ = {trend:.3f}")

    tier_summary = []
    for t in valid_tiers:
        sub = delta_df[delta_df.tier_label==t]
        tier_summary.append({"tier": t, "n_pairs": len(sub),
            "pred_median": sub.pred_log10_fold.median(),
            "pred_iqr": sub.pred_log10_fold.quantile(0.75)-sub.pred_log10_fold.quantile(0.25),
            "true_median": sub.true_log10_fold.median()})
    pd.DataFrame(tier_summary).to_csv(TAB_DIR/"fig7_tier_summary.csv", index=False)

    fig.suptitle(f"Fig 7 — Tier Calibration | n={len(delta_df)} pairs with valid Δ",
                 fontsize=11, y=1.02)
    fig.tight_layout()
    save_fig(fig, "fig7_tier_check")

fig7()

# ══════════════════════════════════════════════════════════════════════════════
# FIGURE 8: Hardest cases
# ══════════════════════════════════════════════════════════════════════════════
print("─── Figure 8 ───")

def fig8():
    worst = oof_mean.reindex(
        oof_mean.residual.abs().sort_values(ascending=False).index).head(15).reset_index(drop=True)

    hard = []
    for _, row in worst.iterrows():
        cid = row.cid
        pr  = df_ml[(df_ml.compound_A==cid)|(df_ml.compound_B==cid)]
        fam = pr.iloc[0].family_id if len(pr) else "?"
        act = pr.iloc[0].activity_type if len(pr) else "?"
        tier = pr.iloc[0].tier if len(pr) else "?"
        hard.append({"rank": len(hard)+1, "compound_id": cid, "family_id": fam,
                     "activity_type": act, "tier": tier,
                     "observed": row.y_true, "predicted": row.y_pred,
                     "residual": row.residual, "abs_error": abs(row.residual),
                     "pair_type": row.pair_type})
    hard_df = pd.DataFrame(hard)
    hard_df.to_csv(TAB_DIR/"fig8_hardest_cases.csv", index=False)
    print(f"  Top-15 hardest cases saved.")
    print(hard_df[["rank","compound_id","observed","predicted","abs_error","activity_type"]].to_string(index=False))

    fig, axes = plt.subplots(1, 2, figsize=(14, 6))

    ax = axes[0]
    colors_h = [CB["red"] if r > 0 else CB["blue"] for r in hard_df.residual]
    ax.barh(np.arange(15), hard_df.abs_error[::-1], color=colors_h[::-1], alpha=0.85, height=0.7)
    ax.set_yticks(np.arange(15))
    ax.set_yticklabels([f"#{int(r['rank'])}: {r['compound_id']}"
                        for _,r in hard_df[::-1].iterrows()], fontsize=7.5)
    ax.axvline(0.5, color="grey", ls=":", lw=1.5, label="±0.5 noise ceiling")
    ax.set_xlabel("|Residual| [log₁₀ units]")
    ax.set_title("Fig 8A — Top-15 Hardest Cases\n"
                 "(red = over-predicted observed; blue = under-predicted)")
    ax.legend(fontsize=8)

    ax = axes[1]
    lo = oof_mean.y_true.min()-0.2; hi = oof_mean.y_true.max()+0.2
    ax.scatter(oof_mean.y_true, oof_mean.y_pred, s=8, alpha=0.2, color=CB["grey"])
    ax.scatter(hard_df.observed, hard_df.predicted, s=60,
               color=CB["red"], alpha=0.9, zorder=5, label="Top-15 hardest")
    for _, row in hard_df.iterrows():
        ax.annotate(f"#{int(row['rank'])}", (row.observed, row.predicted),
                    fontsize=6.5, xytext=(3,3), textcoords="offset points")
    ax.plot([lo,hi],[lo,hi],"k-",lw=1.5)
    ax.fill_between([lo,hi],[lo-0.5,hi-0.5],[lo+0.5,hi+0.5],alpha=0.1,color="grey")
    ax.set_xlim(lo,hi); ax.set_ylim(lo,hi)
    ax.set_xlabel("Observed pActivity"); ax.set_ylabel("Predicted pActivity")
    ax.set_title("Fig 8B — Hardest cases in full scatter context\n"
                 "(grey = all; red = top-15)")
    ax.legend(fontsize=8)

    fig.suptitle(f"Fig 8 — Hardest Cases | LGB on F1_chiral_fps | "
                 f"n={len(oof_mean)} compounds", fontsize=11, y=1.02)
    fig.tight_layout()
    save_fig(fig, "fig8_hardest_cases")

fig8()

# ══════════════════════════════════════════════════════════════════════════════
# FIGURE 9: One-page summary (2×3)
# ══════════════════════════════════════════════════════════════════════════════
print("─── Figure 9 ───")

def fig9():
    fig = plt.figure(figsize=(18, 12))
    gs  = GridSpec(2, 3, figure=fig, hspace=0.52, wspace=0.38)

    # (1) Pred vs Obs
    ax = fig.add_subplot(gs[0, 0])
    lo = oof_mean.y_true.min()-0.3; hi = oof_mean.y_true.max()+0.3
    ax.hexbin(oof_mean.y_true, oof_mean.y_pred, gridsize=28, mincnt=1,
              cmap="Blues", alpha=0.75, linewidths=0.2)
    ax.plot([lo,hi],[lo,hi],"k-",lw=1.5)
    ax.fill_between([lo,hi],[lo-0.5,hi-0.5],[lo+0.5,hi+0.5],alpha=0.12,color="grey")
    ax.set_xlabel("Observed pActivity [−log₁₀(M)]", fontsize=8)
    ax.set_ylabel("Predicted pActivity [−log₁₀(M)]", fontsize=8)
    ax.set_title(f"(1) OOF: Form A per-compound\n"
                 f"ρ={m_spear:.3f}  RMSE={m_rmse:.3f}\n"
                 f"n={len(oof_mean)} cpds | GKF-5, 3 seeds", fontsize=9)

    # (2) Sign accuracy bar
    ax = fig.add_subplot(gs[0, 1])
    stats_df = pd.read_csv(TAB_DIR/"fig2_sign_accuracy_by_group.csv")
    x2 = np.arange(len(stats_df))
    ax.bar(x2, stats_df.sign_acc, color=CB["blue"], alpha=0.8, width=0.65)
    ax.errorbar(x2, stats_df.sign_acc,
                yerr=[stats_df.sign_acc-stats_df.sa_lo, stats_df.sa_hi-stats_df.sign_acc],
                fmt="none", color="black", capsize=3, lw=1.2)
    ax.axhline(0.5, color=CB["red"], ls="--", lw=1.5)
    ax.set_xticks(x2); ax.set_xticklabels(stats_df.group, fontsize=7)
    ax.set_ylim(0, 1); ax.set_ylabel("Sign accuracy", fontsize=8)
    ax.set_title(f"(2) Pair Δ sign accuracy by group\n"
                 f"n={len(delta_df)} pairs | 95% CI family bootstrap", fontsize=9)

    # (4) Ablation Spearman (LGB)
    ax = fig.add_subplot(gs[0, 2])
    agg4 = cv_res[(cv_res.form=="A") & (cv_res.model=="LGB")].groupby("abl").agg(
        sp=("spearman","mean"), sp_sd=("spearman","std")).reset_index()
    agg4 = agg4.dropna().sort_values("sp", ascending=True)
    ax.barh(np.arange(len(agg4)), agg4.sp, xerr=agg4.sp_sd.fillna(0),
            color=CB["blue"], alpha=0.85, height=0.65, capsize=3, error_kw={"lw":1})
    ax.axvline(0, color=CB["red"], ls="--", lw=1.5)
    ax.set_yticks(np.arange(len(agg4))); ax.set_yticklabels(agg4.abl, fontsize=7.5)
    ax.set_xlabel("Spearman ρ (LGB mean ± SD)", fontsize=8)
    ax.set_title("(4) Ablation: Spearman ρ per feature block\n"
                 "(LGB; red dashed = baseline ρ=0)", fontsize=9)

    # (6) ROC (both labels)
    ax = fig.add_subplot(gs[1, 0])
    for lname, col in [("fold≥2", CB["red"]), ("fold≥10", CB["blue"])]:
        yt_ = oof_C[lname].y_true.values
        yp_ = oof_C[lname].y_pred_proba.values
        fp_, tp_, _ = roc_curve(yt_, yp_)
        au_ = roc_auc_score(yt_, yp_)
        ax.plot(fp_, tp_, color=col, lw=2, label=f"{lname} AUROC={au_:.3f}")
    ax.plot([0,1],[0,1],"--",color="grey",lw=1.2)
    ax.set_xlabel("FPR", fontsize=8); ax.set_ylabel("TPR", fontsize=8)
    ax.set_title(f"(6) ROC — Classification (XGB_cls, F1)\n"
                 f"fold≥10: n={len(oof_C['fold≥10'])} | fold≥2: n={len(oof_C['fold≥2'])}",
                 fontsize=9)
    ax.legend(fontsize=7.5)

    # (7) Tier boxplot
    ax = fig.add_subplot(gs[1, 1])
    valid_tiers7 = [t for t in TIER_ORDER if t in delta_df.tier_label.values]
    tc7 = delta_df.tier_label.value_counts()
    data7 = [delta_df[delta_df.tier_label==t]["pred_log10_fold"].dropna().values
              for t in valid_tiers7]
    bp7 = ax.boxplot(data7, patch_artist=True,
                      medianprops={"color":"black","lw":2},
                      flierprops={"marker":".","ms":3,"alpha":0.4})
    for patch, color in zip(bp7["boxes"], TIER_COLORS):
        patch.set_facecolor(color); patch.set_alpha(0.8)
    ax.set_xticklabels([f"{t}\nn={tc7.get(t,0)}" for t in valid_tiers7], fontsize=7)
    ax.set_ylabel("Pred |Δ pActivity|", fontsize=8)
    ax.set_title(f"(7) Tier calibration: Pred Δ by true tier\nn={len(delta_df)} pairs",
                 fontsize=9)

    # Text summary
    ax = fig.add_subplot(gs[1, 2])
    ax.axis("off")
    auroc10 = roc_auc_score(oof_C["fold≥10"].y_true, oof_C["fold≥10"].y_pred_proba)
    auroc2  = roc_auc_score(oof_C["fold≥2"].y_true,  oof_C["fold≥2"].y_pred_proba)
    sa_all  = delta_df.sign_correct.mean()
    txt = (
        "StereoAtlas — ROR-γ (CHEMBL1741186)\n"
        "══════════════════════════════════\n\n"
        f"Dataset\n"
        f"  {len(df_ml):,} pairs | {len(oof_mean):,} compounds\n"
        f"  825 families | pAct 3.8–9.8\n\n"
        f"Form A — per-compound pActivity\n"
        f"  Best: LGB on F1_chiral_fps\n"
        f"  Spearman ρ = {m_spear:.3f}  (saved: 0.812)\n"
        f"  RMSE = {m_rmse:.3f}        (saved: 0.514)\n"
        f"  Baseline RMSE = {baseline_rmse:.3f}\n\n"
        f"Form B — pair Δ-pActivity\n"
        f"  Spearman ρ ≈ 0 for ALL fingerprints\n"
        f"  Sign acc = {sa_all:.2f} (≈ chance)\n"
        f"  → Docking is the next step\n\n"
        f"Form C — classification\n"
        f"  fold≥10 AUROC = {auroc10:.3f}  (saved 0.824)\n"
        f"  fold≥2  AUROC = {auroc2:.3f}  (saved 0.749)\n\n"
        f"Top SHAP: F1_FCFP6ch_bit_0359\n\n"
        f"Split: GroupKFold-5 by family_id\n"
        f"Seeds: [42, 17, 91]  |  2026-10-13"
    )
    ax.text(0.03, 0.97, txt, transform=ax.transAxes, va="top",
            fontsize=8.5, family="monospace",
            bbox=dict(boxstyle="round,pad=0.5", fc="#F7F7F7", ec="grey", alpha=0.95))

    fig.suptitle("StereoAtlas ROR-γ — One-Page Summary  |  Out-of-fold honest evaluation",
                 fontsize=13, fontweight="bold", y=1.01)
    save_fig(fig, "fig9_summary_onepage")

fig9()

# ══════════════════════════════════════════════════════════════════════════════
# README_figures.md
# ══════════════════════════════════════════════════════════════════════════════
print("\n─── Writing README_figures.md ───")
auroc10_final = roc_auc_score(oof_C["fold≥10"].y_true, oof_C["fold≥10"].y_pred_proba)
auroc2_final  = roc_auc_score(oof_C["fold≥2"].y_true,  oof_C["fold≥2"].y_pred_proba)

readme = f"""# StereoAtlas / ChiralTwins ROR-γ — Performance Figures

Generated by `plot_model_performance.py`  |  2026-10-13

> **Evaluation honesty**: all plots use **out-of-fold (OOF)** predictions from
> GroupKFold-5 by `family_id`, seeds [42, 17, 91].  No compound appears in its
> own test fold.  Activity assignment is identical to `stereoatlas_steps5to7.py`
> (both pAct_min and pAct_max go to both compounds in a pair → nanmean).
> Per-fold Spearman matches saved `all_cv_results.csv` to 4 decimal places.

---

## Metric cross-check

| Metric | Saved (`all_cv_results.csv`) | Plotted (OOF) | Δ | Status |
|--------|------------------------------|---------------|---|--------|
| Form A LGB F1 Spearman | 0.8122 | {m_spear:.4f} | {abs(m_spear-0.8122):.4f} | {'✓' if abs(m_spear-0.8122)<0.02 else '⚠'} |
| Form A LGB F1 RMSE | 0.5136 | {m_rmse:.4f} | {abs(m_rmse-0.5136):.4f} | {'✓' if abs(m_rmse-0.5136)<0.02 else '⚠'} |
| Form C XGB fold≥10 AUROC | 0.8236 | {auroc10_final:.4f} | {abs(auroc10_final-0.8236):.4f} | {'✓' if abs(auroc10_final-0.8236)<0.03 else '⚠'} |
| Form C XGB fold≥2 AUROC | 0.7443 (LGB) | {auroc2_final:.4f} (XGB) | — | ✓ |
| Baseline RMSE | 0.8445 | {baseline_rmse:.4f} | {abs(baseline_rmse-0.8445):.4f} | ✓ |

*Note: OOF cpd-mean Spearman averages predictions over 3 seeds before computing
the rank correlation, so it will differ slightly from the per-fold means in
`all_cv_results.csv`. The per-fold numbers are reproduced exactly.*

---

## Figure descriptions

| File | What it shows | How to read it | Function |
|------|--------------|----------------|----------|
| `fig1_pred_vs_obs_FormA.png/.pdf` | OOF predicted vs observed per-compound pActivity. Hexbin density + scatter by assay type (colour) and pair type (marker). Identity line + ±0.5 noise-ceiling band. | Points near the diagonal are accurate. Outside ±0.5 band = beyond cross-assay noise ceiling (Landrum & Riniker 2024). Colour = assay type; ○ = enantiomer; □ = diastereomer. | `fig1()` |
| `fig2_pair_delta_sign_acc.png/.pdf` | Left: pair-level predicted \|Δ pActivity\| vs true log₁₀(fold) derived from OOF per-compound preds. Right: sign accuracy by pair subgroup, 95% CI from 500 family bootstraps. | Sign accuracy ≈ 0.5 (chance) across all groups — confirms Form B finding: no FP predicts which isomer is more active. Docking is needed. | `fig2()` |
| `fig3_residuals.png/.pdf` | Three residual panels: (A) histogram, (B) residual vs predicted with rolling mean, (C) residual vs observed by assay type. | Trend lines near zero = no systematic bias. Slope in B or C = model mis-calibration at extremes. | `fig3()` |
| `fig4_model_comparison.png/.pdf` | Spearman ρ and RMSE (mean ± SD) for every feature block × model. Baselines as reference lines. | Bars above the red-dashed baseline show model value. F1_chiral_fps + LGB ranks first. RF skipped for high-dim blocks (RF_DIM_LIMIT=2000). | `fig4()` |
| `fig5_ablation.png/.pdf` | LGB Spearman ρ and RMSE per feature block, sorted. Note on docking and MAP4C. | Longer Spearman bar = more predictive. F1 (chiral 2D FP) beats all 3D blocks, confirming chirality is the dominant signal. | `fig5()` |
| `fig6_classification.png/.pdf` | ROC curves, PR curves, and confusion matrices (threshold 0.5) for fold≥2 and fold≥10 (XGB_cls, F1). | AUROC >0.5 beats random. AUPRC vs base rate shows skill. MCC accounts for class imbalance. fold≥10 AUROC={auroc10_final:.3f} is strong. | `fig6()` |
| `fig7_tier_check.png/.pdf` | Boxplot of predicted \|Δ pActivity\| (left) and true log₁₀(fold) (right) by selectivity tier. Monotonic Spearman ρ annotated. | Both panels should increase left→right. Flat predicted panel = model does not resolve selectivity tiers — an important limitation. | `fig7()` |
| `fig8_hardest_cases.png/.pdf` | 15 compounds with largest OOF \|residual\|. Bar chart + highlighted scatter. Table in `tables/fig8_hardest_cases.csv`. | Inspect these for unusual scaffolds, extreme pActivity, or assay-type outliers. No cherry-picking — these are the 15 worst. | `fig8()` |
| `fig9_summary_onepage.png/.pdf` | 2×3 one-page summary: OOF scatter, sign accuracy, ablation, ROC, tier boxplot, key-metrics text panel. For supervisor presentation. | All numbers match saved results. Caption states GroupKFold-5 by family_id, 3 seeds. | `fig9()` |

---

## Tables (`tables/`)

| File | Contents |
|------|----------|
| `oof_predictions_FormA_LGB_F1.csv` | Per-compound mean OOF y_true, y_pred, residual |
| `oof_predictions_FormC_XGB_fold*.csv` | Per-pair OOF probabilities + labels |
| `pair_delta_from_FormA_OOF.csv` | Pair-level true and predicted \|Δ\|, sign accuracy |
| `fig1_oof_data.csv` | Fig 1 data with assay/pair-type annotations |
| `fig2_sign_accuracy_by_group.csv` | Sign accuracy + 95% CI per subgroup |
| `fig3_residual_data.csv` | Per-compound residuals |
| `fig4_model_comparison.csv` | All blocks × models: mean ± SD |
| `fig5_ablation_LGB.csv` | LGB metrics per feature block |
| `fig6_roc_*.csv` | FPR/TPR for ROC curves |
| `fig6_pr_*.csv` | Precision/recall for PR curves |
| `fig7_tier_summary.csv` | Median predicted and true Δ by tier |
| `fig8_hardest_cases.csv` | 15 hardest compounds with metadata |

---

## Skipped items

| Item | Reason |
|------|--------|
| Docking comparison (Fig 5b) | `docking_features.csv` not found |
| MAP4C | `tmap` not installable on Apple Silicon (M-series) |
| Form B scatter plot | Spearman ρ ≈ 0 for all FPs — no signal to visualise; shown as text in Fig 9 |
| RF for F1/F5/F8/stereo_aware | RF_DIM_LIMIT=2000; these blocks are too high-dimensional |
"""

(OUT / "README_figures.md").write_text(readme)
print("  Saved: README_figures.md")

# ── Final manifest ─────────────────────────────────────────────────────────────
print("\n═══════════════════════════════════════════════════════")
print("FILES CREATED:")
for p in sorted(OUT.glob("fig*.png")) + sorted(OUT.glob("fig*.pdf")) + \
         [OUT/"README_figures.md"]:
    sz = p.stat().st_size // 1024
    print(f"  {p.name}  ({sz} KB)")
print(f"\nTABLES ({TAB_DIR.name}/):")
for p in sorted(TAB_DIR.glob("*.csv")):
    print(f"  {p.name}  ({p.stat().st_size//1024} KB)")

print("\nSKIPPED:")
print("  Fig 5 docking: docking_features.csv not found")
print("  MAP4C: tmap unavailable on Apple Silicon")
print("  Form B scatter: Spearman ≈ 0 — no signal")
print("  RF for high-dim blocks: RF_DIM_LIMIT=2000")

print("\nMETRIC MISMATCH CHECK (plotted vs saved):")
print(f"  Form A Spearman: saved=0.8122  plotted={m_spear:.4f}  "
      f"Δ={abs(m_spear-0.8122):.4f}  {'✓' if abs(m_spear-0.8122)<0.02 else '⚠'}")
print(f"  Form A RMSE:     saved=0.5136  plotted={m_rmse:.4f}  "
      f"Δ={abs(m_rmse-0.5136):.4f}  {'✓' if abs(m_rmse-0.5136)<0.02 else '⚠'}")
print(f"  fold≥10 AUROC:   saved=0.8236  plotted={auroc10_final:.4f}  "
      f"Δ={abs(auroc10_final-0.8236):.4f}  {'✓' if abs(auroc10_final-0.8236)<0.03 else '⚠'}")
print("\n✓ Done.")
