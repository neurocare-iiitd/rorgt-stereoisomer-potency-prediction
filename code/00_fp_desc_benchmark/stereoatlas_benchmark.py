"""
stereoatlas_benchmark.py
─────────────────────────────────────────────────────────────────────────────
StereoAtlas ROR-γ: PyDescC* Mapping, Four-Tool Benchmark,
n=1/n=2 Stereocentre Analysis
─────────────────────────────────────────────────────────────────────────────
"""

import time, warnings, difflib, os, subprocess
import numpy as np
import pandas as pd
from pathlib import Path
from scipy.spatial.distance import cosine as scipy_cosine
from sklearn.preprocessing import MinMaxScaler
from rdkit import Chem
from rdkit.Chem import AllChem, Descriptors
from rdkit.Chem.EnumerateStereoisomers import (
    EnumerateStereoisomers, StereoEnumerationOptions)
from rdkit.ML.Descriptors import MoleculeDescriptors
MolecularDescriptorCalculator = MoleculeDescriptors.MolecularDescriptorCalculator
try:
    from mordred import Calculator as MordredCalc
    from mordred import descriptors as mordred_descs
    HAS_MORDRED = True
except ImportError:
    HAS_MORDRED = False

warnings.filterwarnings("ignore")

# ─────────────────────────────────────────────────────────────────────────────
# PATHS
# ─────────────────────────────────────────────────────────────────────────────
BASE_FP_DESC = Path("/Users/saisaran/Desktop/M.tech_desc_fp/all_fp_desc_1")
BASE_PYDESCC = Path("/Users/saisaran/Desktop/M.Tech_IP/ChemBL_SQL/"
                    "All_species_v3/descriptor_results/pydescriptor/"
                    "pydescriptorc_3D_results_merged.csv")
BASE_PAIRS   = Path("/Users/saisaran/Desktop/M.Tech_IP/ChemBL_SQL/"
                    "All_species_v3/outputs/true_isomers/TRUE_ISOMER_PAIRS.csv")
VPAIRS       = Path("/Users/saisaran/Desktop/M.Tech_IP/ChemBL_SQL/"
                    "All_species_v3/outputs/all_pairs_analysis_full/"
                    "verified_pairs_1029.csv")
TANIMOTO_DIR = BASE_FP_DESC / "tanimoto_results"
DESC_DIR     = BASE_FP_DESC / "descriptors"
FP_DIR       = BASE_FP_DESC / "fingerprints"
BASE_OUT     = Path("/Users/saisaran/Desktop/M.tech_desc_fp/tanimoto_benchmark")
PADEL_JAR    = Path("/opt/homebrew/Caskroom/miniforge/base/envs/descriptor_env"
                    "/lib/python3.11/site-packages/padelpy/PaDEL-Descriptor/"
                    "PaDEL-Descriptor.jar")

for d in [BASE_OUT, BASE_OUT/"generated_mol2", BASE_OUT/"generated_sdf"]:
    d.mkdir(parents=True, exist_ok=True)

log_lines = []
def log(msg):
    print(msg, flush=True)
    log_lines.append(msg)

log(f"stereoatlas_benchmark started: {time.strftime('%Y-%m-%d %H:%M')}")

# ─────────────────────────────────────────────────────────────────────────────
# HELPERS
# ─────────────────────────────────────────────────────────────────────────────
def minmax_tanimoto(a, b):
    """MinMax Tanimoto for real-valued normalised vectors [0,1]."""
    num = np.sum(np.minimum(a, b))
    den = np.sum(np.maximum(a, b))
    return float(num / den) if den > 0 else np.nan

def tanimoto_binary(a, b):
    a = np.asarray(a, dtype=bool); b = np.asarray(b, dtype=bool)
    c11 = np.sum(a & b); c10 = np.sum(a & ~b); c01 = np.sum(~a & b)
    d = c11 + c10 + c01
    return float(c11 / d) if d > 0 else np.nan

def load_matrix(fpath):
    df = pd.read_csv(fpath)
    id_col = next((c for c in df.columns if 'chembl_id' in c.lower()), df.columns[0])
    df[id_col] = df[id_col].astype(str).str.strip()
    return df.set_index(id_col).apply(pd.to_numeric, errors="coerce")

# ─────────────────────────────────────────────────────────────────────────────
# PHASE 0 — LOAD EXISTING RESULTS
# ─────────────────────────────────────────────────────────────────────────────
log("\n\n╔══════════════════════════════════════════════════════╗")
log("║  PHASE 0 — LOAD EXISTING RESULTS                   ║")
log("╚══════════════════════════════════════════════════════╝")

# ── 0.1 Inventory all_fp_desc_1
log("\n── STEP 0.1: Inventory all_fp_desc_1 ──")
inv_rows = []
for f in sorted(BASE_FP_DESC.rglob("*.csv")):
    try:
        df_tmp = pd.read_csv(f, nrows=1)
        nrows  = sum(1 for _ in open(f)) - 1
        ncols  = df_tmp.shape[1]
        cols5  = list(df_tmp.columns[:5])
        # Categorise
        cols_lower = [c.lower() for c in df_tmp.columns]
        if any(x in cols_lower for x in ['tanimoto','fp_id','fp_name']):
            cat = "FP_RESULT"
        elif any(x in cols_lower for x in ['cosine_sim','descriptor_set']):
            cat = "DESC_RESULT"
        elif ncols > 20 and any(x in str(f) for x in ['rdkit','mordred','padel','desc']):
            cat = "RAW_DESC"
        else:
            cat = "OTHER"
        inv_rows.append({"file": f.name, "rows": nrows, "cols": ncols,
                         "category": cat, "key_cols": str(cols5)})
        log(f"  {cat:12} | {nrows:5}×{ncols:6} | {f.name}")
    except Exception as e:
        log(f"  ERROR: {f.name}: {e}")

df_inv = pd.DataFrame(inv_rows)

# ── 0.2 Load descriptor tanimoto (E1) and FP tanimoto (E2)
log("\n── STEP 0.2/0.3: Load pre-computed Tanimoto results ──")

df_e1 = pd.read_csv(TANIMOTO_DIR / "E1_descriptor_similarity_1029.csv")
df_e1["id1"] = df_e1["id1"].astype(str).str.strip()
df_e1["id2"] = df_e1["id2"].astype(str).str.strip()
log(f"  E1 descriptor similarity: {df_e1.shape}")

df_e2 = pd.read_csv(TANIMOTO_DIR / "E2_fingerprint_similarity_1029.csv")
df_e2["id1"] = df_e2["id1"].astype(str).str.strip()
df_e2["id2"] = df_e2["id2"].astype(str).str.strip()
log(f"  E2 fingerprint similarity: {df_e2.shape}")

# Per-FP summary
log("\n  FP Summary (E2):")
fp_summ = df_e2.groupby("fp_id").apply(lambda g: pd.Series({
    "N_blind":   int((g["tanimoto"] >= 0.9999).sum()),
    "pct_blind": round(100*(g["tanimoto"] >= 0.9999).mean(), 1),
    "mean_T":    round(g["tanimoto"].mean(), 4),
    "min_T":     round(g["tanimoto"].min(), 4),
})).reset_index()
log(fp_summ.to_string(index=False))

# ── 0.4 Load pair index (verified_pairs_1029 = primary)
log("\n── STEP 0.4: Load pair index ──")
df_pairs = pd.read_csv(VPAIRS)
df_pairs["id1"] = df_pairs["id1"].astype(str).str.strip()
df_pairs["id2"] = df_pairs["id2"].astype(str).str.strip()
# rename classification → tier for clarity
if "classification" in df_pairs.columns and "tier" not in df_pairs.columns:
    df_pairs = df_pairs.rename(columns={"classification": "tier"})
n_unique = len(set(df_pairs["id1"]) | set(df_pairs["id2"]))
log(f"  ROR-γ pairs  : {len(df_pairs)}")
log(f"  Unique compounds: {n_unique}")
all_ror_ids = set(df_pairs["id1"]) | set(df_pairs["id2"])

# ─────────────────────────────────────────────────────────────────────────────
# PHASE 1 — PyDescC* MAPPING AND MINMAX TANIMOTO
# ─────────────────────────────────────────────────────────────────────────────
log("\n\n╔══════════════════════════════════════════════════════╗")
log("║  PHASE 1 — PyDescC* TANIMOTO                        ║")
log("╚══════════════════════════════════════════════════════╝")

# ── 1.1 Load PyDescC*
log("\n── STEP 1.1: Load PyDescC* ──")
df_pydc = pd.read_csv(BASE_PYDESCC)
id_col_pydc = "compound_chembl_id"
df_pydc[id_col_pydc] = df_pydc[id_col_pydc].astype(str).str.strip()
df_pydc = df_pydc.set_index(id_col_pydc)
pydc_all_cols = df_pydc.columns.tolist()
log(f"  PyDescC* loaded: {df_pydc.shape[0]} compounds × {len(pydc_all_cols)} descriptors")
log(f"  First 5 descriptor names: {pydc_all_cols[:5]}")

n_covered = len(set(df_pydc.index) & all_ror_ids)
log(f"  ROR-γ coverage: {n_covered}/{len(all_ror_ids)}")
missing_pydc = all_ror_ids - set(df_pydc.index)
if missing_pydc:
    log(f"  Missing {len(missing_pydc)} compounds from PyDescC*")
    (BASE_OUT / "pydescc_missing_compounds.txt").write_text("\n".join(sorted(missing_pydc)))

# ── 1.2 Zero-variance descriptor identification
log("\n── STEP 1.2: Zero-variance descriptors ──")
df_pydc_num = df_pydc.apply(pd.to_numeric, errors="coerce")
col_std = df_pydc_num.std(axis=0)
zero_var_cols = col_std[col_std == 0].index.tolist()
usable_cols   = col_std[col_std > 0].index.tolist()
log(f"  Zero-variance: {len(zero_var_cols)}")
log(f"  Usable descriptors: {len(usable_cols)}")

# ── 1.3 Fit MinMaxScaler on all ROR-γ compounds
log("\n── STEP 1.3: Fit MinMaxScaler on PyDescC* ──")
df_pydc_use = df_pydc_num[usable_cols].copy()
# Impute column medians before scaling
for col in usable_cols:
    if df_pydc_use[col].isna().any():
        df_pydc_use[col] = df_pydc_use[col].fillna(df_pydc_use[col].median())

scaler_pydc = MinMaxScaler()
mat_pydc_scaled = pd.DataFrame(
    scaler_pydc.fit_transform(df_pydc_use),
    index=df_pydc_use.index,
    columns=usable_cols
)
log(f"  Scaled matrix: {mat_pydc_scaled.shape}")

# ── 1.4 Compute MinMax Tanimoto for all 1,029 pairs
log("\n── STEP 1.4: Compute PyDescC* MinMax Tanimoto ──")
pydc_rows = []
for _, pair in df_pairs.iterrows():
    id1, id2 = str(pair["id1"]), str(pair["id2"])
    avail = (id1 in mat_pydc_scaled.index) and (id2 in mat_pydc_scaled.index)
    row = {
        "id1": id1, "id2": id2,
        "family_id":      pair.get("family_id", ""),
        "fold_difference": pair.get("fold_difference", np.nan),
        "tier":           pair.get("tier", ""),
        "n_stereocenters":pair.get("n_stereocenters", np.nan),
        "pydescc_available": avail,
    }
    if not avail:
        row.update({"tanimoto_pydescc": np.nan, "n_sensitive": np.nan,
                    "pct_sensitive": np.nan, "stereo_blind": np.nan})
    else:
        a = mat_pydc_scaled.loc[id1].values
        b = mat_pydc_scaled.loc[id2].values
        t = minmax_tanimoto(a, b)
        n_sens = int(np.sum(np.abs(a - b) > 1e-6))
        pct_s  = round(100 * n_sens / len(usable_cols), 2)
        row.update({"tanimoto_pydescc": round(t, 6),
                    "n_sensitive":      n_sens,
                    "pct_sensitive":    pct_s,
                    "stereo_blind":     bool(t >= 0.9999)})
    pydc_rows.append(row)

df_pydc_tan = pd.DataFrame(pydc_rows)
df_pydc_tan.to_csv(BASE_OUT / "pydescc_tanimoto_all_pairs.csv", index=False)

avail_mask = df_pydc_tan["pydescc_available"]
n_blind = int(df_pydc_tan.loc[avail_mask, "stereo_blind"].sum())
mean_t  = df_pydc_tan.loc[avail_mask, "tanimoto_pydescc"].mean()
mean_s  = df_pydc_tan.loc[avail_mask, "pct_sensitive"].mean()
log(f"  PyDescC* | N_blind: {n_blind} | pct_blind: {100*n_blind/avail_mask.sum():.1f}% "
    f"| mean_T: {mean_t:.4f} | mean_%_sens: {mean_s:.2f}%")

# ── 1.5 PyDescC* discriminating descriptor identification
log("\n── STEP 1.5: Per-descriptor discriminating power ──")
disc_counts = {c: {"n_pairs": 0, "deltas": []} for c in usable_cols}
for _, pair in df_pairs.iterrows():
    id1, id2 = str(pair["id1"]), str(pair["id2"])
    if id1 not in mat_pydc_scaled.index or id2 not in mat_pydc_scaled.index:
        continue
    a = mat_pydc_scaled.loc[id1].values
    b = mat_pydc_scaled.loc[id2].values
    deltas = np.abs(a - b)
    for j, c in enumerate(usable_cols):
        if deltas[j] > 1e-6:
            disc_counts[c]["n_pairs"] += 1
            disc_counts[c]["deltas"].append(deltas[j])

disc_rows = []
for c, d in disc_counts.items():
    disc_rows.append({
        "descriptor_name":       c,
        "n_pairs_differentiated": d["n_pairs"],
        "pct_pairs":              round(100 * d["n_pairs"] / len(df_pairs), 2),
        "mean_abs_delta":         round(float(np.mean(d["deltas"])), 6) if d["deltas"] else 0.0,
    })
df_disc = pd.DataFrame(disc_rows).sort_values("n_pairs_differentiated", ascending=False)
df_disc.to_csv(BASE_OUT / "pydescc_discriminating_descriptors.csv", index=False)
log("  Top 20 discriminating PyDescC* descriptors:")
log(df_disc.head(20)[["descriptor_name","n_pairs_differentiated","pct_pairs","mean_abs_delta"]].to_string(index=False))

# ─────────────────────────────────────────────────────────────────────────────
# PHASE 2 — FOUR-TOOL BENCHMARK AND OVERLAP
# ─────────────────────────────────────────────────────────────────────────────
log("\n\n╔══════════════════════════════════════════════════════╗")
log("║  PHASE 2 — FOUR-TOOL BENCHMARK                      ║")
log("╚══════════════════════════════════════════════════════╝")

# ── 2.1 Build unified benchmark table
log("\n── STEP 2.1: Build unified benchmark table ──")
bench = df_pairs[["rank","family_id","id1","id2","fold_difference","tier",
                  "n_stereocenters","activity_type"]].copy()

# Descriptor Tanimoto columns from E1
for desc_set in df_e1["descriptor_set"].unique():
    sub = df_e1[df_e1["descriptor_set"] == desc_set][["id1","id2","tanimoto_cont","cosine_sim","pct_sensitive"]].copy()
    col_t = f"T_{desc_set}"
    col_c = f"cos_{desc_set}"
    col_s = f"pct_sens_{desc_set}"
    sub = sub.rename(columns={"tanimoto_cont": col_t, "cosine_sim": col_c, "pct_sensitive": col_s})
    bench = bench.merge(sub, on=["id1","id2"], how="left")

# PyDescC* columns
bench = bench.merge(
    df_pydc_tan[["id1","id2","tanimoto_pydescc","pct_sensitive","stereo_blind"]].rename(
        columns={"tanimoto_pydescc":"T_PyDescC",
                 "pct_sensitive":"pct_sens_PyDescC",
                 "stereo_blind":"blind_PyDescC"}),
    on=["id1","id2"], how="left")

# FP Tanimoto columns from E2
for fp_id in df_e2["fp_id"].unique():
    sub = df_e2[df_e2["fp_id"] == fp_id][["id1","id2","tanimoto"]].copy()
    sub = sub.rename(columns={"tanimoto": f"T_{fp_id}"})
    bench = bench.merge(sub, on=["id1","id2"], how="left")

# Best descriptor T (lowest = most discriminating)
desc_t_cols_3d = [c for c in bench.columns if c.startswith("T_") and
                  any(x in c for x in ["3D","PyDescC","PaDEL_TDB"])]
if desc_t_cols_3d:
    bench["best_desc3D_T"]    = bench[desc_t_cols_3d].min(axis=1)
    bench["best_desc3D_tool"] = bench[desc_t_cols_3d].idxmin(axis=1)

fp_t_cols = [c for c in bench.columns if c.startswith("T_FP") or c.startswith("T_P0")]
if fp_t_cols:
    bench["best_fp_T"]    = bench[fp_t_cols].min(axis=1)
    bench["best_fp_name"] = bench[fp_t_cols].idxmin(axis=1)

bench.to_csv(BASE_OUT / "four_tool_benchmark_all_pairs.csv", index=False)
log(f"  Benchmark table: {bench.shape}")

# ── 2.2 Summary table
log("\n── STEP 2.2: Summary table ──")
log("\n" + "═"*70)
log("  FOUR-TOOL DESCRIPTOR BENCHMARK — ROR-γ, 1,029 PAIRS")
log("═"*70)
log(f"  {'Tool':<20} │ {'N_desc':>7} │ {'N_blind':>7} │ {'%_blind':>7} │ {'mean_T':>7} │ {'mean_%sens':>10}")
log("  " + "─"*67)

# Pull from E1 and PyDescC
for ds, tool_label, n_desc_total in [
    ("PyDescC",          "PyDescC*",      len(usable_cols)),
    ("RDKit_3D_RDF",     "RDKit 3D RDF",  210),
    ("RDKit_3D_MORSE",   "RDKit 3D MORSE",224),
    ("RDKit_3D_WHIM",    "RDKit 3D WHIM", 114),
    ("RDKit_3D_GETAWAY", "RDKit 3D GETAWAY",273),
    ("RDKit_3D_Shape",   "RDKit 3D Shape", 11),
    ("RDKit_3D_AC3D",    "RDKit 3D AC3D",  80),
    ("RDKit_2D",         "RDKit 2D",       217),
    ("Mordred_all",      "Mordred 2D",    1491),
    ("PaDEL_TDB",        "PaDEL TDB 3D",16523),
]:
    if ds == "PyDescC":
        sub = df_pydc_tan[df_pydc_tan["pydescc_available"]]
        if len(sub) == 0: continue
        n_b = int(sub["stereo_blind"].sum())
        m_t = sub["tanimoto_pydescc"].mean()
        m_s = sub["pct_sensitive"].mean()
    else:
        sub = df_e1[df_e1["descriptor_set"] == ds]
        if len(sub) == 0: continue
        t_col = "tanimoto_cont"
        n_b = int((sub[t_col] >= 0.9999).sum())
        m_t = sub[t_col].mean()
        m_s = sub["pct_sensitive"].mean()
    pct_b = round(100 * n_b / len(sub), 1)
    log(f"  {tool_label:<20} │ {n_desc_total:>7} │ {n_b:>7} │ {pct_b:>6.1f}% │ {m_t:>7.4f} │ {m_s:>9.2f}%")

log("═"*70)
log("  FINGERPRINT BENCHMARK")
log("═"*70)
log(f"  {'FP':<24} │ {'N_bits':>6} │ {'N_blind':>7} │ {'%_blind':>7} │ {'mean_T':>7} │ {'min_T':>7}")
log("  " + "─"*67)
e4 = pd.read_csv(TANIMOTO_DIR / "E4_stereo_sensitive_fingerprints.csv")
for _, row in e4.sort_values("pct_blind").iterrows():
    log(f"  {row['fp_id']:<24} │ {row['total_bits']:>6} │ "
        f"{row['n_pairs_blind']:>7} │ {row['pct_blind']:>6.1f}% │ "
        f"{row['mean_tanimoto']:>7.4f} │ {row['min_tanimoto']:>7.4f}")
log("═"*70)

# ── 2.3 Descriptor overlap — four tools
log("\n── STEP 2.3: Descriptor overlap — four tools ──")

# Collect column names per tool
tool_cols = {
    "RDKit":    set(),
    "Mordred":  set(),
    "PaDEL":    set(),
    "PyDescC":  set(usable_cols),
}
desc_file_map = {
    "RDKit":   [DESC_DIR/"rdkit_2d_217_1735_clean_217.csv",
                DESC_DIR/"rdkit_3d_shape_11_1735.csv",
                DESC_DIR/"rdkit_3d_ac3d_80_1735.csv",
                DESC_DIR/"rdkit_3d_rdf_210_1735.csv",
                DESC_DIR/"rdkit_3d_whim_114_1735.csv",
                DESC_DIR/"rdkit_3d_getaway_273_1735.csv",
                DESC_DIR/"rdkit_3d_morse_224_1735.csv"],
    "Mordred": [DESC_DIR/"mordred_all_1826_1735_clean_1491.csv"],
    "PaDEL":   [DESC_DIR/"padel_3d_tdb_16523_1735.csv"],
}
for tool, files in desc_file_map.items():
    for f in files:
        if f.exists():
            cols = [c for c in pd.read_csv(f, nrows=1).columns if c != "chembl_id"]
            tool_cols[tool].update(cols)

R, M, P, D = (tool_cols["RDKit"], tool_cols["Mordred"],
               tool_cols["PaDEL"],  tool_cols["PyDescC"])
Rl = {c.lower() for c in R}; Ml = {c.lower() for c in M}
Pl = {c.lower() for c in P}; Dl = {c.lower() for c in D}

def intersect(sets_lower, exclude_lower, original_sets):
    result = set.intersection(*sets_lower)
    for ex in exclude_lower:
        result -= ex
    # map back to original case from first set
    return result

# Exact (lowercase) overlaps
regions = {
    "RDKit only":             Rl - Ml - Pl - Dl,
    "PaDEL only":             Pl - Rl - Ml - Dl,
    "Mordred only":           Ml - Rl - Pl - Dl,
    "PyDescC* only":          Dl - Rl - Ml - Pl,
    "RDKit ∩ PaDEL":         (Rl & Pl) - Ml - Dl,
    "RDKit ∩ Mordred":       (Rl & Ml) - Pl - Dl,
    "RDKit ∩ PyDescC*":      (Rl & Dl) - Ml - Pl,
    "PaDEL ∩ Mordred":       (Pl & Ml) - Rl - Dl,
    "PaDEL ∩ PyDescC*":      (Pl & Dl) - Rl - Ml,
    "Mordred ∩ PyDescC*":    (Ml & Dl) - Rl - Pl,
    "RDKit ∩ PaDEL ∩ Mordred": (Rl & Pl & Ml) - Dl,
    "RDKit ∩ PaDEL ∩ PyDescC*":(Rl & Pl & Dl) - Ml,
    "RDKit ∩ Mordred ∩ PyDescC*":(Rl & Ml & Dl) - Pl,
    "PaDEL ∩ Mordred ∩ PyDescC*":(Pl & Ml & Dl) - Rl,
    "All four":               Rl & Ml & Pl & Dl,
}

log("\n  ┌──────────────────────────────────────┬───────┬───────────────────────────┐")
log("  │ Region                               │ Count │ Example names (first 3)   │")
log("  ├──────────────────────────────────────┼───────┼───────────────────────────┤")
overlap_rows = []
for region, names_lower in regions.items():
    examples = list(names_lower)[:3]
    log(f"  │ {region:<36} │ {len(names_lower):>5} │ {str(examples)[:25]:<25} │")
    overlap_rows.append({"region": region, "count": len(names_lower),
                         "examples": "; ".join(list(names_lower)[:5])})
log("  └──────────────────────────────────────┴───────┴───────────────────────────┘")

df_overlap_exact = pd.DataFrame(overlap_rows)
df_overlap_exact.to_csv(BASE_OUT / "descriptor_overlap_exact.csv", index=False)

# Fuzzy matches (SequenceMatcher, ratio > 0.85) — RDKit vs PyDescC* (most novel pair)
log("\n  Computing fuzzy matches (RDKit ↔ PyDescC*) ...")
fuzzy_rows = []
r_list = list(R); d_list = list(D)
for r_name in r_list:
    for d_name in d_list:
        ratio = difflib.SequenceMatcher(None, r_name.lower(), d_name.lower()).ratio()
        if ratio > 0.85 and r_name.lower() != d_name.lower():
            fuzzy_rows.append({"RDKit_name": r_name, "PyDescC_name": d_name,
                                "match_score": round(ratio, 3)})
df_fuzzy = pd.DataFrame(fuzzy_rows).sort_values("match_score", ascending=False)
df_fuzzy.to_csv(BASE_OUT / "descriptor_overlap_fuzzy.csv", index=False)
log(f"  Fuzzy matches (RDKit ↔ PyDescC*, ratio>0.85): {len(df_fuzzy)}")

# All-four overlap detail
all_four_names = regions["All four"]
df_all_four = pd.DataFrame({"descriptor_lower": list(all_four_names)})
df_all_four.to_csv(BASE_OUT / "descriptor_overlap_all_four.csv", index=False)
log(f"  All-four exact: {len(all_four_names)}")

# ── 2.4 Correlation for overlapping descriptors
log("\n── STEP 2.4: Tanimoto correlation for overlapping descriptors ──")
# RDKit ∩ Mordred is the largest overlap — compute per-pair per-descriptor tanimoto correlation
rm_shared = list((Rl & Ml) - Pl - Dl)[:50]  # cap at 50 for speed
corr_rows = []
if rm_shared:
    mat_r = load_matrix(DESC_DIR / "rdkit_2d_217_1735_clean_217.csv")
    mat_m = load_matrix(DESC_DIR / "mordred_all_1826_1735_clean_1491.csv")
    mat_r.index = mat_r.index.astype(str).str.strip()
    mat_m.index = mat_m.index.astype(str).str.strip()

    for d_name_l in rm_shared:
        # find actual column (case-sensitive) in each tool
        r_col = next((c for c in mat_r.columns if c.lower() == d_name_l), None)
        m_col = next((c for c in mat_m.columns if c.lower() == d_name_l), None)
        if r_col is None or m_col is None: continue

        tan_r, tan_m = [], []
        for _, pair in df_pairs.iterrows():
            id1, id2 = str(pair["id1"]), str(pair["id2"])
            if id1 not in mat_r.index or id2 not in mat_r.index: continue
            if id1 not in mat_m.index or id2 not in mat_m.index: continue
            vr1, vr2 = mat_r.loc[id1, r_col], mat_r.loc[id2, r_col]
            vm1, vm2 = mat_m.loc[id1, m_col], mat_m.loc[id2, m_col]
            if any(pd.isna([vr1,vr2,vm1,vm2])): continue
            # Per-pair per-descriptor tanimoto = |v1-v2|/(max(v1,v2)+eps)
            tan_r.append(abs(vr1 - vr2) / (max(abs(vr1), abs(vr2)) + 1e-9))
            tan_m.append(abs(vm1 - vm2) / (max(abs(vm1), abs(vm2)) + 1e-9))

        if len(tan_r) > 5:
            from scipy.stats import pearsonr
            corr, _ = pearsonr(tan_r, tan_m)
            corr_rows.append({"descriptor": d_name_l, "RDKit_col": r_col,
                               "Mordred_col": m_col, "pearson_r": round(corr,4),
                               "n_pairs": len(tan_r)})

df_corr = pd.DataFrame(corr_rows).sort_values("pearson_r", ascending=False)
df_corr.to_csv(BASE_OUT / "overlapping_desc_tanimoto_correlation.csv", index=False)
if len(df_corr):
    log("  Top 10 highest correlation (RDKit vs Mordred for shared descriptors):")
    log(df_corr.head(10).to_string(index=False))
    log("  Bottom 5 lowest correlation:")
    log(df_corr.tail(5).to_string(index=False))

# ─────────────────────────────────────────────────────────────────────────────
# PHASE 3 — n=1 AND n=2 STEREOCENTRE ANALYSIS
# ─────────────────────────────────────────────────────────────────────────────
log("\n\n╔══════════════════════════════════════════════════════╗")
log("║  PHASE 3 — n=1 / n=2 ANALYSIS                      ║")
log("╚══════════════════════════════════════════════════════╝")

# ── 3.1 Filter by stereocentre count
log("\n── STEP 3.1: Filter by n_stereocenters ──")
pairs_n1 = df_pairs[df_pairs["n_stereocenters"] == 1].copy()
pairs_n2 = df_pairs[df_pairs["n_stereocenters"] == 2].copy()
log(f"  n=1 pairs: {len(pairs_n1)} | families: {pairs_n1['family_id'].nunique()}")
log(f"  n=2 pairs: {len(pairs_n2)} | families: {pairs_n2['family_id'].nunique()}")

# ── 3.2 n=2 completeness audit
log("\n── STEP 3.2: n=2 completeness audit ──")

# Build SMILES map
smiles_map = {}
for _, r in df_pairs.iterrows():
    smiles_map[str(r["id1"])] = str(r["smi1"])
    smiles_map[str(r["id2"])] = str(r["smi2"])

# Per-family: find all member compounds
fam_members = {}
for _, r in df_pairs.iterrows():
    fam = r["family_id"]
    if fam not in fam_members:
        fam_members[fam] = set()
    fam_members[fam].add(str(r["id1"]))
    fam_members[fam].add(str(r["id2"]))

n2_fams = pairs_n2["family_id"].unique()
audit_rows = []
generated_compounds = []

for fam_id in n2_fams:
    members = list(fam_members.get(fam_id, set()))
    n_existing = len(members)

    # Assign stereo labels via RDKit
    member_labels = {}
    representative_smi = None
    for cid in members:
        smi = smiles_map.get(cid)
        if not smi: continue
        try:
            mol = Chem.MolFromSmiles(smi)
            if mol is None: continue
            if representative_smi is None:
                representative_smi = smi
            centres = Chem.FindMolChiralCenters(mol, includeUnassigned=True)
            label = tuple(sorted((idx, rs) for idx, rs in centres))
            member_labels[cid] = label
        except: pass

    existing_labels = set(member_labels.values())
    existing_pairs_in_csv = len(pairs_n2[pairs_n2["family_id"] == fam_id])

    # Enumerate all 4 theoretical stereoforms from flat SMILES
    all_theoretical_labels = set()
    if representative_smi:
        try:
            mol_flat = Chem.MolFromSmiles(
                Chem.MolToSmiles(Chem.MolFromSmiles(representative_smi),
                                 isomericSmiles=False))
            opts = StereoEnumerationOptions(unique=True, onlyStereoGroups=False)
            all_isos = list(EnumerateStereoisomers(mol_flat, options=opts))
            for iso in all_isos:
                centres = Chem.FindMolChiralCenters(iso, includeUnassigned=True)
                lbl = tuple(sorted((idx, rs) for idx, rs in centres))
                all_theoretical_labels.add(lbl)
        except: pass

    n_theoretical = len(all_theoretical_labels) if all_theoretical_labels else 4
    n_theoretical_pairs = n_theoretical * (n_theoretical - 1) // 2
    missing_labels = all_theoretical_labels - existing_labels
    n_missing_pairs = n_theoretical_pairs - existing_pairs_in_csv

    audit_rows.append({
        "family_id":          fam_id,
        "n_existing":         n_existing,
        "n_theoretical":      n_theoretical,
        "existing_combos":    str(list(existing_labels)[:2]),
        "missing_combos":     str(list(missing_labels)[:2]),
        "n_csv_pairs":        existing_pairs_in_csv,
        "n_theoretical_pairs":n_theoretical_pairs,
        "n_missing_pairs":    n_missing_pairs,
        "complete":           n_existing >= n_theoretical,
    })

    # ── 3.3 Generate missing stereoforms
    if missing_labels and representative_smi:
        mol_flat = Chem.MolFromSmiles(
            Chem.MolToSmiles(Chem.MolFromSmiles(representative_smi),
                             isomericSmiles=False))
        opts = StereoEnumerationOptions(unique=True, onlyStereoGroups=False)
        all_isos = list(EnumerateStereoisomers(mol_flat, options=opts))

        for iso in all_isos:
            centres = Chem.FindMolChiralCenters(iso, includeUnassigned=True)
            lbl = tuple(sorted((idx, rs) for idx, rs in centres))
            if lbl not in existing_labels:
                lbl_str = "_".join(f"{i}{r}" for i, r in lbl)
                gen_id  = f"GEN_{fam_id[:12]}_{lbl_str}"
                iso_smi = Chem.MolToSmiles(iso, isomericSmiles=True)

                # 3D conformer
                try:
                    mol_h = Chem.AddHs(iso)
                    p = AllChem.ETKDGv3(); p.randomSeed = 42
                    r = AllChem.EmbedMolecule(mol_h, p)
                    if r == -1:
                        p2 = AllChem.ETKDGv3(); p2.randomSeed = 42
                        p2.useRandomCoords = True
                        AllChem.EmbedMolecule(mol_h, p2)
                    AllChem.MMFFOptimizeMolecule(mol_h, maxIters=500)
                    mol_3d = Chem.RemoveHs(mol_h)
                    has_conf = mol_3d.GetNumConformers() > 0
                except:
                    mol_3d = iso; has_conf = False

                # Save SDF
                if has_conf:
                    try:
                        from rdkit.Chem import SDWriter
                        sdf_path = BASE_OUT / "generated_sdf" / f"{gen_id}.sdf"
                        w = SDWriter(str(sdf_path))
                        mol_3d.SetProp("_Name", gen_id)
                        w.write(mol_3d); w.close()
                    except: pass

                generated_compounds.append({
                    "gen_id":              gen_id,
                    "family_id":           fam_id,
                    "stereo_label":        str(lbl),
                    "smiles_with_stereo":  iso_smi,
                    "source":              "ETKDG_generated",
                    "has_experimental_activity": False,
                    "has_3d_conf":         has_conf,
                })

df_audit = pd.DataFrame(audit_rows)
df_audit.to_csv(BASE_OUT / "n2_family_completeness_audit.csv", index=False)
n_complete = int(df_audit["complete"].sum())
log(f"  n=2 families — complete (all stereoforms): {n_complete}")
log(f"  n=2 families — partial                   : {len(df_audit)-n_complete}")
log(f"  Structures generated                      : {len(generated_compounds)}")

# ── 3.4 Compute descriptors for generated compounds
log("\n── STEP 3.4: Compute descriptors for generated compounds ──")
df_gen_manifest = pd.DataFrame(generated_compounds)
df_gen_manifest.to_csv(BASE_OUT / "generated_compounds_manifest.csv", index=False)

gen_rdkit_rows, gen_mordred_rows = [], []
rdkit_desc_names = [n for n, _ in Descriptors.descList]
calculator = MolecularDescriptorCalculator(rdkit_desc_names)

sdf_dir = BASE_OUT / "generated_sdf"
for _, rec in df_gen_manifest.iterrows():
    sdf_f = sdf_dir / f"{rec['gen_id']}.sdf"
    if not sdf_f.exists(): continue
    supp = list(Chem.SDMolSupplier(str(sdf_f), removeHs=False))
    if not supp or supp[0] is None: continue
    mol = supp[0]

    # RDKit
    try:
        vals = calculator.CalcDescriptors(mol)
        row = {"gen_id": rec["gen_id"], "family_id": rec["family_id"],
               "smiles": rec["smiles_with_stereo"]}
        for n, v in zip(rdkit_desc_names, vals):
            row[n] = v if (v is not None and not (isinstance(v,float) and np.isinf(v))) else np.nan
        gen_rdkit_rows.append(row)
    except Exception as e:
        log(f"    RDKit failed for {rec['gen_id']}: {e}")

    # Mordred
    if HAS_MORDRED:
        try:
            calc_m = MordredCalc(mordred_descs, ignore_3D=False)
            res = calc_m([mol])
            for r in res:
                mrow = {"gen_id": rec["gen_id"], "family_id": rec["family_id"]}
                mrow.update({str(k): v for k, v in zip(r.ix, r)})
                gen_mordred_rows.append(mrow)
        except Exception as e:
            log(f"    Mordred failed for {rec['gen_id']}: {e}")

if gen_rdkit_rows:
    pd.DataFrame(gen_rdkit_rows).to_csv(BASE_OUT/"generated_rdkit_desc.csv", index=False)
    log(f"  RDKit descriptors for {len(gen_rdkit_rows)} generated compounds — saved")
if gen_mordred_rows:
    pd.DataFrame(gen_mordred_rows).to_csv(BASE_OUT/"generated_mordred_desc.csv", index=False)
    log(f"  Mordred descriptors for {len(gen_mordred_rows)} generated compounds — saved")

# PaDEL — write SDF batch, attempt or print manual command
gen_batch_sdf = BASE_OUT / "generated_batch.sdf"
if sdf_dir.exists() and list(sdf_dir.glob("*.sdf")):
    from rdkit.Chem import SDWriter
    writer = SDWriter(str(gen_batch_sdf))
    for sdf_f in sorted(sdf_dir.glob("*.sdf")):
        for m in Chem.SDMolSupplier(str(sdf_f), removeHs=False):
            if m: writer.write(m)
    writer.close()
    log(f"  Generated batch SDF: {gen_batch_sdf}")
    padel_out = BASE_OUT / "generated_padel_desc.csv"
    if PADEL_JAR.exists():
        try:
            subprocess.run(["java", "-jar", str(PADEL_JAR),
                            "-dir", str(gen_batch_sdf),
                            "-file", str(padel_out),
                            "-3d", "-retainorder", "-maxruntime", "120000"],
                           timeout=180, check=True, capture_output=True)
            log(f"  PaDEL descriptors for generated compounds — saved")
        except Exception as e:
            log(f"  PaDEL failed ({e}). Manual command:")
            log(f"    java -jar {PADEL_JAR} -dir {gen_batch_sdf} -file {padel_out} -3d")
    else:
        log(f"  PaDEL JAR not found. Run manually:")
        log(f"    java -jar PaDEL-Descriptor.jar -dir {gen_batch_sdf} -file {padel_out} -3d")

# ── 3.5 Tanimoto benchmark for n=1 and n=2
log("\n── STEP 3.5: n=1 / n=2 Tanimoto subsets ──")
bench_n1 = bench[bench["n_stereocenters"] == 1].copy()
bench_n2 = bench[bench["n_stereocenters"] == 2].copy()
bench_n1.to_csv(BASE_OUT / "tanimoto_n1_all_tools.csv", index=False)
bench_n2.to_csv(BASE_OUT / "tanimoto_n2_existing.csv",  index=False)
log(f"  n=1 benchmark: {bench_n1.shape}")
log(f"  n=2 benchmark: {bench_n2.shape}")

# ── 3.6 n=1 / n=2 benchmark summary printout
for n_val, subset_bench, label in [(1, bench_n1, "n=1"), (2, bench_n2, "n=2")]:
    log(f"\n  {'═'*63}")
    log(f"  FOUR-TOOL BENCHMARK — {label} STEREOCENTRES ({len(subset_bench)} pairs)")
    log(f"  {'═'*63}")
    log(f"  {'Tool':<22} │ {'N_pairs':>7} │ {'N_blind':>7} │ {'%_blind':>7} │ {'mean_T':>7}")
    log(f"  {'─'*62}")

    for ds, tool_label in [
        ("PyDescC",       "PyDescC*"),
        ("RDKit_3D_RDF",  "RDKit 3D RDF"),
        ("RDKit_3D_MORSE","RDKit 3D MORSE"),
        ("Mordred_all",   "Mordred 2D"),
        ("PaDEL_TDB",     "PaDEL TDB 3D"),
        ("RDKit_2D",      "RDKit 2D"),
    ]:
        t_col = f"T_{ds}"
        if t_col not in subset_bench.columns: continue
        sub = subset_bench[t_col].dropna()
        if len(sub) == 0: continue
        n_b = int((sub >= 0.9999).sum())
        log(f"  {tool_label:<22} │ {len(sub):>7} │ {n_b:>7} │ "
            f"{100*n_b/len(sub):>6.1f}% │ {sub.mean():>7.4f}")
    log(f"  {'═'*63}")

# ─────────────────────────────────────────────────────────────────────────────
# MASTER EXCEL WORKBOOK (17 sheets)
# ─────────────────────────────────────────────────────────────────────────────
log("\n\n═══ BUILDING MASTER EXCEL WORKBOOK ═══")
xl_path = BASE_OUT / "StereoAtlas_RORg_FourTool_Benchmark.xlsx"

# Helper to cap columns at Excel limit
def excel_safe(df_in):
    if df_in.shape[1] > 16384:
        df_in = df_in.iloc[:, :16384]
    return df_in

# Run metadata
run_meta = pd.DataFrame([
    {"key": "run_date",           "value": time.strftime("%Y-%m-%d %H:%M")},
    {"key": "n_pairs",            "value": len(df_pairs)},
    {"key": "n_compounds",        "value": n_unique},
    {"key": "pydescc_covered",    "value": n_covered},
    {"key": "pydescc_n_desc",     "value": len(usable_cols)},
    {"key": "n_generated",        "value": len(generated_compounds)},
    {"key": "base_fp_desc",       "value": str(BASE_FP_DESC)},
    {"key": "base_out",           "value": str(BASE_OUT)},
])

e3_top = pd.read_csv(TANIMOTO_DIR / "E3_stereo_sensitive_descriptors.csv")
e3_top_all = e3_top.sort_values("pct_pairs_sensitive", ascending=False)

# Build discriminating_desc per tool (top 200 each)
disc_all_rows = []
for ds in df_e1["descriptor_set"].unique():
    sub = df_e1[df_e1["descriptor_set"] == ds]
    subset_e3 = e3_top_all[e3_top_all["descriptor_set"] == ds].head(200)
    disc_all_rows.append(subset_e3)
disc_all_rows.append(df_disc.rename(columns={"descriptor_name":"descriptor"}).assign(
    descriptor_set="PyDescC*").head(200))
df_disc_all = pd.concat(disc_all_rows, ignore_index=True)

with pd.ExcelWriter(xl_path, engine="openpyxl") as writer:
    df_pairs.to_excel(writer,                                  sheet_name="Pair_Index",             index=False)
    fp_summ.to_excel(writer,                                   sheet_name="FP_Summary",             index=False)
    excel_safe(df_e2).to_excel(writer,                         sheet_name="FP_Tanimoto_Raw",        index=False)
    pd.DataFrame(overlap_rows).to_excel(writer,                sheet_name="Desc_Summary_AllTools",  index=False)
    excel_safe(df_e1).to_excel(writer,                         sheet_name="Desc_Tanimoto_Raw",      index=False)
    df_pydc_tan.to_excel(writer,                               sheet_name="PyDescC_Tanimoto",       index=False)
    excel_safe(bench).to_excel(writer,                         sheet_name="Four_Tool_Benchmark",    index=False)
    df_disc_all.to_excel(writer,                               sheet_name="Discriminating_Desc",    index=False)
    df_overlap_exact.to_excel(writer,                          sheet_name="Overlap_Exact",          index=False)
    df_fuzzy.to_excel(writer,                                  sheet_name="Overlap_Fuzzy",          index=False)
    (df_corr if len(df_corr) else pd.DataFrame()).to_excel(writer, sheet_name="Overlap_Tan_Corr",  index=False)
    bench_n1.to_excel(writer,                                  sheet_name="n1_Benchmark",           index=False)
    bench_n2.to_excel(writer,                                  sheet_name="n2_Existing",            index=False)
    (pd.DataFrame(generated_compounds) if generated_compounds
     else pd.DataFrame()).to_excel(writer,                     sheet_name="n2_Complete_Families",   index=False)
    df_audit.to_excel(writer,                                  sheet_name="n2_Completeness_Audit",  index=False)
    df_gen_manifest.to_excel(writer,                           sheet_name="Generated_Manifest",     index=False)
    run_meta.to_excel(writer,                                  sheet_name="Run_Summary",            index=False)

log(f"  ✅ Saved: {xl_path}")

# ─────────────────────────────────────────────────────────────────────────────
# FINAL STATUS
# ─────────────────────────────────────────────────────────────────────────────
log("\n\n" + "═"*67)
log("  PIPELINE COMPLETE")
log("═"*67)
log(f"  PyDescC* compounds mapped        : {n_covered}/1735")
log(f"  PyDescC* Tanimoto computed       : {int(avail_mask.sum())}/1029 pairs")
log(f"  Four-tool benchmark              : complete")
log(f"  Descriptor overlaps — exact      : {sum(v for v in [len(s) for s in regions.values()])} total across all regions")
log(f"  Descriptor overlaps — fuzzy      : {len(df_fuzzy)} RDKit↔PyDescC* matches")
log(f"  n=1 pairs benchmarked            : {len(bench_n1)}")
log(f"  n=2 pairs — existing             : {len(bench_n2)}")
log(f"  n=2 families audited             : {len(df_audit)}")
log(f"  Structures generated (ETKDG)     : {len(generated_compounds)}")
log(f"  mol2 for PyDescC* submission     : {BASE_OUT}/generated_sdf/")
log(f"  Master Excel                     : {xl_path}")
log("─"*67)
log("  NEXT STEP: Submit generated_sdf/ to PyDescC* manually.")
log("  Once received, add T_PyDescC_generated column to n2_Complete_Families sheet.")
log("═"*67)

# Save full log
(BASE_OUT / "benchmark_run_log.txt").write_text("\n".join(log_lines))
log(f"\nLog: {BASE_OUT}/benchmark_run_log.txt")
log(f"Completed: {time.strftime('%Y-%m-%d %H:%M')}")
