"""
compute_chiral_desc.py
======================
Compute Schneider (2018) ChiralCliff descriptors for all 1735 RORγ compounds.
Uses RDKit Contrib/ChiralPairs/ChiralDescriptors.py — no extra install needed.

Features per stereocenter (~53):
  arLevel1/2/3          — aromatic atoms at distance 1/2/3
  s1–s4 size/phSize/pathLength/numRotBonds/numAroBonds/relSizes
  s34 combined features
  chiralMoment / chiralPhMoment  ← key: steric + pharmacophoric asymmetry

Aggregation strategy → fixed-size vector per molecule:
  1. Per-center padded  : features × N_MAX_CENTERS (zero-padded, sorted by atom idx)
  2. Global aggregates  : mean / max / sum across all active stereocenters
  → total ~53 × 6 + 53 × 3 = 477 features (before VarianceThreshold)

Output: data/feature_blocks/F11_ChiralDesc.npz
"""
from __future__ import annotations
import os, sys, time, warnings
import numpy as np
import pandas as pd
from pathlib import Path
from rdkit import Chem, RDConfig
warnings.filterwarnings("ignore")

# ── Config ──────────────────────────────────────────────────────────────────
SMILES_CSV = "/Users/saisaran/Desktop/M.tech_desc_fp/all_fp_desc_1/compounds_smiles_RORg_1735.csv"
OUT_NPZ    = "/Users/saisaran/Desktop/M.tech_desc_fp/ML_model/feature_blocks/F11_ChiralDesc.npz"
N_MAX      = 6      # max stereocenters to keep (sorted by atom idx)

# ── Load RDKit ChiralDescriptors ──────────────────────────────────────────
contrib = os.path.join(RDConfig.RDContribDir, 'ChiralPairs')
sys.path.insert(0, contrib)
try:
    from ChiralDescriptors import generateChiralDescriptorsForAllCenters
    print(f"✓ Loaded ChiralDescriptors from {contrib}")
except ImportError as e:
    # Patch: ChiralDescriptors.py imports seaborn only for plotting — strip it
    import importlib, types
    fake_sns = types.ModuleType("seaborn")
    sys.modules["seaborn"] = fake_sns
    from ChiralDescriptors import generateChiralDescriptorsForAllCenters
    print("✓ Loaded ChiralDescriptors (seaborn patched)")

# ── Discover feature names from a test molecule ───────────────────────────
def get_feature_names():
    mol = Chem.MolFromSmiles("C[C@H](O)[C@@H](N)C(=O)O")
    res = generateChiralDescriptorsForAllCenters(mol)
    if not res:
        return []
    return sorted(list(res.values())[0].keys())

FEAT_NAMES = get_feature_names()
N_FEATS    = len(FEAT_NAMES)
print(f"Features per stereocenter: {N_FEATS} — {FEAT_NAMES[:6]} ...")

# ── Per-molecule descriptor vector ────────────────────────────────────────
def mol_to_chiral_vec(mol) -> np.ndarray:
    """
    Returns fixed-size float32 array of length N_FEATS*(N_MAX+3).
    Slots 0..N_FEATS*N_MAX-1: per-center padded (sorted atom idx, zero if absent)
    Slots N_FEATS*N_MAX..end: global mean / max / sum across active centers
    """
    n_total = N_FEATS * (N_MAX + 3)
    vec = np.zeros(n_total, dtype=np.float32)

    try:
        res = generateChiralDescriptorsForAllCenters(mol)
    except Exception:
        return vec

    if not res:
        return vec

    # Sort centers by atom index for consistency across stereoisomers
    centers = sorted(res.items(), key=lambda x: x[0])[:N_MAX]
    center_vecs = []

    for i, (atom_idx, feat_dict) in enumerate(centers):
        fv = np.array([float(feat_dict.get(k, 0.0)) for k in FEAT_NAMES],
                      dtype=np.float32)
        # fill per-center slot
        start = i * N_FEATS
        vec[start:start + N_FEATS] = fv
        center_vecs.append(fv)

    # Global aggregates
    if center_vecs:
        mat = np.stack(center_vecs)
        base = N_FEATS * N_MAX
        vec[base:base + N_FEATS]             = mat.mean(axis=0)   # mean
        vec[base + N_FEATS:base + 2*N_FEATS] = mat.max(axis=0)    # max
        vec[base + 2*N_FEATS:base + 3*N_FEATS] = mat.sum(axis=0) # sum

    return vec

# ── Feature names for NPZ ─────────────────────────────────────────────────
def build_feature_names():
    names = []
    for i in range(N_MAX):
        for fn in FEAT_NAMES:
            names.append(f"ChiralDesc_c{i}_{fn}")
    for agg in ["mean", "max", "sum"]:
        for fn in FEAT_NAMES:
            names.append(f"ChiralDesc_{agg}_{fn}")
    return np.array(names)

# ── Main ──────────────────────────────────────────────────────────────────
if __name__ == "__main__":
    if Path(OUT_NPZ).exists():
        d = np.load(OUT_NPZ, allow_pickle=True)
        print(f"Already exists: {d['features'].shape} — delete to recompute.")
        sys.exit(0)

    df = pd.read_csv(SMILES_CSV)
    print(f"Compounds: {len(df)}")

    cids, vecs = [], []
    failed = 0
    t0 = time.time()

    for i, row in df.iterrows():
        cid, smi = row["chembl_id"], str(row["canonical_smiles"])
        try:
            mol = Chem.MolFromSmiles(smi)
            if mol is None:
                raise ValueError("parse failed")
            vec = mol_to_chiral_vec(mol)
            cids.append(cid)
            vecs.append(vec)
        except Exception as e:
            print(f"  FAIL [{cid}]: {e}")
            failed += 1

        if (i+1) % 200 == 0:
            print(f"  {i+1}/{len(df)} | {time.time()-t0:.1f}s")

    fp_matrix = np.stack(vecs).astype(np.float32)
    feat_names = build_feature_names()

    np.savez_compressed(OUT_NPZ, cids=np.array(cids),
                        features=fp_matrix, feature_names=feat_names)

    print(f"\n✓ Saved: {OUT_NPZ}")
    print(f"  Shape : {fp_matrix.shape}")
    print(f"  Failed: {failed}")
    print(f"  Var>0 features: {(fp_matrix.var(axis=0) > 0).sum()} / {fp_matrix.shape[1]}")
    print(f"  Time  : {(time.time()-t0):.1f}s")

    # Spot-check chiralMoment values
    cm_idx = [j for j, n in enumerate(feat_names) if "chiralMoment" in n and "mean" in n]
    if cm_idx:
        print(f"  chiralMoment (mean) range: "
              f"[{fp_matrix[:,cm_idx[0]].min():.3f}, {fp_matrix[:,cm_idx[0]].max():.3f}]")
