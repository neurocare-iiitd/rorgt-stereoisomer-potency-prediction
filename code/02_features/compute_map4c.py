"""
compute_map4c.py
================
StereoAtlas RORγ — Compute MAP4C fingerprints for all compounds.

MAP4C = MinHashed Atom Pair Fingerprint v4, Chiral variant (Reymond group)
- Uses isomeric SMILES to preserve @/@@ stereocenter information
- 1024-dimensional by default (folded MinHash)

Installation fallback chain (automatic):
  1. map4 from GitHub  (pip install git+https://github.com/reymond-group/map4)
  2. mhfp from PyPI    (pip install mhfp)  — MHFP6, same Reymond group, chiral-aware
  3. Custom RDKit+datasketch implementation (pip install datasketch) — self-contained

Output
------
~/ml_ror_gamma/data/feature_blocks/F10_MAP4C.npz
    cids          : (N,)   compound IDs
    features      : (N, D) float32 fingerprint matrix (normalised MinHash values)
    feature_names : (D,)   ["MAP4C_0", ..., "MAP4C_1023"]

Usage
-----
conda activate ml_ror
cd ~/ml_ror_gamma
python scripts/compute_map4c.py --data-dir ~/ml_ror_gamma/data
"""

from __future__ import annotations

import argparse
import logging
import os
import subprocess
import sys
import warnings
from pathlib import Path

import numpy as np
import pandas as pd

warnings.filterwarnings("ignore")

# ─────────────────────────────────────────────────────────────────────────────
# CLI
# ─────────────────────────────────────────────────────────────────────────────
def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description="Compute MAP4C fingerprints",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    p.add_argument("--data-dir",   default=os.path.expanduser("~/ml_ror_gamma/data"))
    p.add_argument("--dimensions", type=int, default=1024)
    p.add_argument("--radius",     type=int, default=2)
    p.add_argument("--max-dist",   type=int, default=8,
                   help="Max atom-pair path distance to include (custom impl only)")
    p.add_argument("--backend",    default="auto",
                   choices=["auto", "map4", "mhfp", "custom"],
                   help="Force a specific backend")
    return p.parse_args()


# ─────────────────────────────────────────────────────────────────────────────
# LOGGING
# ─────────────────────────────────────────────────────────────────────────────
def setup_logging(log_dir: str) -> logging.Logger:
    Path(log_dir).mkdir(parents=True, exist_ok=True)
    fmt = "%(asctime)s [%(levelname)s] %(message)s"
    logging.basicConfig(
        level=logging.INFO, format=fmt,
        handlers=[
            logging.StreamHandler(sys.stdout),
            logging.FileHandler(os.path.join(log_dir, "compute_map4c.log"), mode="a"),
        ],
    )
    return logging.getLogger("map4c")


# ─────────────────────────────────────────────────────────────────────────────
# BACKEND SELECTION
# ─────────────────────────────────────────────────────────────────────────────
def _pip_install(pkg: str, log: logging.Logger) -> bool:
    log.info(f"  pip install {pkg} …")
    r = subprocess.run(
        [sys.executable, "-m", "pip", "install", pkg, "-q"],
        capture_output=True, text=True,
    )
    return r.returncode == 0


def get_backend(backend_pref: str, dimensions: int, radius: int, log: logging.Logger):
    """
    Returns (backend_name, calculator_fn) where
    calculator_fn(mol) -> list[int] of length `dimensions`
    """

    # ── 1. Official map4 package (try multiple import names) ─────────────────
    if backend_pref in ("auto", "map4"):
        for mod_name in ("map4", "MAP4"):
            try:
                import importlib
                mod = importlib.import_module(mod_name)
                MAP4Calculator = getattr(mod, "MAP4Calculator")
                calc = MAP4Calculator(dimensions=dimensions, radius=radius,
                                      is_counted=False, is_folded=True)
                log.info(f"  Backend: {mod_name} (official) dim={dimensions} r={radius}")
                return "map4", lambda mol: list(calc.calculate(mol))
            except (ImportError, ModuleNotFoundError, AttributeError):
                continue

        # Try installing from GitHub (only if not already installed)
        import pkg_resources
        try:
            pkg_resources.get_distribution("MAP4")
            log.warning("  MAP4 is installed but import failed — trying importlib reload")
            import importlib, sys
            for k in list(sys.modules.keys()):
                if "map4" in k.lower():
                    del sys.modules[k]
            try:
                from map4 import MAP4Calculator
                calc = MAP4Calculator(dimensions=dimensions, radius=radius,
                                      is_counted=False, is_folded=True)
                log.info("  Backend: map4 (after reload)")
                return "map4", lambda mol: list(calc.calculate(mol))
            except Exception:
                pass
        except Exception:
            pass

        if backend_pref in ("auto", "map4"):
            ok = _pip_install(
                "git+https://github.com/reymond-group/map4", log)
            if ok:
                try:
                    from map4 import MAP4Calculator
                    calc = MAP4Calculator(dimensions=dimensions, radius=radius,
                                         is_counted=False, is_folded=True)
                    log.info("  Backend: map4 (GitHub install)")
                    return "map4", lambda mol: list(calc.calculate(mol))
                except ImportError:
                    log.warning("  map4 GitHub install succeeded but import failed.")

    # ── 2. mhfp package (MHFP6 — same Reymond group, chiral via iso-SMILES) ──
    if backend_pref in ("auto", "mhfp"):
        try:
            from mhfp.encoder import MHFPEncoder
            enc = MHFPEncoder(n_permutations=dimensions)
            log.info(f"  Backend: mhfp (MHFP6) dim={dimensions}")

            def mhfp_fn(mol):
                from rdkit.Chem import MolToSmiles
                smi = MolToSmiles(mol, isomericSmiles=True)
                fp = enc.encode_smiles(smi, radius=radius, rings=True,
                                       kekulize=True, min_radius=1)
                # MHFPEncoder returns list of uint32 hash values
                return list(fp)
            return "mhfp", mhfp_fn

        except ImportError:
            ok = _pip_install("mhfp", log)
            if ok:
                try:
                    from mhfp.encoder import MHFPEncoder
                    enc = MHFPEncoder(n_permutations=dimensions)
                    log.info("  Backend: mhfp (installed)")

                    def mhfp_fn(mol):
                        from rdkit.Chem import MolToSmiles
                        smi = MolToSmiles(mol, isomericSmiles=True)
                        fp = enc.encode_smiles(smi, radius=radius, rings=True,
                                               kekulize=True, min_radius=1)
                        return list(fp)
                    return "mhfp", mhfp_fn
                except Exception as e:
                    log.warning(f"  mhfp install/import failed: {e}")

    # ── 3. Custom RDKit + datasketch implementation ───────────────────────────
    log.info("  Backend: custom RDKit + datasketch (MAP4C-compatible)")
    try:
        from datasketch import MinHash
    except ImportError:
        ok = _pip_install("datasketch", log)
        if not ok:
            log.error("datasketch install failed. Try: pip install datasketch")
            sys.exit(1)
        from datasketch import MinHash

    def custom_map4c(mol, _dim=dimensions, _r=radius):
        return _custom_map4c_impl(mol, dimensions=_dim, radius=_r)

    log.info(f"  Custom MAP4C: dim={dimensions} radius={radius}")
    return "custom", custom_map4c


# ─────────────────────────────────────────────────────────────────────────────
# CUSTOM MAP4C IMPLEMENTATION (RDKit + datasketch)
# ─────────────────────────────────────────────────────────────────────────────
def _get_env_smiles(mol, atom_idx: int, radius: int) -> str:
    """
    Get isomeric canonical SMILES of circular atom environment.
    isomericSmiles=True → @/@@ stereocenters are preserved → MAP4C (chiral).
    """
    from rdkit import Chem

    env = Chem.FindAtomEnvironmentOfRadiusN(mol, radius, atom_idx)
    if not env:
        return mol.GetAtomWithIdx(atom_idx).GetSymbol()
    try:
        amap = {}
        submol = Chem.PathToSubmol(mol, env, atomMap=amap)
        smi = Chem.MolToSmiles(submol, isomericSmiles=True, canonical=True)
        return smi if smi else mol.GetAtomWithIdx(atom_idx).GetSymbol()
    except Exception:
        return mol.GetAtomWithIdx(atom_idx).GetSymbol()


def _custom_map4c_impl(mol, dimensions: int = 1024, radius: int = 2,
                        max_dist: int = 8) -> list:
    """
    MAP4C fingerprint:
    For each atom pair (i, j) with path distance d ≤ max_dist:
        shingle = sort([env_i, env_j]) + "|" + str(d)
    Apply MinHash → dimensions-length fingerprint.

    Chiral because env SMILES use isomericSmiles=True.
    Faithful to Capecchi et al. 2020 (J. Cheminformatics).
    """
    from datasketch import MinHash
    from rdkit.Chem import rdmolops

    n_atoms = mol.GetNumAtoms()
    if n_atoms == 0:
        return [0] * dimensions

    try:
        dm = rdmolops.GetDistanceMatrix(mol).astype(int)
    except Exception:
        return [0] * dimensions

    # Pre-compute all atom environment SMILES
    envs = [_get_env_smiles(mol, i, radius) for i in range(n_atoms)]

    # Build shingle set
    shingles = []
    for i in range(n_atoms):
        for j in range(i, n_atoms):
            d = dm[i, j]
            if d > max_dist:
                continue
            if i == j:
                shingle = f"{envs[i]}|{d}|{envs[i]}"
            else:
                parts = sorted([envs[i], envs[j]])
                shingle = f"{parts[0]}|{d}|{parts[1]}"
            shingles.append(shingle.encode("utf-8"))

    if not shingles:
        return [0] * dimensions

    m = MinHash(num_perm=dimensions, seed=42)
    for s in shingles:
        m.update(s)

    return [int(v) for v in m.hashvalues]


# ─────────────────────────────────────────────────────────────────────────────
# SMILES SOURCE DETECTION
# ─────────────────────────────────────────────────────────────────────────────
def find_smiles_source(data_dir: Path, log: logging.Logger) -> pd.DataFrame:
    """
    Find a table with (cid, smiles). Checks pairs_used.csv first
    (for smiles_A/smiles_B columns), then generic compounds CSV files.
    Returns DataFrame with columns: ['cid', 'smiles']
    """
    # 1. pairs_used.csv — try smiles_A / smiles_B
    pairs_path = data_dir / "cohort" / "pairs_used.csv"
    if pairs_path.exists():
        pairs = pd.read_csv(pairs_path)
        smiles_cols = [c for c in pairs.columns if "smiles" in c.lower()]
        log.info(f"  pairs_used.csv SMILES columns found: {smiles_cols}")

        if "smiles_A" in pairs.columns and "smiles_B" in pairs.columns:
            a = pairs[["compound_A", "smiles_A"]].rename(
                columns={"compound_A": "cid", "smiles_A": "smiles"})
            b = pairs[["compound_B", "smiles_B"]].rename(
                columns={"compound_B": "cid", "smiles_B": "smiles"})
            df = pd.concat([a, b]).drop_duplicates("cid").dropna().reset_index(drop=True)
            log.info(f"  Loaded {len(df)} compounds from pairs_used.csv (smiles_A/B)")
            return df

        # Try other common column naming
        for sc in ["SMILES_A", "smi_A", "canonical_smiles_A"]:
            sc_b = sc.replace("_A", "_B")
            cc_a = sc.replace("_A", "").lower() + "_a"
            cc_b = sc.replace("_A", "").lower() + "_b"
            cols = {c.lower(): c for c in pairs.columns}
            if sc.lower() in cols and sc_b.lower() in cols:
                a = pairs[["compound_A", cols[sc.lower()]]].rename(
                    columns={"compound_A": "cid", cols[sc.lower()]: "smiles"})
                b = pairs[["compound_B", cols[sc_b.lower()]]].rename(
                    columns={"compound_B": "cid", cols[sc_b.lower()]: "smiles"})
                df = pd.concat([a, b]).drop_duplicates("cid").dropna().reset_index(drop=True)
                log.info(f"  Loaded {len(df)} compounds from pairs_used.csv ({sc}/{sc_b})")
                return df

    # 2. Search for compounds CSV files
    search_paths = [
        data_dir / "compounds.csv",
        data_dir / "molecules.csv",
        data_dir / "raw" / "compounds.csv",
        data_dir / "cohort" / "compounds.csv",
    ]
    search_paths += list(data_dir.glob("**/*.csv"))

    for path in search_paths:
        if not path.exists():
            continue
        try:
            sample = pd.read_csv(path, nrows=3)
        except Exception:
            continue
        cols_l = {c.lower(): c for c in sample.columns}
        smiles_col = next((cols_l[c] for c in cols_l if "smiles" in c), None)
        cid_col    = next((cols_l[c] for c in cols_l
                          if any(k in c for k in ["cid", "compound_id", "mol_id", "id"])), None)
        if smiles_col and cid_col:
            df = pd.read_csv(path)[[cid_col, smiles_col]].dropna()
            df = df.rename(columns={cid_col: "cid", smiles_col: "smiles"})
            df = df.drop_duplicates("cid").reset_index(drop=True)
            log.info(f"  Loaded {len(df)} compounds from {path}")
            return df

    # 3. Fallback: extract unique CIDs from pairs and ask user
    log.error("Could not find SMILES source!")
    log.error("Expected: pairs_used.csv with 'smiles_A'/'smiles_B' columns,")
    log.error("          OR a compounds.csv with 'smiles' and 'compound_id' columns.")
    log.error("Check column names with: head -1 data/cohort/pairs_used.csv")
    sys.exit(1)


# ─────────────────────────────────────────────────────────────────────────────
# MAIN COMPUTATION LOOP
# ─────────────────────────────────────────────────────────────────────────────
def compute_fingerprints(
    compounds_df: pd.DataFrame,
    calc_fn,
    backend: str,
    dimensions: int,
    log: logging.Logger,
) -> tuple[np.ndarray, np.ndarray]:
    from rdkit import Chem

    cids, fps = [], []
    failed = 0

    for i, row in enumerate(compounds_df.itertuples(index=False)):
        cid    = row.cid
        smiles = str(row.smiles)
        try:
            mol = Chem.MolFromSmiles(smiles)
            if mol is None:
                raise ValueError(f"RDKit parse failed: {smiles[:60]}")
            fp = calc_fn(mol)
            if len(fp) != dimensions:
                # Pad or truncate if backend returns different size
                fp = list(fp[:dimensions]) + [0] * max(0, dimensions - len(fp))
            cids.append(cid)
            fps.append(np.array(fp, dtype=np.float32))
        except Exception as e:
            log.warning(f"  FAILED [{cid}]: {e}")
            failed += 1

        if (i + 1) % 200 == 0:
            log.info(f"  Progress: {i+1}/{len(compounds_df)} | failed={failed}")

    log.info(f"  Computed {backend} FP for {len(cids)} compounds | {failed} failed")
    return np.array(cids), np.stack(fps).astype(np.float32)


# ─────────────────────────────────────────────────────────────────────────────
# MAIN
# ─────────────────────────────────────────────────────────────────────────────
def main() -> None:
    args     = parse_args()
    data_dir = Path(args.data_dir)
    out_dir  = data_dir / "feature_blocks"
    out_path = out_dir / "F10_MAP4C.npz"
    log_dir  = str(data_dir.parent / "logs")
    out_dir.mkdir(parents=True, exist_ok=True)

    log = setup_logging(log_dir)
    log.info("=" * 60)
    log.info("StereoAtlas RORγ — Compute MAP4C Fingerprints")
    log.info(f"  dimensions={args.dimensions} | radius={args.radius} | backend={args.backend}")
    log.info("=" * 60)

    if out_path.exists():
        d = np.load(out_path, allow_pickle=True)
        log.info(f"F10_MAP4C.npz already exists: {d['features'].shape} — skipping.")
        log.info("Delete file to recompute.")
        return

    # Select backend
    backend, calc_fn = get_backend(args.backend, args.dimensions, args.radius, log)

    # Find SMILES
    log.info("\nLocating SMILES source …")
    compounds_df = find_smiles_source(data_dir, log)
    log.info(f"  {len(compounds_df)} unique compounds")

    # Show sample
    for row in compounds_df.head(3).itertuples():
        log.info(f"  Sample: {row.cid} → {str(row.smiles)[:70]}")

    # Compute
    log.info(f"\nComputing MAP4C fingerprints ({backend}, dim={args.dimensions}) …")
    import time
    t0 = time.time()
    cids, fp_matrix = compute_fingerprints(
        compounds_df, calc_fn, backend, args.dimensions, log)
    log.info(f"  Done in {time.time()-t0:.1f}s")

    # Normalise to [0,1] float32 (MinHash values are uint32/uint64 — normalise for ML)
    fp_max = fp_matrix.max(axis=0, keepdims=True)
    fp_max[fp_max == 0] = 1  # avoid /0
    fp_norm = (fp_matrix / fp_max).astype(np.float32)

    feature_names = np.array([f"MAP4C_{i}" for i in range(args.dimensions)])

    np.savez_compressed(out_path, cids=cids, features=fp_norm,
                        feature_names=feature_names)

    log.info(f"\nSaved → {out_path}")
    log.info(f"  Shape   : {fp_norm.shape}")
    log.info(f"  dtype   : {fp_norm.dtype}")
    log.info(f"  Backend : {backend}")
    variances = fp_norm.var(axis=0)
    log.info(f"  Features with var>0 : {(variances > 0).sum()} / {args.dimensions}")
    log.info(f"  Mean variance        : {variances.mean():.6f}")
    log.info("MAP4C done ✅")


if __name__ == "__main__":
    main()
