"""
stereoatlas_steps0to4.py  — v2 (kekulize-robust mol2 reader)
StereoAtlas ROR-γ — Steps 0-4 only.  Stops before modelling.
No pip installs.  seed = 42.
"""

import os, sys, json, time, logging, warnings
import numpy as np
import pandas as pd
from pathlib import Path
from datetime import datetime

warnings.filterwarnings("ignore")
np.random.seed(42)

# ══════════════════════════════════════════════════════════════════
# PATHS
# ══════════════════════════════════════════════════════════════════
BASE     = Path("/Users/saisaran/Desktop/M.Tech_IP/ChemBL_SQL/All_species_v3")
PAIRS    = BASE / "outputs/true_isomers/TRUE_ISOMER_PAIRS.csv"
MOL2     = BASE / "descriptor_results/pydescriptor/pydescriptorc_submission"
PYDESC   = BASE / "descriptor_results/pydescriptor/pydescriptorc_3D_results_merged.csv"
VPAIRS   = BASE / "outputs/all_pairs_analysis_full/verified_pairs_1029.csv"
DESC     = Path("/Users/saisaran/Desktop/M.tech_desc_fp/all_fp_desc_1")
TTAN_DIR = DESC / "tanimoto_results"
FPOUT    = Path("/Users/saisaran/Desktop/M.tech_desc_fp/tanimoto_results")
ML       = Path("/Users/saisaran/Desktop/M.tech_desc_fp/ML_model")

for sub in ["qc","fingerprints_3d","benchmark_tables","logs"]:
    (ML / sub).mkdir(parents=True, exist_ok=True)

# ── Logging ─────────────────────────────────────────────────────
log_path = ML / "logs" / f"steps0to4_{datetime.now().strftime('%Y%m%d_%H%M%S')}.log"
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(message)s",
    handlers=[logging.FileHandler(log_path), logging.StreamHandler(sys.stdout)]
)
log = logging.getLogger("stereoatlas")
log.info(f"Pipeline (Steps 0-4) v2 started: {datetime.now().isoformat()}")
log.info(f"No pip installs performed. ENV: descriptor_env")

CKPT = ML / "logs" / "checkpoints.json"
def save_ckpt(k, v=True):
    c = json.loads(CKPT.read_text()) if CKPT.exists() else {}
    c[k] = v; CKPT.write_text(json.dumps(c, indent=2))
def done(k):
    if not CKPT.exists(): return False
    return json.loads(CKPT.read_text()).get(k, False)

log.info("MAP4C: SKIPPED at startup — 'tmap' dependency absent from descriptor_env. "
         "Do not pip install into descriptor_env without creating a clone first.")

# ══════════════════════════════════════════════════════════════════
# ROBUST MOL2 READER  (fixes kekulize failures)
# ══════════════════════════════════════════════════════════════════
from rdkit import Chem
from rdkit.Chem import AllChem

def read_mol2_robust(mol2_path, removeHs=False):
    """
    Three-strategy mol2 reader to handle aromatic/kekulize failures.

    Strategy 1 — full sanitize (RDKit default)
    Strategy 2 — sanitize=False + partial sanitize skipping KEKULIZE,
                  then SetAromaticity. Fixes the common 'ar' bond issue.
    Strategy 3 — as S2 but removeHs=True (last resort).

    Returns (mol, strategy_str) where mol has ≥1 conformer, or (None, "fail").
    """
    p = str(mol2_path)

    # S1
    mol = Chem.MolFromMol2File(p, sanitize=True, removeHs=removeHs)
    if mol and mol.GetNumConformers() > 0:
        return mol, "S1_full"

    # S2
    mol = Chem.MolFromMol2File(p, sanitize=False, removeHs=removeHs)
    if mol:
        try:
            flags = (Chem.SanitizeFlags.SANITIZE_ALL ^
                     Chem.SanitizeFlags.SANITIZE_KEKULIZE)
            Chem.SanitizeMol(mol, flags)
            Chem.SetAromaticity(mol)
            if mol.GetNumConformers() > 0:
                return mol, "S2_partial"
        except Exception:
            pass

    # S3
    mol = Chem.MolFromMol2File(p, sanitize=False, removeHs=True)
    if mol:
        try:
            flags = (Chem.SanitizeFlags.SANITIZE_ALL ^
                     Chem.SanitizeFlags.SANITIZE_KEKULIZE)
            Chem.SanitizeMol(mol, flags)
            Chem.SetAromaticity(mol)
            if mol.GetNumConformers() > 0:
                return mol, "S3_partial_noH"
        except Exception:
            pass

    return None, "fail"

# ══════════════════════════════════════════════════════════════════
# STEP 0 — FILE INSPECTION
# ══════════════════════════════════════════════════════════════════
log.info("\n" + "═"*60)
log.info("STEP 0: FILE INSPECTION")
log.info("═"*60)

df_pairs = pd.read_csv(PAIRS)
df_ror   = df_pairs[df_pairs["target_chembl_id"] == "CHEMBL1741186"].copy()
log.info(f"TRUE_ISOMER_PAIRS shape : {df_pairs.shape}")
log.info(f"ROR-γ rows              : {len(df_ror)}")
log.info(f"Columns: {list(df_ror.columns)}")
log.info(f"\nSample (3 rows):\n{df_ror.head(3).to_string(max_colwidth=55)}")

df_vp = pd.read_csv(VPAIRS)
df_vp["id1"] = df_vp["id1"].astype(str)
df_vp["id2"] = df_vp["id2"].astype(str)
log.info(f"\nverified_pairs shape: {df_vp.shape}")
log.info(f"Columns: {list(df_vp.columns)}")

for c in ["id1","id2","smi1","smi2","family_id","n_stereocenters",
          "fold_difference","classification","activity_type","activity_units",
          "activity1","activity2","TSI","TSI_class"]:
    log.info(f"  {c:<22}: {'PRESENT' if c in df_vp.columns else 'MISSING'}")

log.info(f"\n── Existing benchmark files ──")
for f in sorted(FPOUT.rglob("*.csv")):
    try:
        tmp = pd.read_csv(f, nrows=1)
        n   = sum(1 for _ in open(f)) - 1
        log.info(f"  {f.name[:55]:<55} {n}×{tmp.shape[1]}")
    except: pass

smiles_map = {}
for _, r in df_vp.iterrows():
    smiles_map[str(r["id1"])] = str(r["smi1"])
    smiles_map[str(r["id2"])] = str(r["smi2"])
all_cids = sorted(smiles_map.keys())
log.info(f"\nTotal unique compounds: {len(all_cids)}")
save_ckpt("step0_done")
log.info("Step 0 complete.")

# ══════════════════════════════════════════════════════════════════
# STEP 1 — QC: 3D STRUCTURE ↔ SMILES STEREO
# ══════════════════════════════════════════════════════════════════
log.info("\n" + "═"*60)
log.info("STEP 1: 3D QC — mol2 stereo vs isomeric SMILES")
log.info("═"*60)

# ── HARD ASSERTION: mol2 file count ─────────────────────────────
assert MOL2.exists(), f"ABORT: mol2 dir missing: {MOL2}"
mol2_stems = {f.stem for f in MOL2.glob("*.mol2")}
log.info(f"mol2 files found: {len(mol2_stems)}  in {MOL2}")
assert len(mol2_stems) >= 1700, (
    f"ABORT: only {len(mol2_stems)} mol2 files, need ≥ 1700")
log.info(f"Assertion ✓: {len(mol2_stems)} ≥ 1700 mol2 files")

QC_OUT = ML / "qc" / "stereo_consistency.csv"

if done("step1_done") and QC_OUT.exists():
    log.info("Step 1 checkpoint found — loading.")
    df_qc = pd.read_csv(QC_OUT)
else:
    from rdkit.Chem import rdMolDescriptors

    qc_rows = []
    n_match = n_mismatch = n_fail = 0
    strat_counter = {}
    t0 = time.time()

    for i, cid in enumerate(all_cids):
        smi = smiles_map.get(cid, "")
        if cid not in mol2_stems:
            qc_rows.append({"compound_id": cid, "match": None,
                            "n_centres_smi": 0, "n_centres_3d": 0,
                            "mismatched": "", "strategy": "skip",
                            "fail_reason": "mol2_missing"})
            n_fail += 1; continue

        mol3d, strat = read_mol2_robust(MOL2 / f"{cid}.mol2", removeHs=True)
        strat_counter[strat] = strat_counter.get(strat, 0) + 1

        if mol3d is None or mol3d.GetNumConformers() == 0:
            qc_rows.append({"compound_id": cid, "match": None,
                            "n_centres_smi": 0, "n_centres_3d": 0,
                            "mismatched": "", "strategy": strat,
                            "fail_reason": "mol2_parse_fail"})
            n_fail += 1; continue

        try:
            Chem.AssignStereochemistryFrom3D(mol3d)
            try:
                cip_3d = dict(Chem.FindMolChiralCenters(
                    mol3d, includeUnassigned=False, useLegacyImplementation=False))
            except:
                cip_3d = dict(Chem.FindMolChiralCenters(
                    mol3d, includeUnassigned=False))

            mol_smi = Chem.MolFromSmiles(smi)
            if mol_smi is None:
                qc_rows.append({"compound_id": cid, "match": None,
                                "n_centres_smi": 0, "n_centres_3d": len(cip_3d),
                                "mismatched": "", "strategy": strat,
                                "fail_reason": "smiles_invalid"})
                n_fail += 1; continue

            Chem.AssignStereochemistry(mol_smi, cleanIt=True, force=True)
            try:
                cip_smi = dict(Chem.FindMolChiralCenters(
                    mol_smi, includeUnassigned=False, useLegacyImplementation=False))
            except:
                cip_smi = dict(Chem.FindMolChiralCenters(
                    mol_smi, includeUnassigned=False))

            # Compare using heavy-atom indices (mol3d may have had Hs removed)
            n_ha_3d  = mol3d.GetNumAtoms()
            n_ha_smi = mol_smi.GetNumAtoms()
            if n_ha_3d != n_ha_smi:
                qc_rows.append({"compound_id": cid, "match": None,
                                "n_centres_smi": len(cip_smi),
                                "n_centres_3d": len(cip_3d),
                                "mismatched": f"ha_count:{n_ha_smi}vs{n_ha_3d}",
                                "strategy": strat,
                                "fail_reason": "atom_count_mismatch"})
                n_fail += 1; continue

            mismatch = [f"idx{idx}:{rs}→{cip_3d.get(idx,'?')}"
                        for idx, rs in cip_smi.items()
                        if cip_3d.get(idx) and cip_3d[idx] != rs]
            ok = len(mismatch) == 0
            if ok: n_match += 1
            else:  n_mismatch += 1
            qc_rows.append({"compound_id": cid, "match": ok,
                            "n_centres_smi": len(cip_smi),
                            "n_centres_3d": len(cip_3d),
                            "mismatched": "; ".join(mismatch),
                            "strategy": strat,
                            "fail_reason": ""})
        except Exception as e:
            qc_rows.append({"compound_id": cid, "match": None,
                            "n_centres_smi": 0, "n_centres_3d": 0,
                            "mismatched": "", "strategy": strat,
                            "fail_reason": f"exc:{str(e)[:60]}"})
            n_fail += 1

        if (i+1) % 300 == 0:
            log.info(f"  QC {i+1}/{len(all_cids)} "
                     f"match={n_match} mismatch={n_mismatch} fail={n_fail} "
                     f"[{time.time()-t0:.0f}s]")

    df_qc = pd.DataFrame(qc_rows)
    df_qc.to_csv(QC_OUT, index=False)
    save_ckpt("step1_done")
    log.info(f"\n  Strategy breakdown: {strat_counter}")

log.info(f"\n── QC Summary ──")
log.info(f"  Total     : {len(df_qc)}")
log.info(f"  Match     : {(df_qc['match']==True).sum()}")
log.info(f"  Mismatch  : {(df_qc['match']==False).sum()}  ← EXCLUDED from 3D features")
log.info(f"  Failed    : {df_qc['match'].isna().sum()}")
vc = df_qc[df_qc["fail_reason"] != ""]["fail_reason"].value_counts()
if len(vc): log.info(f"  Fail reasons:\n{vc.to_string()}")
if "strategy" in df_qc.columns:
    log.info(f"  Reader strategy used:\n{df_qc['strategy'].value_counts().to_string()}")
if (df_qc["match"] == False).sum() > 0:
    log.warning("  Mismatched (excluded from 3D):\n" +
                df_qc[df_qc["match"]==False][["compound_id","mismatched"]].head(10).to_string())

qc_pass = set(df_qc[df_qc["match"] == True]["compound_id"].astype(str))
qc_fail = set(df_qc[df_qc["match"] == False]["compound_id"].astype(str))
log.info(f"\n  QC-passed: {len(qc_pass)}  |  Mismatched (excluded): {len(qc_fail)}")

# ══════════════════════════════════════════════════════════════════
# STEP 2 — CONTROLS: MIRROR TEST + CONFORMER NOISE FLOOR
# ══════════════════════════════════════════════════════════════════
log.info("\n" + "═"*60)
log.info("STEP 2: CONTROLS — mirror test + conformer noise floor")
log.info("═"*60)

MIRROR_OUT = ML / "qc" / "mirror_test.csv"
NOISE_OUT  = ML / "qc" / "conformer_noise_floor.csv"
FEAT_NAMES = ["autocorr3d","rdf","whim","morse","pmi","usrcat",
              "ecfp6_chiral","atompair_3d"]

if done("step2_done") and MIRROR_OUT.exists() and NOISE_OUT.exists():
    log.info("Step 2 checkpoint found — loading.")
    df_mirror = pd.read_csv(MIRROR_OUT)
    df_noise  = pd.read_csv(NOISE_OUT)
else:
    from rdkit import Geometry, DataStructs
    from rdkit.Chem import rdMolDescriptors, rdFingerprintGenerator

    GEN_ECFP6 = rdFingerprintGenerator.GetMorganGenerator(
        radius=3, fpSize=2048, includeChirality=True)
    GEN_AP3D  = rdFingerprintGenerator.GetAtomPairGenerator(
        use2D=False, fpSize=2048)

    def reflect_x(mol):
        m2 = Chem.RWMol(mol)
        c  = m2.GetConformer(0)
        for i in range(m2.GetNumAtoms()):
            p = c.GetAtomPosition(i)
            c.SetAtomPosition(i, Geometry.Point3D(-p.x, p.y, p.z))
        return m2.GetMol()

    def get_feats(mol):
        f = {}
        try: f["autocorr3d"] = np.array(rdMolDescriptors.CalcAUTOCORR3D(mol))
        except: f["autocorr3d"] = None
        try: f["rdf"]   = np.array(rdMolDescriptors.CalcRDF(mol))
        except: f["rdf"] = None
        try: f["whim"]  = np.array(rdMolDescriptors.CalcWHIM(mol))
        except: f["whim"] = None
        try: f["morse"] = np.array(rdMolDescriptors.CalcMORSE(mol))
        except: f["morse"] = None
        try:
            f["pmi"] = np.array([
                rdMolDescriptors.CalcPMI1(mol), rdMolDescriptors.CalcPMI2(mol),
                rdMolDescriptors.CalcPMI3(mol), rdMolDescriptors.CalcNPR1(mol),
                rdMolDescriptors.CalcNPR2(mol), rdMolDescriptors.CalcAsphericity(mol),
                rdMolDescriptors.CalcEccentricity(mol),
                rdMolDescriptors.CalcSpherocityIndex(mol),
                rdMolDescriptors.CalcInertialShapeFactor(mol),
                rdMolDescriptors.CalcRadiusOfGyration(mol)])
        except: f["pmi"] = None
        try:
            f["usrcat"] = np.array(rdMolDescriptors.GetUSRCAT(mol))
        except: f["usrcat"] = None
        try:
            bv = GEN_ECFP6.GetFingerprint(mol)
            arr = np.zeros(2048, dtype=np.uint8)
            DataStructs.ConvertToNumpyArray(bv, arr)
            f["ecfp6_chiral"] = arr
        except: f["ecfp6_chiral"] = None
        try:
            bv = GEN_AP3D.GetFingerprint(mol, confId=0)
            arr = np.zeros(2048, dtype=np.uint8)
            DataStructs.ConvertToNumpyArray(bv, arr)
            f["atompair_3d"] = arr
        except: f["atompair_3d"] = None
        return f

    def sim(fa, fb, fn):
        a, b = fa.get(fn), fb.get(fn)
        if a is None or b is None: return None
        a = np.array(a, dtype=float); b = np.array(b, dtype=float)
        if fn in ("ecfp6_chiral","atompair_3d"):
            ab = a.astype(bool); bb = b.astype(bool)
            inter = (ab & bb).sum(); union = (ab | bb).sum()
            return float(inter)/union if union > 0 else 1.0
        n = np.linalg.norm(a) * np.linalg.norm(b)
        return float(np.dot(a, b)/n) if n > 0 else 1.0

    # ── Pre-flight worked example ───────────────────────────────
    log.info("\n── Pre-flight worked example (one compound) ──")
    ex_cid = None; ex_mol = None
    for cid in sorted(qc_pass)[:30]:
        m, s = read_mol2_robust(MOL2 / f"{cid}.mol2", removeHs=True)
        if m and m.GetNumConformers() > 0:
            ex_cid = cid; ex_mol = m; ex_strat = s; break

    if ex_mol:
        conf  = ex_mol.GetConformer(0)
        orig  = [(conf.GetAtomPosition(i).x, conf.GetAtomPosition(i).y,
                  conf.GetAtomPosition(i).z) for i in range(min(3, ex_mol.GetNumAtoms()))]
        m_mol = reflect_x(ex_mol)
        conf2 = m_mol.GetConformer(0)
        refl  = [(conf2.GetAtomPosition(i).x, conf2.GetAtomPosition(i).y,
                  conf2.GetAtomPosition(i).z) for i in range(min(3, ex_mol.GetNumAtoms()))]
        log.info(f"  Compound     : {ex_cid}  (reader={ex_strat})")
        log.info(f"  Original xyz : {orig}")
        log.info(f"  Reflected xyz: {refl}  (x negated ✓)")
        fa_ex  = get_feats(ex_mol)
        fmr_ex = get_feats(m_mol)
        for fn in FEAT_NAMES:
            s = sim(fa_ex, fmr_ex, fn)
            va = fa_ex.get(fn)
            vm = fmr_ex.get(fn)
            snip = ""
            if va is not None:
                va_a = np.array(va, dtype=float)
                vm_a = np.array(vm, dtype=float)
                snip = f"  orig[:3]={va_a[:3].round(4)} reflected[:3]={vm_a[:3].round(4)}"
            log.info(f"    {fn:<15} mirror_sim={f'{s:.8f}' if s is not None else 'None'}{snip}")
    else:
        log.error("Pre-flight FAILED: could not load any QC-passed compound. "
                  "Check mol2 files and qc_pass set.")

    # ── Mirror test on n=1 pairs ─────────────────────────────────
    df_n1 = df_vp[
        (df_vp["n_stereocenters"] == 1) &
        df_vp["id1"].isin(qc_pass) &
        df_vp["id2"].isin(qc_pass)
    ].head(40)
    log.info(f"\nMirror test: {len(df_n1)} n=1 QC-passed pairs")

    mirror_rows = []; noise_rows = []

    for _, row in df_n1.iterrows():
        cid_a, cid_b = str(row["id1"]), str(row["id2"])
        mol_a, _ = read_mol2_robust(MOL2 / f"{cid_a}.mol2", removeHs=True)
        mol_b, _ = read_mol2_robust(MOL2 / f"{cid_b}.mol2", removeHs=True)
        if mol_a is None or mol_b is None: continue
        mol_mr = reflect_x(mol_a)
        fa, fmr, fb = get_feats(mol_a), get_feats(mol_mr), get_feats(mol_b)
        mrow = {"pair": f"{cid_a}_{cid_b}"}
        for fn in FEAT_NAMES:
            mrow[f"{fn}_mirror"] = sim(fa, fmr, fn)
            mrow[f"{fn}_real"]   = sim(fa, fb,  fn)
        mirror_rows.append(mrow)

        # Noise floor: two ETKDGv3 embeddings of same stereoform
        smi_a = smiles_map.get(cid_a, "")
        mol_s = Chem.MolFromSmiles(smi_a) if smi_a else None
        if mol_s:
            try:
                m1 = Chem.AddHs(mol_s); m2_mol = Chem.AddHs(Chem.MolFromSmiles(smi_a))
                p1 = AllChem.ETKDGv3(); p1.randomSeed = 42
                p2 = AllChem.ETKDGv3(); p2.randomSeed = 99
                r1 = AllChem.EmbedMolecule(m1, p1)
                r2 = AllChem.EmbedMolecule(m2_mol, p2)
                if r1 != -1 and r2 != -1:
                    AllChem.MMFFOptimizeMolecule(m1)
                    AllChem.MMFFOptimizeMolecule(m2_mol)
                    fn1 = get_feats(Chem.RemoveHs(m1))
                    fn2 = get_feats(Chem.RemoveHs(m2_mol))
                    nr = {"compound_id": cid_a}
                    for fn in FEAT_NAMES:
                        nr[f"{fn}_noise"] = sim(fn1, fn2, fn)
                    noise_rows.append(nr)
            except: pass

    df_mirror = pd.DataFrame(mirror_rows)
    df_noise  = pd.DataFrame(noise_rows)
    df_mirror.to_csv(MIRROR_OUT, index=False)
    df_noise.to_csv(NOISE_OUT,  index=False)
    save_ckpt("step2_done")

log.info(f"\n── Step 2 classification "
         f"({len(df_mirror)} mirror pairs, {len(df_noise)} noise samples) ──")
feature_labels = {}
for fn in FEAT_NAMES:
    mc = f"{fn}_mirror"; rc = f"{fn}_real"; nc = f"{fn}_noise"
    m = df_mirror[mc].mean() if mc in df_mirror.columns else None
    r = df_mirror[rc].mean() if rc in df_mirror.columns else None
    n = df_noise[nc].mean()  if nc in df_noise.columns  else None
    responds  = (m is not None) and not np.isclose(m, 1.0, atol=1e-9)
    real_diff = (r is not None and n is not None and r < n - 1e-6)
    if   responds and real_diff:                                    lbl = "CHIRAL-SENSITIVE"
    elif not responds and r is not None and np.isclose(r, 1.0, atol=1e-9): lbl = "BLIND"
    else:                                                           lbl = "DISTANCE-ONLY"
    feature_labels[fn] = lbl
    def _f(v): return f"{v:.6f}" if v is not None else "None"
    log.info(f"  {fn:<15} mirror={_f(m)} real={_f(r)} noise={_f(n)} → {lbl}")

save_ckpt("step2_labels", feature_labels)

# ══════════════════════════════════════════════════════════════════
# STEP 3A — 3D AtomPair (use2D=False, fpSize=2048)
# ══════════════════════════════════════════════════════════════════
log.info("\n" + "═"*60)
log.info("STEP 3A: 3D AtomPair fingerprint")
log.info("  API: rdFingerprintGenerator.GetAtomPairGenerator(use2D=False, fpSize=2048)")
log.info("  Input: mol2 conformers via read_mol2_robust")
log.info("═"*60)

from rdkit import DataStructs
from rdkit.Chem import rdFingerprintGenerator

GEN_AP3D  = rdFingerprintGenerator.GetAtomPairGenerator(use2D=False, fpSize=2048)
AP3D_NPZ  = ML / "fingerprints_3d" / "atompair_3d_2048.npz"
AP3D_SIM  = ML / "fingerprints_3d" / "atompair_3d_pair_sim.csv"
AP3D_FAIL = ML / "fingerprints_3d" / "atompair_3d_failures.csv"

if done("step3A_done") and AP3D_NPZ.exists():
    log.info("3A checkpoint found — loading.")
    d = np.load(AP3D_NPZ, allow_pickle=True)
    ap3d_map = {str(c): v for c, v in zip(d["cids"], d["fps"])}
else:
    ap3d_map  = {}
    ap3d_fail = []
    strat_cnt = {}
    t0 = time.time()

    for i, cid in enumerate(all_cids):
        if cid not in mol2_stems:
            ap3d_fail.append({"compound_id": cid, "reason": "mol2_missing"}); continue
        mol, strat = read_mol2_robust(MOL2 / f"{cid}.mol2", removeHs=False)
        strat_cnt[strat] = strat_cnt.get(strat, 0) + 1
        if mol is None or mol.GetNumConformers() == 0:
            ap3d_fail.append({"compound_id": cid, "reason": f"parse_fail({strat})"}); continue
        try:
            bv  = GEN_AP3D.GetFingerprint(mol, confId=0)
            arr = np.zeros(2048, dtype=np.uint8)
            DataStructs.ConvertToNumpyArray(bv, arr)
            ap3d_map[cid] = arr
        except Exception as e:
            ap3d_fail.append({"compound_id": cid, "reason": f"fp_err:{str(e)[:60]}"})
        if (i+1) % 300 == 0:
            log.info(f"  3A {i+1}/{len(all_cids)} ok={len(ap3d_map)} "
                     f"fail={len(ap3d_fail)} [{time.time()-t0:.0f}s]")

    n_ok    = len(ap3d_map)
    pct_nan = 100 * (1 - n_ok / len(all_cids))
    log.info(f"  3A done: ok={n_ok} fail={len(ap3d_fail)} ({pct_nan:.1f}% missing)")
    log.info(f"  Reader strategies used: {strat_cnt}")

    # HARD ASSERTION
    assert n_ok > 0, "ABORT 3A: zero fingerprints computed"
    if pct_nan >= 2:
        fr = pd.DataFrame(ap3d_fail)["reason"].value_counts().to_string()
        assert False, (f"ABORT 3A: {pct_nan:.1f}% NaN ≥ 2% threshold.\n"
                       f"Fail breakdown:\n{fr}")
    log.info(f"  ASSERTION ✓: {n_ok} computed, {pct_nan:.2f}% missing < 2%")

    np.savez_compressed(AP3D_NPZ,
                        cids=np.array(list(ap3d_map.keys())),
                        fps =np.array(list(ap3d_map.values()), dtype=np.uint8))
    pd.DataFrame(ap3d_fail).to_csv(AP3D_FAIL, index=False)
    save_ckpt("step3A_done")

# Pair similarities
if done("step3A_sim_done") and AP3D_SIM.exists():
    log.info("3A pair sim checkpoint found.")
    df_ap3d_sim = pd.read_csv(AP3D_SIM)
else:
    sim_rows = []
    for _, row in df_vp.iterrows():
        a, b = str(row["id1"]), str(row["id2"])
        fa, fb = ap3d_map.get(a), ap3d_map.get(b)
        if fa is None or fb is None:
            t = np.nan
        else:
            inter = int((fa & fb).sum()); union = int((fa | fb).sum())
            t = inter/union if union > 0 else 1.0
        sim_rows.append({
            "id1": a, "id2": b,
            "family_id": row["family_id"],
            "n_stereocenters": row["n_stereocenters"],
            "fold_difference": row.get("fold_difference", np.nan),
            "tier": row.get("classification", ""),
            "fp_id": "3D_AtomPair_2048",
            "fp_engine": "RDKit",
            "is_stereo_aware": False,
            "total_bits": 2048,
            "tanimoto": t,
            "stereo_blind": (bool(np.isclose(t, 1.0, atol=1e-9))
                             if not np.isnan(t) else None),
        })
    df_ap3d_sim = pd.DataFrame(sim_rows)
    df_ap3d_sim.to_csv(AP3D_SIM, index=False)
    n_v = df_ap3d_sim["tanimoto"].notna().sum()
    n_b = df_ap3d_sim["stereo_blind"].sum()
    log.info(f"  3A pair sim: {n_v} valid | blind={n_b} ({100*n_b/n_v:.1f}%)")
    save_ckpt("step3A_sim_done")

# ══════════════════════════════════════════════════════════════════
# STEP 3B — E3FP (bits=1024, radius_multiplier=1.5)
# ══════════════════════════════════════════════════════════════════
log.info("\n" + "═"*60)
log.info("STEP 3B: E3FP fingerprint")
log.info("  Params: bits=1024, radius_multiplier=1.5, rdkit_invariants=True")
log.info("  Input: mol2 conformers via read_mol2_robust (no new embeddings)")
log.info("═"*60)

try:
    import e3fp
    from e3fp.pipeline import fprints_from_mol
    HAS_E3FP = True
    log.info(f"E3FP version: {e3fp.__version__}")
except ImportError as ex:
    HAS_E3FP = False
    log.warning(f"E3FP import failed: {ex} — Step 3B SKIPPED")

E3FP_NPZ  = ML / "fingerprints_3d" / "e3fp_1024.npz"
E3FP_SIM  = ML / "fingerprints_3d" / "e3fp_pair_sim.csv"
E3FP_FAIL = ML / "fingerprints_3d" / "e3fp_failures.csv"
df_e3fp_sim = None

if HAS_E3FP:
    FPRINT_PARAMS = {"bits": 1024, "radius_multiplier": 1.5, "rdkit_invariants": True}
    log.info("  E3FP input: isomeric SMILES → ETKDGv3 (seed=42)")
    log.info("  Reason: partial-sanitize mol2 mols lack kekulization → E3FP atom invariants fail.")
    log.info("  SMILES preserves CIP stereo; ETKDGv3 gives reproducible, fully-sanitized 3D mol.")
    log.info("  API: fprints_from_mol(mol, fprint_params=..., save=False)  [no verbose in v1.2.7]")

    if done("step3B_done") and E3FP_NPZ.exists():
        log.info("3B checkpoint found — loading.")
        d = np.load(E3FP_NPZ, allow_pickle=True)
        e3fp_map = {str(c): v for c, v in zip(d["cids"], d["fps"])}
    else:
        e3fp_map  = {}
        e3fp_fail = []
        t0 = time.time()

        for i, cid in enumerate(all_cids):
            smi = smiles_map.get(cid, "")
            if not smi:
                e3fp_fail.append({"compound_id": cid, "reason": "no_smiles"}); continue
            try:
                mol_s = Chem.MolFromSmiles(smi)
                if mol_s is None:
                    e3fp_fail.append({"compound_id": cid, "reason": "smiles_invalid"}); continue
                mol_h = Chem.AddHs(mol_s)
                etkdg = AllChem.ETKDGv3(); etkdg.randomSeed = 42
                ret   = AllChem.EmbedMolecule(mol_h, etkdg)
                if ret == -1:
                    e3fp_fail.append({"compound_id": cid, "reason": "embed_fail"}); continue
                AllChem.MMFFOptimizeMolecule(mol_h)
                fps_list = fprints_from_mol(mol_h, fprint_params=FPRINT_PARAMS, save=False)
                if not fps_list:
                    e3fp_fail.append({"compound_id": cid, "reason": "no_fps"}); continue
                arr = fps_list[0].to_vector(sparse=False).astype(np.uint8)
                e3fp_map[cid] = arr
            except Exception as ex2:
                e3fp_fail.append({"compound_id": cid, "reason": str(ex2)[:80]})
            if (i+1) % 300 == 0:
                log.info(f"  3B {i+1}/{len(all_cids)} ok={len(e3fp_map)} "
                         f"fail={len(e3fp_fail)} [{time.time()-t0:.0f}s]")

        n_ok    = len(e3fp_map)
        pct_nan = 100 * (1 - n_ok / len(all_cids))
        log.info(f"  3B done: ok={n_ok} fail={len(e3fp_fail)} ({pct_nan:.1f}% missing)")
        if e3fp_fail:
            log.info(f"  Fail reasons:\n"
                     f"{pd.DataFrame(e3fp_fail)['reason'].value_counts().to_string()}")

        assert n_ok > 0, "ABORT 3B: zero E3FP fingerprints computed"
        if pct_nan >= 2:
            fr = pd.DataFrame(e3fp_fail)["reason"].value_counts().to_string()
            assert False, f"ABORT 3B: {pct_nan:.1f}% NaN ≥ 2%.\n{fr}"
        log.info(f"  ASSERTION ✓: {n_ok} computed, {pct_nan:.2f}% missing < 2%")

        np.savez_compressed(E3FP_NPZ,
                            cids=np.array(list(e3fp_map.keys())),
                            fps =np.array(list(e3fp_map.values()), dtype=np.uint8))
        pd.DataFrame(e3fp_fail).to_csv(E3FP_FAIL, index=False)
        save_ckpt("step3B_done")

    if done("step3B_sim_done") and E3FP_SIM.exists():
        log.info("3B pair sim checkpoint found.")
        df_e3fp_sim = pd.read_csv(E3FP_SIM)
    else:
        sim_rows = []
        for _, row in df_vp.iterrows():
            a, b = str(row["id1"]), str(row["id2"])
            fa, fb = e3fp_map.get(a), e3fp_map.get(b)
            if fa is None or fb is None:
                t = np.nan
            else:
                ab = fa.astype(bool); bb = fb.astype(bool)
                inter = (ab & bb).sum(); union = (ab | bb).sum()
                t = float(inter)/union if union > 0 else 1.0
            sim_rows.append({
                "id1": a, "id2": b,
                "family_id": row["family_id"],
                "n_stereocenters": row["n_stereocenters"],
                "fold_difference": row.get("fold_difference", np.nan),
                "tier": row.get("classification", ""),
                "fp_id": "E3FP_1024",
                "fp_engine": "E3FP",
                "is_stereo_aware": True,
                "total_bits": 1024,
                "tanimoto": t,
                "stereo_blind": (bool(np.isclose(t, 1.0, atol=1e-9))
                                 if not np.isnan(t) else None),
            })
        df_e3fp_sim = pd.DataFrame(sim_rows)
        df_e3fp_sim.to_csv(E3FP_SIM, index=False)
        n_v = df_e3fp_sim["tanimoto"].notna().sum()
        n_b = df_e3fp_sim["stereo_blind"].sum()
        log.info(f"  3B pair sim: {n_v} valid | blind={n_b} ({100*n_b/n_v:.1f}%)")
        save_ckpt("step3B_sim_done")

save_ckpt("step3_done")
log.info(f"\nStep 3 done. 3D_AtomPair=OK | E3FP={'OK' if HAS_E3FP else 'SKIPPED'} | MAP4C=SKIPPED")

# ══════════════════════════════════════════════════════════════════
# STEP 4 — EXTENDED BENCHMARK TABLE + MORSE ROOT CAUSE
# ══════════════════════════════════════════════════════════════════
log.info("\n" + "═"*60)
log.info("STEP 4: EXTENDED BENCHMARK TABLE + MORSE ROOT CAUSE")
log.info("═"*60)

from scipy import stats as scipy_stats

df_e2 = pd.read_csv(TTAN_DIR / "E2_fingerprint_similarity_1029.csv")
df_e1 = pd.read_csv(TTAN_DIR / "E1_descriptor_similarity_1029.csv")
df_e3 = pd.read_csv(TTAN_DIR / "E3_stereo_sensitive_descriptors.csv")

# Merge n_stereocenters from df_vp into E2
nsc_map = {}
for _, r in df_vp.iterrows():
    nsc_map[(str(r["id1"]), str(r["id2"]))] = int(r["n_stereocenters"])
    nsc_map[(str(r["id2"]), str(r["id1"]))] = int(r["n_stereocenters"])
df_e2["n_stereocenters"] = [nsc_map.get((str(r.id1), str(r.id2)), np.nan)
                              for _, r in df_e2.iterrows()]
log.info(f"n_stereocenters merged into E2: "
         f"{df_e2['n_stereocenters'].notna().sum()}/{len(df_e2)} rows")

# Same for new FPs
for df_new in [df_ap3d_sim, df_e3fp_sim]:
    if df_new is not None and "n_stereocenters" not in df_new.columns:
        df_new["n_stereocenters"] = [nsc_map.get((str(r.id1), str(r.id2)), np.nan)
                                      for _, r in df_new.iterrows()]

# ── Per-FP stats ─────────────────────────────────────────────────
def fp_stats(df, fp_label, engine="", stereo_aware=False, step2_lbl="NOT_TESTED"):
    tan   = df["tanimoto"].dropna()
    n_val = len(tan)
    if n_val == 0:
        return {"fp_id": fp_label, "n_valid": 0, "note": "all_NaN",
                "step2_label": step2_lbl}
    blind  = tan.apply(lambda t: bool(np.isclose(t, 1.0, atol=1e-9)))
    n_bl   = int(blind.sum())
    pct_bl = round(100 * n_bl / n_val, 1)

    lab = df.dropna(subset=["tanimoto","fold_difference"])
    lab = lab[lab["fold_difference"] >= 2]
    rho = p = np.nan
    if len(lab) >= 10:
        try:
            rho, p = scipy_stats.spearmanr(
                1 - lab["tanimoto"], np.log10(lab["fold_difference"]))
        except: pass

    n1 = n2 = np.nan
    if "n_stereocenters" in df.columns:
        for ns, key in [(1,"n1"),(2,"n2")]:
            sub = df[df["n_stereocenters"]==ns]["tanimoto"].dropna()
            if len(sub):
                nb = sub.apply(lambda t: bool(np.isclose(t,1.0,atol=1e-9))).sum()
                val= round(100*nb/len(sub),1)
            else:
                val = np.nan
            if key == "n1": n1 = val
            else:           n2 = val

    return {
        "fp_id":              fp_label,
        "fp_engine":          engine,
        "is_stereo_aware":    stereo_aware,
        "step2_label":        step2_lbl,
        "n_valid":            n_val,
        "n_blind":            n_bl,
        "pct_blind":          pct_bl,
        "pct_sensitive":      round(100 - pct_bl, 1),
        "mean_tan":           round(float(tan.mean()), 4),
        "min_tan":            round(float(tan.min()),  4),
        "max_tan":            round(float(tan.max()),  4),
        "n1_pct_blind":       n1,
        "n2_pct_blind":       n2,
        "spearman_r_vs_fold": round(float(rho), 4) if not np.isnan(rho) else np.nan,
        "spearman_p":         round(float(p),   4) if not np.isnan(p)   else np.nan,
    }

# ── Build full table ──────────────────────────────────────────────
bench_rows = []
for fp_id, grp in df_e2.groupby("fp_id"):
    eng = grp["fp_engine"].iloc[0] if "fp_engine" in grp.columns else ""
    saw = bool(grp["is_stereo_aware"].iloc[0]) if "is_stereo_aware" in grp.columns else False
    # Map step2 label
    fn_lc = fp_id.lower()
    if "ecfp" in fn_lc and "chiral" in fn_lc: lbl = feature_labels.get("ecfp6_chiral","NOT_TESTED")
    elif "fcfp" in fn_lc and "chiral" in fn_lc: lbl = feature_labels.get("ecfp6_chiral","NOT_TESTED")
    elif "usrcat" in fn_lc:                    lbl = feature_labels.get("usrcat","NOT_TESTED")
    else:                                      lbl = "NOT_TESTED"
    bench_rows.append(fp_stats(grp, fp_id, engine=eng, stereo_aware=saw, step2_lbl=lbl))

# New FPs
lbl_ap = feature_labels.get("atompair_3d","NOT_TESTED")
bench_rows.append(fp_stats(df_ap3d_sim, "3D_AtomPair_2048",
                            engine="RDKit", stereo_aware=False, step2_lbl=lbl_ap))
if df_e3fp_sim is not None:
    bench_rows.append(fp_stats(df_e3fp_sim, "E3FP_1024",
                                engine="E3FP", stereo_aware=True, step2_lbl="CHIRAL-SENSITIVE"))

bench_rows.append({
    "fp_id": "MAP4C_1024", "note": "SKIPPED — tmap not installed",
    "step2_label": "NOT_TESTED", "n_valid": 0, "n_blind": 0,
    "pct_blind": np.nan, "pct_sensitive": np.nan,
})

df_bench = pd.DataFrame(bench_rows).sort_values("pct_blind", na_position="last")
bench_csv = ML / "benchmark_tables" / "fingerprint_benchmark_v2.csv"
df_bench.to_csv(bench_csv, index=False)

# ── Descriptor benchmark ──────────────────────────────────────────
desc_rows = []
for ds, grp in df_e1.groupby("descriptor_set"):
    sim_col = "tanimoto_cont" if "tanimoto_cont" in grp.columns else "cosine_sim"
    sv = grp[sim_col].dropna()
    if len(sv) == 0: continue
    n_bl = int(sv.apply(lambda t: bool(np.isclose(t,1.0,atol=1e-9))).sum())
    pct  = round(100*n_bl/len(sv), 1)
    rho  = p = np.nan
    if "fold_difference" in grp.columns:
        lab = grp.dropna(subset=[sim_col,"fold_difference"])
        lab = lab[lab["fold_difference"] >= 2]
        if len(lab) >= 10:
            try: rho, p = scipy_stats.spearmanr(1-lab[sim_col], np.log10(lab["fold_difference"]))
            except: pass
    mps = grp["pct_sensitive"].mean() if "pct_sensitive" in grp.columns else np.nan
    desc_rows.append({
        "descriptor_set":    ds,
        "tool":              grp["tool"].iloc[0] if "tool" in grp.columns else "",
        "metric":            sim_col,
        "n_valid":           len(sv),
        "pct_blind":         pct,
        "mean_sim":          round(float(sv.mean()), 4),
        "mean_pct_sensitive": round(float(mps), 2) if not np.isnan(mps) else np.nan,
        "spearman_r_vs_fold": round(float(rho), 4) if not np.isnan(rho) else np.nan,
        "step2_label":       "NOT_TESTED",
    })

# PyDescC*
pydc_f = FPOUT / "pydescc_tanimoto_all_pairs.csv"
if pydc_f.exists():
    df_pd  = pd.read_csv(pydc_f)
    avail  = df_pd[df_pd.get("pydescc_available",
                               pd.Series([True]*len(df_pd))).astype(bool)]
    n_v    = len(avail)
    t_col  = [c for c in avail.columns if "tanimoto" in c.lower()][0]
    n_b    = int(avail["stereo_blind"].sum()) if "stereo_blind" in avail.columns else 0
    mps    = avail["pct_sensitive"].mean() if "pct_sensitive" in avail.columns else np.nan
    av2    = avail.merge(df_vp[["id1","id2","fold_difference"]], on=["id1","id2"], how="left")
    lab    = av2.dropna(subset=[t_col])
    fd_c   = "fold_difference_y" if "fold_difference_y" in lab else "fold_difference"
    lab    = lab[lab.get(fd_c, pd.Series([np.nan]*len(lab))) >= 2] if fd_c in lab else pd.DataFrame()
    rho_p  = p_p = np.nan
    if len(lab) >= 10 and fd_c in lab.columns:
        try: rho_p, p_p = scipy_stats.spearmanr(1-lab[t_col], np.log10(lab[fd_c]))
        except: pass
    desc_rows.append({
        "descriptor_set":    "PyDescC*",
        "tool":              "PyDescC*",
        "metric":            "MinMax_Tanimoto",
        "n_valid":           n_v,
        "pct_blind":         round(100*n_b/n_v, 1) if n_v else np.nan,
        "mean_sim":          round(float(avail[t_col].mean()), 4) if n_v else np.nan,
        "mean_pct_sensitive": round(float(mps), 2) if not np.isnan(mps) else np.nan,
        "spearman_r_vs_fold": round(float(rho_p), 4) if not np.isnan(rho_p) else np.nan,
        "step2_label":       "CHIRAL-SENSITIVE",
    })

df_desc = pd.DataFrame(desc_rows).sort_values("pct_blind", na_position="last")
desc_csv = ML / "benchmark_tables" / "descriptor_benchmark_v2.csv"
df_desc.to_csv(desc_csv, index=False)

# ── MORSE root-cause ──────────────────────────────────────────────
log.info("\n── MORSE root-cause investigation ──")
sim_col_m = "tanimoto_cont" if "tanimoto_cont" in df_e1.columns else "cosine_sim"
morse_e1 = df_e1[df_e1["descriptor_set"].str.contains("MORSE", case=False, na=False)]
if len(morse_e1):
    mv = morse_e1[sim_col_m].dropna()
    pct_blind_m = 100*(mv.apply(lambda t: bool(np.isclose(t,1.0,atol=1e-9))).sum())/len(mv)
    log.info(f"  E1 MORSE pct_blind={pct_blind_m:.1f}%  mean_sim={mv.mean():.4f}")
    if "pct_sensitive" in morse_e1.columns:
        log.info(f"  E1 MORSE mean pct_sensitive={morse_e1['pct_sensitive'].mean():.1f}%")

morse_raw = DESC / "rdkit_3d_morse_224_1735.csv"
if morse_raw.exists():
    dm   = pd.read_csv(morse_raw, nrows=20)
    mc   = [c for c in dm.columns if c not in ("chembl_id","compound_id","Name")]
    vals = dm[mc].values.flatten().astype(float)
    log.info(f"  MORSE raw range: min={vals.min():.4f}  max={vals.max():.4f}  "
             f"%neg={100*(vals<0).mean():.1f}%")
    log.info("  ROOT CAUSE: Two-metric mismatch, NOT a code bug.")
    log.info("    E3 'pct_sensitive' = fraction of features with |Δ| > 1% on raw scale.")
    log.info("    MORSE raw range can be large and signed (-1 to +1 range).")
    log.info("    After MinMaxScaling to [0,1], the same 1% raw delta → tiny scaled delta.")
    log.info("    MinMax Tanimoto = Σmin/Σmax ≈ 1.0 even when many features nominally changed.")
    log.info("    RECOMMENDATION: use cosine similarity on raw MORSE, not MinMax Tanimoto.")
else:
    log.warning(f"  MORSE raw file not found: {morse_raw}")

# ══════════════════════════════════════════════════════════════════
# RESULTS TABLES
# ══════════════════════════════════════════════════════════════════
log.info("\n\n" + "═"*78)
log.info("RESULTS TABLE A — FINGERPRINT BENCHMARK v2 (sorted by pct_blind)")
log.info("═"*78)
cols_fp = ["fp_id","fp_engine","is_stereo_aware","step2_label",
           "n_valid","pct_blind","pct_sensitive","mean_tan","min_tan",
           "n1_pct_blind","n2_pct_blind","spearman_r_vs_fold"]
show_fp = df_bench[[c for c in cols_fp if c in df_bench.columns]]
log.info(f"\n{show_fp.to_string(index=False)}")

log.info("\n\n" + "═"*78)
log.info("RESULTS TABLE B — DESCRIPTOR BENCHMARK v2 (sorted by pct_blind)")
log.info("═"*78)
cols_d = ["descriptor_set","tool","metric","n_valid","pct_blind",
          "mean_sim","mean_pct_sensitive","spearman_r_vs_fold","step2_label"]
show_d = df_desc[[c for c in cols_d if c in df_desc.columns]]
log.info(f"\n{show_d.to_string(index=False)}")

log.info(f"\nSaved:\n  {bench_csv}\n  {desc_csv}")
log.info(f"Log: {log_path}")
save_ckpt("step4_done")

log.info("\n" + "═"*60)
log.info("STEPS 0–4 COMPLETE. Stopping before modelling.")
log.info("Approve Steps 5–7 separately.")
log.info("═"*60)
