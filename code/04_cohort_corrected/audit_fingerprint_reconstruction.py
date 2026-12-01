"""Diagnostic only: preserve F1 and compare one explicit preparation recipe.

Failure to reproduce a cached row is not proof that its original calculation was
wrong. Mol2 preparation, hydrogen handling and stereochemistry can differ.
"""
from pathlib import Path
import numpy as np
import pandas as pd
from rdkit import Chem
from rdkit.Chem import rdFingerprintGenerator
P=Path(__file__).resolve().parent
f=np.load(P.parent/'feature_blocks/F1_rdkit_chiral_fps.npz',allow_pickle=True)
s=pd.read_csv(P/'compound_audit.csv').set_index('compound_id')
gens=[rdFingerprintGenerator.GetMorganGenerator(radius=r,fpSize=2048,includeChirality=True,
      atomInvariantsGenerator=rdFingerprintGenerator.GetMorganFeatureAtomInvGen() if ft else None)
      for ft,r in [(False,3),(False,2),(True,3),(True,2)]]
records=[]
for i,c in enumerate(f['cids']):
    mol=Chem.MolFromSmiles(s.loc[c,'canonical_smiles'])
    mh=Chem.AddHs(mol)
    arr=np.concatenate([g.GetFingerprintAsNumPy(mh if j<2 else mol) for j,g in enumerate(gens)])
    records.append({'compound_id':c,'mismatched_bits':int(np.count_nonzero(arr!=f['features'][i]))})
pd.DataFrame(records).to_csv(P/'fingerprint_regeneration_audit.csv',index=False)
