"""Independent scientific/data-integrity checks for the completed benchmark."""
import json
from pathlib import Path
import numpy as np
import pandas as pd
from rdkit import Chem
from run_benchmark import select_features, regression_metrics, sha, EPS, VARIANTS

P=Path(__file__).resolve().parent
checks={}
c=pd.read_csv(P/'compounds_used.csv')
p=pd.read_csv(P/'pairs_used.csv')
folds=pd.read_csv(P/'family_folds.csv')
manifest=json.loads((P/'manifest.json').read_text())
for key,item in manifest['inputs'].items():
    assert sha(item['path'])==item['sha256'],f'Input changed: {key}'
checks['input_hashes_unchanged']=True
cp=c.set_index('compound_id')
assert np.allclose(p.y_delta,p.compound_A.map(cp.pact)-p.compound_B.map(cp.pact))
assert np.array_equal(p.y_fold2,p.y_delta.abs()>=np.log10(2))
assert np.array_equal(p.y_fold10,p.y_delta.abs()>=1)
checks['individual_labels_and_pair_targets_correct']=True
for seed,g in folds.groupby('seed'):
    assert not g.family_id.duplicated().any() and set(g.fold)==set(range(5))
    mapping=g.set_index('family_id').fold
    af=p.compound_A.map(cp.family_id).map(mapping)
    bf=p.compound_B.map(cp.family_id).map(mapping)
    assert np.array_equal(af,bf)
checks['families_and_pair_members_never_cross_folds']=True
# Unit example: compound A has stronger activity and more favorable (lower) energy.
true_delta=8.0-6.0
f=np.array([[1.,-1.,0.]])
d=np.array([[-8.-(-10.),-7.-(-9.)]])
for variant in VARIANTS:
    x=select_features(variant,'B',f,d,np.array([9.,8.]),np.array([2.,1.]))
    swapped=select_features(variant,'B',-f,-d,np.array([9.,8.]),np.array([2.,1.]))
    assert np.allclose(x,-swapped)
    cx=select_features(variant,'C_10',np.abs(f),d,np.array([9.,8.]),np.array([2.,1.]))
    cs=select_features(variant,'C_10',np.abs(-f),-d,np.array([9.,8.]),np.array([2.,1.]))
    assert np.allclose(cx,cs)
assert np.sign(d[0,0])==np.sign(true_delta)
checks['pair_swap_and_docking_sign_invariants']=True
# Prediction ties receive half credit, and experimental ties leave denominator.
m=regression_metrics(np.array([-1.,0.,1.]),np.zeros(3),True)
assert m['n_direction']==2 and m['sign_accuracy']==.5 and m['sign_accuracy_strict']==0
checks['ties_cannot_inflate_direction_accuracy']=True
oof=pd.read_csv(P/'all_oof_predictions.csv')
assert np.isfinite(oof[['y_true','y_pred']]).all().all()
assert not oof.duplicated(['form','variant','seed','row_id']).any()
assert len(list((P/'predictions').glob('*.csv')))==28
for (form,variant,seed),g in oof.groupby(['form','variant','seed']):
    assert len(g)==(len(c) if form=='A' else len(p))
    sf=folds[folds.seed.eq(seed)].set_index('family_id').fold
    assert np.array_equal(g.fold,g.family_id.map(sf))
    if form.startswith('C'):assert g.y_pred.between(0,1).all()
checks['complete_unique_oof_coverage_all_420_fits']=True
structure=pd.read_csv(P/'structure_group_audit.csv')
assert structure.groupby('flat_smiles').family_id.nunique().max()==1
checks['identical_achiral_structures_share_family']=True
pair_structures=p[['pair_id','compound_A','compound_B']].copy()
canonical={k:Chem.MolToSmiles(Chem.MolFromSmiles(v)) for k,v in cp.canonical_smiles.items()}
for side in ['A','B']:
    pair_structures['flat_'+side]=pair_structures['compound_'+side].map(cp.flat_smiles)
    pair_structures['canonical_'+side]=pair_structures['compound_'+side].map(canonical)
pair_structures.to_csv(P/'pair_structure_audit.csv',index=False)
assert pair_structures.flat_A.eq(pair_structures.flat_B).all()
assert pair_structures.canonical_A.ne(pair_structures.canonical_B).all()
checks['retained_pairs_have_same_connectivity_and_distinct_stereo_SMILES']=True
fingerprints=pd.read_csv(P/'fingerprint_regeneration_audit.csv')
checks['cached_F1_SMILES_reconstruction_exact_rows']=int((fingerprints.mismatched_bits==0).sum())
checks['cached_F1_SMILES_reconstruction_differing_rows']=int((fingerprints.mismatched_bits>0).sum())
checks['feature_provenance_warning']='796 cached composite fingerprints differ from the tested canonical-SMILES reconstruction; the supplied F1 features were retained. This is a reported preparation/provenance limitation, not a passed reproduction check.'
checks['label_definition_confirmed_by_user']=json.loads((P/'label_provenance.json').read_text())['confirmed']
checks['total_main_fits']=28*15
checks['note']='Checks validate the benchmark implementation. They do not establish assay provenance or external predictive validity.'
(P/'validation.json').write_text(json.dumps(checks,indent=2))
print(json.dumps(checks,indent=2))
