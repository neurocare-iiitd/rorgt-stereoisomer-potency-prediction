# GNINA 176-compound recovery and no-imputation re-run

Date: 2026-11-21. Read-only on all pre-existing files. New files written:

| New file | What |
|---|---|
| `data/04_features/gnina_features_complete.csv` | 1719 rows, 1700/1700 cohort coverage |
| `data/04_features/docking_verification_table_complete.csv` | 1707 rows, 1701 finite GNINA |
| `scripts/stereoatlas_lr_gnina_complete.py` | pipeline with imputation hard-disabled |
| `results/final_complete/oof_compound_lr_gnina_complete.npz` | OOF scores |
| `results/final_complete/final_leaderboard_lr_gnina_complete.csv` | metrics table |
| `logs_complete/lr_gnina_complete.log` | run log |
| `results/gnina_complete_rerun.md` | this file |

---

## PART 1 — The missing set

Derived, not taken on trust. `gnina_missing_176.csv` is **NOT FOUND IN REPO**
(the only near-matches are `~/gnina_missing.py` and
`~/docking_RORg_1029/mapping/todo_gnina_missing.txt`, which has exactly 176 lines).

From `data/07_hybrid_benchmark/pairs_used.csv` (1010 rows) ∪ of `compound_A`,`compound_B`
= **1700** unique compounds. `data/04_features/gnina_features.csv` has 1543 rows, all
with finite `gnina_cnn_affinity`; 1524 of them are in the 1700.

```
MISSING COUNT: 176          <- matches the brief
covered:       1524
pairs affected: 120         <- matches the brief
y_fold10 sum: 187   y_fold2 sum: 532
```

**Correction to the brief.** The brief states "the rows already exist in the feature
table with an empty value". They do not. All 176 are **absent as rows** from
`gnina_features.csv` — `g[g.compound_id.isin(miss)]` returns 0 rows. There was no
empty-value merge artifact; the compounds were never written to that table at all.

**Root cause, located.** The Nov 1–2 GNINA run read its ligand list from
`~/docking_RORg_1029/mapping/todo_gnina.txt` (1553 lines) against ligand directory
`~/docking_RORg_1029/ligands_new_smiles`, which holds exactly 1553 `.pdbqt` files.
**None of the 176 has a `.pdbqt` in that directory** (0/176). So this was not a lost
merge step — the 176 were never prepared for, and never submitted to, the Nov 1–2 run.

---

## PART 2 — Where the scores are

All 176 found, in one place, from a dedicated re-run on 2026-11-18/19.

| Source | Rows | Covers the 176 | mtime |
|---|---|---|---|
| `~/docking_RORg_1029/results_fix/gnina_results.csv` | 176 | **176/176** | 2026-11-19 12:24 |
| `~/gnina_features_fix.csv` | 176 | 176/176 | 2026-11-19 12:24 |
| `ml_ror_gamma/data/04_features/gnina_features_1700.csv` | 1719 | 176/176 | 2026-11-19 17:00 |
| `~/fail_gnina.csv` | 182 | 176/176 (input todo list, no scores) | 2026-11-18 17:36 |
| `~/docking_RORg_1029/results/gnina_results.csv` | 1543 | 0/176 | 2026-11-02 16:10 |
| `~/GNINA/gpu_cnn_run/run_2e1836b4/GNINA_gpu_results.csv` | 10 | 0/176 | 2026-11-01 20:06 |

Primary evidence is `results_fix/gnina_results.csv`, all 176 rows `status=done`, each
backed by a per-ligand log and pose file in `~/docking_RORg_1029/gnina_fix_gpu/`
(352 files = 176 `.log` + 176 `_out.sdf`). Progress logs:
`~/docking_RORg_1029/logs/launch_gnina_progress_w0.log:439` and `w1.log:407`, both
`todo : 176 compounds, 88 for this worker`.

Values are in the per-compound CSV; two examples with their log lines:

```
launch_gnina_progress_w0.log:443  DONE CHEMBL3907148 best=-9.26806068 CNNaff=8.1586895 poses=9
launch_gnina_progress_w1.log:411  DONE CHEMBL3911203 best=-8.66876698 CNNaff=8.53725624 poses=9
```

**NOT FOUND: none.** All 176 recovered. No value was estimated, interpolated or
substituted from a similar compound.

### Conflicts — reported, not silently resolved

**107 of the 176 have a second, different, successful GNINA value** in a separate run
tree, `~/GNINA/cpu_cnn_run_35/work/chunk_*/`, dated 2026-05-07 to 2026-06-01
(110 per-ligand logs matched the 176; 107 contain a parsed pose table).

That run is **disqualified**: every one of the 110 command lines carries
`--cnn_rotation 8`, against `--cnn_rotation 24` in both the existing 1524 and the
recovered 176. Same receptor, same box, same `--exhaustiveness 32`, same
`--cnn_scoring rescore`.

The two sets of values are not interchangeable:

```
n compared: 107
mean diff (rot24 - rot8)  +0.2852   sd 0.8306
mean |diff|                0.5648   max 2.7475
Pearson r                  0.4561
```

Worst disagreements (`rot24` used, `rot8` rejected):

| compound | rot24 | rot8 | Δ |
|---|---|---|---|
| CHEMBL6017381 | 8.088 | 5.341 | 2.747 |
| CHEMBL3953884 | 8.398 | 5.899 | 2.499 |
| CHEMBL3911203 | 8.537 | 6.241 | 2.296 |
| CHEMBL3953288 | 7.936 | 5.646 | 2.290 |
| CHEMBL5918242 | 8.038 | 5.906 | 2.132 |

r = 0.46 between two CNN-rotation settings on the same poses is itself worth knowing:
GNINA CNN affinity is not stable to the rotation count at this scale.
Full listing: `conflicts_full.csv` in the session scratchpad.

---

## PART 3 — Same-experiment verification

Pulled from command lines and run headers, not assumed.

| Setting | Existing 1524 | Recovered 176 | |
|---|---|---|---|
| GNINA version | v1.3.2 master:f23dd2b, Built Jul 8 2025 | identical | PASS |
| Receptor | `~/944_newsplit/ligand_centroid/7NPC.pdbqt` (HETATM: 6) | identical | PASS |
| Box centre | (-1.694, -43.963, -15.057) | identical | PASS |
| Box size | (30.0, 26.4, 28.9) | identical | PASS |
| Exhaustiveness | 32 | 32 | PASS |
| `num_modes` | 9 | 9 | PASS |
| `cnn_scoring` | rescore | rescore | PASS |
| `cnn_rotation` | 24 | 24 | PASS |
| Seed | 42 | 42 | PASS |
| GPU | Tesla V100-PCIE-16GB | Tesla V100-PCIE-16GB | PASS |
| **`--cpu` threads** | **8** (1553/1553 logs) | **17** (176/176 logs) | **DIFFERS** |
| **Ligand pdbqt source** | `docking_RORg_1029/ligands_new_smiles` (1553/1553) | `docking/rdkit_ligands/rdkit_pdbqt` (176/176) | **DIFFERS** |

Sources: `~/docking_RORg_1029/results/gnina_run_settings.txt:1-24`;
`logs/launch_gnina_progress_w0.log:435-442` (fix) and `:15-22` (original);
per-ligand `Commandline:` lines in `gnina/` and `gnina_fix_gpu/`.

Note `results_fix/gnina_run_settings.txt` records only
`exhaustiveness=32 cnn_rotation=24 seed=42` — version, receptor and box are
**NOT in that file**; they come from the progress-log headers and the per-ligand logs.

### Numeric range — PASS

```
existing 1524  n=1543  min=4.968 max=9.126 mean=7.789 sd=0.704
recovered 176  n= 176  min=4.999 max=8.542 mean=7.616 sd=0.683
outside the 4-11 pK window: 0 of 176, 0 of 1543
```

Recovered values sit inside the existing distribution and are ~0.17 pK lower on
average — consistent with these being harder/larger ligands, not a different column
or scale.

### The two differences, assessed

`--cpu 8` vs `--cpu 17`: thread count changes the parallel search order in the
Vina-family optimiser, so a fixed `--seed 42` does **not** guarantee identical poses
between the two runs.

Ligand preparation is the larger concern. 767 compounds exist in both ligand
directories, which permits a direct test. On a 120-compound random sample of that
overlap:

```
same atom count:        113 / 120
different atom count:     7 / 120   (differing H / protonation treatment)
coordinate-identical:     0 / 120
max atom displacement:   13.211 A
```

The two preparations are **not** equivalent. One fix log shows
`| pose 0 | initial pose not within box`, confirming a different coordinate origin.
GNINA re-docks with a global search at exhaustiveness 32, so the input conformer
matters far less than it would for rescoring-only; but the ~6% atom-count mismatch
means some ligands differ in protonation, which does change scoring.

**I did not stop.** Every setting the brief enumerated — receptor, box, exhaustiveness,
CNN rotations, seed, version — is confirmed identical, and the brief's stated stop
trigger is "different boxes or scoring settings". Those match. The ligand-prep and
thread-count deltas are outside that list, so I proceeded and flag them here as
**NOT VERIFIED equivalent**. Say the word and I will stop and treat this as blocking.

---

## PART 4 — Merge and gates

`data/04_features/gnina_features_complete.csv`: 1543 original rows + 176 recovered,
no overlap, same 9-column schema, sorted by `compound_id` = **1719 rows**.
Originals untouched.

```
GATE 1  compounds with finite gnina_cnn_affinity: 1700 / 1700  -> PASS
GATE 2  pairs with BOTH members covered:          1010 / 1010  -> PASS
GATE 3  pairs with y_fold10==1:                    187 / 187   -> PASS
GATE 4  pairs with y_fold2==1:                     532 / 532   -> PASS
```

Independent confirmation: my merge is **bit-identical** to the author's pre-existing
`data/04_features/gnina_features_1700.csv` (1719/1719 rows matched,
max |Δ| in `gnina_cnn_affinity` = 0.000e+00). The author's Nov 19 recovery was correct.

`docking_verification_table_complete.csv`: source `~/docking_verification_table.csv`
(1707 rows, Nov 17 23:33) had **1525** finite `GNINA_cnn_affinity_raw`. 176 rows
filled, now **1701 / 1707**. The 6 still blank are cohort-K compounds that appear in
no retained pair, so they are outside the 1700 and out of scope.
`GNINA_converted_pIC50` was refilled after verifying the stored conversion is the
identity map (slope 1.000000, intercept 0.000000, max|resid| 6.2e-15).

> Side note for the earlier audit: **1525 is not fiction.** It is this file —
> `gnina_features.csv` ∩ cohort K (1707) = 1525, versus ∩ cohort K′ (1700) = 1524.
> 1524 and 1525 are the same coverage counted against two different cohorts.

---

## PART 5 — Re-run with imputation disabled

Script: `scripts/stereoatlas_lr_gnina_complete.py` (new file, derived from
`scripts/stereoatlas_lr_gnina.py`). Five deliberate changes, each tagged in-source:

| Tag | Line | Change | Replaces |
|---|---|---|---|
| `L_NOIMPUTE` | **`stereoatlas_lr_gnina_complete.py:148-151`** | missing GNINA raises `RuntimeError`, never fills | `stereoatlas_lr_gnina.py:187-194` |
| `L_FOLDS` | `:75-77` | saved `family_folds.csv` assignment per seed | `:77,79` fresh `GroupKFold` |
| `L_BOOTSTRAP` | `:50-61` | 2000 resamples over **families** | `:45-52` resamples pairs |
| `L_DIR` | `:62-66` | Dir% with ties at half credit; reported on 1010 and on 187 | `:114` hard threshold, all-valid only |
| `L_WEIGHTS` | `:191-203` | both weight schemes reported | `:291-294` one scheme |

The line you asked for is **`L_NOIMPUTE`, `scripts/stereoatlas_lr_gnina_complete.py:148-151`**:

```python
# ---- L_NOIMPUTE (replaces original lines 187-194) ----
if cid not in gn.index or not np.isfinite(gn.loc[cid, col]):
    raise RuntimeError(f"NO-IMPUTE: missing {col} for {cid}; refusing to fill.")
gf.append(float(gn.loc[cid, col]))
```

It is a hard failure, not a reliance on there being nothing left to fill.
Run log `logs_complete/lr_gnina_complete.log:5` confirms
`Feature matrix: (1700, 10968) (noF9=10966, GNINA=2)  imputed: 0/1700`.

### Two discrepancies against the brief

1. **Blend weights.** The brief says 0.20 each. The script that produced 0.8311 and
   0.8206 uses **0.30 / 0.30 / 0.30 / 0.05 / 0.05**
   (`stereoatlas_lr_gnina.py:291-292`). AD4 and Vina get 0.05, not 0.20. I report both.
2. **Bootstrap unit.** The brief says resample over families; the original
   `bootstrap_auc` (`:45-52`) resamples **pairs**. All published CIs are pair-level.
   Mine are family-level, so they are wider and not directly comparable to the
   published intervals.

### Results — all 1,010 pairs, complete measured data, zero imputation

Source: `logs_complete/lr_gnina_complete.log`, table in
`results/final_complete/final_leaderboard_lr_gnina_complete.csv`.

Script-native weights 0.30/0.30/0.30/0.05/0.05:

| Model | AUROC≥10 [95% CI] | AUROC≥2 [95% CI] | Dir% (1010) | Dir% (187) |
|---|---|---|---|---|
| **GNINA blend** (LR_gnina+MLP+cls+AD4+Vina) | **0.8266** [0.756, 0.887] | 0.7487 [0.701, 0.795] | 61.93 | 74.33 |
| **CONTROL no-GNINA** (LR+MLP+cls+AD4+Vina) | **0.8279** [0.759, 0.887] | 0.7538 [0.706, 0.800] | 62.86 | 76.47 |

Brief's weights, 0.20 each:

| Model | AUROC≥10 [95% CI] | AUROC≥2 [95% CI] | Dir% (1010) | Dir% (187) |
|---|---|---|---|---|
| GNINA blend 0.20 each | 0.7939 [0.720, 0.861] | 0.7306 [0.680, 0.778] | 60.80 | 74.33 |
| CONTROL no-GNINA 0.20 each | 0.7980 [0.726, 0.864] | 0.7344 [0.685, 0.782] | 61.21 | 75.40 |

Single signals, same run:

| Signal | AUROC≥10 [95% CI] | AUROC≥2 | Dir% (1010) | Dir% (187) |
|---|---|---|---|---|
| LR_noF9 | 0.7485 [0.666, 0.822] | 0.7120 | 60.89 | 67.38 |
| LR_noF9+GNINA (complete) | 0.7364 [0.656, 0.812] | 0.6926 | 60.00 | 68.98 |
| MLP_noF9 | 0.7913 [0.705, 0.870] | 0.7098 | 59.01 | 68.98 |
| cls_fC3 (Form C XGB) | 0.7681 [0.691, 0.837] | 0.6714 | 58.85 | 70.59 |
| AD4 dScore | 0.4741 [0.388, 0.559] | 0.5170 | 53.56 | 48.66 |
| Vina dScore | 0.5422 [0.460, 0.628] | 0.5353 | 50.89 | 52.94 |

38 of the 1010 pairs are exact ties and took half credit.

### Brier / RMSE_prob — NOT FOUND

`grep -rn "brier\|Brier\|rmse_prob\|RMSE_prob"` over `ml_ror_gamma/scripts/` and
`~/*.py` returns **nothing**. No Brier or probability-RMSE code exists in this
pipeline. Per instruction, no number is produced. The blend outputs are
`expit()` of a z-scored sum, uncalibrated, so a Brier score on them would measure
the squashing function as much as the model. Available on request if wanted.

---

## The honest number

**AUROC≥10 = 0.8266, 95% CI [0.756, 0.887]**, on 1700/1700 measured GNINA scores
with imputation hard-disabled.

The headline 0.8311 came from the run with 176/1700 mean-imputed GNINA values
(`logs/lr_gnina.log:12`, `missing GNINA (imputed): 176/1700`, Nov 2). Those 176
imputations were worth about +0.005 to +0.010 AUROC of nothing.

The result that matters is not the drop. It is the control:

```
GNINA blend   0.8266
no-GNINA      0.8279
delta         -0.0013
paired family bootstrap, 2000 resamples:
  mean delta  -0.0016   95% CI [-0.0225, +0.0178]
  P(GNINA blend better) = 0.435
```

**Adding GNINA to the ensemble does not help.** It is 0.0013 worse at the point
estimate, the difference is indistinguishable from zero, and a coin flip decides the
sign. The author's own weight sweep found the same thing independently —
`logs/lr_gnina_1700.log:38-44`, best GNINA-LR weight **0.00**, AUROC 0.8276:

```
w_gnina_lr=0.00  AUROC>=10=0.8276   <- best
w_gnina_lr=0.05  AUROC>=10=0.8261
w_gnina_lr=0.10  AUROC>=10=0.8224
w_gnina_lr=0.25  AUROC>=10=0.8130
```

Monotonically decreasing. On complete measured data the optimal weight on GNINA is zero.

My 0.8266 and the author's 0.8206 (`logs/lr_gnina_1700.log:33`) differ only in the
fold assignment — saved `family_folds.csv` here, fresh `GroupKFold` there. Both land
on the no-GNINA control within noise.

AD4 at AUROC≥10 = 0.4741 and Vina at 0.5422 are at or below chance on the hard pairs,
which is the other half of the story: the two physics signals carrying 0.05 weight
each are not contributing either.
