# LazyPredict results: StereoAtlas RORγ

## Direct answer

**ML_F1: LGBMRegressor** has the lowest observed LazyPredict RMSE: **0.6246**, compared with **0.6245** for the custom model (-0.01% RMSE reduction). Spearman ρ = 0.7507; R² = 0.5569.

## Protocol

Same 1,707 compounds, corrected individual labels, cached 8,192-bit F1 features and 15 saved outer folds (five family folds × three seeds). Metrics average three pooled OOF evaluations. Default LazyPredict preprocessing is trained within each fold. Models with internal CV use training-family GroupKFold-3; CPU parallelism is capped at two threads. No PCA, feature selection or test-based automatic tuning was used.

LazyPredict is a benchmarking wrapper: the comparison tests its algorithm defaults and preprocessing against the saved custom configuration.

## Completed ML-only models

| Model | RMSE | Spearman ρ | R² |
|---|---:|---:|---:|
| LGBMRegressor | 0.6246 | 0.7507 | 0.5569 |
| RandomForestRegressor | 0.6268 | 0.7502 | 0.5537 |
| BayesianRidge | 0.6387 | 0.7452 | 0.5367 |
| BaggingRegressor | 0.6499 | 0.7301 | 0.5202 |
| TweedieRegressor | 0.6511 | 0.7304 | 0.5184 |
| GammaRegressor | 0.6519 | 0.7279 | 0.5173 |
| XGBRegressor | 0.6589 | 0.7229 | 0.5069 |
| GradientBoostingRegressor | 0.6610 | 0.7173 | 0.5037 |
| SVR | 0.6626 | 0.7345 | 0.5013 |
| NuSVR | 0.6632 | 0.7342 | 0.5005 |
| KNeighborsRegressor | 0.6919 | 0.7068 | 0.4562 |
| PoissonRegressor | 0.7109 | 0.6860 | 0.4259 |
| OrthogonalMatchingPursuitCV | 0.7561 | 0.6444 | 0.3497 |
| HuberRegressor | 0.7677 | 0.6601 | 0.3306 |
| AdaBoostRegressor | 0.7746 | 0.6294 | 0.3185 |
| ExtraTreeRegressor | 0.7975 | 0.6324 | 0.2775 |
| DecisionTreeRegressor | 0.7994 | 0.6305 | 0.2742 |
| PassiveAggressiveRegressor | 0.8109 | 0.6354 | 0.2532 |
| RidgeCV | 0.8756 | 0.6002 | 0.1290 |
| ElasticNet | 0.9405 | -0.0789 | -0.0046 |
| Lasso | 0.9405 | -0.0789 | -0.0046 |
| LassoLars | 0.9405 | -0.0789 | -0.0046 |
| DummyRegressor | 0.9405 | -0.0789 | -0.0046 |
| QuantileRegressor | 0.9456 | -0.0755 | -0.0156 |
| Ridge | 1.0289 | 0.5486 | -0.2036 |
| LinearSVR | 1.0393 | 0.5398 | -0.2282 |
| OrthogonalMatchingPursuit | 1.8744 | 0.4029 | -2.9920 |
| MLPRegressor | 2.5731 | 0.4497 | -6.5518 |
| KernelRidge | 7.1812 | 0.5327 | -57.5915 |
| LinearRegression | 699.9666 | 0.0398 | -558023.7494 |
| TransformedTargetRegressor | 699.9666 | 0.0398 | -558023.7494 |
| SGDRegressor | 1761664509482.7937 | 0.0127 | -3527994759314546070913024.0000 |

## Model completion

Only complete 15-fold models enter the tables. Incomplete results are not compared on a smaller/easier subset.

- complete: 32 model/configuration runs
- failed: 3 model/configuration runs
- timeout: 7 model/configuration runs
- ElasticNetCV: timeout; 3/15 folds saved.
- ExtraTreesRegressor: timeout; 10/15 folds saved.
- GaussianProcessRegressor: timeout; 2/15 folds saved.
- HistGradientBoostingRegressor: timeout; 11/15 folds saved.
- Lars: failed; 0/15 folds saved.
- LarsCV: timeout; 0/15 folds saved.
- LassoCV: timeout; 3/15 folds saved.
- LassoLarsCV: timeout; 9/15 folds saved.
- LassoLarsIC: failed; 0/15 folds saved.
- RANSACRegressor: failed; 0/15 folds saved.

Runtime fields describe the most recent attempt, not cumulative runtime across resumes. Existing checkpoints were verified unchanged; original inputs and custom results match their saved hashes.

See `model_status.csv` and the per-model `run.log` for exact compatibility errors and time limits. Some slow models were stopped by a resource budget, which is not evidence of poor predictive performance.

## Pair-direction check

These figures subtract individual-compound predictions (B_from_A); they are **not direct Formulation B training**. The denominator is the same 972 non-tied pairs.

| Variant | Best activity model | Strict direction | Half-credit ties | Predicted ties |
|---|---|---:|---:|---:|
| ML_F1 | LGBMRegressor | 51.85% | 57.03% | 10.36% |

Custom ML-only direction from individual predictions is 52.88%; custom ML+AD4 is 56.89%. A model selected for RMSE need not have the best pair-direction score.

## Uncertainty and limitations

- ML_F1, LGBMRegressor: RMSE difference (LazyPredict minus custom) +0.0001; paired family-bootstrap 95% interval [-0.0039, +0.0041].

These intervals are conditional on the selected model and do **not** correct for trying many algorithms. Reused benchmark folds provide exploratory evidence, not independent confirmation of superiority. Nested validation or an untouched external set is needed before claiming a general improvement.

The original fingerprint-preparation discrepancy and mixed-endpoint label provenance limitations remain. This run preserves the original cached inputs for comparability. Direct signed-gap regression and LazyClassifier cliff classification were not run.

## Files

- `leaderboard.csv`, `comparison_with_custom.csv`: complete scores and deltas.
- `pair_direction_summary.csv`: derived pair-ranking scores.
- `best_vs_custom_family_bootstrap.csv`: conditional uncertainty estimates.
- `prediction_validation.json`: ID, label, fold and finite-prediction checks.
- `manifest_*.json`: inputs, hashes, versions and settings.
- `runs/`: fold predictions, native LazyPredict tables, parameters and logs.
- `regression_comparison.png`: main comparison figure.

Reference: [LazyPredict](https://github.com/shankarpandala/lazypredict).
