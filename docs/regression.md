# Regression in LazyQSAR: design and evidence

Every regression choice described here was made on a benchmark rather than carried over
from classification. This note records what was compared, what won, and by how much, so a
future change can be judged against the same evidence.

"The first implementation" below is regression as first merged (#54), before any of this
work; it was never released. 3.8.0 ships what this note describes.

## The benchmark

`dev/benchmarks/regression/` downloads every dataset into a git-ignored cache; it needs
no package beyond LazyQSAR's own dependencies.

| Source | Tasks | Notes |
|---|---|---|
| TDC ADMET group | 9 | Caco2, lipophilicity, solubility, PPBR (human), LD50, VDss, half-life, hepatocyte and microsomal clearance; the last four log10-transformed |
| Biogen ADME (Fang et al. 2023) | 6 | HLM/RLM clearance, MDR1-MDCK efflux, solubility, human/rat PPB, in published log units |
| MoleculeACE (van Tilborg et al. 2022) | 30 | ChEMBL Ki/EC50 sets with an activity-cliff-aware split |

- **Splits:** random 80/20 (seeds 0–2), plus one structural split. That is a Bemis–Murcko scaffold split for TDC and Biogen, and MoleculeACE's own split.
- **Metrics:** RMSE, MAE, Spearman ρ and R² on the held-out rows, in the target's units.
- **Features:** fast mode (Morgan) unless stated otherwise.
- **Fit time:** measured against a `LazyClassifier` fitted on the same rows with the target binarised at its median.

| Script | What it does |
|---|---|
| `run.py` | Full LazyQSAR fits |
| `heads.py` | Each candidate preset of each head, fitted alone |
| `poolers.py` | Pooling rules and head subsets, scored offline on one set of head predictions |
| `tdc_official.py` | TDC's fixed `admet_group` split, with the leaderboard metrics |
| `svr_guard.py` | What the SVR slot is worth under a 5 MB ONNX cap, against an uncapped kernel |
| `xgb_stop.py` | Early-stopping rules for XGBoost, replayed on stored validation curves |
| `ace_reference.py` | Reproduces MoleculeACE's best published method (SVR on ECFP with its per-dataset tuned hyperparameters: 0.671 RMSE / 0.751 on cliff compounds, as published) and runs LazyQSAR on the same splits |

## Heads: one preset each

Each preset was fitted alone on the preprocessed features of all 45 tasks, on `random-0`
and the structural split (90 task splits). In the table, "gap" is the mean test RMSE
above the best preset on each task and split.

| Head | Preset chosen | Gap | Best on | Alternatives (gap) |
|---|---|---|---|---|
| SVR | RBF, C=10, ε=0.05, γ='scale' | 0.29% | 50/86 | C=3 (0.49%), C=10 ε=0.1 (0.71%), Cherkassky–Ma analytic C/ε (1.86%), sklearn default C=1 (3.75%), LinearSVR (43.8%) |
| XGBoost | Probst, Boulesteix & Bischl (2019) tuned defaults: η 0.052, depth 11, min_child_weight 2, subsample 0.87, colsample_bytree 0.71, colsample_bylevel 0.64 | 1.08% | 41/90 | depth 7 (1.49%), η 0.05 + colsample 0.5 (1.95%), AutoGluon (4.44%), xgboost defaults (6.79%) |
| Random forest | max_features=1/3, min_samples_leaf=3 | 1.61% | 18/90 | sklearn default (1.46%, but trees 3.5× larger), Probst (1.67%), sqrt (2.62%), Breiman leaf 5 (4.18%), the first implementation's heuristic (5.48%) |
| Linear | RidgeCV with leave-one-out over α = n·logspace(−4, 2, 13) | 0.51% | 68/90 | ElasticNetCV (6.55%) |

**Why one preset and no race.** The first implementation's heads raced presets on holdout splits. The race
cost more fit time than it recovered, and for the SVR it sometimes picked the LinearSVR,
44% worse than the kernel. With one preset per head:
- XGBoost's number of rounds comes from early stopping on a quantile-stratified held-out
  split: 10% of the rows, 20% below 200 rows, and a fixed 100 rounds below 50 rows.
- The SVR's ONNX size guard falls back to a LinearSVR when the support vectors would
  make the graph larger than 20 MB on disk. On Morgan bits that is about 1,950 rows, just
  under the 2,000-row ceiling where an SVR is fitted at all.

**Above 2,000 rows**, XGBoost uses η 0.08 with depth 8. On the 32 benchmark splits of that
size this costs 0.8% RMSE on the head and 31% of its fit time. It was the cheapest of the
faster variants tried: η 0.1 cost 1.1% (0.58× time), depth 7 cost 0.9% (0.95×). Below 2,000 rows the same
preset is not worth it: on 54 splits of 600–2,000 rows it cost +0.59% (+1.47% between
1,000 and 2,000, better on 4 of 14) for 0.64× the head's time.

## Pooling: stacking, not a gate

Pooling rules were scored on the same heads' out-of-fold and test predictions, over 90
task splits. "RMSE vs gate" is the test RMSE relative to the first implementation's gate.

| Rule | RMSE vs gate | Better on | Mean ρ |
|---|---|---|---|
| Gaussian-likelihood Ridge gate (first implementation) | — | — | 0.742 |
| Equal weights | −0.09% | 44/90 | 0.742 |
| **NNLS stacking on OOF predictions** | **−2.61%** | **76/90** | **0.756** |
| Best single head by OOF RMSE | −1.64% | 59/90 | 0.747 |
| Mean of the two best heads | −1.81% | 64/90 | 0.753 |

- **The gate added nothing.** Its per-sample weights all but collapse to uniform once
  softmaxed.
- **What replaces it:** non-negative least squares of the target on the heads' out-of-fold
  predictions, normalised to sum to one (Breiman 1996, "Stacked regressions").
  - Out-of-fold predictions are honest held-out predictions, so the weights are fitted on
    data no head trained on.
  - The checkpoint carries one weight per head.

## Which heads: by size

Every subset of the four heads was scored under the same stacking. The table shows RMSE
relative to all four heads.

| Rows | Best subset | Notes |
|---|---|---|
| ≤ 2,000 (62 splits) | lr + xgb + svr | +0.04%: the forest adds nothing once the kernel SVR is in |
| 2,000–5,000 (24 splits) | lr + xgb | −0.13% (better than all four): the SVR stops helping where its O(n²) kernel becomes the dominant cost |
| > 5,000 (4 splits) | xgb + rf | xgb alone is 0.9% worse; the SVR and the linear head are not fitted at this size |

No dataset-profile feature (sparsity, n/p, signal strength) changed the winning subset
once size was accounted for, so the regression selector has no profile scores.

## Combining descriptors: stacking

In slow mode a regression model fits one ensemble per descriptor and blends them per
molecule. `descriptors.py` fitted Morgan and RDKit models on all 45 tasks (random-0 and
the structural split, 90 splits) and scored blending rules on the same predictions:

| Rule | RMSE vs the first implementation's rule | Better on |
|---|---|---|
| Skill × rank-error reliability, AD veto (first implementation) | — | — |
| The same without the reliability curve | −0.17% | 50/90 |
| Plain mean | −0.14% | 53/90 |
| Best descriptor by OOF RMSE | +0.57% | 34/90 |
| **NNLS stacking on OOF predictions, AD veto** | **−0.63%** | **59/90** |

Stacking won on random splits (−0.83%) and on structural ones (−0.44%). The model fits
one non-negative weight per active descriptor on their out-of-fold predictions. The
per-molecule applicability-domain veto still applies: a descriptor that finds a molecule
out of domain is dropped for it, and the remaining weights are renormalised. The weights
are saved in `metadata.json` as `descriptor_weights`. A checkpoint without them falls back
to skill × reliability weighting.

## Out-of-fold predictions and speed

- **Folds:** out-of-fold predictions use 5 quantile-stratified folds up to 2,000 rows and
  3 folds above. Each head refits once per fold, so the folds were most of a large fit's
  cost.
- **Random forest above 5,000 rows:** its own out-of-bag predictions replace the fold
  refits. On the benchmark that cost 0.4% RMSE on average, mostly at small n, where folds
  remain.

Effect on the two large TDC tasks:
- solubility (7,984 rows): 163 s → 61 s, against about 55 s for classification;
- lipophilicity (3,360 rows): 46 s → 42 s, against 21 s for classification.

**XGBoost early stopping, tried and kept as is.** At η 0.08 the validation RMSE keeps
creeping down, so lipophilicity runs to 1,100 rounds. On 46 splits with at least 1,000
rows (`xgb_stop.py`), the stopping rules tried all lost accuracy for little time:
- a minimum improvement of 1e-4 (standardised RMSE) saved 6% of rounds and cost +0.13% RMSE, up to +4.6% on one split;
- 1e-3 saved 20% of rounds and cost +0.28%;
- a patience of 25 instead of 50 saved 22% and cost +0.42%.

A **hard cap of 500 rounds** behaves differently, because it trims only the long tail. On all 90 splits it bound 11 of them and moved test RMSE by +0.002% on average, +0.41% at worst; caps of 800 and 1,000 bound 4 and 3. The preset now stops at 500. On MoleculeACE CHEMBL218 that took the head from 2,000 rounds to 491, and from 16 s to 4 s.

**The SVR's size cap.** The kernel SVR's ONNX graph stores every support vector
densely. At ε=0.05 about 90% of rows become support vectors, so on 2,048 Morgan bits the
former 5 MB cap was exceeded from about 700 rows, and the head fell back to a LinearSVR.
`svr_guard.py` measured that fallback on the 45 splits between 600 and 2,000 rows:

| SVR in the stack | Stack RMSE vs shipped | Better on | Median ONNX size |
|---|---|---|---|
| LinearSVR fallback (5 MB cap) | — | — | < 0.1 MB |
| No SVR (lr + xgb) | +0.39% | 8/45 | — |
| Kernel SVR, no cap | −0.89% | 33/45 | 8.5 MB (max 17.7) |
| Kernel SVR, ε=0.2, no cap | −0.34% | 29/45 | 6.7 MB |
| Random forest instead | +0.24% | 21/45 | 2.4 MB |

The kernel is worth about 0.9% RMSE in this range, so the SVR's cap is now 20 MB on
disk, which admits the kernel across the whole range at a median of 8.5 MB per head.

The stored support vectors are training rows, so `allow_kernel_svm=False` leaves the SVR
out for models trained on private data. The selector then fits `lr + xgb` up to 5,000
rows. From the table, that stack's RMSE is about 1.3% higher than the kernel SVR stack's
in this range (+0.39% against −0.89%, both relative to the LinearSVR fallback).

## Prediction intervals

The ensemble's pooled out-of-fold predictions give an honest residual for every training
row. Their split-conformal quantiles, with the finite-sample correction
(⌈(n+1)q⌉-th smallest), give an interval that covers a fraction q of molecules like the
training set.

- **Binning by applicability domain.** Residuals are split into tertiles of the
  molecule's mean applicability-domain score (a Mondrian conformal predictor), so coverage
  holds within each bin.
  - Molecules far from the training set take the widest bin's half-width.
  - With fewer than 90 training rows there is a single bin.
- **Storage.** Quantiles are stored at 101 levels and interpolated, so any coverage
  level can be requested at prediction time.
- **Feature level.** `LazyRegressor`, which has no applicability domain, uses a single
  bin.

Measured coverage of single-bin intervals on the 90 benchmark splits (stacked heads,
held-out test rows):

| Split | 0.80 | 0.90 | 0.95 |
|---|---|---|---|
| Random (45) | 0.806 | 0.903 | 0.952 |
| Scaffold / provided (45) | 0.774 | 0.879 | 0.935 |

On random splits coverage is nominal. On new scaffolds it falls 2–3 points short:
conformal coverage assumes test molecules resemble the training ones, and the
applicability-domain binning of the SMILES-level model is there to soften exactly that.

## Against published results

**MoleculeACE**, with the benchmark's own splits on all 30 datasets, in fast mode (Morgan only). Source: `ace_reference.py`.

| Method | RMSE | RMSE on cliff compounds |
|---|---|---|
| SVR on ECFP, the best published method (our reproduction) | 0.671 | 0.751 |
| GBM on ECFP (reproduction) | 0.698 | 0.787 |
| RF on ECFP (reproduction) | 0.700 | 0.785 |
| LazyQSAR, first implementation | 0.678 | 0.766 |
| **LazyQSAR now** | **0.664** | **0.752** |

**TDC ADMET group**, on the fixed test split with the leaderboard metrics (MAE ↓, or Spearman ↑ for the last four tasks). Fast mode, seed 0. Source: `tdc_official.py`.

| Task | First implementation | Now |
|---|---|---|
| Caco2 (MAE) | 0.363 | **0.355** |
| Lipophilicity (MAE) | 0.644 | **0.634** |
| Solubility (MAE)¹ | — | 0.970 |
| PPBR (MAE) | 9.633 | **9.022** |
| LD50 (MAE) | 0.642 | **0.640** |
| VDss (ρ) | 0.616 | **0.642** |
| Half-life (ρ) | **0.550** | 0.516 |
| Hepatocyte clearance (ρ) | 0.412 | **0.419** |
| Microsomal clearance (ρ) | **0.574** | 0.547 |

¹ Two test SMILES do not parse in RDKit. LazyQSAR returns NaN for them, and the harness now scores them at the training mean; the first implementation's run predates that, so it has no score.

In slow mode (all five descriptors), lipophilicity reaches 0.530 MAE, against 0.535 for the first implementation and 0.539 for MapLight. Caco2 reaches 0.278, against 0.297.

## Results against the first implementation

`run.py --label v2 --n-random 3 --clf-time` against the first implementation's run, both in fast mode (Morgan). There are 45 tasks, each with 3 random splits and 1 structural split. "Better" counts the splits where test RMSE fell.

| Source | Split | Fits | RMSE vs first | Better | ρ first → now | R² first → now |
|---|---|---|---|---|---|---|
| Biogen ADME | random | 18 | −8.74% | 16/18 | 0.569 → 0.631 | 0.265 → 0.390 |
| Biogen ADME | structural | 6 | −7.63% | 4/6 | 0.544 → 0.603 | 0.115 → 0.236 |
| MoleculeACE | random | 90 | −5.66% | 85/90 | 0.801 → 0.820 | 0.647 → 0.685 |
| MoleculeACE | structural | 30 | −5.36% | 28/30 | 0.793 → 0.814 | 0.638 → 0.676 |
| TDC ADMET | random | 27 | −3.64% | 25/27 | 0.670 → 0.694 | 0.464 → 0.503 |
| TDC ADMET | structural | 9 | −4.42% | 8/9 | 0.529 → 0.581 | 0.278 → 0.341 |
| **All** | | **180** | **−5.62%** | **166/180** | **0.735 → 0.762** | **0.544 → 0.595** |

**Fit time** is measured as the ratio to a `LazyClassifier` fitted on the same rows. In this run the median ratio fell from 1.62 to 1.05. That run shared the machine with other studies, so its tail (p90 1.85) is not a reliable measurement.

A timing pass run alone (`run.py --label timing4 --n-random 1 --clf-time`, 90 fits) with the shipped configuration: 500-round XGBoost cap, 20 MB SVR budget, RBF SVR as matrix products:

| Rows | Fits | Ratio to classification, median | p90 |
|---|---|---|---|
| ≤ 1,000 | 44 | 0.70 | 1.08 |
| 1,000–2,000 | 18 | 1.38 | 1.62 |
| 2,000–5,000 | 24 | 0.66 | 0.91 |
| > 5,000 | 4 | 1.51 | 1.59 |
| **All** | **90** | **0.85** | **1.50** |

Each step towards this configuration, on the same 90 fits:
- With the 5 MB SVR budget the ratio was 0.88 (median) / 1.47 (p90), but RMSE was 0.42% worse (1.0% worse at 1,000–2,000 rows).
- Raising the budget to 20 MB with skl2onnx's `SVMRegressor` pushed the p90 to 2.17.
- The matrix-product graph brought it back to 1.50.

Against the first implementation on these splits: −6.1% RMSE (better on 83 of 90); Spearman 0.724 → 0.757.
