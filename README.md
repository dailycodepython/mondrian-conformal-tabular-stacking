# Mondrian Mid-P Conformal Tabular Stacking

An implementation of **Inductive and Mondrian Conformal Prediction** (Gammerman & Vovk, *The Computer Journal*, 2007) adapted as a distribution-free calibration and meta-stacking layer for imbalanced tabular classification (**Kaggle Playground Series S6E12**).

## Overview & Key Achievement

Using **zero handcrafted features** (raw tabular columns only across 700,000 training rows and 300,000 test rows), translating heterogeneous base learners into fold-isolated **Mondrian Mid-P** nonconformity scores pushed the Public Leaderboard score to **`0.83698` ROC-AUC**—outperforming both simple rank ensembles and heavily engineered multi-model blends (`0.83694`).

## Core Mathematical Architecture

Instead of combining raw model probabilities or uncalibrated ranks, this framework maps diverse model families (`LightGBM`, `XGBoost`, `HistGradientBoosting`, and `Quantile-Spline Logistic Regression`) into class-conditional p-values:

1. **Class-Conditional Nonconformity (Mondrian CP, Rejoinder p. 38):**
   Computes \(\alpha_i = \vert{}y_i - \hat{p}_i\vert{}\) and maintains separate calibration pools for majority (Y=0) and minority (Y=1) classes, eliminating probability skew under class imbalance (`16% / 84%`).
2. **Deterministic Mid-P Smoothing:**
   Resolves discrete rank ties on tabular duplicates without injecting Monte Carlo noise η:
   \[p_Y = \frac{\text{count}_{>} + 0.5 \cdot \text{count}_{=} + 0.5}{n_{\text{cal}} + 1}\]
3. **Fold-Isolated Calibration (Leak-Free Variance Alignment):**
   Conformal features are calibrated strictly inside each cross-validation fold against out-of-fold residuals, ensuring identical variance distributions between validation folds and individual test-fold predictions.
4. **Log-Odds & Credibility Meta-Space:**
   Feeds an L₂-regularized meta-learner with tail-preserving log-odds logit(p̂), Mondrian differential p₁ - p₀, and log-credibility \(\log \max(p_0, p_1)\).

## Empirical Ablation Benchmarks (Raw Features Only, 700k Rows)

| Pipeline Stage | OOF ROC-AUC | Public LB | Key Finding |
| :--- | :---: | :---: | :--- |
| Baseline `LightGBM` | `0.83519` | — | Confirmed exact `2.00%` label noise tail (\(p_{\text{true}} \le 0.02\)) and `0.00%` test covariate drift. |
| Simple Rank Blend (4 Models) | `0.83550` | — | Weaker linear/spline learners drag down unweighted rank averaging. |
| Standard ICP Stack (`LGB+XGB+HGB`) | `0.83559` | `0.83687` | Distribution-free p-value calibration outperforms raw blends on unseen test data. |
| Mondrian CP + Hard Pseudo-Labels | `0.83572` | `0.83655` | Class-conditional calibration restored class balance (`18.14% / 81.86%`), but hard `0/1` pseudo-labels overfit leaf-wise `LightGBM`. |
| **Upgraded Mondrian Mid-P Stack (4 Models)** | **`0.83571`** | **`0.83698`** | **Best pure author score (+0.00011 LB over ICP Stack)** via fold-isolated Mondrian `mid-p`, `logit`, and spline diversity. |

## Quick Start

```python
from conformal_stacker import MondrianMidPConformalPredictor, run_upgraded_conformal_stack

# Run full 5-fold heterogeneous stack with fold-isolated Mondrian Mid-P calibration
submission = run_upgraded_conformal_stack(
    train_path="train.csv",
    test_path="test.csv",
    target_col="attrition",
    id_col="id",
)
```

## Repository Structure

* `conformal_stacker.py` — Reusable `MondrianMidPConformalPredictor` class and fold-isolated stacking pipeline.
* `s6e12_mondrian_midp_conformal_stacking.ipynb` — End-to-end reproducible experiment notebook with diagnostic logs.

## Reference

* Gammerman, A., & Vovk, V. (2007). *Hedging Predictions in Machine Learning*. The Computer Journal, 50(2), 151–163.

