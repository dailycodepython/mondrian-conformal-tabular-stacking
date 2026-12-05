
"""
Mondrian Mid-P Conformal Tabular Stacking.

Distribution-free calibration and meta-stacking framework for imbalanced binary
classification, grounded in Inductive and Mondrian Conformal Prediction
(Gammerman & Vovk, The Computer Journal, 2007).
"""

from pathlib import Path
from typing import Sequence

import lightgbm as lgb
import numpy as np
import pandas as pd
import xgboost as xgb
from scipy.special import logit
from scipy.stats import rankdata
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import OneHotEncoder, QuantileTransformer, SplineTransformer


# ==============================================================================
# BLOCK 1: CONFORMAL CALIBRATION CORE (Gammerman & Vovk, 2007)
# ==============================================================================


class MondrianMidPConformalPredictor:
    """
    Class-conditional (Mondrian) inductive conformal predictor with deterministic
    mid-p smoothing for binary classification.

    References:
        Gammerman, A., & Vovk, V. (2007). Hedging Predictions in Machine Learning.
        The Computer Journal, 50(2), 151-163 (Rejoinder, p. 38).
    """

    def __init__(self) -> None:
        self.cal_scores_0_: np.ndarray | None = None
        self.cal_scores_1_: np.ndarray | None = None

    @staticmethod
    def compute_nonconformity(y_true: np.ndarray, y_prob: np.ndarray) -> np.ndarray:
        """Computes absolute probability residual alpha_i = |y_i - P(y=1 | x_i)|."""
        return np.abs(y_true - y_prob)

    def fit(self, y_cal: np.ndarray, prob_cal: np.ndarray) -> "MondrianMidPConformalPredictor":
        """Fits separate sorted nonconformity pools for class 0 and class 1."""
        scores = self.compute_nonconformity(y_cal, prob_cal)
        self.cal_scores_0_ = np.sort(scores[y_cal == 0])
        self.cal_scores_1_ = np.sort(scores[y_cal == 1])
        return self

    @staticmethod
    def _mid_p_values(cal_scores: np.ndarray, test_alphas: np.ndarray) -> np.ndarray:
        """
        Computes deterministic mid-p conformal p-values:
            p_Y = (count_{>} + 0.5 * count_{=} + 0.5) / (n_cal + 1)
        """
        n_cal = len(cal_scores)
        idx_left = np.searchsorted(cal_scores, test_alphas, side="left")
        idx_right = np.searchsorted(cal_scores, test_alphas, side="right")
        count_gt = n_cal - idx_right
        count_eq = idx_right - idx_left
        return (count_gt + 0.5 * count_eq + 0.5) / (n_cal + 1.0)

    def transform(self, prob: np.ndarray) -> dict[str, np.ndarray]:
        """
        Maps predicted probabilities into class-conditional p-values, Mondrian
        differential (p_1 - p_0), and log-credibility.
        """
        if self.cal_scores_0_ is None or self.cal_scores_1_ is None:
            raise RuntimeError("MondrianMidPConformalPredictor must be fitted before calling transform().")

        p_0 = self._mid_p_values(self.cal_scores_0_, prob)
        p_1 = self._mid_p_values(self.cal_scores_1_, 1.0 - prob)
        credibility = np.maximum(p_0, p_1)
        confidence = 1.0 - np.minimum(p_0, p_1)

        return {
            "p_0": p_0,
            "p_1": p_1,
            "confidence": confidence,
            "credibility": credibility,
            "mcp_diff": p_1 - p_0,
            "log_cred": np.log(np.clip(credibility, 1e-6, 1.0)),
        }


def build_conformal_meta_features(
    y: np.ndarray,
    oof_probs: dict[str, np.ndarray],
    test_probs_folds: dict[str, np.ndarray],
    splits: Sequence[tuple[np.ndarray, np.ndarray]],
    eps: float = 1e-6,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """
    Constructs leak-free, fold-isolated Mondrian Mid-P conformal meta-features
    alongside tail-preserving log-odds for stacking.
    """
    n_train = len(y)
    n_splits = len(splits)
    first_model = next(iter(oof_probs))
    n_test = test_probs_folds[first_model].shape[1]

    meta_train = pd.DataFrame(index=np.arange(n_train))
    meta_test = pd.DataFrame(index=np.arange(n_test))

    for model_name, oof_pred in oof_probs.items():
        oof_mcp_diff = np.zeros(n_train, dtype=np.float64)
        oof_log_cred = np.zeros(n_train, dtype=np.float64)
        test_mcp_diff = np.zeros(n_test, dtype=np.float64)
        test_log_cred = np.zeros(n_test, dtype=np.float64)

        for fold, (tr_idx, val_idx) in enumerate(splits):
            calibrator = MondrianMidPConformalPredictor().fit(y[tr_idx], oof_pred[tr_idx])

            val_res = calibrator.transform(oof_pred[val_idx])
            oof_mcp_diff[val_idx] = val_res["mcp_diff"]
            oof_log_cred[val_idx] = val_res["log_cred"]

            test_res = calibrator.transform(test_probs_folds[model_name][fold])
            test_mcp_diff += test_res["mcp_diff"] / n_splits
            test_log_cred += test_res["log_cred"] / n_splits

        meta_train[f"{model_name}_logit"] = logit(np.clip(oof_pred, eps, 1.0 - eps))
        meta_test[f"{model_name}_logit"] = logit(
            np.clip(test_probs_folds[model_name].mean(axis=0), eps, 1.0 - eps)
        )

        meta_train[f"{model_name}_mcp_diff"] = oof_mcp_diff
        meta_test[f"{model_name}_mcp_diff"] = test_mcp_diff

        meta_train[f"{model_name}_log_cred"] = oof_log_cred
        meta_test[f"{model_name}_log_cred"] = test_log_cred

    return meta_train, meta_test
# ==============================================================================
# BLOCK 2: HETEROGENEOUS STACKING PIPELINE & CLI ENTRYPOINT
# ==============================================================================


def run_upgraded_conformal_stack(
    train_path: str | Path = "train.csv",
    test_path: str | Path = "test.csv",
    target_col: str = "attrition",
    id_col: str = "id",
    n_splits: int = 5,
    seed: int = 42,
    output_sub_path: str | Path = "submission_conformal_upgraded.csv",
    save_oof_archive: str | Path | None = "conformal_midp_oof.npz",
) -> pd.DataFrame:
    """
    Trains a 4-family heterogeneous ensemble (LightGBM, XGBoost, HistGradientBoosting,
    and Quantile-Spline Logistic Regression) with fold-isolated Mondrian Mid-P
    conformal meta-stacking.
    """
    train = pd.read_csv(train_path)
    test = pd.read_csv(test_path)

    train.columns = [c.lower() for c in train.columns]
    test.columns = [c.lower() for c in test.columns]
    target_col = target_col.lower()
    id_col = id_col.lower()

    if train[target_col].dtype == "object":
        train[target_col] = train[target_col].map({"Yes": 1, "No": 0, "yes": 1, "no": 0}).astype(int)

    features = [c for c in train.columns if c not in [target_col, id_col]]
    cat_cols = train[features].select_dtypes(include=["object", "category"]).columns.tolist()
    num_cols = [c for c in features if c not in cat_cols]

    for col in cat_cols:
        train[col] = train[col].astype("category")
        test[col] = test[col].astype("category")

    X = train[features]
    y = train[target_col].values
    X_test = test[features]

    skf = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=seed)
    splits = list(skf.split(X, y))

    model_names = ["lgb", "xgb", "hgb", "lin_spline"]
    oof_probs = {m: np.zeros(len(train), dtype=np.float64) for m in model_names}
    test_probs_folds = {m: np.zeros((n_splits, len(test)), dtype=np.float64) for m in model_names}

    for fold, (tr_idx, val_idx) in enumerate(splits):
        X_tr, y_tr = X.iloc[tr_idx], y[tr_idx]
        X_va, y_va = X.iloc[val_idx], y[val_idx]

        # 1. LightGBM
        model_lgb = lgb.LGBMClassifier(
            n_estimators=1500,
            learning_rate=0.03,
            num_leaves=31,
            subsample_for_bin=50000,
            colsample_bytree=0.8,
            subsample=0.8,
            random_state=seed + fold,
            n_jobs=-1,
            verbose=-1,
        )
        model_lgb.fit(
            X_tr,
            y_tr,
            eval_set=[(X_va, y_va)],
            callbacks=[lgb.early_stopping(50, verbose=False)],
        )
        oof_probs["lgb"][val_idx] = model_lgb.predict_proba(X_va)[:, 1]
        test_probs_folds["lgb"][fold] = model_lgb.predict_proba(X_test)[:, 1]

        # 2. XGBoost
        model_xgb = xgb.XGBClassifier(
            n_estimators=1500,
            learning_rate=0.03,
            max_depth=6,
            colsample_bytree=0.8,
            subsample=0.8,
            enable_categorical=True,
            tree_method="hist",
            eval_metric="auc",
            early_stopping_rounds=50,
            random_state=seed + fold,
            n_jobs=-1,
        )
        model_xgb.fit(
            X_tr,
            y_tr,
            eval_set=[(X_va, y_va)],
            verbose=False,
        )
        oof_probs["xgb"][val_idx] = model_xgb.predict_proba(X_va)[:, 1]
        test_probs_folds["xgb"][fold] = model_xgb.predict_proba(X_test)[:, 1]

        # 3. HistGradientBoosting
        model_hgb = HistGradientBoostingClassifier(
            max_iter=1000,
            learning_rate=0.03,
            max_leaf_nodes=31,
            categorical_features="from_dtype",
            early_stopping=True,
            validation_fraction=0.1,
            n_iter_no_change=50,
            random_state=seed + fold,
        )
        model_hgb.fit(X_tr, y_tr)
        oof_probs["hgb"][val_idx] = model_hgb.predict_proba(X_va)[:, 1]
        test_probs_folds["hgb"][fold] = model_hgb.predict_proba(X_test)[:, 1]

        # 4. Quantile-Spline Logistic Regression
        preprocessor = ColumnTransformer(
            [
                (
                    "num",
                    make_pipeline(
                        QuantileTransformer(n_quantiles=500, output_distribution="uniform", random_state=seed),
                        SplineTransformer(n_knots=5, degree=2, include_bias=False),
                    ),
                    num_cols,
                ),
                ("cat", OneHotEncoder(handle_unknown="ignore", min_frequency=20), cat_cols),
            ]
        )
        model_lin = make_pipeline(
            preprocessor,
            LogisticRegression(C=0.5, max_iter=500),
        )
        model_lin.fit(X_tr, y_tr)
        oof_probs["lin_spline"][val_idx] = model_lin.predict_proba(X_va)[:, 1]
        test_probs_folds["lin_spline"][fold] = model_lin.predict_proba(X_test)[:, 1]

        print(
            f"Fold {fold + 1}/{n_splits} AUC | "
            f"LGB: {roc_auc_score(y_va, oof_probs['lgb'][val_idx]):.5f} | "
            f"XGB: {roc_auc_score(y_va, oof_probs['xgb'][val_idx]):.5f} | "
            f"HGB: {roc_auc_score(y_va, oof_probs['hgb'][val_idx]):.5f} | "
            f"SPLINE: {roc_auc_score(y_va, oof_probs['lin_spline'][val_idx]):.5f}"
        )

    print("\n--- Base Models OOF ROC-AUC ---")
    for m in model_names:
        print(f"{m.upper()}: {roc_auc_score(y, oof_probs[m]):.5f}")

    # Fold-isolated Mondrian Mid-P meta-features
    meta_train, meta_test = build_conformal_meta_features(
        y=y,
        oof_probs=oof_probs,
        test_probs_folds=test_probs_folds,
        splits=splits,
    )

    meta_oof = np.zeros(len(train), dtype=np.float64)
    meta_test_pred = np.zeros(len(test), dtype=np.float64)

    for tr_idx, val_idx in splits:
        meta_model = LogisticRegression(C=0.05, max_iter=1000)
        meta_model.fit(meta_train.iloc[tr_idx], y[tr_idx])
        meta_oof[val_idx] = meta_model.predict_proba(meta_train.iloc[val_idx])[:, 1]
        meta_test_pred += meta_model.predict_proba(meta_test)[:, 1] / n_splits

    rank_blend_oof = np.mean([rankdata(oof_probs[m]) / len(y) for m in model_names], axis=0)
    print(f"\nSimple Rank Blend OOF AUC: {roc_auc_score(y, rank_blend_oof):.5f}")
    print(f"Upgraded Mondrian Mid-P Stack OOF AUC: {roc_auc_score(y, meta_oof):.5f}")

    if save_oof_archive is not None:
        np.savez_compressed(
            save_oof_archive,
            oof_lgb=oof_probs["lgb"],
            oof_xgb=oof_probs["xgb"],
            oof_hgb=oof_probs["hgb"],
            oof_spline=oof_probs["lin_spline"],
            meta_oof=meta_oof,
            meta_test=meta_test_pred,
        )

    submission = pd.DataFrame({id_col: test[id_col], target_col: meta_test_pred})
    submission.to_csv(output_sub_path, index=False)
    print(f"Saved submission to {output_sub_path}")
    return submission


if __name__ == "__main__":
    run_upgraded_conformal_stack()
  
