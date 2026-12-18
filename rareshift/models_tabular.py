"""Tabular gradient-boosted model zoo + calibrated multi-model stacking fusion."""

from __future__ import annotations

import warnings
from typing import Dict, List, Tuple

import numpy as np
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler

warnings.filterwarnings("ignore", category=UserWarning)


def _fit_platt_calibrator(raw_probs: np.ndarray, y_val: np.ndarray) -> LogisticRegression:
    """Platt (logistic) recalibration strictly fitted on past validation/sub-train split."""
    eps = 1e-6
    logits = np.log(np.clip(raw_probs, eps, 1.0 - eps) / np.clip(1.0 - raw_probs, eps, 1.0 - eps)).reshape(-1, 1)
    cal = LogisticRegression(C=1.0, max_iter=500)
    cal.fit(logits, y_val)
    return cal


def _apply_platt(cal: LogisticRegression, raw_probs: np.ndarray) -> np.ndarray:
    eps = 1e-6
    logits = np.log(np.clip(raw_probs, eps, 1.0 - eps) / np.clip(1.0 - raw_probs, eps, 1.0 - eps)).reshape(-1, 1)
    return cal.predict_proba(logits)[:, 1]


def build_tabular_models(seed: int = 42, pos_weight: float = 5.0) -> Dict[str, object]:
    """Return LightGBM, XGBoost, CatBoost (with graceful HistGBM fallback if a library is absent)."""
    models: Dict[str, object] = {}
    pw = float(np.clip(pos_weight, 1.0, 25.0))

    try:
        import lightgbm as lgb

        models["LightGBM"] = lgb.LGBMClassifier(
            n_estimators=300,
            learning_rate=0.04,
            num_leaves=31,
            subsample=0.8,
            colsample_bytree=0.8,
            scale_pos_weight=pw,
            random_state=seed,
            n_jobs=-1,
            verbose=-1,
        )
    except ImportError:
        models["HistGBM"] = HistGradientBoostingClassifier(max_iter=200, learning_rate=0.05, random_state=seed)

    try:
        import xgboost as xgb

        models["XGBoost"] = xgb.XGBClassifier(
            n_estimators=300,
            learning_rate=0.04,
            max_depth=6,
            subsample=0.8,
            colsample_bytree=0.8,
            scale_pos_weight=pw,
            eval_metric="logloss",
            tree_method="hist",
            random_state=seed,
            n_jobs=-1,
        )
    except ImportError:
        pass

    try:
        from catboost import CatBoostClassifier

        models["CatBoost"] = CatBoostClassifier(
            iterations=400,
            learning_rate=0.05,
            depth=6,
            scale_pos_weight=pw,
            random_seed=seed,
            verbose=0,
        )
    except ImportError:
        pass

    return models


def train_and_predict_tabular_zoo(
    X_train: np.ndarray,
    y_train: np.ndarray,
    X_cal: np.ndarray,
    y_cal: np.ndarray,
    X_test: np.ndarray,
    seed: int = 42,
) -> Dict[str, Tuple[np.ndarray, np.ndarray]]:
    """Train all tabular models strictly on train_idx, Platt-calibrate on inner tail of train_idx
    (zero leakage into cal_idx or test_idx!), and output (cal_probs, test_probs) plus CalibratedFusion."""
    scaler = StandardScaler()
    X_tr_all = scaler.fit_transform(np.nan_to_num(X_train, nan=0.0, posinf=0.0, neginf=0.0))
    X_ca = scaler.transform(np.nan_to_num(X_cal, nan=0.0, posinf=0.0, neginf=0.0))
    X_te = scaler.transform(np.nan_to_num(X_test, nan=0.0, posinf=0.0, neginf=0.0))

    # Chronological inner split of training data (80% fit / 20% Platt calibration + stacking weights)
    n_fit = int(0.80 * len(y_train))
    if np.sum(y_train[n_fit:]) < 3 or np.sum(y_train[:n_fit]) < 3:
        n_fit = int(0.75 * len(y_train))
    X_fit, y_fit = X_tr_all[:n_fit], y_train[:n_fit]
    X_platt, y_platt = X_tr_all[n_fit:], y_train[n_fit:]

    n_pos = max(int(np.sum(y_fit == 1)), 1)
    n_neg = max(int(np.sum(y_fit == 0)), 1)
    pos_weight = float(np.sqrt(n_neg / n_pos))  # damped inverse-prevalence weighting preserves calibration

    models = build_tabular_models(seed=seed, pos_weight=pos_weight)
    out: Dict[str, Tuple[np.ndarray, np.ndarray]] = {}
    platt_preds: List[np.ndarray] = []
    cal_preds: List[np.ndarray] = []
    test_preds: List[np.ndarray] = []

    has_platt_both = (np.sum(y_platt == 1) >= 2) and (np.sum(y_platt == 0) >= 2)

    for name, clf in models.items():
        clf.fit(X_fit, y_fit)
        p_platt_raw = clf.predict_proba(X_platt)[:, 1]
        p_cal_raw = clf.predict_proba(X_ca)[:, 1]
        p_test_raw = clf.predict_proba(X_te)[:, 1]

        if has_platt_both:
            platt = _fit_platt_calibrator(p_platt_raw, y_platt)
            p_platt = _apply_platt(platt, p_platt_raw)
            p_cal = _apply_platt(platt, p_cal_raw)
            p_test = _apply_platt(platt, p_test_raw)
        else:
            p_platt, p_cal, p_test = p_platt_raw, p_cal_raw, p_test_raw

        out[name] = (p_cal.astype(np.float64), p_test.astype(np.float64))
        platt_preds.append(p_platt)
        cal_preds.append(p_cal)
        test_preds.append(p_test)

    # Calibrated Multi-Model Fusion (stacked logistic meta-learner on strictly past inner validation split)
    if len(cal_preds) >= 2:
        if has_platt_both:
            Z_val = np.column_stack(platt_preds)
            Z_cal = np.column_stack(cal_preds)
            Z_te = np.column_stack(test_preds)
            meta = LogisticRegression(C=0.5, max_iter=500)
            meta.fit(Z_val, y_platt)
            p_cal_f = meta.predict_proba(Z_cal)[:, 1]
            p_te_f = meta.predict_proba(Z_te)[:, 1]
        else:
            p_cal_f = np.mean(np.column_stack(cal_preds), axis=1)
            p_te_f = np.mean(np.column_stack(test_preds), axis=1)
        out["CalibratedFusion-Tab"] = (p_cal_f.astype(np.float64), p_te_f.astype(np.float64))

    return out
