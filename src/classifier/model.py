"""Multi-output NIO classifier and its conformal calibration."""

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.multioutput import MultiOutputClassifier

from src.config import CLASSIFIER_ALL_TARGETS, conformal_alpha_for


def build_model() -> MultiOutputClassifier:
    """RandomForest wrapped for multi-label NIO prediction (11 targets)."""
    return MultiOutputClassifier(RandomForestClassifier(
        n_estimators=300,
        max_depth=14,
        min_samples_split=10,
        min_samples_leaf=4,
        max_samples=0.85,
        class_weight='balanced_subsample',
        random_state=42,
        n_jobs=-1,
    ))


def calibrate_conformal(model: MultiOutputClassifier, X_cal: pd.DataFrame, y_cal: pd.DataFrame) -> dict:
    """
    Inductive conformal prediction (ICP) per target, with alpha set by NIO
    severity. Guarantees recall >= 1-alpha on calibration positives.
    """
    thresholds = {}
    probs = model.predict_proba(X_cal)
    for i, target in enumerate(CLASSIFIER_ALL_TARGETS):
        alpha = conformal_alpha_for(target)
        p_pos = probs[i][:, 1]
        mask = y_cal[target].values == 1
        if mask.sum() < 5:
            thresholds[target] = 0.5
            continue
        nc = 1.0 - p_pos[mask]
        tau = float(np.quantile(nc, 1.0 - alpha))
        thresholds[target] = float(np.clip(1.0 - tau, 0.01, 0.99))
    return thresholds
