"""L2-regularised logistic regression used as a linear read-out of the patient state.

Every read-out uses the same learner: standardisation followed by logistic
regression, with the regularisation strength C taken from a fixed grid.
"""
from __future__ import annotations

import numpy as np

C_GRID = [1e-4, 1e-3, 1e-2, 1e-1, 1.0, 10.0]


def logistic_pipeline(C: float):
    from sklearn.linear_model import LogisticRegression
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler

    return make_pipeline(StandardScaler(), LogisticRegression(C=C, max_iter=5000))


def choose_regularisation(X: np.ndarray, y: np.ndarray):
    """C with the highest mean AUROC over stratified five-fold cross-validation (seed 42; ties: smaller C)."""
    from sklearn.metrics import roc_auc_score
    from sklearn.model_selection import StratifiedKFold

    folds = list(StratifiedKFold(5, shuffle=True, random_state=42).split(X, y))
    scores = []
    for C in C_GRID:
        a = []
        for tr, va in folds:
            m = logistic_pipeline(C).fit(X[tr], y[tr])
            a.append(roc_auc_score(y[va], m.predict_proba(X[va])[:, 1]))
        scores.append(float(np.mean(a)))
    return C_GRID[int(np.argmax(np.round(scores, 12)))], scores, folds
