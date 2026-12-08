"""Hourly clinical feature frame: from recorded feature values to the model-ready frame.

The model-ready frame has 1,696 columns: 1,065 hourly features and 631 explicit
missing-value indicators. With the parameters fitted on the development set
(``weights/hourly_features/feature_preprocessing.csv``) every feature is

    imputed        with the development-set median when it is missing
    clipped        to the development-set bounds: the 1st and 99th percentiles, or the 99th
                   percentile of the positive values (0 / 1 features are not clipped)
    standardised   with the development-set mean and standard deviation (0 / 1 features are kept as they are)

and every feature that can be missing is followed by a column ``<feature>__missing``
that is 1 when the value was missing before imputation. Category features are
0 / 1 indicators of the categories in ``categorical_vocabularies.json``; the column
order is in ``feature_names.json``.
"""
from __future__ import annotations

from pathlib import Path
from typing import Optional

import numpy as np

from ..constants import WEIGHTS_DIR


def load_feature_preprocessing(weights_dir: Optional[str | Path] = None):
    """Preprocessing parameters of the 1,065 hourly features: a table with one row per feature."""
    import pandas as pd

    weights_dir = Path(weights_dir) if weights_dir is not None else WEIGHTS_DIR / "hourly_features"
    return pd.read_csv(weights_dir / "feature_preprocessing.csv", keep_default_na=False, float_precision="round_trip")


def model_ready_features(raw, preprocessing=None) -> np.ndarray:
    """float32 [n, 1696] model-ready frame from a table of recorded feature values.

    ``raw`` is a pandas DataFrame with one row per scoring hour and one column per
    hourly feature (``feature_name`` of the preprocessing table), missing where
    no value is available at the scoring hour.
    """
    preprocessing = load_feature_preprocessing() if preprocessing is None else preprocessing
    n_columns = len(preprocessing) + int(preprocessing.missing_indicator.sum())
    out = np.empty((len(raw), n_columns), dtype=np.float32)
    column = 0
    for feature in preprocessing.itertuples(index=False):
        value = raw[feature.feature_name].to_numpy(dtype=np.float64, na_value=np.nan)
        missing = np.isnan(value)
        value = np.where(missing, feature.impute_value, value)
        if np.isfinite(feature.lower):
            value = np.maximum(feature.lower, value)
        if np.isfinite(feature.upper):
            value = np.minimum(feature.upper, value)
        out[:, column] = (value - feature.center) / feature.scale
        column += 1
        if feature.missing_indicator:
            out[:, column] = missing
            column += 1
    return out
