"""Risk branch: hourly features and event components read by gradient-boosted trees.

At every scoring hour t the risk branch reads

    x(t) = [ 1,677 hourly clinical features | ICU-time channel | 32 event components ]     (1,710 inputs)

and returns the probability of first sepsis onset within 6, 12 and 24 h, one
LightGBM classifier per horizon. Each stay raises one alarm, at the first
scoring hour at which the uncalibrated 24-h output reaches the frozen threshold.

    event_pca      32 principal components of the encoder representation e(t)
    input_layout   order of the 1,710 inputs
    model          the frozen risk branch
    calibration    Platt scaling with the frozen calibrators
    alarm          first-crossing alarm rule
"""
from .alarm import first_alarms
from .calibration import platt_apply
from .event_pca import EventPCA
from .input_layout import KEPT_FRAME_COLUMNS, assemble_inputs, input_names
from .model import RiskBranch

__all__ = [
    "EventPCA",
    "KEPT_FRAME_COLUMNS",
    "RiskBranch",
    "assemble_inputs",
    "first_alarms",
    "input_names",
    "platt_apply",
]
