"""Early courses: clustering of the trajectories recorded after onset.

The input is the hourly trajectory from onset (T0) to T0 + 72 h, or to ICU
discharge or ICU death if earlier: 55 concepts in 258 channels. Continuous
states carry value, observed-flag, time-since-observation and carried-forward
channels; organ support and treatments carry status, exposure-coverage and
delivered-amount channels. Unobserved values are not treated as normal.

    network    bidirectional LSTM encoder with attention pooling, decoder and cluster head
    assigner   frozen assignment from the released weights
"""
from .assigner import EarlyCourseAssigner
from .network import EarlyCourseModel, TrajectoryDecoder, TrajectoryEncoder

__all__ = [
    "EarlyCourseAssigner",
    "EarlyCourseModel",
    "TrajectoryDecoder",
    "TrajectoryEncoder",
]
