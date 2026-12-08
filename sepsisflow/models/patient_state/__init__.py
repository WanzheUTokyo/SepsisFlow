"""Patient-state branch: the 256-dimensional patient state h(t) of every scoring hour.

    layers           tabular encoder, event-stream projector, gated fusion, direct horizon head
    competing_risk   discrete-time competing-risk head
    network          the patient-state network
"""
from .competing_risk import CompetingRiskHead
from .layers import DirectHorizonHead, EventStreamProjector, GatedFusion, TabularEncoder
from .network import PatientStateNetwork

__all__ = [
    "CompetingRiskHead",
    "DirectHorizonHead",
    "EventStreamProjector",
    "GatedFusion",
    "PatientStateNetwork",
    "TabularEncoder",
]
