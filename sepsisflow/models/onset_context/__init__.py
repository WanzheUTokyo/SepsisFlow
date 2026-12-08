"""Onset contexts: deep embedded clustering of the patient state at onset.

Onset contexts are clusters of the patient state at the last scoring hour before
onset, h(T0-). The clustering model was fitted with five random seeds; the final
contexts are the consensus of the five seeds, and a patient is assigned to the
consensus class whose discovery members most often received the labels that the
five seed models give to that patient.

    network        projection network, decoder and cluster head
    consensus      assignment to the consensus contexts from the five seed labels
    assigner       frozen assignment from the released weights
    bedside_rule   two-question bedside summary of the contexts
"""
from .assigner import OnsetContextAssigner, load_state_scaler
from .bedside_rule import two_question_rule
from .consensus import consensus_affinity
from .network import OnsetContextModel

__all__ = [
    "OnsetContextAssigner",
    "OnsetContextModel",
    "consensus_affinity",
    "load_state_scaler",
    "two_question_rule",
]
