"""Assignment of a patient to the consensus onset contexts.

The clustering model was fitted with five random seeds, and the final contexts
are the consensus of the five partitions of the discovery patients. A patient is
assigned to the consensus class whose discovery members most often received the
labels that the five seed models give to that patient. These label frequencies
are stored with the weights, so no patient-level record of the discovery set is
needed.
"""
from __future__ import annotations

import numpy as np


def consensus_affinity(frequency: np.ndarray, query_labels: np.ndarray) -> np.ndarray:
    """Affinity [n, k] of query patients to the consensus classes.

    ``query_labels`` is [n_seeds, n], the hard label of every query patient under
    each seed model. affinity[i, c] = mean over seeds of frequency[s, c, label_s(i)].
    """
    n_seeds, k, _ = frequency.shape
    out = np.zeros((query_labels.shape[1], k))
    for c in range(k):
        for s in range(n_seeds):
            out[:, c] += frequency[s, c][query_labels[s]] / n_seeds
    return out
