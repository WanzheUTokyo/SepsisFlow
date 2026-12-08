"""Onset context of each sepsis case from the patient state at onset.

The input is the patient state h(T0-) at the last scoring hour before onset,
as written by ``sepsisflow.inference.patient_state``.

Usage
    python -m sepsisflow.inference.onset_context \\
        --states path/to/onset_states.npz --output path/to/onset_contexts.parquet
"""
from __future__ import annotations

import argparse
from pathlib import Path
from typing import Optional

import numpy as np

from ..models.onset_context import OnsetContextAssigner


def last_row_before_onset(stay_id: np.ndarray, pred_index: np.ndarray) -> np.ndarray:
    """Row index of the last scoring hour of every stay (rows must be pre-onset scoring hours)."""
    order = np.lexsort((np.asarray(pred_index), np.asarray(stay_id)))
    stays = np.asarray(stay_id)[order]
    last = np.r_[np.flatnonzero(stays[1:] != stays[:-1]), len(stays) - 1]
    return order[last]


def assign_onset_context(h: np.ndarray, assigner: Optional[OnsetContextAssigner] = None, device: str = "cpu"):
    """Table with context index, context name, the three consensus memberships and the five seed labels."""
    import pandas as pd

    assigner = assigner or OnsetContextAssigner.from_pretrained(device=device)
    result = assigner.assign(np.asarray(h, dtype=np.float32))
    table = pd.DataFrame({"context": result["context"], "context_name": result["name"]})
    for c in range(result["membership"].shape[1]):
        table[f"membership_{c}"] = result["membership"][:, c]
    for s in range(result["seed_labels"].shape[0]):
        table[f"seed{s + 1}_label"] = result["seed_labels"][s]
    return table


def main() -> None:
    parser = argparse.ArgumentParser(description="SepsisFlow onset contexts")
    parser.add_argument("--states", required=True, help=".npz with h [n, 256], stay_id and pred_index")
    parser.add_argument("--output", required=True, help="output parquet, one row per stay")
    parser.add_argument("--weights", default=None,
                        help="onset-context weight directory (default: weights/onset_context)")
    parser.add_argument("--device", default="cpu")
    args = parser.parse_args()

    with np.load(args.states) as z:
        h, stay_id, pred_index = z["h"], z["stay_id"], z["pred_index"]
    rows = last_row_before_onset(stay_id, pred_index)
    assigner = OnsetContextAssigner.from_pretrained(args.weights, args.device)
    table = assign_onset_context(h[rows], assigner)
    table.insert(0, "pred_index", pred_index[rows])
    table.insert(0, "stay_id", stay_id[rows])
    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    table.to_parquet(output, index=False)
    print(f"wrote {output}: {table.context_name.value_counts().to_dict()}")


if __name__ == "__main__":
    main()
