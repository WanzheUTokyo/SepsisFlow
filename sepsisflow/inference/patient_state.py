"""Patient state h(t) from the frozen patient-state network.

The same forward pass serves scoring hours before and after onset; post-onset
states are computed with the frozen weights under the same visibility rule.

Usage
    python -m sepsisflow.inference.patient_state \\
        --inputs path/to/scoring_inputs --output path/to/patient_state.npz
"""
from __future__ import annotations

import argparse
from pathlib import Path
from typing import Optional

import numpy as np
import torch

from ..constants import HORIZONS, STATE_DIM
from ..models.patient_state import PatientStateNetwork
from .inputs import ScoringInputs, token_window


def make_batch(inputs: ScoringInputs, rows: np.ndarray) -> dict[str, torch.Tensor]:
    ids, attention, empty = [], [], []
    for r in rows:
        i, m, count = token_window(inputs.tokens, inputs.event_start[r], inputs.event_stop[r], inputs.token_meta)
        ids.append(i)
        attention.append(m)
        empty.append(count == 0)
    return {
        "features": torch.from_numpy(np.ascontiguousarray(inputs.features[rows], dtype=np.float32)),
        "input_ids": torch.from_numpy(np.stack(ids)),
        "attention_mask": torch.from_numpy(np.stack(attention)),
        "hours_in_icu": torch.from_numpy(np.asarray(inputs.icu_time[rows], np.float32)),
        "is_empty_history": torch.from_numpy(np.asarray(empty, bool)),
    }


@torch.no_grad()
def forward_states(model: PatientStateNetwork, batch: dict, device) -> dict[str, np.ndarray]:
    """One batch under bfloat16 autocast, the precision used in the study.

    Returns h, h_tab, h_es and gate [B, 256] and the direct 6/12/24-h risks [B, 3].
    """
    batch = {k: v.to(device) for k, v in batch.items()}
    if torch.device(device).type == "cuda":
        with torch.autocast("cuda", dtype=torch.bfloat16):
            outputs = model(batch)
    else:
        outputs = model(batch)
    result = {k: outputs[k].float().cpu().numpy() for k in ("h", "h_tab", "h_es", "gate")}
    result["risk"] = outputs["horizon_logits"].float().sigmoid().cpu().numpy()
    return result


def export_states(model: PatientStateNetwork, inputs: ScoringInputs, rows: Optional[np.ndarray] = None,
                  batch_size: int = 64, device="cuda") -> dict[str, np.ndarray]:
    """Patient state h [n, 256] and direct risks [n, 3] for the selected scoring hours."""
    rows = np.arange(len(inputs)) if rows is None else np.asarray(rows, dtype=np.int64)
    model = model.to(device).eval()
    h = np.empty((len(rows), STATE_DIM), np.float32)
    risk = np.empty((len(rows), len(HORIZONS)), np.float32)
    for start in range(0, len(rows), batch_size):
        part = rows[start:start + batch_size]
        out = forward_states(model, make_batch(inputs, part), device)
        h[start:start + len(part)] = out["h"]
        risk[start:start + len(part)] = out["risk"]
    if not (np.isfinite(h).all() and np.isfinite(risk).all()):
        raise RuntimeError("Non-finite patient state")
    return {"h": h, "risk": risk, "stay_id": inputs.stay_id[rows], "pred_index": inputs.pred_index[rows]}


def main() -> None:
    parser = argparse.ArgumentParser(description="SepsisFlow patient state h(t)")
    parser.add_argument("--inputs", required=True, help="directory of model-ready scoring inputs")
    parser.add_argument("--weights", default=None, help="weight directory (default: weights/)")
    parser.add_argument("--output", required=True, help="output .npz with h, risk, stay_id and pred_index")
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--device", default="cuda")
    args = parser.parse_args()

    inputs = ScoringInputs.load(args.inputs)
    model = PatientStateNetwork.from_pretrained(args.weights, require_fast_path=(args.device == "cuda"))
    out = export_states(model, inputs, None, args.batch_size, args.device)
    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    np.savez(output, **out)
    print(f"wrote {output}: {len(out['h'])} scoring hours")


if __name__ == "__main__":
    main()
