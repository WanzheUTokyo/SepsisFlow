"""Event representation e(t) of every scoring hour from the frozen encoder.

``encode_scoring_hours`` is the entry point of the pipeline. Scoring hours with
visible events are encoded by one of two equivalent computations:

``encode_windows``  encodes the token window of each scoring hour separately
                    ([CLS] [BOS] events [EOS], fp32). This is the definition.
``encode_stays``    runs each stay's event stream once through the recurrent
                    Mamba kernels and applies one end-symbol step at every
                    scoring cut. Because the model is causal this gives the same
                    representation at a fraction of the cost; scoring hours whose
                    window is left-truncated (more than 4,093 visible events) are
                    encoded with ``encode_windows``.

Scoring hours before the first visible event have the empty sequence
[CLS] [BOS] [EOS] as input; its representation is a constant of the frozen
encoder and is read from the weights.

Usage
    python -m sepsisflow.inference.event_embeddings \\
        --inputs path/to/scoring_inputs --output path/to/event_embeddings.npy
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Optional

import numpy as np
import torch

from ..constants import ENCODER_HIDDEN_DIM, EVENT_BUDGET, WEIGHTS_DIR
from ..models.event_encoder import EventStreamEncoder, RecurrentStepper
from .inputs import ScoringInputs


@torch.no_grad()
def encode_windows(encoder: EventStreamEncoder, tokens: np.ndarray, starts: np.ndarray, stops: np.ndarray,
                   meta: dict, device, token_budget: int = 262_144) -> np.ndarray:
    """e(t) [n, 768] (float32) for the windows tokens[start:stop], one forward pass per batch.

    Rows are batched by length so that a batch holds at most ``token_budget``
    padded tokens.
    """
    starts, stops = np.asarray(starts, np.int64), np.asarray(stops, np.int64)
    counts = np.minimum(stops - starts, EVENT_BUDGET)
    order = np.argsort(counts, kind="stable")
    out = np.zeros((len(starts), ENCODER_HIDDEN_DIM), dtype=np.float32)
    p = 0
    while p < len(order):
        q = p + 1
        while q < len(order) and (q - p + 1) * (int(counts[order[q]]) + 3) <= token_budget:
            q += 1
        batch = order[p:q]
        length = int(counts[batch].max()) + 3
        ids = np.full((len(batch), length), meta["pad_id"], dtype=np.int64)
        attention = np.zeros((len(batch), length), dtype=np.int64)
        ids[:, 0], ids[:, 1] = meta["cls_id"], meta["bos_id"]
        for j, i in enumerate(batch):
            c = int(counts[i])
            ids[j, 2:2 + c] = tokens[stops[i] - c:stops[i]]
            ids[j, 2 + c] = meta["eos_id"]
            attention[j, :c + 3] = 1
        rep = encoder(torch.from_numpy(ids).to(device), torch.from_numpy(attention).to(device))
        out[batch] = rep.float().cpu().numpy()
        p = q
    return out


@torch.no_grad()
def encode_stays(encoder: EventStreamEncoder, tokens: np.ndarray, stay_id: np.ndarray, starts: np.ndarray,
                 stops: np.ndarray, meta: dict, device, group_size: int = 2048) -> np.ndarray:
    """e(t) [n, 768] (float32) with one causal pass per stay.

    ``starts`` / ``stops`` are the visible-event ranges of the scoring hours;
    within a stay every range must begin at the first event of the stay.
    """
    import pandas as pd

    stay_id = np.asarray(stay_id)
    starts, stops = np.asarray(starts, np.int64), np.asarray(stops, np.int64)
    counts = np.minimum(stops - starts, EVENT_BUDGET)
    truncated = (stops - starts) > EVENT_BUDGET
    n = len(stay_id)
    out = np.zeros((n, ENCODER_HIDDEN_DIM), dtype=np.float32)
    done = np.zeros(n, dtype=bool)

    frame = pd.DataFrame({"stay": stay_id, "start": starts, "stop": stops, "trunc": truncated})
    per = frame.loc[~frame.trunc].groupby("stay").agg(s0=("start", "min"), s1=("start", "max"), L=("stop", "max"))
    if not (per.s0 == per.s1).all():
        raise ValueError("event_start varies within a stay")
    per["L"] = per["L"] - per["s0"]
    per = per.sort_values("L", ascending=False)
    stays_sorted = per.index.to_numpy()
    lengths = per.L.to_numpy(np.int64)
    first_event = per.s0.to_numpy(np.int64)

    rows_prefix = np.flatnonzero(~truncated)
    cut = counts[rows_prefix]
    position = pd.Series(np.arange(len(stays_sorted)), index=stays_sorted).loc[stay_id[rows_prefix]].to_numpy()

    stepper = RecurrentStepper(encoder)
    eos = torch.tensor([meta["eos_id"]], device=device)
    for g0 in range(0, len(stays_sorted), group_size):
        g1 = min(g0 + group_size, len(stays_sorted))
        size = g1 - g0
        max_len = int(lengths[g0])
        sel = np.flatnonzero((position >= g0) & (position < g1))
        local = position[sel] - g0
        key = local.astype(np.int64) * (max_len + 1) + cut[sel]
        unique_key, inverse = np.unique(key, return_inverse=True)
        u_pos, u_cut = unique_key // (max_len + 1), unique_key % (max_len + 1)
        emitted = torch.zeros((len(unique_key), ENCODER_HIDDEN_DIM), device=device, dtype=torch.float32)
        by_cut = {}
        order = np.argsort(u_cut, kind="stable")
        cuts, first = np.unique(u_cut[order], return_index=True)
        bounds = list(first) + [len(order)]
        for j, c in enumerate(cuts):
            members = order[bounds[j]:bounds[j + 1]]
            by_cut[int(c)] = (torch.from_numpy(u_pos[members]).to(device), torch.from_numpy(members).to(device))

        stream = np.full((size, max_len), meta["pad_id"], dtype=np.int64)
        for j in range(size):
            length = int(lengths[g0 + j])
            stream[j, :length] = tokens[first_event[g0 + j]:first_event[g0 + j] + length]
        stream = torch.from_numpy(stream).to(device)
        conv, ssm = stepper.zeros(size, device)

        def emit(c: int) -> None:
            if c not in by_cut:
                return
            pos, target = by_cut[c]
            for a in range(0, len(pos), 512):
                pp = pos[a:a + 512]
                # copies of the state: the end-symbol step must not advance the stream
                emitted[target[a:a + 512]] = stepper.step(eos.expand(len(pp)), conv[:, pp].contiguous(),
                                                          ssm[:, pp].contiguous())

        stepper.step(torch.full((size,), meta["cls_id"], device=device), conv, ssm)
        stepper.step(torch.full((size,), meta["bos_id"], device=device), conv, ssm)
        emit(0)
        # stays are sorted by decreasing length, so the first n_active rows are still running
        n_active = (lengths[g0:g1][None, :] >= np.arange(1, max_len + 1)[:, None]).sum(1) if max_len > 0 else []
        for c in range(1, max_len + 1):
            na = int(n_active[c - 1])
            stepper.step(stream[:na, c - 1], conv[:, :na], ssm[:, :na])
            emit(c)
        rows = rows_prefix[sel]
        out[rows] = emitted[torch.from_numpy(inverse).to(device)].cpu().numpy()
        done[rows] = True
        del conv, ssm, emitted, stream

    rows_truncated = np.flatnonzero(truncated)
    if len(rows_truncated):
        out[rows_truncated] = encode_windows(encoder, tokens, starts[rows_truncated], stops[rows_truncated],
                                             meta, device)
        done[rows_truncated] = True
    if not (done.all() and np.isfinite(out).all()):
        raise RuntimeError("Incomplete or non-finite event representations")
    return out


def empty_sequence_representation(weights_dir: Optional[str | Path] = None) -> np.ndarray:
    """Representation of the empty sequence [CLS] [BOS] [EOS], float16 [768]."""
    weights_dir = Path(weights_dir) if weights_dir is not None else WEIGHTS_DIR / "risk_branch"
    config = json.loads((weights_dir / "config.json").read_text())
    return np.load(weights_dir / config["event_encoder"]["empty_sequence_representation"])


def encode_scoring_hours(encoder: EventStreamEncoder, inputs: ScoringInputs, device,
                         method: str = "stays") -> np.ndarray:
    """e(t) of every scoring hour, float16 [n, 768] (half precision, as in the study).

    Scoring hours with visible events are encoded with ``method`` ("stays" or
    "windows"); those before the first visible event take the representation of
    the empty sequence.
    """
    if method not in ("stays", "windows"):
        raise ValueError(f"unknown method {method!r}")
    out = np.empty((len(inputs), ENCODER_HIDDEN_DIM), dtype=np.float16)
    out[:] = empty_sequence_representation()
    rows = np.flatnonzero(inputs.event_stop > inputs.event_start)
    if len(rows):
        tokens = np.asarray(inputs.tokens)
        starts, stops = inputs.event_start[rows], inputs.event_stop[rows]
        if method == "stays":
            rep = encode_stays(encoder, tokens, inputs.stay_id[rows], starts, stops, inputs.token_meta, device)
        else:
            rep = encode_windows(encoder, tokens, starts, stops, inputs.token_meta, device)
        out[rows] = rep.astype(np.float16)
    return out


def main() -> None:
    parser = argparse.ArgumentParser(description="Event representations of the frozen SepsisFlow encoder")
    parser.add_argument("--inputs", required=True, help="directory of model-ready scoring inputs")
    parser.add_argument("--weights", default=None, help="weight directory (default: weights/)")
    parser.add_argument("--output", required=True, help="output .npy, float16 [n, 768]")
    parser.add_argument("--method", choices=["stays", "windows"], default="stays")
    parser.add_argument("--device", default="cuda")
    args = parser.parse_args()

    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    device = torch.device(args.device)
    inputs = ScoringInputs.load(args.inputs)
    encoder = EventStreamEncoder(args.weights, require_fast_path=(args.method == "stays")).to(device)
    emb = encode_scoring_hours(encoder, inputs, device, args.method)
    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    np.save(output, emb)
    print(f"wrote {output}: {emb.shape[0]} scoring hours")


if __name__ == "__main__":
    main()
