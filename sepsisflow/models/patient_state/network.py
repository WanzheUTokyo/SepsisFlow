"""Patient-state network.

    hourly features [B, 1696] --> TabularEncoder ------------------> h_tab [B, 256]
                                                                         \\
    event tokens [B, L] --> EventStreamEncoder --> e [B, 768] --+         \\
    ICU time [B] ----------------------------------------------+--> EventStreamProjector --> h_es [B, 256]
                                                                          |
                                     g = sigmoid(MLP([h_tab, h_es]))      v
                                     h = g * h_es + (1 - g) * h_tab   (GatedFusion)
                                                                          |
                         +------------------------------------------------+
                         v                                                v
             CompetingRiskHead (72 one-hour intervals)          DirectHorizonHead (6 / 12 / 24 h)

The 256-dimensional state h serves the onset contexts, the state trajectories
and the organ-dysfunction models. The network is used here with its frozen
weights, which are in ``model.safetensors`` of the weight directory together
with the settings under which it was fitted (``config.json`` of that directory).
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import Optional

import torch
import torch.nn as nn

from ...constants import WEIGHTS_DIR
from ..event_encoder import EventStreamEncoder, load_weight_file
from ..event_encoder.mamba import FINE_TUNED_PREFIX
from .competing_risk import CompetingRiskHead
from .layers import DirectHorizonHead, EventStreamProjector, GatedFusion, TabularEncoder

MODULE_PREFIX = "patient_state."


class PatientStateNetwork(nn.Module):
    """Tabular encoder and event-stream encoder fused by an element-wise gate.

    A batch is a dict with
        features          float32 [B, 1696]   hourly feature frame (model-ready)
        input_ids         int64   [B, L]      [CLS] [BOS] events ... [EOS], right-padded
        attention_mask    int64   [B, L]
        hours_in_icu      float32 [B]         ICU-time channel
        is_empty_history  bool    [B]         True when no event is visible yet
    For rows without any visible event the gate is set to 0, so the state equals
    the tabular representation.
    """

    def __init__(
        self,
        event_encoder: EventStreamEncoder,
        tabular_input_dim: int = 1696,
        hidden_dim: int = 256,
        n_intervals: int = 72,
        n_competing_risks: int = 2,
        tabular_dropout: float = 0.15,
        event_dropout: float = 0.1,
        fusion_dropout: float = 0.15,
        head_dropout: float = 0.15,
    ):
        super().__init__()
        self.tabular_encoder = TabularEncoder(tabular_input_dim, hidden_dim, hidden_dim, tabular_dropout)
        self.event_encoder = event_encoder
        self.es_projector = EventStreamProjector(self.event_encoder.hidden_dim, hidden_dim, event_dropout)
        self.fusion = GatedFusion(hidden_dim, fusion_dropout)
        self.survival_head = CompetingRiskHead(hidden_dim, n_intervals, n_competing_risks, head_dropout)
        self.horizon_head = DirectHorizonHead(hidden_dim, head_dropout)

    # ------------------------------------------------------------------ state
    def encode(self, batch: dict) -> dict[str, torch.Tensor]:
        """Branch representations, gate and fused patient state: h_tab, h_es, gate, h."""
        h_tab = self.tabular_encoder(batch["features"])
        event_representation = self.event_encoder(batch["input_ids"], batch.get("attention_mask"))
        h_es = self.es_projector(event_representation, batch["hours_in_icu"])

        h, gate = self.fusion(h_tab, h_es)
        empty = batch.get("is_empty_history")
        if empty is not None:
            empty = empty.bool().view(-1, 1).to(gate.device)
            if empty.any():
                gate = torch.where(empty, torch.zeros_like(gate), gate)
                h = gate * h_es + (1.0 - gate) * h_tab
        return {"h_tab": h_tab, "h_es": h_es, "gate": gate, "h": h}

    def forward(self, batch: dict) -> dict[str, torch.Tensor]:
        """Patient state, competing-risk outputs and direct horizon risks.

        ``risk_6h`` / ``risk_12h`` / ``risk_24h`` are the direct horizon outputs
        [B, 1]; the cumulative incidences of the competing-risk head are returned
        as ``cif_risk_*`` [B, 2] (sepsis onset, ICU death).
        """
        components = self.encode(batch)
        outputs = dict(self.survival_head(components["h"]))
        for key in ("risk_6h", "risk_12h", "risk_24h"):
            outputs["cif_" + key] = outputs[key]
        horizon_logits = self.horizon_head(components["h"])
        horizon_risk = torch.sigmoid(horizon_logits)
        outputs["horizon_logits"] = horizon_logits
        outputs["risk_6h"] = horizon_risk[:, 0:1]
        outputs["risk_12h"] = horizon_risk[:, 1:2]
        outputs["risk_24h"] = horizon_risk[:, 2:3]
        outputs.update(components)
        return outputs

    # ---------------------------------------------------------------- weights
    @classmethod
    def from_pretrained(cls, weights_dir: Optional[str | Path] = None,
                        require_fast_path: bool = False) -> "PatientStateNetwork":
        """Build the frozen network of the study.

        ``weights_dir`` is the SepsisFlow weight directory (default: ``weights/``).
        Its ``model.safetensors`` holds the whole network: the encoder with the
        blocks fine-tuned in this study and the SepsisFlow modules.
        """
        weights_dir = Path(weights_dir) if weights_dir is not None else WEIGHTS_DIR
        arch = json.loads((weights_dir / "config.json").read_text())["patient_state"]["architecture"]
        tensors = load_weight_file(weights_dir)
        encoder = EventStreamEncoder(weights_dir, fine_tuned=True, require_fast_path=require_fast_path, tensors=tensors)
        model = cls(encoder, arch["tabular_input_dim"], arch["hidden_dim"], arch["n_intervals"],
                    arch["n_competing_risks"])
        modules = {k[len(MODULE_PREFIX):]: v for k, v in tensors.items()
                   if k.startswith(MODULE_PREFIX) and not k.startswith(FINE_TUNED_PREFIX)}
        result = model.load_state_dict(modules, strict=False)
        if result.unexpected_keys or any(not k.startswith("event_encoder.") for k in result.missing_keys):
            raise RuntimeError(
                f"The weight file does not match the network: unexpected {result.unexpected_keys}, "
                f"missing {[k for k in result.missing_keys if not k.startswith('event_encoder.')]}"
            )
        for parameter in model.parameters():
            parameter.requires_grad_(False)
        return model.eval()
