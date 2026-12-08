"""Event-stream encoder.

SepsisFlow reads the event stream with the CLMBR Mamba state-space model
(24 layers, hidden size 768, context length 4,096) pretrained and released by
the Stanford Shah Lab (Wornow et al., "Context Clues", ICLR 2025). The encoder
maps a token sequence

    [CLS] [BOS] e_1 ... e_c [EOS]          c <= 4,093 most recent visible events

to the last-layer hidden state at the end symbol, the event representation e(t)
of that scoring hour.

The encoder weights are in ``model.safetensors`` of the SepsisFlow weight
directory, together with the patient-state network. In that file

    event_encoder.*                 the pretrained encoder, unchanged; the risk branch uses it frozen
    patient_state.event_encoder.*   the last three blocks and the final normalisation as fine-tuned
                                    with the patient-state network
"""
from __future__ import annotations

from pathlib import Path
from typing import Optional

import torch
import torch.nn as nn

from ...constants import WEIGHTS_DIR

WEIGHTS_FILE = "model.safetensors"
MAMBA_CONFIG_FILE = "mamba_config.json"
PRETRAINED_PREFIX = "event_encoder."
FINE_TUNED_PREFIX = "patient_state.event_encoder."

FAST_PATH_SYMBOLS = (
    "selective_state_update",
    "selective_scan_fn",
    "causal_conv1d_fn",
    "causal_conv1d_update",
    "mamba_inner_fn",
)


def use_local_mamba_kernels(require: bool = False) -> bool:
    """Point the Hugging Face Mamba implementation at the locally installed
    ``mamba_ssm`` and ``causal_conv1d`` CUDA kernels.

    Recent ``transformers`` releases resolve these kernels through an optional
    hub package; seeding the loader mapping keeps the model on the compiled
    local extensions, which is the configuration used in the study.
    Returns True when the local kernels were registered.
    """
    try:
        import causal_conv1d
        import mamba_ssm
        from transformers.integrations import hub_kernels
    except Exception as exc:  # noqa: BLE001
        if require:
            raise RuntimeError(
                "Could not import the local Mamba kernels (mamba_ssm and causal_conv1d)."
            ) from exc
        return False
    hub_kernels._KERNEL_MODULE_MAPPING["mamba-ssm"] = mamba_ssm
    hub_kernels._KERNEL_MODULE_MAPPING["causal-conv1d"] = causal_conv1d
    return True


def missing_fast_path_symbols() -> list[str]:
    """Names of the Mamba fast-path kernels that ``transformers`` could not load."""
    import transformers.models.mamba.modeling_mamba as mm

    return [name for name in FAST_PATH_SYMBOLS if getattr(mm, name, None) is None]


def load_weight_file(weights_dir: Optional[str | Path] = None) -> dict[str, torch.Tensor]:
    """All tensors of ``model.safetensors`` (event-stream encoder and patient-state network)."""
    from safetensors.torch import load_file

    weights_dir = Path(weights_dir) if weights_dir is not None else WEIGHTS_DIR
    return load_file(str(weights_dir / WEIGHTS_FILE))


class EventStreamEncoder(nn.Module):
    """CLMBR Mamba over event tokens, with frozen weights.

    ``weights_dir`` is the SepsisFlow weight directory (default: ``weights/``).
    With ``fine_tuned=False`` the encoder carries the pretrained
    weights, as the risk branch uses it; with ``fine_tuned=True`` its last three
    blocks and final normalisation carry the values fine-tuned with the
    patient-state network.

    ``forward`` returns a fixed-size representation [B, 768]: the last-layer
    hidden state (after the final normalisation) at the last non-padding token,
    which is the end symbol under the SepsisFlow sequence layout.
    """

    def __init__(
        self,
        weights_dir: Optional[str | Path] = None,
        fine_tuned: bool = False,
        require_fast_path: bool = False,
        tensors: Optional[dict[str, torch.Tensor]] = None,
    ):
        super().__init__()
        from transformers import MambaConfig, MambaForCausalLM

        use_local_mamba_kernels(require=require_fast_path)
        weights_dir = Path(weights_dir) if weights_dir is not None else WEIGHTS_DIR
        self.model = MambaForCausalLM(MambaConfig.from_json_file(str(weights_dir / MAMBA_CONFIG_FILE)))
        tensors = load_weight_file(weights_dir) if tensors is None else tensors
        state = {k[len(PRETRAINED_PREFIX):]: v for k, v in tensors.items() if k.startswith(PRETRAINED_PREFIX)}
        if fine_tuned:
            state.update({k[len(FINE_TUNED_PREFIX):]: v for k, v in tensors.items() if k.startswith(FINE_TUNED_PREFIX)})
        result = self.model.load_state_dict(state, strict=False)
        if result.unexpected_keys or set(result.missing_keys) - {"lm_head.weight"}:
            raise RuntimeError(f"The weight file does not match the encoder: unexpected {result.unexpected_keys}, "
                               f"missing {result.missing_keys}")
        if "lm_head.weight" in result.missing_keys:      # the output head shares the embedding matrix
            self.model.lm_head.weight = self.model.backbone.embeddings.weight
        self.hidden_dim = int(self.model.config.hidden_size)
        if require_fast_path:
            missing = missing_fast_path_symbols()
            if missing:
                raise RuntimeError(f"Mamba fast path unavailable; missing kernels: {', '.join(missing)}")
        for parameter in self.model.parameters():
            parameter.requires_grad = False
        self.model.eval()

    def forward(
        self,
        input_ids: torch.Tensor,
        attention_mask: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        # The backbone is called directly: the language-model head would
        # materialise [B, L, vocabulary] logits that are never used here.
        # Padding sits to the right of the end symbol and the model is causal,
        # so the mask does not change the representation that is read out.
        try:
            hidden = self.model.backbone(input_ids=input_ids, attention_mask=attention_mask).last_hidden_state
        except TypeError:   # older transformers: the Mamba backbone takes no attention mask
            hidden = self.model.backbone(input_ids=input_ids).last_hidden_state   # [B, L, H]
        if attention_mask is not None:
            last = (attention_mask.sum(dim=1).long() - 1).clamp(min=0)
            return hidden[torch.arange(hidden.size(0), device=hidden.device), last]
        return hidden[:, -1, :]
