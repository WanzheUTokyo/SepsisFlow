"""Recurrent Mamba step: encode a whole stay in one causal pass."""
from __future__ import annotations

import torch

from .mamba import EventStreamEncoder


class RecurrentStepper:
    """One recurrent Mamba step for a batch of independent sequences (fp32).

    Mamba is causal, so the representation at the end symbol depends only on the
    recurrent state after the last visible event. Running each stay's stream
    once and applying one end-symbol step at every scoring cut gives the same
    representation as encoding every window separately, at a fraction of the
    cost. Requires the ``mamba_ssm`` and ``causal_conv1d`` CUDA kernels.
    """

    def __init__(self, encoder: EventStreamEncoder):
        from causal_conv1d import causal_conv1d_update
        from mamba_ssm.ops.triton.selective_state_update import (
            selective_state_update,
            selective_state_update_ref,
        )

        self._conv_update = causal_conv1d_update
        self._state_update = selective_state_update
        self._state_update_ref = selective_state_update_ref
        self.backbone = encoder.model.backbone
        config = encoder.model.config
        self.n_layers = config.num_hidden_layers
        self.d_inner = config.intermediate_size
        self.conv_kernel = config.conv_kernel
        self.state_size = config.state_size
        self.layers = []
        for block in self.backbone.layers:
            mixer = block.mixer
            if not block.residual_in_fp32:
                raise ValueError("The recurrent path expects fp32 residuals")
            self.layers.append(dict(
                norm=block.norm, in_proj=mixer.in_proj, x_proj=mixer.x_proj, out_proj=mixer.out_proj,
                conv_w=mixer.conv1d.weight.view(mixer.conv1d.weight.size(0), mixer.conv1d.weight.size(2)),
                conv_b=mixer.conv1d.bias, act=mixer.activation, A=-torch.exp(mixer.A_log.float()),
                D=mixer.D, dt_w=mixer.dt_proj.weight, dt_b=mixer.dt_proj.bias.float(), rank=mixer.time_step_rank,
            ))

    def zeros(self, n: int, device) -> tuple[torch.Tensor, torch.Tensor]:
        conv = torch.zeros((self.n_layers, n, self.d_inner, self.conv_kernel), device=device, dtype=torch.float32)
        ssm = torch.zeros((self.n_layers, n, self.d_inner, self.state_size), device=device, dtype=torch.float32)
        return conv, ssm

    @torch.no_grad()
    def step(self, tokens: torch.Tensor, conv: torch.Tensor, ssm: torch.Tensor) -> torch.Tensor:
        """Advance every sequence by one token. ``conv`` [L, b, d, k] and ``ssm``
        [L, b, d, n] are updated in place; returns the normalised hidden state."""
        h = self.backbone.embeddings(tokens).float()
        for index, layer in enumerate(self.layers):
            residual = h
            x = layer["norm"](h)
            xz = layer["in_proj"](x)
            xs, z = xz[:, :self.d_inner].contiguous(), xz[:, self.d_inner:].contiguous()
            xs = self._conv_update(xs, conv[index], layer["conv_w"], layer["conv_b"], layer["act"])
            projected = layer["x_proj"](xs)
            ts, B, C = torch.split(projected, [layer["rank"], self.state_size, self.state_size], dim=-1)
            dt = ts @ layer["dt_w"].t()
            try:
                y = self._state_update(ssm[index], xs, dt, layer["A"], B, C, layer["D"], z, layer["dt_b"],
                                       dt_softplus=True)
            except RuntimeError:
                if self._state_update is self._state_update_ref:
                    raise
                # Triton cannot compile on this node: fall back to the reference update (same arithmetic).
                self._state_update = self._state_update_ref
                y = self._state_update(ssm[index], xs, dt, layer["A"], B, C, layer["D"], z, layer["dt_b"],
                                       dt_softplus=True)
            h = residual + layer["out_proj"](y)
        return self.backbone.norm_f(h)
