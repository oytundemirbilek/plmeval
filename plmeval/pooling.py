from __future__ import annotations

from dataclasses import dataclass

import torch.nn.functional as F
from torch import Tensor
from torch.nn import Bilinear, Conv1d, LayerNorm, Linear, Module, Tanh
from transformers.models.esm.configuration_esm import EsmConfig


@dataclass
class PetaHeadConfig:
    hidden_size: int
    num_labels: int


class MaskedConv1d(Conv1d):
    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        kernel_size: int,
        stride: int = 1,
        dilation: int = 1,
        groups: int = 1,
        bias: bool = True,
    ) -> None:
        padding = dilation * (kernel_size - 1) // 2
        super().__init__(
            in_channels,
            out_channels,
            kernel_size,
            stride=stride,
            dilation=dilation,
            groups=groups,
            bias=bias,
            padding=padding,
        )

    def forward(self, x: Tensor, input_mask: Tensor | None = None) -> Tensor:
        if input_mask is not None:
            x = x * input_mask
        return super().forward(x.transpose(1, 2)).transpose(1, 2)


class Attention1dPooling(Module):
    def __init__(self, config: EsmConfig) -> None:
        super().__init__()
        self.layer = MaskedConv1d(config.hidden_size, 1, 1)

    def forward(
        self, x: Tensor, input_mask: Tensor | None = None
    ) -> tuple[Tensor, Tensor]:
        batch_size = x.shape[0]
        attn = self.layer(x, input_mask=input_mask)
        attn = attn.view(batch_size, -1)
        if input_mask is not None:
            if input_mask.dim() == 3:
                mask = input_mask.view(batch_size, -1).bool()
            else:
                mask = input_mask.bool()
            attn = attn.masked_fill(~mask, float("-inf"))
        residue_weights = F.softmax(attn, dim=-1)
        pooled = (residue_weights.unsqueeze(-1) * x).sum(dim=1)
        return pooled, residue_weights
        # attn = F.softmax(attn, dim=-1).view(batch_size, -1, 1)
        # return (attn * x).sum(dim=1)


class Attention1dPoolingProjection(Module):
    def __init__(self, config: EsmConfig) -> None:
        super().__init__()
        self.bilinear = Bilinear(config.hidden_size, config.hidden_size, 32)
        self.norm = LayerNorm(32)
        self.tanh = Tanh()
        if config.num_labels is not None:
            self.final = Linear(32, config.num_labels)

    def forward(self, x1: Tensor, x2: Tensor, symmetric: bool = True) -> Tensor:
        if symmetric:
            x = 0.5 * (self.bilinear(x1, x2) + self.bilinear(x2, x1))
        else:
            x = self.bilinear(x1, x2)
        x = self.tanh(self.norm(x))
        return self.final(x)
