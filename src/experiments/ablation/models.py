#!/usr/bin/env python3
"""Parameterized PatchECG encoders, S3 stack, and reference-style Transformer."""

from __future__ import annotations

import importlib.util
import math
import sys
from collections import OrderedDict
from functools import partial
from pathlib import Path
from typing import Dict, List

import torch
import torch.nn as nn

from experiment_config import (
    FOUNDER_CHECKPOINT,
    FOUNDER_SRC,
    LABELS,
    REFERENCE_SRC,
    ExperimentConfig,
)
from runtime_utils import sha256_file


class DropPath(nn.Module):
    def __init__(self, drop_prob: float = 0.0) -> None:
        super().__init__()
        self.drop_prob = drop_prob

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if self.drop_prob == 0.0 or not self.training:
            return x
        keep_prob = 1.0 - self.drop_prob
        shape = (x.shape[0],) + (1,) * (x.ndim - 1)
        random_tensor = keep_prob + torch.rand(
            shape, dtype=x.dtype, device=x.device
        )
        random_tensor.floor_()
        return x.div(keep_prob) * random_tensor


class ReferenceAttention(nn.Module):
    """Exact attention computation and missing-token semantics from my_transformer.py."""

    def __init__(
        self,
        dim: int,
        num_heads: int,
        qkv_bias: bool = True,
        qk_scale: float | None = None,
        attn_drop_ratio: float = 0.0,
        proj_drop_ratio: float = 0.0,
    ) -> None:
        super().__init__()
        if dim % num_heads:
            raise ValueError(f"Embedding dimension {dim} is not divisible by {num_heads}")
        self.num_heads = num_heads
        head_dim = dim // num_heads
        self.scale = qk_scale or head_dim ** -0.5
        self.qkv = nn.Linear(dim, dim * 3, bias=qkv_bias)
        self.attn_drop = nn.Dropout(attn_drop_ratio)
        self.proj = nn.Linear(dim, dim)
        self.proj_drop = nn.Dropout(proj_drop_ratio)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        batch, tokens, dim = x.shape
        qkv = (
            self.qkv(x)
            .reshape(batch, tokens, 3, self.num_heads, dim // self.num_heads)
            .permute(2, 0, 3, 1, 4)
        )
        query, key, value = qkv[0], qkv[1], qkv[2]
        attention = (query @ key.transpose(-2, -1)) * self.scale

        # Retain the supplied reference behavior verbatim for baseline fidelity.
        missing = torch.all(x == 0, dim=2)
        attention_mask = missing.unsqueeze(1).unsqueeze(-1)
        attention = torch.where(
            attention_mask == 0,
            torch.full_like(attention, -1e9),
            attention,
        )
        attention = self.attn_drop(attention.softmax(dim=-1))
        output = (attention @ value).transpose(1, 2).reshape(batch, tokens, dim)
        return self.proj_drop(self.proj(output))


class Mlp(nn.Module):
    def __init__(
        self,
        in_features: int,
        hidden_features: int,
        out_features: int | None = None,
        drop: float = 0.0,
    ) -> None:
        super().__init__()
        out_features = out_features or in_features
        self.fc1 = nn.Linear(in_features, hidden_features)
        self.activation = nn.GELU()
        self.fc2 = nn.Linear(hidden_features, out_features)
        self.dropout = nn.Dropout(drop)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.dropout(self.activation(self.fc1(x)))
        return self.dropout(self.fc2(x))


class ReferenceBlock(nn.Module):
    def __init__(
        self,
        dim: int,
        num_heads: int,
        mlp_ratio: float = 4.0,
        qkv_bias: bool = True,
        drop_ratio: float = 0.0,
        attn_drop_ratio: float = 0.0,
        drop_path_ratio: float = 0.0,
    ) -> None:
        super().__init__()
        norm_layer = partial(nn.LayerNorm, eps=1e-6)
        self.norm1 = norm_layer(dim)
        self.attention = ReferenceAttention(
            dim,
            num_heads=num_heads,
            qkv_bias=qkv_bias,
            attn_drop_ratio=attn_drop_ratio,
            proj_drop_ratio=drop_ratio,
        )
        self.drop_path = (
            DropPath(drop_path_ratio) if drop_path_ratio > 0 else nn.Identity()
        )
        self.norm2 = norm_layer(dim)
        self.mlp = Mlp(dim, int(dim * mlp_ratio), drop=drop_ratio)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x + self.drop_path(self.attention(self.norm1(x)))
        return x + self.drop_path(self.mlp(self.norm2(x)))


class TrackingS3(nn.Module):
    def __init__(self, layers: int, multiplier: int) -> None:
        super().__init__()
        sys.path.insert(0, str(REFERENCE_SRC))
        from S3 import S3

        self.stack = S3(
            num_layers=layers,
            initial_num_segments=4,
            shuffle_vector_dim=1,
            segment_multiplier=multiplier,
        )
        self.last_trace: List[Dict[str, object]] = []

    def trace_for_length(self, token_count: int) -> List[Dict[str, object]]:
        trace: List[Dict[str, object]] = []
        current = token_count
        for index, layer in enumerate(self.stack.S3_layers):
            segments = int(layer.num_segments)
            before = current
            applied = before >= segments
            truncated = before % segments if applied else 0
            if applied:
                current = before - truncated
            trace.append(
                {
                    "layer": index + 1,
                    "segments": segments,
                    "tokens_before": before,
                    "truncated_prefix_tokens": truncated,
                    "tokens_processed": current if applied else 0,
                    "applied": applied,
                }
            )
        return trace

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        self.last_trace = self.trace_for_length(int(x.shape[1]))
        output = self.stack(x)
        if output.shape != x.shape:
            raise RuntimeError(f"S3 changed tensor shape from {x.shape} to {output.shape}")
        return output


class PatchTransformer(nn.Module):
    def __init__(self, config: ExperimentConfig) -> None:
        super().__init__()
        dim = config.embedding_dim
        number_of_patches = config.number_of_patches
        self.dim = dim
        self.number_of_patches = number_of_patches
        self.channel_position = nn.Parameter(torch.zeros(1, 12, 1, dim))
        self.patch_position = nn.Parameter(
            torch.zeros(1, 1, number_of_patches, dim)
        )
        # The supplied model owns this parameter although its forward path does not use it.
        self.pos_embed = nn.Parameter(
            torch.zeros(1, 12 * number_of_patches, dim)
        )
        self.cls_token = nn.Parameter(torch.zeros(1, 1, dim))
        self.s3 = TrackingS3(config.s3_layers, config.s3_multiplier)
        self.positional_dropout = nn.Dropout(0.0)
        self.blocks = nn.Sequential(
            *[
                ReferenceBlock(
                    dim=dim,
                    num_heads=config.attention_heads,
                    mlp_ratio=4.0,
                    qkv_bias=True,
                    drop_ratio=0.0,
                    attn_drop_ratio=0.0,
                    drop_path_ratio=0.0,
                )
                for _ in range(config.transformer_depth)
            ]
        )
        self.norm = nn.LayerNorm(dim, eps=1e-6)
        self.pre_logits = nn.Identity()
        self.head = nn.Linear(dim, len(LABELS))

        nn.init.trunc_normal_(self.pos_embed, std=0.02)
        nn.init.trunc_normal_(self.channel_position, std=0.02)
        nn.init.trunc_normal_(self.patch_position, std=0.02)
        nn.init.trunc_normal_(self.cls_token, std=0.02)

    def forward(self, encoded: torch.Tensor, patch_valid: torch.Tensor) -> torch.Tensor:
        batch, channels, patches, dim = encoded.shape
        expected = (12, self.number_of_patches, self.dim)
        if (channels, patches, dim) != expected:
            raise ValueError(
                f"Expected encoded shape [B,{expected[0]},{expected[1]},{expected[2]}], "
                f"got {tuple(encoded.shape)}"
            )
        if patch_valid.shape != (batch, channels, patches):
            raise ValueError("Patch-valid mask shape does not match encoded patches")

        x = encoded.masked_fill(~patch_valid.unsqueeze(-1), 0.0)
        x = x + self.channel_position + self.patch_position
        x = x * patch_valid.unsqueeze(-1)
        x = x.reshape(batch, channels * patches, dim)
        x = torch.cat((self.cls_token.expand(batch, -1, -1), x), dim=1)
        x = self.s3(x)
        x = self.positional_dropout(x)
        x = self.blocks(x)
        x = self.norm(x)
        return self.head(self.pre_logits(x[:, 0]))


class ProjectionEncoder(nn.Module):
    def __init__(self, patch_size: int, embedding_dim: int) -> None:
        super().__init__()
        self.projection = nn.Linear(patch_size, embedding_dim, bias=True)

    def forward(self, signal: torch.Tensor, point_mask: torch.Tensor) -> torch.Tensor:
        del point_mask
        return self.projection(signal)


def load_founder_class():
    path = FOUNDER_SRC / "net1d.py"
    if not path.is_file():
        raise FileNotFoundError(f"ECGFounder Net1D source is missing: {path}")
    spec = importlib.util.spec_from_file_location("ablation_founder_net1d", path)
    if spec is None or spec.loader is None:
        raise ImportError(f"Cannot import ECGFounder Net1D from {path}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module.Net1D


class FounderEncoder(nn.Module):
    """Frozen ECGFounder backbone, trainable 1024->768 head, optional 768->D adapter."""

    def __init__(self, embedding_dim: int) -> None:
        super().__init__()
        FounderNet1D = load_founder_class()
        self.backbone = FounderNet1D(
            in_channels=1,
            base_filters=64,
            ratio=1.0,
            filter_list=[64, 160, 160, 400, 400, 1024, 1024],
            m_blocks_list=[2, 2, 2, 3, 3, 4, 4],
            kernel_size=16,
            stride=2,
            groups_width=16,
            verbose=False,
            use_bn=False,
            use_do=False,
            n_classes=768,
        )
        if not FOUNDER_CHECKPOINT.is_file():
            raise FileNotFoundError(
                f"ECGFounder checkpoint is missing: {FOUNDER_CHECKPOINT}"
            )
        checkpoint = torch.load(
            FOUNDER_CHECKPOINT, map_location="cpu", weights_only=False
        )
        pretrained = {
            key: value
            for key, value in checkpoint["state_dict"].items()
            if not key.startswith("dense.")
        }
        incompatible = self.backbone.load_state_dict(pretrained, strict=False)
        if set(incompatible.missing_keys) != {"dense.weight", "dense.bias"}:
            raise RuntimeError(
                f"Unexpected ECGFounder missing keys: {incompatible.missing_keys}"
            )
        if incompatible.unexpected_keys:
            raise RuntimeError(
                f"Unexpected ECGFounder keys: {incompatible.unexpected_keys}"
            )
        self.backbone.dense = nn.Linear(self.backbone.dense.in_features, 768)
        for parameter in self.backbone.parameters():
            parameter.requires_grad = False
        for parameter in self.backbone.dense.parameters():
            parameter.requires_grad = True
        self.adapter = (
            nn.Identity() if embedding_dim == 768 else nn.Linear(768, embedding_dim)
        )
        self.pretrained_sha256 = sha256_file(FOUNDER_CHECKPOINT)

    def forward(self, signal: torch.Tensor, point_mask: torch.Tensor) -> torch.Tensor:
        del point_mask
        shape = signal.shape
        flat = signal.reshape(-1, 1, shape[-1])
        output = self.adapter(self.backbone(flat))
        return output.reshape(shape[0], shape[1], shape[2], -1)


class Net1DEncoder(nn.Module):
    def __init__(self, embedding_dim: int) -> None:
        super().__init__()
        reference = str(REFERENCE_SRC)
        if reference not in sys.path:
            sys.path.insert(0, reference)
        from code_v5_eval import Net1D

        self.network = Net1D(
            in_channels=2,
            base_filters=16,
            ratio=1.0,
            filter_list=[16, 32, 32, 40, 40, 64, 64],
            m_blocks_list=[2, 2, 2, 2, 2, 2, 2],
            kernel_size=16,
            stride=2,
            groups_width=16,
            verbose=False,
            n_classes=embedding_dim,
        )

    def forward(self, signal: torch.Tensor, point_mask: torch.Tensor) -> torch.Tensor:
        shape = signal.shape
        flat_signal = signal.reshape(-1, shape[-1])
        flat_mask = point_mask.reshape(-1, shape[-1])
        inputs = torch.stack((flat_signal, flat_mask), dim=1)
        output = self.network(inputs)
        return output.reshape(shape[0], shape[1], shape[2], -1)


class PatchECGModel(nn.Module):
    def __init__(self, config: ExperimentConfig) -> None:
        super().__init__()
        self.config = config
        if config.encoder == "Projection":
            self.encoder = ProjectionEncoder(
                config.patch_size, config.embedding_dim
            )
        elif config.encoder == "Net1D":
            self.encoder = Net1DEncoder(config.embedding_dim)
        elif config.encoder == "ECGFounder":
            self.encoder = FounderEncoder(config.embedding_dim)
        else:
            raise ValueError(f"Unsupported encoder: {config.encoder}")
        self.classifier = PatchTransformer(config)

    def forward(
        self,
        patches: torch.Tensor,
        structural_mask: torch.Tensor,
        training_mask_semantics: bool | None = None,
    ) -> torch.Tensor:
        if training_mask_semantics is None:
            training_mask_semantics = self.training
        finite = torch.isfinite(patches)
        structural_mask = structural_mask.bool()
        observed = finite & structural_mask
        missing_inside_signal = (~finite) & structural_mask
        structural_points = structural_mask.any(dim=-1)
        if training_mask_semantics:
            patch_valid = structural_points & (~missing_inside_signal.any(dim=-1))
        else:
            patch_valid = observed.any(dim=-1)
        signal = torch.nan_to_num(patches, nan=0.0)
        point_mask = observed.to(dtype=signal.dtype)
        encoded = self.encoder(signal, point_mask)
        encoded = encoded.masked_fill(~patch_valid.unsqueeze(-1), 0.0)
        return self.classifier(encoded, patch_valid)

    def trainable_state_dict(self) -> OrderedDict[str, torch.Tensor]:
        """Return all trainable parameters and persistent model buffers.

        BatchNorm running statistics are buffers rather than parameters. They
        must travel with a validation-selected checkpoint; otherwise restoring
        best-epoch parameters with last-epoch statistics does not reproduce the
        selected model and can produce non-finite predictions. Frozen
        ECGFounder parameters remain excluded.
        """
        trainable_names = {
            name for name, parameter in self.named_parameters() if parameter.requires_grad
        }
        buffer_names = {name for name, _ in self.named_buffers()}
        state = self.state_dict()
        return OrderedDict(
            (name, tensor.detach().cpu())
            for name, tensor in state.items()
            if name in trainable_names or name in buffer_names
        )

    def load_trainable_state_dict(
        self, state: Dict[str, torch.Tensor]
    ) -> None:
        incompatible = self.load_state_dict(state, strict=False)
        if incompatible.unexpected_keys:
            raise RuntimeError(
                f"Unexpected checkpoint keys: {incompatible.unexpected_keys}"
            )
        required = {
            name for name, parameter in self.named_parameters() if parameter.requires_grad
        }
        required.update(name for name, _ in self.named_buffers())
        missing_required = sorted(required.intersection(incompatible.missing_keys))
        if missing_required:
            raise RuntimeError(
                "Checkpoint lacks trainable parameters or persistent buffers: "
                f"{missing_required}"
            )

    def model_metadata(self) -> Dict[str, object]:
        total = sum(parameter.numel() for parameter in self.parameters())
        trainable = sum(
            parameter.numel()
            for parameter in self.parameters()
            if parameter.requires_grad
        )
        token_count = 1 + 12 * self.config.number_of_patches
        metadata: Dict[str, object] = {
            "total_parameters": int(total),
            "trainable_parameters": int(trainable),
            "sequence_tokens_including_cls": token_count,
            "requested_s3_segments": self.config.requested_segments,
            "actual_s3_trace": self.classifier.s3.trace_for_length(token_count),
        }
        if isinstance(self.encoder, FounderEncoder):
            metadata.update(
                {
                    "ecgfounder_checkpoint": str(FOUNDER_CHECKPOINT),
                    "ecgfounder_checkpoint_sha256": self.encoder.pretrained_sha256,
                    "ecgfounder_backbone_frozen": True,
                    "ecgfounder_768_to_d_adapter": self.config.embedding_dim != 768,
                }
            )
        return metadata
