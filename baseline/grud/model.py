#!/usr/bin/env python3
"""GRU-D classifier heads built on the PyPOTS 1.5 GRU-D backbone."""

from __future__ import annotations

from typing import Tuple

import torch
import torch.nn as nn
import torch.nn.functional as functional
from pypots.nn.modules.grud import BackboneGRUD


def prepare_grud_inputs(
    X_with_nan: torch.Tensor,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Vectorized equivalent of PyPOTS LOCF and time-gap preprocessing.

    Returns zero-filled observations, observation masks, deltas, and LOCF values.
    Initial missing runs use next-observation-carried-backward, matching PyPOTS'
    default GRU-D dataset behavior. Entirely missing features fall back to zero.
    """
    if X_with_nan.ndim != 3:
        raise ValueError(
            f"GRU-D expects [batch, time, features], got {X_with_nan.shape}"
        )
    batch, n_steps, n_features = X_with_nan.shape
    missing_mask_bool = torch.isfinite(X_with_nan)
    missing_mask = missing_mask_bool.to(dtype=X_with_nan.dtype)
    X = torch.nan_to_num(X_with_nan, nan=0.0, posinf=0.0, neginf=0.0)

    time_indices = torch.arange(
        n_steps, device=X.device, dtype=torch.long
    ).view(1, n_steps, 1)
    time_indices = time_indices.expand(batch, n_steps, n_features)

    # Last observation carried forward.
    last_indices = torch.where(
        missing_mask_bool, time_indices, torch.zeros_like(time_indices)
    ).cummax(dim=1).values
    X_filled_locf = X.gather(dim=1, index=last_indices)

    # PyPOTS uses backward filling for a missing sequence prefix.
    first_indices = torch.where(
        missing_mask_bool,
        time_indices,
        torch.full_like(time_indices, n_steps),
    ).amin(dim=1, keepdim=True)
    first_indices = first_indices.clamp_max(n_steps - 1)
    first_values = X.gather(dim=1, index=first_indices)
    has_previous_observation = missing_mask_bool.cumsum(dim=1) > 0
    X_filled_locf = torch.where(
        has_previous_observation,
        X_filled_locf,
        first_values.expand_as(X_filled_locf),
    )

    # delta[t] = 1 + (1 - mask[t-1]) * delta[t-1], delta[0] = 0.
    last_observed = torch.where(
        missing_mask_bool,
        time_indices,
        torch.full_like(time_indices, -1),
    ).cummax(dim=1).values
    deltas = torch.zeros_like(X)
    if n_steps > 1:
        previous_last_observed = last_observed[:, :-1, :]
        current_times = torch.arange(
            1, n_steps, device=X.device, dtype=torch.long
        ).view(1, n_steps - 1, 1)
        current_times = current_times.expand(batch, n_steps - 1, n_features)
        gap = torch.where(
            previous_last_observed >= 0,
            current_times - previous_last_observed,
            current_times,
        )
        deltas[:, 1:, :] = gap.to(dtype=X.dtype)

    return X, missing_mask, deltas, X_filled_locf


class GRUDClassifier(nn.Module):
    """GRU-D backbone plus a sigmoid-compatible classification head."""

    def __init__(
        self,
        n_steps: int,
        n_features: int,
        hidden_size: int,
        n_outputs: int,
        dropout: float = 0.1,
    ) -> None:
        super().__init__()
        self.n_steps = int(n_steps)
        self.n_features = int(n_features)
        self.hidden_size = int(hidden_size)
        self.n_outputs = int(n_outputs)
        self.backbone = BackboneGRUD(
            n_steps=self.n_steps,
            n_features=self.n_features,
            rnn_hidden_size=self.hidden_size,
        )
        self.dropout = nn.Dropout(float(dropout))
        self.classifier = nn.Linear(self.hidden_size, self.n_outputs)
        self.register_buffer(
            "empirical_mean", torch.zeros(self.n_features, dtype=torch.float32)
        )

    def set_empirical_mean(self, value: torch.Tensor) -> None:
        value = torch.as_tensor(
            value, dtype=self.empirical_mean.dtype, device=self.empirical_mean.device
        )
        if value.shape != self.empirical_mean.shape:
            raise ValueError(
                f"Expected empirical mean {tuple(self.empirical_mean.shape)}, "
                f"got {tuple(value.shape)}"
            )
        self.empirical_mean.copy_(value)

    def forward(self, X_with_nan: torch.Tensor) -> torch.Tensor:
        if X_with_nan.shape[1:] != (self.n_steps, self.n_features):
            raise ValueError(
                f"Expected [batch, {self.n_steps}, {self.n_features}], "
                f"got {tuple(X_with_nan.shape)}"
            )
        X, missing_mask, deltas, X_filled_locf = prepare_grud_inputs(X_with_nan)
        _representations, hidden_state = self.backbone(
            X,
            missing_mask,
            deltas,
            self.empirical_mean,
            X_filled_locf,
        )
        return self.classifier(self.dropout(hidden_state))


class MultiLabelFocalLoss(nn.Module):
    """Focal BCE used by the supplied PatchECG subclass training code."""

    def __init__(self, alpha: float = 1.0, gamma: float = 2.0) -> None:
        super().__init__()
        self.alpha = float(alpha)
        self.gamma = float(gamma)

    def forward(self, logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        elementwise_bce = functional.binary_cross_entropy_with_logits(
            logits, targets, reduction="none"
        )
        probability_correct = torch.exp(-elementwise_bce)
        focal = (
            self.alpha
            * (1.0 - probability_correct).pow(self.gamma)
            * elementwise_bce
        )
        return focal.mean()
