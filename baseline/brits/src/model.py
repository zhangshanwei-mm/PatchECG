"""Task-adapted BRITS model built on the PyPOTS BRITS backbone.

PyPOTS reference:
https://github.com/WenjieDu/PyPOTS/tree/main/pypots/classification/brits

The upstream classifier uses softmax and cross entropy. This wrapper keeps the
PyPOTS bidirectional RITS/BRITS backbone unchanged and replaces only the task
head and classification criterion for multilabel ECG classification.
"""

from __future__ import annotations

from typing import Dict, Optional

import torch
import torch.nn as nn
import torch.nn.functional as F
from pypots.nn.modules.brits import BackboneBRITS


class ECGMultiLabelBRITS(nn.Module):
    """PyPOTS BRITS backbone with sigmoid-compatible classification heads."""

    def __init__(
        self,
        n_steps: int,
        n_features: int,
        n_outputs: int,
        rnn_hidden_size: int,
        classification_weight: float = 1.0,
        reconstruction_weight: float = 0.1,
        pos_weight: Optional[torch.Tensor] = None,
    ) -> None:
        super().__init__()
        self.n_steps = int(n_steps)
        self.n_features = int(n_features)
        self.n_outputs = int(n_outputs)
        self.rnn_hidden_size = int(rnn_hidden_size)
        self.classification_weight = float(classification_weight)
        self.reconstruction_weight = float(reconstruction_weight)

        self.backbone = BackboneBRITS(
            n_steps=self.n_steps,
            n_features=self.n_features,
            rnn_hidden_size=self.rnn_hidden_size,
        )
        self.forward_classifier = nn.Linear(self.rnn_hidden_size, self.n_outputs)
        self.backward_classifier = nn.Linear(self.rnn_hidden_size, self.n_outputs)
        if pos_weight is None:
            pos_weight = torch.ones(self.n_outputs, dtype=torch.float32)
        self.register_buffer("pos_weight", pos_weight.to(dtype=torch.float32))

    def forward(
        self,
        inputs: Dict[str, Dict[str, torch.Tensor]],
        targets: Optional[torch.Tensor] = None,
    ) -> Dict[str, torch.Tensor]:
        (
            imputed_data,
            forward_reconstruction,
            backward_reconstruction,
            forward_hidden,
            backward_hidden,
            consistency_loss,
            reconstruction_loss,
        ) = self.backbone(inputs)

        forward_logits = self.forward_classifier(forward_hidden)
        backward_logits = self.backward_classifier(backward_hidden)
        probabilities = (
            torch.sigmoid(forward_logits) + torch.sigmoid(backward_logits)
        ) / 2.0

        result = {
            "probabilities": probabilities,
            "forward_logits": forward_logits,
            "backward_logits": backward_logits,
            "imputation": imputed_data,
            "forward_reconstruction": forward_reconstruction,
            "backward_reconstruction": backward_reconstruction,
            "consistency_loss": consistency_loss,
            "reconstruction_loss": reconstruction_loss,
        }
        if targets is not None:
            targets = targets.to(dtype=forward_logits.dtype)
            forward_classification_loss = F.binary_cross_entropy_with_logits(
                forward_logits,
                targets,
                pos_weight=self.pos_weight,
            )
            backward_classification_loss = F.binary_cross_entropy_with_logits(
                backward_logits,
                targets,
                pos_weight=self.pos_weight,
            )
            classification_loss = (
                forward_classification_loss + backward_classification_loss
            ) / 2.0
            loss = (
                consistency_loss
                + self.reconstruction_weight * reconstruction_loss
                + self.classification_weight * classification_loss
            )
            result.update(
                {
                    "loss": loss,
                    "classification_loss": classification_loss,
                }
            )
        return result


def build_model(config: dict, pos_weight: Optional[torch.Tensor] = None) -> ECGMultiLabelBRITS:
    """Construct a model from a saved training configuration."""
    return ECGMultiLabelBRITS(
        n_steps=int(config["n_steps"]),
        n_features=int(config["n_features"]),
        n_outputs=int(config["n_outputs"]),
        rnn_hidden_size=int(config["rnn_hidden_size"]),
        classification_weight=float(config["classification_weight"]),
        reconstruction_weight=float(config["reconstruction_weight"]),
        pos_weight=pos_weight,
    )
