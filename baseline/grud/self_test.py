#!/usr/bin/env python3
"""Fast deterministic checks that do not create any files."""

from __future__ import annotations

import numpy as np
import torch

from data_utils import layout_observation_masks, normalize_observed
from model import GRUDClassifier, prepare_grud_inputs


def main() -> None:
    masks = layout_observation_masks()
    observed_counts = masks.sum(axis=(1, 2)).tolist()
    assert observed_counts == [3000, 3750, 4500, 6000, 6500, 12000], observed_counts

    example = torch.tensor(
        [[[float("nan")], [2.0], [float("nan")], [float("nan")], [5.0]]]
    )
    _x, mask, deltas, locf = prepare_grud_inputs(example)
    np.testing.assert_allclose(mask.squeeze().numpy(), [0, 1, 0, 0, 1])
    np.testing.assert_allclose(deltas.squeeze().numpy(), [0, 1, 1, 2, 3])
    np.testing.assert_allclose(locf.squeeze().numpy(), [2, 2, 2, 2, 5])

    normalized = normalize_observed(
        torch.tensor([[[1.0, float("nan")], [3.0, 5.0]]])
    )
    assert torch.isnan(normalized[0, 0, 1])
    observed = normalized[torch.isfinite(normalized)]
    assert abs(float(observed.mean())) < 1e-6

    model = GRUDClassifier(
        n_steps=5,
        n_features=1,
        hidden_size=4,
        n_outputs=2,
        dropout=0.0,
    )
    logits = model(example)
    assert logits.shape == (1, 2)
    assert torch.isfinite(logits).all()
    print("SELF_TEST_OK")


if __name__ == "__main__":
    main()

