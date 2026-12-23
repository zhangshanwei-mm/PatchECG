"""Core correctness tests for the BRITS ECG implementation."""

import sys
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from constants import LABELS
from data import calculate_deltas, generate_ecg_layout
from metrics import (
    binary_metrics,
    find_balanced_accuracy_thresholds,
    multilabel_metrics,
)
from model import ECGMultiLabelBRITS


def test_layout_observation_counts():
    signal = np.arange(1000 * 12, dtype=np.float32).reshape(1000, 12)
    expected = {0: 3000, 1: 3750, 2: 4500, 3: 6000, 4: 6500, 5: 12000}
    for layout, expected_observed in expected.items():
        output = generate_ecg_layout(signal, layout)
        assert int(np.isfinite(output).sum()) == expected_observed
        assert np.array_equal(signal, np.arange(1000 * 12).reshape(1000, 12))


def test_deltas_match_pypots_definition():
    from pypots.data.utils import _parse_delta_torch

    rng = np.random.default_rng(123)
    mask = rng.integers(0, 2, size=(31, 7), dtype=np.int8).astype(bool)
    expected = _parse_delta_torch(torch.from_numpy(mask.astype(np.float32))).numpy()
    actual = calculate_deltas(mask)
    np.testing.assert_array_equal(actual, expected)


def test_brits_multilabel_forward_and_loss():
    torch.manual_seed(1)
    batch, steps, features, outputs = 3, 8, 4, 2
    values = torch.randn(batch, steps, features)
    mask = (torch.rand(batch, steps, features) > 0.3).float()
    values = values * mask

    def batched_deltas(mask_tensor):
        return torch.stack(
            [
                torch.from_numpy(calculate_deltas(item.numpy().astype(bool)))
                for item in mask_tensor
            ]
        )

    inputs = {
        "forward": {
            "X": values,
            "missing_mask": mask,
            "deltas": batched_deltas(mask),
        },
        "backward": {
            "X": torch.flip(values, dims=[1]),
            "missing_mask": torch.flip(mask, dims=[1]),
            "deltas": batched_deltas(torch.flip(mask, dims=[1])),
        },
    }
    targets = torch.tensor([[1, 0], [0, 1], [1, 1]], dtype=torch.float32)
    model = ECGMultiLabelBRITS(
        n_steps=steps,
        n_features=features,
        n_outputs=outputs,
        rnn_hidden_size=5,
        reconstruction_weight=0.1,
        pos_weight=torch.ones(outputs),
    )
    result = model(inputs, targets)
    assert result["probabilities"].shape == (batch, outputs)
    assert torch.isfinite(result["loss"])
    assert torch.all((result["probabilities"] >= 0) & (result["probabilities"] <= 1))


def test_metrics_use_probabilities_and_thresholds():
    y_true = np.array([[0, 1], [0, 0], [1, 1], [1, 0]], dtype=np.uint8)
    y_score = np.array(
        [[0.1, 0.9], [0.2, 0.2], [0.8, 0.8], [0.9, 0.1]],
        dtype=np.float32,
    )
    thresholds = find_balanced_accuracy_thresholds(y_true, y_score)
    metrics = multilabel_metrics(
        y_true,
        y_score,
        thresholds,
        LABELS[:2],
    )
    assert metrics["macro_auroc"] == 1.0
    assert metrics["macro_f1"] == 1.0
    af = binary_metrics(y_true[:, 0], y_score[:, 0], float(thresholds[0]))
    assert af["auroc"] == 1.0
    assert af["auprc"] == 1.0


if __name__ == "__main__":
    tests = [
        test_layout_observation_counts,
        test_deltas_match_pypots_definition,
        test_brits_multilabel_forward_and_loss,
        test_metrics_use_probabilities_and_thresholds,
    ]
    for test in tests:
        test()
        print(f"PASS {test.__name__}")
    print(f"PASS_ALL count={len(tests)}")
