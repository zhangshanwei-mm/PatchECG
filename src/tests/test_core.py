"""Small CPU checks with no real data, checkpoints or output files."""
from pathlib import Path
import sys
import unittest

import numpy as np
import torch

SRC = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(SRC / p) for p in (
    "training", "models", "experiments/explainability", "experiments/missingness",
    "experiments/ablation", "statistics/ptbxl"
)]
from experiment_config import canonical_configs
from train_patchencoder import build_models, forward_logits, normalize_and_patch, FOLD_PAIRS
from new_utils import add_mask, gen_true_ecg_layout
from overlap import compare
from bootstrap import cluster_weights, contrast, holm
from predict import layouts


class PatchECGChecks(unittest.TestCase):
    def test_layouts(self):
        signals = np.ones((1000, 12), dtype=np.float32)
        for i, expected in enumerate(layouts()):
            actual = gen_true_ecg_layout(signals, layout=i)
            np.testing.assert_array_equal(np.isfinite(actual), expected)
        self.assertTrue(np.all(signals == 1))

    def test_masks(self):
        np.random.seed(13)
        signal = np.random.randn(12, 1000).astype("float32")
        patches = normalize_and_patch(add_mask(signal))
        self.assertEqual(patches.shape, (12, 15, 64))
        for lead in signal:
            indices = np.flatnonzero(np.isnan(lead))
            self.assertIn(len(indices), range(0, 801, 100))
            self.assertTrue(np.all(np.diff(indices) == 1))

    def test_study_design(self):
        self.assertEqual(len(canonical_configs()), 60)
        for split in range(1, 6):
            self.assertEqual(FOLD_PAIRS[split], (2 * split, 2 * split - 1))

    def test_patient_weights(self):
        ids = np.array([1, 1, 2, 3, 4, 4])
        labels = np.array([[1], [1], [1], [0], [0], [0]], dtype=np.uint8)
        weights = cluster_weights(1, ids, labels, 2000)
        np.testing.assert_array_equal(weights[0], np.ones(len(ids)))
        np.testing.assert_array_equal(weights[:, 0], weights[:, 1])
        np.testing.assert_array_equal(weights[:, 4], weights[:, 5])
        self.assertTrue(np.all(weights[:, 0] + weights[:, 2] == 2))
        self.assertTrue(np.all(weights[:, 3] + weights[:, 4] == 2))

    def test_paired_contrast(self):
        a = np.full(2001, .9)
        equal = contrast(1, "ref", "same", a, a)
        lower = contrast(1, "ref", "lower", a, np.full(2001, .8))
        holm([equal, lower])
        self.assertEqual(equal["p_raw"], 1)
        self.assertEqual(lower["p_raw"], 1 / 2001)
        self.assertEqual(lower["p_holm"], 2 / 2001)
        self.assertAlmostEqual(lower["ci95_low"], .1)
        self.assertAlmostEqual(lower["ci95_high"], .1)

    def test_projection(self):
        torch.manual_seed(7)
        encoder, classifier, _, _ = build_models("projection", torch.device("cpu"))
        patches = torch.randn(2, 12, 15, 64)
        patches[:, 1, :2, :] = torch.nan
        patches[:, 1, 2, :25] = torch.nan
        with torch.no_grad():
            logits = forward_logits(patches, encoder.eval(), classifier.eval(), "projection", False)
        self.assertEqual(tuple(logits.shape), (2, 23))
        self.assertTrue(torch.isfinite(logits).all().item())

    def test_overlap(self):
        self.assertEqual(compare([1, 2, 3], [2, 3]), (50, 100 / 3))
        with self.assertRaises(ValueError):
            compare([1], [])


if __name__ == "__main__":
    torch.set_num_threads(2)
    unittest.main()
