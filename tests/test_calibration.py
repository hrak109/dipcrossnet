import unittest
import numpy as np
from sklearn.metrics import brier_score_loss

from src.training.calibration import apply_platt_scaler, fit_platt_scaler, probs_to_logits


class TestCalibration(unittest.TestCase):
    def test_platt_calibration_improves_compressed_probabilities(self):
        rng = np.random.default_rng(7)
        true_logits = rng.normal(0.0, 2.0, size=400)
        targets = rng.binomial(1, 1.0 / (1.0 + np.exp(-true_logits)))
        compressed_logits = true_logits * 0.25 + 0.4
        raw_probs = 1.0 / (1.0 + np.exp(-compressed_logits))

        scaler = fit_platt_scaler(compressed_logits[:200], targets[:200])
        self.assertIsNotNone(scaler)
        cal_probs = apply_platt_scaler(scaler, compressed_logits[200:])
        self.assertTrue(np.all((cal_probs >= 0.0) & (cal_probs <= 1.0)))
        self.assertLess(brier_score_loss(targets[200:], cal_probs), brier_score_loss(targets[200:], raw_probs[200:]))

    def test_platt_scaler_single_class_fallback_and_probs_to_logits(self):
        logits = np.array([-1.0, 0.0, 1.0])
        scaler = fit_platt_scaler(logits, np.ones(3))
        self.assertIsNone(scaler)
        fallback_probs = apply_platt_scaler(scaler, logits)
        np.testing.assert_allclose(fallback_probs, 1.0 / (1.0 + np.exp(-logits)), atol=1e-6)
        np.testing.assert_allclose(probs_to_logits(fallback_probs), logits, atol=1e-5)
