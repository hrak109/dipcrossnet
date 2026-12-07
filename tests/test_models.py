import unittest
import torch

from src.models.dipcrossnet import DipCrossNet, DipCrossNetLite
from src.models.loss import FocalLoss


class TestModels(unittest.TestCase):
    def test_dipcrossnet_forward_shapes(self):
        model = DipCrossNet(stock_dim=23, macro_dim=14, d_model=32, num_heads=4, num_gru_layers=2, num_lstm_layers=2, num_cross_layers=2, deep_heads=True)
        logits, attn = model(torch.randn(4, 60, 23), torch.randn(4, 60, 14), return_attn=True)
        self.assertEqual(logits.shape, (4, 1))
        self.assertIsNotNone(attn)
        self.assertEqual(attn.shape, (4, 60, 60))

    def test_dipcrossnet_lite_forward_shapes(self):
        model = DipCrossNetLite(stock_dim=23, macro_dim=14, d_model=48, num_heads=4)
        logits, attn = model(torch.randn(4, 60, 23), torch.randn(4, 60, 14), return_attn=True)
        self.assertEqual(logits.shape, (4, 1))
        self.assertIsNotNone(attn)
        self.assertEqual(attn.shape, (4, 60, 60))

    def test_focal_loss_outputs_finite_scalar(self):
        loss = FocalLoss(alpha=0.65, gamma=2.5)(torch.randn(8, 1), torch.randint(0, 2, (8, 1)).float())
        self.assertTrue(torch.isfinite(loss))
        self.assertEqual(loss.ndim, 0)

    def test_models_use_layernorm_and_support_batch_size_one_in_train_mode(self):
        for model in (DipCrossNet(stock_dim=23, macro_dim=14, d_model=32, num_heads=4), DipCrossNetLite(stock_dim=23, macro_dim=14, d_model=32, num_heads=4)):
            self.assertFalse(any(isinstance(m, torch.nn.BatchNorm1d) for m in model.modules()))
            self.assertTrue(any(isinstance(m, torch.nn.LayerNorm) for m in model.modules()))
            model.train()
            logits, _ = model(torch.randn(1, 60, 23), torch.randn(1, 60, 14))
            self.assertEqual(logits.shape, (1, 1))
