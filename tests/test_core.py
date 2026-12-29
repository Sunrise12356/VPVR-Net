import unittest
import numpy as np
import torch
from tce_vasr.losses import MaskedDiceBCELoss, VesselPriorPyramidLoss
from tce_vasr.models import MODEL_VARIANTS, build_model
from tce_vasr.models.modules import VesselSemanticVASRBlock
from tce_vasr.statistics import holm_adjust, paired_bootstrap_mean_ci


class PaperCoreTests(unittest.TestCase):
    def test_only_nine_paper_variants(self):
        self.assertEqual(len(MODEL_VARIANTS), 9)
        with self.assertRaises(ValueError):
            build_model({"model": {"variant": "unpublished_trial"}})

    def test_unobserved_class_does_not_change_loss(self):
        torch.manual_seed(2026)
        logits = torch.randn(1, 3, 4, 4, 4, requires_grad=True)
        target = (torch.rand_like(logits) > 0.5).float()
        mask = torch.tensor([[0.0, 1.0, 1.0]])
        criterion = MaskedDiceBCELoss(class_loss_weights=[1, 1, 1.5])
        a = criterion(logits, target, mask)
        target[:, 0] = 1 - target[:, 0]
        b = criterion(logits, target, mask)
        self.assertTrue(torch.equal(a, b))
        b.backward()
        self.assertEqual(logits.grad[:, 0].abs().sum().item(), 0)

    def test_no_visible_class_is_finite_zero(self):
        x = torch.randn(1, 3, 3, 3, 3)
        value = MaskedDiceBCELoss()(x, torch.zeros_like(x), torch.zeros(1, 3))
        self.assertEqual(value.item(), 0)

    def test_zero_initialized_semantic_scale(self):
        block = VesselSemanticVASRBlock(4, 8).eval()
        e = torch.randn(1, 4, 8, 8, 8)
        d = torch.randn(1, 8, 4, 4, 4)
        a = block(e, d, torch.zeros(1, 1, 4, 4, 4))
        b = block(e, d, torch.ones(1, 1, 4, 4, 4))
        self.assertTrue(torch.equal(a, b))
        self.assertEqual(block.residual_scale.item(), 0)

    def test_statistical_helpers(self):
        self.assertTrue(np.allclose(holm_adjust([0.01, 0.04, 0.03]), [0.03, 0.06, 0.06]))
        x = np.array([0.1, 0.2, 0.3])
        self.assertEqual(
            paired_bootstrap_mean_ci(x, 1000, 2026), paired_bootstrap_mean_ci(x, 1000, 2026)
        )


if __name__ == "__main__":
    unittest.main()
