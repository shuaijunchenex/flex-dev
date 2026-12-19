import math
import unittest

import torch

# Init startup path, change current path to test py file folder
#-----------------------------------------------------------------
import os
from startup_init import startup_init_path
startup_init_path(os.path.dirname(os.path.abspath(__file__)))
#-----------------------------------------------------------------

from flex.sfl.compression import CutCompressionFunction, CutCompressorFactory


def _compressor(**config):
    return CutCompressorFactory.create_compressor(CutCompressorFactory.create_args({"cut_compression": config}))


def _through_cut(compressor, x, labels=None, weight=None):
    """Forward through the cut, backward a fixed linear loss; return (input grad, payload)."""
    x = x.clone().requires_grad_(True)
    out, payload = CutCompressionFunction.cut(x, compressor, labels)
    weight = torch.ones_like(out) if weight is None else weight
    (out * weight).sum().backward()
    return x.grad, payload, out


class TestCutCompressors(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(0)
        self.x = torch.randn(4, 8, 5, 5)
        self.w = torch.randn(4, 8, 5, 5)

    def test_dense_fp32_is_the_identity(self):
        grad, payload, out = _through_cut(_compressor(method="none", value_dtype="fp32"), self.x, weight=self.w)
        self.assertTrue(torch.equal(out, self.x))
        self.assertTrue(torch.equal(grad, self.w))
        self.assertEqual(payload.up_bytes.tolist(), [200 * 4] * 4)
        self.assertEqual(payload.down_bytes.tolist(), [200 * 4] * 4)
        bf16 = _through_cut(_compressor(method="none"), self.x)[1]
        self.assertEqual(bf16.up_bytes.tolist(), [400] * 4)

    def test_quantization_error_and_bytes(self):
        for bits in (8, 4, 2):
            grad, payload, out = _through_cut(_compressor(method="quant", bits=bits), self.x, weight=self.w)
            span = self.x.amax((0, 2, 3)) - self.x.amin((0, 2, 3))
            step = (span / (2 ** bits - 1)).view(1, -1, 1, 1)
            self.assertTrue(bool(((out - self.x).abs() <= step / 2 + 1e-5).all()))
            self.assertTrue(all(b <= math.ceil(200 * bits / 8) for b in payload.up_bytes))
            self.assertEqual(payload.up_meta, 4 * 8)
            self.assertEqual(payload.down_meta, 4 * 8)
            self.assertEqual(len(payload.down_bytes), 4)

    def test_rand_topk_keeps_k_and_masks_the_gradient(self):
        compressor = _compressor(method="rand_topk", ratio=0.1, value_bits=16)
        grad, payload, out = _through_cut(compressor, self.x, weight=self.w)
        kept = payload.mask.reshape(4, -1).sum(1)
        self.assertEqual(kept.tolist(), [20] * 4)
        self.assertTrue(bool((grad[~payload.mask] == 0).all()))
        self.assertTrue(bool((out[~payload.mask] == 0).all()))
        index = min(math.ceil(200 / 8), math.ceil(20 * 8 / 8))
        self.assertEqual(payload.up_bytes.tolist(), [20 * 2 + index] * 4)
        self.assertEqual(payload.down_bytes.tolist(), [20 * 2] * 4)

    def test_rand_topk_without_exploration_is_plain_topk(self):
        compressor = _compressor(method="rand_topk", ratio=0.2, explore=0.0, value_bits=16)
        _, payload, _ = _through_cut(compressor, self.x)
        flat = self.x.reshape(4, -1).abs()
        top = torch.zeros_like(flat, dtype=torch.bool).scatter_(1, flat.topk(40, dim=1).indices, True)
        self.assertTrue(torch.equal(payload.mask.reshape(4, -1), top))

    def test_channel_calibrates_then_selects_and_charges_masks(self):
        compressor = _compressor(method="channel", ratio=0.25, calibration_every=2, calibration_fraction=0.5)
        labels = torch.tensor([0, 1, 0, 1])
        compressor.begin_batch(1, 0, 4, "client.1")
        _, first, _ = _through_cut(compressor, self.x, labels, self.w)
        self.assertTrue(first.calibration)
        self.assertEqual(first.up_bytes.tolist(), [400] * 4)
        compressor.observe(first, labels)
        self.assertIsNotNone(compressor.importance)

        compressor.begin_batch(1, 2, 4, "client.1")
        _, second, out = _through_cut(compressor, self.x, labels, self.w)
        self.assertFalse(second.calibration)
        self.assertEqual(second.mask_down, 1)
        kept = second.mask[0, :, 0, 0]
        self.assertEqual(int(kept.sum()), 2)
        self.assertTrue(bool((out[:, ~kept] == 0).all()))
        self.assertEqual(second.up_meta, 4 * 2)

        compressor.begin_batch(1, 3, 4, "client.1")
        self.assertEqual(_through_cut(compressor, self.x, labels, self.w)[1].mask_down, 0)
        compressor.begin_batch(1, 3, 4, "client.2")
        self.assertEqual(_through_cut(compressor, self.x, labels, self.w)[1].mask_down, 1)

    def test_dropped_channel_can_reenter_after_calibration(self):
        compressor = _compressor(method="channel", ratio=0.125, calibration_every=1, calibration_fraction=1.0)
        labels = torch.zeros(4, dtype=torch.long)
        compressor.begin_batch(1, 0, 1, "c")
        payload = _through_cut(compressor, self.x, labels, self.w)[1]
        compressor.observe(payload, labels)
        before = compressor.kept_channels.tolist()
        dropped = next(c for c in range(8) if c not in before)
        boosted_x, boosted_w = self.x.clone(), self.w.clone()
        boosted_x[:, dropped] = 50.0
        boosted_w[:, dropped] = 50.0
        compressor.begin_batch(2, 0, 1, "c")
        payload = _through_cut(compressor, boosted_x, labels, boosted_w)[1]
        self.assertTrue(payload.calibration)
        compressor.observe(payload, labels)
        self.assertEqual(compressor.kept_channels.tolist(), [dropped])

    def test_without_grad_only_the_uplink_is_charged(self):
        out, payload = CutCompressionFunction.cut(self.x, _compressor(method="quant", bits=4))
        self.assertEqual(out.shape, self.x.shape)
        self.assertIsNone(payload.down_bytes)

    def test_unknown_method_rejected(self):
        with self.assertRaises(ValueError):
            _compressor(method="magic")
        with self.assertRaises(ValueError):
            _compressor(method="rand_topk", ratio=0.0)


if __name__ == "__main__":
    unittest.main()
