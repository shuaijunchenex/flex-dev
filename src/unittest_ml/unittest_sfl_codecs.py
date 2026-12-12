import unittest

import numpy as np
import torch

# Init startup path, change current path to test py file folder
#-----------------------------------------------------------------
import os
from startup_init import startup_init_path
startup_init_path(os.path.dirname(os.path.abspath(__file__)))
#-----------------------------------------------------------------

from flex.ml_utils.communication.codec import BitPacker, FeatureCodec, ImageCodec


def _pixels(seed, size=224):
    rng = np.random.default_rng(seed)
    base = rng.integers(0, 256, (size // 8, size // 8, 3), dtype=np.uint8)
    # Smooth content compresses like a photo; pure noise would not.
    return np.kron(base, np.ones((8, 8, 1), dtype=np.uint8))


class TestBitPacker(unittest.TestCase):
    def test_pack_unpack_roundtrip(self):
        rng = np.random.default_rng(0)
        for bits in (1, 2, 4, 8):
            codes = rng.integers(0, 2 ** bits, 1001, dtype=np.uint8)
            packed = BitPacker.pack(codes, bits)
            self.assertEqual(len(packed), -(-len(codes) // (8 // bits)))
            np.testing.assert_array_equal(BitPacker.unpack(packed, bits, len(codes)), codes)

    def test_deflate_never_exceeds_payload(self):
        rng = np.random.default_rng(1)
        noise = rng.integers(0, 256, 4096, dtype=np.uint8).tobytes()
        self.assertLessEqual(BitPacker.deflate_bytes(noise), len(noise))
        self.assertLess(BitPacker.deflate_bytes(bytes(4096)), 64)


class TestFeatureCodec(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(0)
        self.features = torch.randn(32, 8, 6, 6)

    def test_uncalibrated_codec_refuses_to_encode(self):
        with self.assertRaises(RuntimeError):
            FeatureCodec(8).transmit(self.features)

    def test_error_within_half_step_inside_range(self):
        for bits in (8, 4, 2):
            codec = FeatureCodec(bits).calibrate(self.features)
            x = torch.maximum(torch.minimum(self.features, codec.hi.view(1, -1, 1, 1)), codec.lo.view(1, -1, 1, 1))
            step = ((codec.hi - codec.lo) / (2 ** bits - 1)).view(1, -1, 1, 1)
            error = (codec.transmit(x) - x).abs()
            self.assertTrue(bool((error <= step / 2 + 1e-5).all()), f"bits={bits}")

    def test_pooled_transmit_keeps_shape(self):
        codec = FeatureCodec(4, pool=True).calibrate(torch.nn.functional.avg_pool2d(self.features, 2))
        self.assertEqual(codec.transmit(self.features).shape, self.features.shape)

    def test_batch_bytes_match_single_sample_bytes(self):
        codec = FeatureCodec(4).calibrate(self.features)
        batch = codec.batch_payload_bytes(self.features[:5])
        single = [codec.payload_bytes(x) for x in self.features[:5]]
        self.assertEqual(batch.tolist(), single)
        self.assertTrue(all(0 < b <= self.features[0].numel() // 2 for b in single))


class TestImageCodec(unittest.TestCase):
    def test_roundtrip_keeps_size_and_charges_payload_only(self):
        pixels = _pixels(0)
        for codec in (ImageCodec("jpeg", 96, 60), ImageCodec("webp", 64, 30), ImageCodec("jpeg", 224, 90)):
            decoded, nbytes = codec.roundtrip(pixels)
            self.assertEqual(decoded.shape, pixels.shape)
            self.assertEqual(decoded.dtype, np.uint8)
            self.assertGreater(nbytes, 0)

    def test_lower_quality_costs_fewer_bytes(self):
        pixels = _pixels(1)
        low = ImageCodec("jpeg", 128, 10).roundtrip(pixels)[1]
        high = ImageCodec("jpeg", 128, 90).roundtrip(pixels)[1]
        self.assertLess(low, high)

    def test_unknown_codec_rejected(self):
        with self.assertRaises(ValueError):
            ImageCodec("png", 64, 50)


if __name__ == "__main__":
    unittest.main()
