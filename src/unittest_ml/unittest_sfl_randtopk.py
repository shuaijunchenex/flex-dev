"""Equation (7) against all ordered draws on tiny inputs, plus protocol boundaries."""
import math
import sys
from collections import defaultdict
from pathlib import Path

import pytest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from flex.sfl.compression import CutCompressorFactory  # noqa: E402


def _codec(**overrides):
    options = dict(method="rand_topk_eq7", ratio=0.5, value_bits=32, explore=0.1,
                   entropy_coding=False, seed=311)
    options.update(overrides)
    args = CutCompressorFactory.create_args({"cut_compression": options})
    return CutCompressorFactory.create_compressor(args)


def _ordered_draw_probabilities(d, k, alpha):
    """Enumerate the paper's per-draw rule independently of the vectorized sampler."""
    probabilities = defaultdict(float)

    def draw(high, low, selected, probability):
        if d - len(high) - len(low) == k:
            probabilities[selected] += probability
            return
        outside = alpha if low else 0.0
        for position in high:
            draw(high - {position}, low, selected | (1 << position), probability * (1 - outside) / len(high))
        for position in low:
            draw(high, low - {position}, selected | (1 << position), probability * outside / len(low))

    draw(set(range(k)), set(range(k, d)), 0, 1.0)
    return probabilities


@pytest.mark.parametrize("d,k,alpha", [(4, 2, 0.1), (5, 1, 0.6), (5, 3, 0.7), (4, 3, 1.0)])
def test_every_subset_matches_ordered_sampling_without_replacement(d, k, alpha):
    expected = _ordered_draw_probabilities(d, k, alpha)
    if (d, k) == (4, 2):
        # The four mixed sets each have probability .045.
        assert expected == pytest.approx({3: .81, 5: .045, 6: .045, 9: .045, 10: .045, 12: .01})

    n = 32_768
    x = torch.arange(d, 0, -1, dtype=torch.float32).expand(n, d)
    _, payload = _codec(ratio=k / d, explore=alpha).compress(x)
    assert (payload.mask.sum(1) == k).all()
    ids = (payload.mask.long() << torch.arange(d)).sum(1)
    counts = torch.bincount(ids, minlength=2**d)
    for subset, count in enumerate(counts.tolist()):
        p = expected.get(subset, 0.0)
        assert abs(count / n - p) <= 6 * math.sqrt(p * (1 - p) / n)


def test_plain_topk_breaks_ties_by_original_index_on_each_sample():
    x = torch.tensor([[0., -4., 4., -5.], [-1., 2., -1., 1.]]).reshape(2, 2, 2)
    expected = torch.tensor([[False, True, False, True], [True, True, False, False]]).reshape_as(x)
    for out, payload in (_codec(explore=0).compress(x), _codec(explore=1).compress_eval(x)):
        assert torch.equal(payload.mask, expected)
        assert torch.equal(out, x * expected)
        assert payload.down_bytes is None


def test_eval_is_deterministic_and_does_not_advance_any_training_rng():
    x = torch.arange(128, dtype=torch.float32).reshape(8, 16)
    codec, other = _codec(), _codec()
    global_state = torch.random.get_rng_state()
    with torch.no_grad():
        # The explicit API also supports a detached front at training time.
        first = codec.compress(x)[1].mask
        assert torch.equal(first, other.compress(x)[1].mask)
        a, b = codec.compress_eval(x), codec.compress_eval(x)
        assert torch.equal(a[0], b[0]) and torch.equal(a[1].mask, b[1].mask)
        following = codec.compress(x)[1].mask
        assert not torch.equal(first, following)
        assert torch.equal(following, other.compress(x)[1].mask)
    assert torch.equal(global_state, torch.random.get_rng_state())


@pytest.mark.parametrize("d,ratio,k,index_bytes", [
    (18_816, .01, 189, 355), (18_816, .1, 1882, 3529), (7, .8, 6, 3), (7, 1., 7, 0), (1, .01, 1, 0),
])
def test_fp32_traffic_and_gradient_reuse_per_request(d, ratio, k, index_bytes):
    x = torch.arange(3 * d, dtype=torch.float32).reshape(3, d)
    grad = x + 1
    codec = _codec(ratio=ratio)
    # Two requests may be outstanding. The mask belongs to the payload.
    sent, first = codec.compress(x)
    _, second = codec.compress(x.flip(1))
    codec.compress_grad(grad, second)
    received = codec.compress_grad(grad, first)
    assert torch.equal(sent, x * first.mask)
    assert torch.equal(received, grad * first.mask)
    assert first.mask.sum(1).tolist() == [k] * 3
    assert first.extra["index_bytes"] == 3 * index_bytes
    assert first.up_bytes.tolist() == [4 * k + index_bytes] * 3
    assert first.down_bytes.tolist() == [4 * k] * 3
    assert first.up_meta == first.down_meta == 0


@pytest.mark.parametrize("overrides", [
    {"explore": -0.1}, {"explore": 1.1}, {"explore": math.nan},
    {"value_bits": 8}, {"value_dtype": "bf16"}, {"entropy_coding": True},
])
def test_invalid_eq7_settings_fail_before_sampling(overrides):
    with pytest.raises(ValueError, match="rand_topk_eq7"):
        _codec(**overrides)


def test_fp16_wire_rounds_only_after_selecting_and_reuses_indices():
    codec = _codec(value_bits=16, value_dtype="fp16", ratio=0.25, explore=0)
    x = torch.tensor([[1.0001, 1.0002, -0.2, 0.4]])
    cut, payload = codec.compress(x)
    # Both candidates round to 1.0. The second is larger before conversion.
    assert cut.tolist() == [[0., 1., 0., 0.]]
    assert payload.up_bytes.tolist() == [3] and payload.extra["index_bytes"] == 1
    grad = torch.tensor([[2., 0.1234567, 5., 4.]])
    received = codec.compress_grad(grad, payload)
    assert torch.equal(received, grad.half().float().masked_fill(~payload.mask, 0))
    assert payload.down_bytes.tolist() == [2]
    half, _ = codec.compress_eval(x.half())
    assert half.dtype == torch.float16 and half.tolist() == [[1., 0., 0., 0.]]
    with pytest.raises(ValueError, match="rand_topk_eq7"):
        _codec(value_bits=32, value_dtype="fp16")


def test_fp32_and_mask_shape_enforced():
    codec = _codec()
    x = torch.eye(4)
    payload = codec.compress(x)[1]
    with pytest.raises(ValueError, match="FP32"):
        codec.compress(x.bfloat16())
    with pytest.raises(ValueError, match="FP32"):
        codec.compress_eval(x.half())
    with pytest.raises(ValueError, match="FP32"):
        codec.compress_grad(x.bfloat16(), payload)
    with pytest.raises(ValueError, match="mask"):
        codec.compress_grad(x[:2], payload)


def test_legacy_inference_still_follows_its_original_training_stream():
    legacy = _codec(method="rand_topk", value_bits=16)
    reference = _codec(method="rand_topk", value_bits=16)
    x = torch.arange(64, dtype=torch.float32).expand(5, -1)
    for _ in range(2):
        assert torch.equal(legacy.compress_eval(x)[1].mask, reference.compress(x)[1].mask)
