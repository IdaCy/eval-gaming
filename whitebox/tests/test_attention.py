"""Compare frozen-prefix attention and gradients with dense causal attention."""
import unittest
from types import SimpleNamespace
import torch
from whitebox.qwen.engine import split_attention, attention, Snapshot, _state


class AttentionTest(unittest.TestCase):
    def test_frozen_prefix_matches_dense(self):
        gen = torch.Generator().manual_seed(13)
        q = torch.randn(1, 4, 3, 8, generator=gen, requires_grad=True)
        pk = torch.randn(1, 2, 5, 8, generator=gen)
        pv = torch.randn(1, 2, 5, 8, generator=gen)
        sk = torch.randn(1, 2, 3, 8, generator=gen, requires_grad=True)
        sv = torch.randn(1, 2, 3, 8, generator=gen, requires_grad=True)
        split = split_attention(q, pk, pv, sk, sv, 8 ** -.5)
        keys = torch.cat([pk, sk], dim=2).repeat_interleave(2, dim=1)
        values = torch.cat([pv, sv], dim=2).repeat_interleave(2, dim=1)
        logits = q @ keys.transpose(-1, -2) * 8 ** -.5
        mask = torch.arange(8)[None, :] > 5 + torch.arange(3)[:, None]
        dense = (logits.masked_fill(mask, -torch.inf).softmax(-1) @ values).transpose(1, 2)
        torch.testing.assert_close(split, dense, atol=2e-6, rtol=2e-6)
        with _state(frozen=Snapshot(length=5, kv={0: (pk, pv)})):
            trained, _ = attention(SimpleNamespace(layer_idx=0), q, sk, sv, None, scaling=8 ** -.5)
        torch.testing.assert_close(trained, dense, atol=2e-6, rtol=2e-6)
        actual = torch.autograd.grad(trained.square().sum(), [q, sk, sv], retain_graph=True)
        expected = torch.autograd.grad(dense.square().sum(), [q, sk, sv])
        for left, right in zip(actual, expected):
            torch.testing.assert_close(left, right, atol=5e-6, rtol=5e-6)
        self.assertIsNone(pk.grad)
        self.assertIsNone(pv.grad)


if __name__ == '__main__':
    unittest.main()
