import unittest
import torch
from acr.btc import BTC, BTCConfig, DirectionalBlock, directional_mask, positional_encoding
from acr.cnn25 import masked_cross_entropy


class BTCTests(unittest.TestCase):
    def test_directional_masks(self):
        past = directional_mask(4, True)
        future = directional_mask(4, False)
        self.assertTrue(torch.equal(past, future.T))
        self.assertFalse(past.diagonal().any())
        self.assertTrue(past[0, 1])
        self.assertTrue(future[1, 0])

    def test_directional_attention_is_masked(self):
        torch.manual_seed(1)
        cfg = BTCConfig(hidden_size=8, heads=2, layers=1, dropout=0)
        block = DirectionalBlock(cfg).eval()
        x = torch.randn(1, 5, 8)
        y = x.clone(); y[:, 4] += 10
        # Convoluções podem usar quadros adjacentes: confere atenção isoladamente.
        z, _ = block.attention(x, x, x, attn_mask=directional_mask(5, True), need_weights=False)
        w, _ = block.attention(y, y, y, attn_mask=directional_mask(5, True), need_weights=False)
        self.assertTrue(torch.allclose(z[:, :4], w[:, :4], atol=1e-6))

    def test_positions_and_dimensions_loss(self):
        pos = positional_encoding(5, 8)
        self.assertEqual(tuple(pos.shape), (5, 8))
        self.assertFalse(torch.equal(pos[0], pos[1]))
        for classes in (25, 169):
            model = BTC(classes, BTCConfig(hidden_size=8, heads=2, layers=1, dropout=0))
            out = model(torch.randn(2, 144, 5))
            self.assertEqual(tuple(out.shape), (2, classes, 5))
            target = torch.zeros(2, 5, dtype=torch.long)
            mask = torch.zeros(2, 5, dtype=torch.bool); mask[:, :3] = True
            loss = masked_cross_entropy(out, target, mask)
            altered = target.clone(); altered[:, 3:] = classes - 1
            self.assertTrue(torch.equal(loss, masked_cross_entropy(out, altered, mask)))
            self.assertTrue(torch.isfinite(loss))


if __name__ == '__main__':
    unittest.main()
