import unittest

import numpy as np

from ai_agent.local_model import Config, Transformer
from ai_agent.local_model.tokenizer import CharTokenizer


class PositionalEmbeddingTest(unittest.TestCase):
    def make_model(self):
        config = Config(vocab_size=30, d_model=16, n_layers=2, n_heads=2,
                        context=8, use_pos=True)
        return Transformer(config, rng=np.random.default_rng(1))

    def test_pos_params_exist_and_shape(self):
        model = self.make_model()
        self.assertIn("pos", model.params)
        self.assertEqual(model.params["pos"].shape, (8, 16))

    def test_no_pos_by_default(self):
        config = Config(vocab_size=30, d_model=16, n_layers=2, n_heads=2,
                        context=8)
        model = Transformer(config, rng=np.random.default_rng(1))
        self.assertNotIn("pos", model.params)

    def test_numeric_gradient_of_pos(self):
        model = self.make_model()
        rng = np.random.default_rng(2)
        ids = rng.integers(0, 30, size=(2, 8))
        targets = rng.integers(0, 30, size=(2, 8))

        def loss_with(params):
            original = model.params["pos"].copy()
            model.params["pos"] = params
            loss, _ = model.loss_and_grads(ids, targets)
            model.params["pos"] = original
            return loss

        _, grads = model.loss_and_grads(ids, targets)
        eps = 1e-5
        for index in [(0, 0), (3, 7), (7, 15)]:
            probe = model.params["pos"].copy()
            probe[index] += eps
            up = loss_with(probe)
            probe[index] -= 2 * eps
            down = loss_with(probe)
            numeric = (up - down) / (2 * eps)
            analytic = grads["pos"][index]
            self.assertAlmostEqual(numeric, analytic, places=4)

    def test_save_load_roundtrip_keeps_pos(self):
        model = self.make_model()
        tokenizer = CharTokenizer("abcdefghijklmnopqrstuvwxyz .")
        model.save("/tmp/test_pos_model", tokenizer)
        loaded, _ = Transformer.load("/tmp/test_pos_model")
        self.assertTrue(loaded.config.use_pos)
        self.assertIn("pos", loaded.params)
        np.testing.assert_array_equal(loaded.params["pos"],
                                      model.params["pos"].astype(np.float32))

    def test_old_checkpoint_still_loads(self):
        import os
        if not os.path.exists("checkpoints/model_v2.json"):
            self.skipTest("checkpoint not present")
        model, _ = Transformer.load("checkpoints/model_v2")
        self.assertFalse(model.config.use_pos)
        self.assertNotIn("pos", model.params)

    def test_load_context_override(self):
        import os
        if not os.path.exists("checkpoints/model_v2.json"):
            self.skipTest("checkpoint not present")
        model, _ = Transformer.load("checkpoints/model_v2", context=8000)
        self.assertEqual(model.config.context, 8000)
        plain, _ = Transformer.load("checkpoints/model_v2")
        self.assertEqual(plain.config.context, 512)


if __name__ == "__main__":
    unittest.main()
