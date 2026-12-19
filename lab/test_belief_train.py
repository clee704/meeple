"""Information boundaries and scoring for the learned hand likelihood."""

import importlib.util
import unittest

from lab._env import have_kahuna_rs

HAVE_DEPS = importlib.util.find_spec("numpy") is not None and have_kahuna_rs()
if HAVE_DEPS:
    import torch

    HAVE_DEPS = hasattr(torch, "nn")
if HAVE_DEPS:
    import kahuna_rs

    from lab.belief_train import errors, examples, logits
    from lab.nn_train import mlp
    from lab.rs_agent import load_nn


def opening(card):
    return {
        "actions": [1, 4, 5, card, 0, 7, 2, 9, 10],
        "decisions": [{"t": 9}],
        "seed": 37,
        "index": 1,
    }


@unittest.skipUnless(HAVE_DEPS, "needs torch and the kahuna_rs wheel")
class BeliefTest(unittest.TestCase):
    def test_only_the_label_may_see_the_hidden_card(self):
        a, hands_a = examples(opening(0), 7)
        b, hands_b = examples(opening(8), 7)
        self.assertEqual(hands_a[0, 0].tolist(), [2, 0, 0, 0, 0, 0, 0, 1, 0, 0, 0, 0])
        self.assertEqual(a[0, 0, :, 0].tolist(), [2, 1, 0, 0, 0])
        self.assertFalse(torch.equal(a[:, 0], b[:, 0]))
        self.assertTrue(torch.equal(a[:, 1:], b[:, 1:]))
        self.assertTrue(torch.equal(hands_a[:, 1:], hands_b[:, 1:]))

    def test_exported_model_matches_rust_including_padding(self):
        sizes, weights = load_nn("lab/nn/belief-v1.bin")
        model = mlp(sizes)
        torch.nn.utils.vector_to_parameters(torch.tensor(weights), model.parameters())
        for card in (0, 8):
            game = opening(card)
            score = kahuna_rs.belief_logit(game["actions"], sizes, weights)
            x, _ = examples(game, 0)
            self.assertAlmostEqual(score, logits(model, x).item(), places=5)

    def test_errors_exclude_the_true_hand_and_weight_the_other_draws(self):
        hands = torch.tensor([[[1, 0], [1, 0], [0, 1]]])
        scores = torch.tensor([[1000.0, 3.0, 1.0]]).log()
        # True count vector is [1, 0]. Expected counts are [1/2, 1/2]
        # under the proposal and [3/4, 1/4] after reweighting.
        torch.testing.assert_close(errors(scores, hands), torch.tensor([0.5, 0.125]))
