import importlib.util
import unittest

from lab._env import have_kahuna_rs

HAVE_DEPS = have_kahuna_rs() and importlib.util.find_spec("numpy") is not None
if HAVE_DEPS:
    import torch

    HAVE_DEPS = hasattr(torch, "nn")
if HAVE_DEPS:
    import numpy as np

    from lab.gravel_kuhn import Kuhn
    from lab.kuhn_expert import Expert, belief, continuation, resolve


@unittest.skipUnless(HAVE_DEPS, "needs torch, numpy and kahuna_rs")
class ExpertTest(unittest.TestCase):
    def setUp(self):
        self.game = Kuhn()
        rng = np.random.default_rng(42)
        self.pi = {h: rng.dirichlet([1, 1], size=3) for h in self.game.actor}

    def test_conditional_leaf_values_reproduce_exact_backups_for_both_seats(self):
        direct = self.game.update(self.pi, 0.1, 0.2, True)
        b = belief(self.game, self.pi)
        leaf = continuation(self.game, b, direct["pb"], 0.1)
        trunk = self.game.update(self.pi, 0.1, 0.2, True, leaf=leaf)
        self.assertEqual(set(trunk), {"", "p", "b"})
        for h in trunk:
            np.testing.assert_allclose(trunk[h], direct[h], atol=1e-12, rtol=0)

    def test_one_action_closed_form_matches_iterative_subgame_solver(self):
        pi = self.pi.copy()
        steps = []
        for _ in range(16):
            pi["pb"] = self.game.update(pi, 0.03, 0.1, False)["pb"]
            steps.append(pi["pb"])
        got = resolve(self.game, belief(self.game, self.pi), self.pi["pb"], 0.03, 0.1, 16)
        np.testing.assert_allclose(got, np.mean(steps, axis=0), atol=1e-12, rtol=0)

    def test_search_uses_value_predictions_and_resolves_under_average_reach(self):
        torch.manual_seed(37)
        expert = Expert(self.game, 0.03, 0.1, 8)
        before, _ = expert.search()
        with torch.no_grad():
            expert.value.out.bias[3:].add_(2.0)
        after, history = expert.search()
        self.assertFalse(np.allclose(before["p"], after["p"]))
        mixed = {h: np.mean([x[h] for x in history], axis=0) for h in history[0]}
        resolved = expert.endgame(belief(self.game, mixed))[1]
        np.testing.assert_allclose(after["pb"], resolved)
