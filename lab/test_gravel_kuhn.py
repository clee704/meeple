import importlib.util
import math
import unittest

from lab._env import have_kahuna_rs

HAVE_DEPS = have_kahuna_rs() and importlib.util.find_spec("numpy") is not None
if HAVE_DEPS:
    import kahuna_rs
    import numpy as np

    from lab.gravel_kuhn import Kuhn, solve


@unittest.skipUnless(HAVE_DEPS, "needs numpy and kahuna_rs")
class GravelTest(unittest.TestCase):
    def setUp(self):
        self.game = Kuhn()

    def test_unregularized_best_responses_obey_information_sets(self):
        uniform = self.game.evaluate(self.game.uniform())
        self.assertAlmostEqual(uniform["value"], 1 / 8)
        self.assertAlmostEqual(uniform["exploitability"], 11 / 24)
        bets = {"": [1 / 3, 0, 1], "p": [1 / 3, 0, 1], "b": [0, 1 / 3, 1], "pb": [0, 2 / 3, 1]}
        equilibrium = {h: np.column_stack([1 - np.array(b), b]) for h, b in bets.items()}
        result = self.game.evaluate(equilibrium)
        self.assertAlmostEqual(result["value"], -1 / 18)
        np.testing.assert_allclose(result["gains"], [0, 0], atol=1e-14)

    def test_rust_update_and_kl_backup_use_different_policies(self):
        # Expected returns are (0.75, 0.25). The old odds are three.
        new, v = kahuna_rs.gravel_node([0.75, 0.25], [[1, 0], [0, 1]], [3, 1], 2, 0.5)
        self.assertAlmostEqual(new[0] / new[1], (3 * math.e) ** 0.5)
        cost = 0.5 * (0.75 * math.log(1.5) + 0.25 * math.log(0.5))
        np.testing.assert_allclose(v, [0.75 - cost, 0.25 - cost])
        for rows, weights in (([[1]], [1]), ([[1, 0]], [0]), ([[1, 0]], [])):
            with self.assertRaises(ValueError):
                kahuna_rs.gravel_node([0.75, 0.25], rows, weights, 2, 0.5)

    def test_posterior_at_the_last_decision_depends_only_on_opponent_reach(self):
        pi = self.game.uniform()
        # Holding Q, we beat J and lose to K. If K bets three times
        # as often as J, calling is worth -1, the same as folding.
        pi["p"][0] = [0.75, 0.25]
        pi["p"][2] = [0.25, 0.75]
        pi[""][1] = [0.1, 0.9]
        for cutoff in (True, False):
            changed = self.game.update(pi, 0.1, 1, cutoff)
            np.testing.assert_allclose(changed["pb"][1], [0.5, 0.5])
        pi["p"][0] = [0.25, 0.75]
        leaf = self.game.update(pi, 0.1, 1, True)["pb"]
        self.assertAlmostEqual(leaf[1, 1], 1 / (1 + math.exp(-10)))

    def test_average_weights_the_second_decision_by_the_players_first(self):
        one = self.game.update(self.game.uniform(), 0.1, 1, False)
        two = self.game.update(one, 0.1, 1, False)
        _, avg = next(solve(self.game, 0.1, 1, [2]))
        left = avg[""][:, 0] * avg["pb"][:, 1]
        right = (one[""][:, 0] * one["pb"][:, 1] + two[""][:, 0] * two["pb"][:, 1]) / 2
        np.testing.assert_allclose(left, right)
        self.assertFalse(np.allclose(avg["pb"], (one["pb"] + two["pb"]) / 2))

    def test_both_search_depths_reduce_exploitability(self):
        for cutoff in (True, False):
            _, strategy = next(solve(self.game, 0.03, 0.1, [1024], cutoff))
            self.assertLess(self.game.evaluate(strategy)["exploitability"], 0.013)
