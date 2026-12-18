import math
import unittest

from lab._env import have_kahuna_rs
from lab.policy_matches import BASE, play_pair
from lab.rollout_study import FRACTIONS, THRESHOLD, VARIANTS, interval, report, verdict


class StoppingTest(unittest.TestCase):
    def test_bound_inverts_average_capital_at_the_deal_level(self):
        counts = [24, 2, 70, 0, 104]
        lo, hi = interval(counts)
        self.assertEqual(verdict(lo, hi), "first")
        # Recompute in ordinary arithmetic, including a draw in one leg.
        scores = [0] * 24 + [0.25] * 2 + [0.5] * 70 + [1] * 104
        values = [math.prod(1 + f * (x - lo) / lo for x in scores) for f in FRACTIONS]
        self.assertAlmostEqual(sum(values) / len(values), THRESHOLD)
        rev_lo, rev_hi = interval(counts[::-1])
        self.assertAlmostEqual(rev_lo, 1 - hi)
        self.assertAlmostEqual(rev_hi, 1 - lo)
        self.assertEqual(verdict(rev_lo, rev_hi), "second")

    def test_equal_score_needs_precision_to_stop(self):
        self.assertEqual(verdict(*interval([50, 0, 100, 0, 50])), "continue")
        self.assertEqual(verdict(*interval([1000, 0, 2000, 0, 1000])), "tie")
        self.assertEqual(verdict(*interval([0, 0, 0, 0, 200])), "first")

    def test_aggregates_both_legs_and_counts_searches_separately(self):
        result = report([(1, 0.5, 1, 5, 2, 4, 60, 3, 10, 2), (0, 0, 2, 5, 3, 6, 40, 2, 20, 4)])
        self.assertEqual(result["pair_counts"], [1, 0, 0, 1, 0])
        self.assertEqual(result["wld"], [1, 2, 1])
        self.assertEqual(result["score"], 0.375)
        self.assertEqual(result["iterations_per_search"], [20, 5])
        self.assertEqual(result["seconds_per_call"], [0.3, 0.5])

    @unittest.skipUnless(have_kahuna_rs(), "needs the kahuna_rs wheel")
    def test_seat_swap_keeps_each_agents_budget(self):
        a = f"{BASE},iterations=20{VARIANTS['symmetric']}"
        b = f"{BASE},iterations=41{VARIANTS['zero']}"
        for index in (0, 1):
            row = play_pair(a, b, 8, index, count_searches=True)
            self.assertEqual(report([row])["iterations_per_search"], [20, 41])
