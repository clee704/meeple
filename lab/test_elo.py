"""Checks of the Elo fit in `lab/elo.py`; skipped without numpy.

uv run --no-project --python 3.14 --with numpy python -m unittest lab.test_elo
"""

import importlib.util
import unittest

HAVE_NUMPY = importlib.util.find_spec("numpy") is not None
if HAVE_NUMPY:
    from lab.elo import fit, misfit


@unittest.skipUnless(HAVE_NUMPY, "needs numpy")
class FitTest(unittest.TestCase):
    def test_known_gap(self):
        # 760 of 1000 is about +200 Elo (expected score 0.760 at +200).
        ratings = fit({("a", "greedy"): [1000, 760.0], ("b", "x"): [10, 5.0]})
        self.assertEqual(set(ratings), {"a", "greedy"})
        self.assertEqual(ratings["greedy"], (1000.0, 0.0))
        elo, half = ratings["a"]
        self.assertAlmostEqual(elo, 1200, delta=3)
        self.assertTrue(22 < half < 28, half)  # the Wilson interval gives about ±25

    def test_shutout_stays_finite(self):
        elo, _ = fit({("greedy", "z"): [100, 0.0]})["z"]
        self.assertTrue(1500 < elo < 2500, elo)


@unittest.skipUnless(HAVE_NUMPY, "needs numpy")
class MisfitTest(unittest.TestCase):
    def test_cycle_flags_intransitive_scores(self):
        # Each agent beats the next 300 of 400, so every gap fits at 0 and each
        # pair is far from its expected 0.5.
        pairs = {("a", "greedy"): [400, 300.0], ("b", "greedy"): [400, 100.0]}
        pairs["a", "b"] = [400, 100.0]
        ratings = fit(pairs)
        chi2, df, off = misfit(pairs, ratings)
        self.assertEqual(df, 1)
        self.assertGreater(chi2, 50)
        self.assertEqual(len(off), 3)
        self.assertEqual({(n, abs(score - 0.5)) for _, _, n, score, _ in off}, {(400, 0.25)})

    def test_cycle_consistent_with_ratings_passes(self):
        # +200 and +200 predict 0.909 for the +400 pair, which it scores.
        pairs = {("a", "greedy"): [1000, 760.0], ("a", "b"): [1000, 240.0]}
        pairs["b", "greedy"] = [1000, 909.0]
        chi2, df, off = misfit(pairs, fit(pairs))
        self.assertEqual(df, 1)
        self.assertLess(chi2, 1)
        self.assertEqual(off, [])

    def test_ladder_has_nothing_to_check(self):
        # Without a cycle, any scores fit; unrated pairs are left out.
        pairs = {("a", "greedy"): [400, 300.0], ("a", "b"): [400, 100.0]}
        pairs["x", "y"] = [400, 0.0]
        chi2, df, off = misfit(pairs, fit(pairs))
        self.assertEqual(df, 0)
        self.assertLess(chi2, 1)
        self.assertEqual(off, [])


if __name__ == "__main__":
    unittest.main()
