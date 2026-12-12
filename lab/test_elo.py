"""Checks of the Elo fit in `lab/elo.py`; skipped without numpy.

uv run --no-project --python 3.14 --with numpy python -m unittest lab.test_elo
"""

import importlib.util
import unittest

HAVE_NUMPY = importlib.util.find_spec("numpy") is not None
if HAVE_NUMPY:
    from lab.elo import fit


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


if __name__ == "__main__":
    unittest.main()
