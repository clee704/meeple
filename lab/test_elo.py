"""Checks of the Elo fit in `lab/elo.py`; skipped without numpy.

uv run --no-project --python 3.14 --with numpy python -m unittest lab.test_elo
"""

import importlib.util
import json
import tempfile
import unittest
from pathlib import Path

HAVE_NUMPY = importlib.util.find_spec("numpy") is not None
if HAVE_NUMPY:
    from lab.elo import fit, load, misfit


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
    @staticmethod
    def cycle(x, y, wins):
        """x beats greedy, greedy beats y and y beats x, each `wins` of 400."""
        return {
            (x, "greedy"): [400, wins],
            (y, "greedy"): [400, 400.0 - wins],
            (x, y): [400, 400.0 - wins],
        }

    def test_flags_cycles_worst_first(self):
        # Two cycles that share only greedy. In the 212-188 one every raw
        # residual is 1.2, but the fit absorbs two thirds of each pair's
        # variance, which leaves 2.08 standard errors.
        pairs = self.cycle("c", "d", 212.0) | self.cycle("a", "b", 300.0)
        pairs["a", "greedy"] = [400, 360.0]  # uneven, so expected scores differ from 0.5
        ratings = fit(pairs)
        chi2, df, off = misfit(pairs)
        self.assertEqual(df, 2)
        self.assertEqual(
            [{a, b} <= {"a", "b", "greedy"} for a, b, *_ in off], [True] * 3 + [False] * 3
        )
        for a, b, n, score, expected in off:
            self.assertEqual((n, score), (400, pairs[a, b][1] / 400))
            self.assertAlmostEqual(
                expected, 1 / (1 + 10 ** ((ratings[b][0] - ratings[a][0]) / 400))
            )
        self.assertNotAlmostEqual(off[0][4], 0.5, places=2)

    def test_mild_cycle_passes(self):
        # 211-189 leaves 1.90 standard errors per pair. The chi-squared uses
        # the fit's counts: 11 points over a variance of 401 / 4 per pair.
        chi2, df, off = misfit(self.cycle("a", "b", 211.0))
        self.assertEqual(df, 1)
        self.assertAlmostEqual(chi2, 3 * 11**2 / (401 / 4), places=6)
        self.assertEqual(off, [])

    def test_cycle_consistent_with_ratings_passes(self):
        # +200 and +200 predict 0.909 for the +400 pair, which it scores.
        pairs = {("a", "greedy"): [1000, 760.0], ("a", "b"): [1000, 240.0]}
        pairs["b", "greedy"] = [1000, 909.0]
        chi2, df, off = misfit(pairs)
        self.assertEqual(df, 1)
        self.assertLess(chi2, 0.1)
        self.assertEqual(off, [])

    def test_ladder_of_shutouts_has_nothing_to_check(self):
        # Without a cycle, the ratings fit any scores exactly, shutouts and the
        # virtual draws included; unrated pairs are left out.
        pairs = {("a", "greedy"): [100, 100.0], ("a", "b"): [100, 0.0], ("b", "c"): [100, 0.0]}
        pairs["x", "y"] = [400, 0.0]
        chi2, df, off = misfit(pairs)
        self.assertEqual(df, 0)
        self.assertAlmostEqual(chi2, 0, places=9)
        self.assertEqual(off, [])

    def test_weak_shortcut_flags_its_whole_cycle(self):
        # Four 399-1 steps imply a far larger gap than the 399-1 shortcut
        # between the ends. The shortcut carries so little information that the
        # other pairs' leverage is within 1e-6 of 1, but they still lie on the
        # cycle, and in a single cycle every standardized residual is equal.
        pairs = {("a", "greedy"): [400, 200.0], ("e", "greedy"): [400, 399.0]}
        for x, y in ("ba", "cb", "dc", "ed"):
            pairs[x, y] = [400, 399.0]
        self.assertEqual(len(misfit(pairs)[2]), 6)


@unittest.skipUnless(HAVE_NUMPY, "needs numpy")
class LoadTest(unittest.TestCase):
    def test_exact_flag_splits_a_spec(self):
        # The same specs pool under different names with and without the
        # code's exact-sampler flag.
        row = {"a": "rs:iterations=2000", "b": "greedy", "games": 2, "wins": 1, "draws": 0}
        row |= {"when": "2026-12-12T16:00:00", "wall_sec": 60}
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "results.jsonl"
            lines = [json.dumps(row | {"a_exact": True, "b_exact": True}), json.dumps(row)]
            path.write_text("\n".join(lines) + "\n")
            pairs, specs = load([path])
        self.assertEqual(set(specs), {"fit-2k-c1-exact", "fit-2k-c1", "greedy"})
        self.assertEqual(len(pairs), 2)

    def test_build_seat_pools_under_its_name(self):
        # An `X@C` seat from an old build, X a canonical spec, is named as X
        # without `-exact`.
        s = "rs:iterations=2000,c=1.0,leaf=fit"
        row = {"games": 2, "wins": 1, "draws": 0, "when": "2026-12-12T16:00:00", "wall_sec": 60}
        rows = [
            row | {"a": s, "b": "greedy"},
            row | {"a": s + "@dc12b4f", "b": s, "a_exact": False, "b_exact": True},
        ]
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "results.jsonl"
            path.write_text("".join(json.dumps(r) + "\n" for r in rows))
            pairs, _ = load([path])
        old = "fit-2k-c1"
        self.assertEqual(pairs, {(old, "greedy"): [2, 1.0], (old, old + "-exact"): [2, 1.0]})


if __name__ == "__main__":
    unittest.main()
