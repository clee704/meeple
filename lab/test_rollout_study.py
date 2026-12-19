import contextlib
import json
import math
import tempfile
import unittest
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from unittest.mock import patch

from lab._env import have_kahuna_rs
from lab.distill_study import AFTER, BEFORE, change, gap
from lab.policy_matches import BASE, play_pair
from lab.rollout_study import FRACTIONS, THRESHOLD, VARIANTS, interval, play, report, study, verdict


class StoppingTest(unittest.TestCase):
    def test_mixed_agents_report_time_without_iteration_counts(self):
        pair = play((("greedy", "random"), None, 45, 0))
        self.assertEqual(pair[:2], play_pair("greedy", "random", 45, 0)[:2])
        r = report([pair])
        self.assertEqual(r["score"], sum(pair[:2]) / 2)
        self.assertEqual(r["seconds_per_call"], [pair[2] / pair[3], pair[4] / pair[5]])
        self.assertNotIn("iterations_per_search", r)

    def test_change_uses_matching_deals_including_draws(self):
        before = [(1, 1), (0, 0.5), (0, 1), (0, 0)]
        after = [(0, 0), (0.5, 0.5), (0.5, 1), (1, 1)]
        result = change(before, after)
        self.assertEqual(result["change_counts"], [1, 0, 0, 0, 0, 2, 0, 0, 1])
        self.assertEqual(result["change"], 0.125)
        self.assertEqual(result["verdict"], "continue")
        self.assertEqual(change(before * 300, after * 300)["verdict"], "narrower")
        self.assertEqual(change(after * 300, before * 300)["verdict"], "wider")
        with self.assertRaises(ValueError):
            change(before, after[:-1])

    def test_gap_reuses_completed_deals_and_extends_both_matched_samples(self):
        first = []
        second = []

        def deal(job):
            match, _, _, i = job
            (first if match == BEFORE else second).append(i)
            # Opposite results for half the initial deals. Each tree wins
            # overall, but the interval on the difference needs more deals.
            win = i < 2400 and i % 4 == int(match == AFTER)
            return (win, win, 1, 1, 1, 1, 4096, 1, 4096, 1)

        with (
            tempfile.TemporaryDirectory() as d,
            patch("lab.distill_study.ProcessPoolExecutor", ThreadPoolExecutor),
            patch("lab.distill_study.play", deal),
            contextlib.redirect_stdout(None),
        ):
            out = Path(d) / "out.jsonl"
            gap(1, out, [(1, 1, 1, 1, 1, 1, 4096, 1, 4096, 1)])
            rows = list(map(json.loads, out.read_text().splitlines()))
        self.assertEqual(rows[2]["verdict"], "continue")
        self.assertEqual(rows[-1]["verdict"], "within four points")
        self.assertEqual(rows[-1]["change"], 0.0)
        self.assertEqual([0, *first], second)
        self.assertEqual(second, list(range(rows[-1]["pairs"])))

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

    def test_root_study_extends_only_the_unresolved_pairing(self):
        def deal(job):
            (a, _), budget, _, i = job
            # 30 losses, 100 splits and 70 wins cross the four-match
            # threshold at 200 deals. The control is even until deal 201.
            n = int(budget.removeprefix("iterations="))
            losses = 30 if a == "root_mean" else 50
            if n == 20000:
                losses = 33
            return (int(i >= losses), int(i >= losses + 100), 1, 1, 1, 1, n, 1, n, 1)

        self.assertEqual(verdict(*interval([30, 0, 100, 0, 70])), "continue")
        with (
            tempfile.TemporaryDirectory() as d,
            patch("lab.rollout_study.ProcessPoolExecutor", ThreadPoolExecutor),
            patch("lab.rollout_study.play", deal),
            contextlib.redirect_stdout(None),
        ):
            out = Path(d) / "out.jsonl"
            study("count", 1, out, root_only=True)
            rows = list(map(json.loads, out.read_text().splitlines()))
            check = Path(d) / "check.jsonl"
            study("root20k", 1, check)
            one = json.loads(check.read_text())
        self.assertEqual(one["match"], ["root_mean", "symmetric"])
        self.assertEqual(one["iterations_per_search"], [20000, 20000])
        self.assertEqual((one["seed"], one["pairs"], one["verdict"]), (474, 200, "first"))
        self.assertEqual(
            [(r["match"], r["pairs"], r["verdict"], r["seed"]) for r in rows],
            [
                (["root_mean", "symmetric"], 200, "first", 471),
                (["root_visits", "symmetric"], 200, "continue", 471),
                (["root_visits", "symmetric"], 300, "first", 471),
            ],
        )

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
