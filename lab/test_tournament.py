"""Checks of the match runner in `lab/tournament.py`.

python3 -m unittest lab.test_tournament
"""

import sys
import types
import unittest
from unittest import mock

from lab.ismcts import ISMCTSAgent
from lab.tournament import make_agent, resolve, run, seat
from lab.versions import EXACT_COMMIT

PARALLEL = "ismcts:iterations=20,trees=2,parallel=1"


class ResolveTest(unittest.TestCase):
    def test_bare_kinds_keep_their_defaults(self):
        for kind in ("ismcts", "rs", "llm"):
            self.assertEqual(resolve(kind), kind)
        self.assertIsInstance(make_agent("ismcts"), ISMCTSAgent)


NOW = "2026-12-12T12:00:00"


def wheel(**attrs):
    """A stand-in kahuna_rs module with `attrs`, for `seat`'s lazy import."""
    return mock.patch.dict(sys.modules, {"kahuna_rs": types.SimpleNamespace(**attrs)})


class SeatTest(unittest.TestCase):
    def test_rs_seats_follow_the_loaded_wheel(self):
        for attrs, exact in (({}, False), ({"EXACT_SAMPLER": True}, True)):
            with self.subTest(attrs=attrs), wheel(**attrs):
                spec, name, flag = seat("rs:iterations=2000", NOW)
                self.assertEqual((name, flag), ("fit-2k-c1" + "-exact" * exact, exact))
        with wheel():  # Python seats go by this code
            self.assertEqual(
                seat("ismcts:iterations=20", NOW), ("ismcts:iterations=20", None, True)
            )

    def test_names_must_match_the_sampler(self):
        cases = [
            ({}, "fit-2k-c1", None),
            ({}, "fit-2k-c1-cheat", None),
            ({}, "fit-2k-c1-exact", "lacks; build it at " + EXACT_COMMIT),
            ({"EXACT_SAMPLER": True}, "fit-2k-c1-exact", None),
            ({"EXACT_SAMPLER": True}, "fit-2k-c1-cheat", None),
            ({"EXACT_SAMPLER": True}, "fit-2k-c1", "old sampler.*before " + EXACT_COMMIT),
            ({"EXACT_SAMPLER": True}, "fit-2k-c1-cheat-exact", "not a canonical"),
        ]
        for attrs, version, error in cases:
            with self.subTest(attrs=attrs, version=version), wheel(**attrs):
                if error is None:
                    self.assertEqual(seat(version, NOW)[1], version)
                else:
                    self.assertRaisesRegex(ValueError, error, seat, version, NOW)

    def test_rules_seats_go_by_their_base(self):
        cases = [
            ({"EXACT_SAMPLER": True}, "fit-2k-c1", "old sampler"),
            ({}, "fit-2k-c1-exact", "lacks"),
            ({"EXACT_SAMPLER": True}, "fit-2k-c1-exact", True),
            ({}, "rs:iterations=30", False),
            ({}, "", True),  # no base: this code's greedy fallback
        ]
        for attrs, base, expected in cases:
            arg = "rules:take3" + "@" * bool(base) + base
            with self.subTest(attrs=attrs, arg=arg), wheel(**attrs):
                if isinstance(expected, str):
                    self.assertRaisesRegex(ValueError, expected, seat, arg, NOW)
                else:
                    self.assertEqual(seat(arg, NOW), (arg, None, expected))


class RunTest(unittest.TestCase):
    def test_one_worker_runs_in_process(self):
        # A pool worker is daemonic, so this agent's own pool would fail there.
        out = run(PARALLEL, "greedy", games=1, seed=0, workers=1, commit="abc1234")
        self.assertEqual(out["games"], 1)
        self.assertEqual(out["commit"], "abc1234")

    def test_nested_pools_rejected(self):
        for spec in (PARALLEL, f"rules:take3@{PARALLEL}"):
            with self.subTest(spec=spec), self.assertRaisesRegex(ValueError, "--workers 1"):
                run("greedy", spec, games=2, seed=0, workers=2)

    def test_no_workers_rejected(self):
        for workers in (0, -1):
            with self.subTest(workers=workers), self.assertRaisesRegex(ValueError, "at least 1"):
                run("greedy", "random", games=1, seed=0, workers=workers)


if __name__ == "__main__":
    unittest.main()
