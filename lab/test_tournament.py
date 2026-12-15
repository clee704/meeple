"""Checks of the match runner in `lab/tournament.py`.

python3 -m unittest lab.test_tournament
"""

import sys
import types
import unittest
from unittest import mock

from lab.tournament import SAMPLER, make_agent, resolve, run, seat


class ResolveTest(unittest.TestCase):
    def test_bare_kinds_keep_their_defaults(self):
        for kind in ("random", "greedy", "rs", "llm"):
            self.assertEqual(resolve(kind), kind)


NOW = "2026-12-12T12:00:00"
# The flags of a wheel built from this checkout.
EXACT = {"EXACT_SAMPLER": True, "SAMPLER": SAMPLER}


def wheel(**attrs):
    """A stand-in kahuna_rs module with `attrs`, for `seat`'s lazy import."""
    return mock.patch.dict(sys.modules, {"kahuna_rs": types.SimpleNamespace(**attrs)})


class SeatTest(unittest.TestCase):
    def test_rs_seats_sample_exactly(self):
        with wheel(**EXACT):
            spec, name, flag = seat("rs:iterations=2000", NOW)
            self.assertEqual((name, flag), ("fit-2k-c1-exact", True))
        with wheel():  # Python seats sample no hidden cards
            self.assertEqual(seat("rules:keep2", NOW), ("rules:keep2", None, True))

    def test_other_samplers_are_rejected(self):
        # A wheel with neither marker (old, or exact from 0af4e09 up to 4138cbb), an
        # interim one (EXACT_SAMPLER alone, maybe a 4,096-state cap) or another revision.
        others = ({}, {"EXACT_SAMPLER": True}, {"EXACT_SAMPLER": True, "SAMPLER": SAMPLER + 1})
        for attrs in others:
            with self.subTest(attrs=attrs), wheel(**attrs):
                self.assertRaisesRegex(
                    ValueError, "other sampler code", seat, "rs:iterations=2000", NOW
                )

    def test_names_must_match_the_sampler(self):
        cases = [
            (EXACT, "fit-2k-c1-exact", None),
            (EXACT, "fit-2k-c1-cheat", None),
            (EXACT, "fit-2k-c1", "old sampler.*lab.versions fit-2k-c1"),
            (EXACT, "fit-2000-c1", "not a canonical"),
        ]
        for attrs, version, error in cases:
            with self.subTest(attrs=attrs, version=version), wheel(**attrs):
                if error is None:
                    self.assertEqual(seat(version, NOW)[1], version)
                else:
                    self.assertRaisesRegex(ValueError, error, seat, version, NOW)

    def test_rules_seats_go_by_their_base(self):
        cases = [
            (EXACT, "rules:take3@fit-2k-c1", "old sampler"),
            ({}, "rules:take3@fit-2k-c1-exact", "other sampler code"),
            (EXACT, "rules:take3@fit-2k-c1-exact", True),
            (EXACT, "rules:take3@rs:iterations=30", True),
            ({}, "rules:take3", True),  # no base: the greedy fallback
            ({}, "rules:take3@", True),  # an empty base, also greedy
        ]
        for attrs, arg, expected in cases:
            with self.subTest(attrs=attrs, arg=arg), wheel(**attrs):
                if isinstance(expected, str):
                    self.assertRaisesRegex(ValueError, expected, seat, arg, NOW)
                else:
                    self.assertEqual(seat(arg, NOW), (arg, None, expected))


def build(sampler, exact):
    """A stand-in for `builds.sampler`: what a build's wheel reports."""
    return mock.patch("lab.builds.sampler", return_value=(sampler, exact))


class BuildSeatTest(unittest.TestCase):
    def test_build_seats_follow_their_wheel(self):
        # The loaded wheel reports no marker, which in-process seats reject, so these
        # seats pass only on the reply of their build.
        cases = [
            ((None, False), "fit-2k-c1@dc12b4f", ("fit-2k-c1", False)),
            ((SAMPLER, True), "fit-2k-c1-exact@dc12b4f", ("fit-2k-c1-exact", True)),
            ((None, False), "rules:take3@fit-2k-c1@dc12b4f", (None, False)),
            (
                (None, False),
                "fit-2k-c1-exact@dc12b4f",
                "build dc12b4f lacks; use a build of fad95a6",
            ),
            ((SAMPLER, True), "fit-2k-c1@dc12b4f", "old sampler.*fit-2k-c1@C"),
            ((None, True), "rs:iterations=2000@dc12b4f", "build dc12b4f.*cannot name"),
            ((SAMPLER + 1, True), "rs:iterations=2000@dc12b4f", "build dc12b4f.*cannot name"),
        ]
        for reply, arg, expected in cases:
            with self.subTest(reply=reply, arg=arg), wheel(), build(*reply):
                if isinstance(expected, str):
                    self.assertRaisesRegex(ValueError, expected, seat, arg, NOW)
                else:
                    spec, *rest = seat(arg, NOW)
                    self.assertTrue(spec.endswith("@dc12b4f"), spec)
                    self.assertEqual(tuple(rest), expected)

    def test_build_rules_base_resolves_here(self):
        # `seat` checks the base as this checkout names it, so the build plays that spec.
        with mock.patch("lab.builds.driver"):
            agent = make_agent("rules:take3@fit-2k-c1@dc12b4f")
        self.assertEqual(agent.spec, f"rules:take3@{resolve('fit-2k-c1')}")


class RunTest(unittest.TestCase):
    def test_one_worker_runs_in_process(self):
        out = run("greedy", "random", games=1, seed=0, workers=1, commit="abc1234")
        self.assertEqual(out["games"], 1)
        self.assertEqual(out["commit"], "abc1234")

    def test_no_workers_rejected(self):
        for workers in (0, -1):
            with self.subTest(workers=workers), self.assertRaisesRegex(ValueError, "at least 1"):
                run("greedy", "random", games=1, seed=0, workers=workers)


if __name__ == "__main__":
    unittest.main()
