"""Checks of play against a build of another commit (`lab/builds.py`);
skipped without the kahuna_rs wheel or a build of HEAD
(`python3 -m lab.builds prepare HEAD`).

    uv run --no-project --python 3.14 --with lab/kahuna_rs/wheels/<wheel> \
        python -m unittest lab.test_builds
"""

import os
import unittest
from unittest import mock

from lab import versions
from lab._env import have_kahuna_rs
from lab.builds import BUILDS, FIRST_EXACT, FIRST_SAMPLER, driver, prepare, sampler
from lab.tournament import git_commit, play_game, run

HEAD = git_commit()
OLD = "dc12b4f"  # before the exact sampler, so without `SAMPLER` or `EXACT_SAMPLER`
BUILT = HEAD is not None and (BUILDS / HEAD / "BUILD.json").exists()


@unittest.skipUnless(have_kahuna_rs() and BUILT, "needs the kahuna_rs wheel and a build of HEAD")
class BuildGameTest(unittest.TestCase):
    def test_build_plays_as_in_process(self):
        # Both seats; `rs:` logs values and root stats, so those replies are compared too.
        spec = "rs:iterations=300"
        for index in (0, 1):
            built = play_game((f"{spec}@{HEAD}", spec, 7, index, True))["game"]
            local = play_game((spec, spec, 7, index, True))["game"]
            self.assertEqual(built.pop("a"), f"{spec}@{HEAD}")
            local.pop("a")
            self.assertEqual(built, local)

    def test_build_reports_its_sampler(self):
        import kahuna_rs

        self.assertEqual(sampler(HEAD), (kahuna_rs.SAMPLER, kahuna_rs.EXACT_SAMPLER))


@unittest.skipUnless(
    have_kahuna_rs() and (BUILDS / OLD / "BUILD.json").exists(),
    f"needs the kahuna_rs wheel and a build of {OLD}",
)
class OldBuildTest(unittest.TestCase):
    def test_old_build_named_without_exact(self):
        line = run(versions.spec("fit-200-c1") + f"@{OLD}", "rs:iterations=200", 1, 0, 1)
        self.assertEqual((line["a_name"], line["a_exact"]), ("fit-200-c1", False))
        self.assertEqual((line["b_name"], line["b_exact"]), ("fit-200-c1-exact", True))

    def test_two_seats_of_one_build(self):
        # Random plays alike in the build and here from the same seed, so
        # moving it into the build must leave the game unchanged; an agent or
        # random generator shared between the seats would not.
        spec = f"rs:iterations=50@{OLD}"
        for index in (0, 1):
            both = play_game((spec, f"random@{OLD}", 3, index, True))["game"]
            one = play_game((spec, "random", 3, index, True))["game"]
            self.assertTrue(both["decisions"])
            self.assertEqual(both["actions"], one["actions"])
            self.assertEqual(both["decisions"], one["decisions"])


@unittest.skipUnless(HEAD is not None, "needs the git history")
class PrepareTest(unittest.TestCase):
    def test_refuses_wheels_without_sampler(self):
        self.assertEqual(FIRST_SAMPLER, versions.EXACT_COMMIT)
        for rev in (FIRST_EXACT, f"{FIRST_SAMPLER}^"):
            with self.assertRaisesRegex(SystemExit, "does not report SAMPLER"):
                prepare(rev)


class DriverCacheTest(unittest.TestCase):
    def test_forked_worker_starts_its_own_driver(self):
        with (
            mock.patch("lab.builds.Driver", side_effect=lambda commit: object()),
            mock.patch.dict("lab.builds._drivers", clear=True),
        ):
            parent = driver(OLD)
            self.assertIs(driver(OLD), parent)
            with mock.patch("os.getpid", return_value=os.getpid() + 1):
                self.assertIsNot(driver(OLD), parent)


if __name__ == "__main__":
    unittest.main()
