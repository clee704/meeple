"""Checks of play against a build of another commit (`lab/builds.py`);
skipped without the kahuna_rs wheel or a build of HEAD
(`python3 -m lab.builds prepare HEAD`).

    uv run --no-project --python 3.14 --with lab/kahuna_rs/wheels/<wheel> \
        python -m unittest lab.test_builds
"""

import unittest

from lab import versions
from lab._env import have_kahuna_rs
from lab.builds import BUILDS, FIRST_EXACT, FIRST_SAMPLER, prepare, sampler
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
        line = run(f"rs:iterations=200@{OLD}", "rs:iterations=200", 1, 0, 1)
        self.assertEqual((line["a_name"], line["a_exact"]), ("fit-200-c1", False))
        self.assertEqual((line["b_name"], line["b_exact"]), ("fit-200-c1-exact", True))


@unittest.skipUnless(HEAD is not None, "needs the git history")
class PrepareTest(unittest.TestCase):
    def test_refuses_wheels_without_sampler(self):
        self.assertEqual(FIRST_SAMPLER, versions.EXACT_COMMIT)
        for rev in (FIRST_EXACT, f"{FIRST_SAMPLER}^"):
            with self.assertRaisesRegex(SystemExit, "does not report SAMPLER"):
                prepare(rev)


if __name__ == "__main__":
    unittest.main()
