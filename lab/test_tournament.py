"""Checks of the match runner in `lab/tournament.py`.

python3 -m unittest lab.test_tournament
"""

import unittest

from lab.ismcts import ISMCTSAgent
from lab.tournament import make_agent, resolve, run

PARALLEL = "ismcts:iterations=20,trees=2,parallel=1"


class ResolveTest(unittest.TestCase):
    def test_bare_kinds_keep_their_defaults(self):
        for kind in ("ismcts", "rs", "llm"):
            self.assertEqual(resolve(kind), kind)
        self.assertIsInstance(make_agent("ismcts"), ISMCTSAgent)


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
