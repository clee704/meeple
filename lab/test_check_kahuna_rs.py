"""Exit status of the engine parity check; skipped without the kahuna_rs wheel.

python3 -m unittest lab.test_check_kahuna_rs
"""

import contextlib
import io
import unittest
from unittest import mock

from lab import _env  # noqa: F401

# Without the wheel, `unittest discover -s lab` imports the Rust source
# directory lab/kahuna_rs/ as a namespace package, so check for the API.
try:
    import kahuna_rs

    HAVE_RS = hasattr(kahuna_rs, "Searcher")
except ImportError:
    HAVE_RS = False

if HAVE_RS:
    from lab import check_kahuna_rs as check
    from lab.tournament import play_game


@unittest.skipUnless(HAVE_RS, "needs the kahuna_rs wheel")
class EngineCheckTest(unittest.TestCase):
    def setUp(self):
        self.games = [play_game(("greedy", "random", 0, 0, True))["game"]["actions"]]

    def run_engine(self, games):
        with contextlib.redirect_stdout(io.StringIO()):
            check.run_engine(games)

    def test_matching_games_pass(self):
        self.run_engine(self.games)

    def test_mismatch_fails(self):
        with (
            mock.patch.object(check, "check_game", return_value=(3, 2, ["to_move 0/1"])),
            self.assertRaises(SystemExit) as cm,
        ):
            self.run_engine(self.games)
        self.assertEqual(cm.exception.code, 1)

    def test_no_games_fails(self):
        with self.assertRaises(SystemExit) as cm:
            self.run_engine([])
        self.assertIn("no games", cm.exception.code)


if __name__ == "__main__":
    unittest.main()
