"""Checks of the rule agents in `lab/rules.py`.

python3 -m unittest lab.test_rules
"""

import unittest

from lab import _env  # noqa: F401
from lab.rules import RULES
from lab.tournament import play_game


class RulesTest(unittest.TestCase):
    def test_rule_agent_plays_full_games(self):
        for name in RULES:
            for i in range(2):
                row = play_game((f"rules:{name}", "greedy", 11, i, False))
                self.assertIn(row["result"], {"win", "loss", "draw"})


if __name__ == "__main__":
    unittest.main()
