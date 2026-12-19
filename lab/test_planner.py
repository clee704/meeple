"""Search at the same information set must give the same distribution."""

import unittest

from lab._env import have_kahuna_rs
from lab.tournament import make_agent, play_game


@unittest.skipUnless(have_kahuna_rs(), "needs the kahuna_rs wheel")
class PlannerTest(unittest.TestCase):
    def test_sampled_action_and_all_values_ignore_private_cards(self):
        hands = ([1, 4, 5, x, 3, 7, 9, 10, 11] for x in (0, 8))
        left, right = hands
        for method in ("gravel", "ataraxos", "turn", "mean", "race", "paired", "halve"):
            planner = make_agent(f"plan:method={method},budget=4,width=2")
            result = planner.decide(left, 23)
            self.assertEqual(result, planner.decide(right, 23))
            action, rows = result
            self.assertIn(action, [a for a, _, prob in rows if prob > 0])
            self.assertAlmostEqual(sum(prob for _, _, prob in rows), 1.0)

    def test_real_game_with_new_agents_in_both_seats(self):
        a = "plan:method=gravel,budget=1,width=1,plies=0"
        b = "plan:method=ataraxos,budget=16,belief=0"
        first = play_game((a, b, 500, 0, True))["game"]
        self.assertEqual(first, play_game((a, b, 500, 0, True))["game"])
        self.assertGreater(len(first["actions"]), 30)

    def test_rejects_bad_configuration_and_incomplete_deals(self):
        with self.assertRaisesRegex(ValueError, "positive step"):
            make_agent("plan:method=ataraxos,budget=30,eta=0")
        p = make_agent("plan:method=gravel,budget=2")
        with self.assertRaisesRegex(ValueError, "player decision"):
            p.decide([1, 2], 42)
