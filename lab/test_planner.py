"""Search at the same information set must give the same distribution."""

import unittest

from lab._env import have_kahuna_rs
from lab.tournament import make_agent, play_game
from meeple.games.kahuna.engine import DRAW_BLIND


@unittest.skipUnless(have_kahuna_rs(), "needs the kahuna_rs wheel")
class PlannerTest(unittest.TestCase):
    def test_replication_multiplies_only_work_and_counts_comparisons_once(self):
        from lab.plan_study import GROUPS, THRESHOLD, scale

        self.assertEqual(
            scale("plan:method=gravel,budget=8,width=2,plies=2,eta=120"),
            "plan:method=gravel,budget=40,width=2,plies=2,eta=120",
        )
        self.assertEqual(scale("rs:policy=3,iterations=960"), "rs:policy=3,iterations=4800")
        pairs = [(seed, a, b) for seed, matches in GROUPS.values() for a, b in matches]
        self.assertEqual(len(set(pairs)), len(pairs))
        self.assertAlmostEqual(len(pairs) * 2 / THRESHOLD, 0.05)
        for _, a, b in pairs:
            self.assertNotEqual(a, b)
            for s in (a, b):
                make_agent(s)

    def test_follow_up_keeps_opponents_fixed_and_uses_new_seeds(self):
        from lab.plan_study import EFFICIENCY, EFFICIENCY_THRESHOLD, GROUPS, THRESHOLD

        self.assertEqual((THRESHOLD, EFFICIENCY_THRESHOLD), (680, 160))
        used = {seed for seed, _ in GROUPS.values()}
        (s1, half), (s2, full) = EFFICIENCY.values()
        self.assertEqual(len({s1, s2} - used), 2)
        for (a, b), (c, d) in zip(half, full, strict=True):
            self.assertEqual(make_agent(a).budget * 2, make_agent(c).budget)
            self.assertEqual(b, d)

    def test_variance_interval_pairs_the_two_estimates_per_game(self):
        from lab.plan_variance import summarize

        # Constant within-game change, despite different noise levels across games.
        r = summarize([(0.25, 0.125), (0.5, 0.375)])
        self.assertEqual(r["approx_ci95"], [-0.125, -0.125])
        self.assertEqual((r["independent"], r["coupled"]), (0.375, 0.25))

    def test_sampled_action_and_all_values_ignore_private_cards(self):
        hands = ([1, 4, 5, x, 3, 7, 9, 10, 11] for x in (0, 8))
        left, right = hands
        for method in (
            "gravel",
            "ataraxos",
            "turn",
            "mean",
            "race",
            "paired",
            "halve",
            "shallow",
            "learned",
            "coupled",
        ):
            planner = make_agent(f"plan:method={method},budget=4,width=2")
            result = planner.decide(left, 23)
            self.assertEqual(result, planner.decide(right, 23))
            action, rows = result
            self.assertIn(action, [a for a, _, prob in rows if prob > 0])
            self.assertAlmostEqual(sum(prob for _, _, prob in rows), 1.0)

    def test_equal_allocation_uses_the_same_full_sample_as_ataraxos(self):
        # With zero extra plies, bridging has no randomness after the deal.
        h = [1, 4, 5, 0, 3, 7, 9, 10, 11]
        values = []
        for method in ("ataraxos", "coupled"):
            p = make_agent(f"plan:method={method},budget=144,plies=0")
            _, rows = p.decide(h, 11)
            values.append({a: q for a, q, _ in rows if a < DRAW_BLIND})
        self.assertGreater(len(values[0]), 1)
        for a, q in values[0].items():
            self.assertAlmostEqual(q, values[1][a], places=12)

    def test_learned_gravel_reduces_to_ataraxos_at_one_update(self):
        h = [1, 4, 5, 0, 3, 7, 9, 10, 11, 135, 2]
        a = make_agent("plan:method=ataraxos,budget=256")
        b = make_agent("plan:method=learned,budget=256,width=1")
        left, right = a.decide(h, 42), b.decide(h, 42)
        self.assertEqual(left[0], right[0])
        for x, y in zip(left[1], right[1], strict=True):
            self.assertEqual(x[0], y[0])
            self.assertAlmostEqual(x[1], y[1], places=12)
            self.assertAlmostEqual(x[2], y[2], places=12)

    def test_one_ply_sequence_average_matches_the_closed_form(self):
        import math

        import kahuna_rs

        from lab.rs_agent import load_policy

        h = [1, 4, 5, 0, 3, 7, 9, 10, 11]
        p = make_agent("plan:method=shallow,budget=32,width=3,eta=4,alpha=0.25")
        _, rows = p.decide(h, 11)
        prior = dict(kahuna_rs.policy_probs(h, *load_policy(3)))
        expected = dict.fromkeys(prior, 0.0)
        for k in range(1, 4):
            power = 0.5**k
            mass = {a: prior[a] ** power * math.exp((1 - power) * q / 0.25) for a, q, _ in rows}
            for a in prior:
                expected[a] += mass[a] / sum(mass.values()) / 3
        for a, _, prob in rows:
            self.assertAlmostEqual(prob, expected[a], places=10)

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
