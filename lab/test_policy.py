"""Information boundaries and prediction checks for the simulated opponent."""

import math
import unittest

from lab._env import have_kahuna_rs

HAVE_RS = have_kahuna_rs()
if HAVE_RS:
    import kahuna_rs

    from lab.check_kahuna_rs import state_after
    from lab.policy_eval import reply, score, teacher_scores
    from lab.policy_matches import pair, summarize
    from lab.rs_agent import RSAgent, load_policy


@unittest.skipUnless(HAVE_RS, "needs the kahuna_rs wheel")
class PolicyTest(unittest.TestCase):
    def setUp(self):
        self.params = load_policy(1)

    def probabilities(self, history):
        moves = kahuna_rs.policy_probs(history, *self.params)
        self.assertEqual([a for a, _ in moves], state_after(history).legal_actions())
        self.assertAlmostEqual(sum(p for _, p in moves), 1, places=5)
        return moves

    def test_private_information_cannot_change_a_reply(self):
        # Both #40 probes and a private hand-limit discard. Compare against
        # an independent search with its own seed at the identical decision.
        reference = RSAgent(iterations=512, c=2, leaf="nn", mast_eps=0.25, nst=4)
        for pair in (
            [
                [1, 2, 5, x, 4, 5, 3, 7, 11, 27, 7, 16, 136, 10, 135, 6, 137, 9, 12, 139]
                for x in (8, 0)
            ],
            [[x, 4, 5, 0, 3, 7, 9, 10, 11, 139] for x in (8, 0)],
            [
                [1, 4, 5, 0, 3, 7, 2, 9, 10, 135, 6, 135, 11, 135, 8, 135, 2, x, 135, 6]
                for x in (141, 144)
            ],
        ):
            left, right = pair
            a, b = map(state_after, pair)
            mover = a.current_player()
            self.assertEqual(a.information_state_key(mover), b.information_state_key(mover))
            self.assertNotEqual(
                a.information_state_key(1 - mover), b.information_state_key(1 - mover)
            )
            self.assertEqual(kahuna_rs.policy_inputs(left), kahuna_rs.policy_inputs(right))
            self.assertEqual(self.probabilities(left), self.probabilities(right))
            self.assertEqual(
                reference._searcher.search(left, 52), reference._searcher.search(right, 52)
            )

    def test_face_up_take_matters_after_refill(self):
        left, right = [[1, 4, 5, 0, 3, 7, x, 9, 10, 136, 11] for x in (8, 0)]
        self.assertEqual(state_after(left).face_up, state_after(right).face_up)
        self.assertNotEqual(self.probabilities(left), self.probabilities(right))

    def test_conflicting_search_modes(self):
        with self.assertRaisesRegex(ValueError, "unknown opponent policy"):
            RSAgent(policy=999)
        for option in ({"mo": True}, {"ov": 0.25}, {"cheat": True}):
            with self.assertRaisesRegex(ValueError, "policy"):
                RSAgent(policy=1, **option)

    def test_rollout_modes_reach_distinct_searches(self):
        history = [1, 4, 5, 0, 3, 7, 9, 10, 11]
        with self.assertRaisesRegex(ValueError, "needs an opponent policy"):
            RSAgent(rollout="policy")
        results = []
        for options in ({}, {"rollout": "policy"}, {"rollout_plies": 0}):
            search = RSAgent(iterations=100, policy=1, **options)._searcher
            result = search.search(history, 37)
            self.assertEqual(result, search.search(history, 37))
            self.assertNotIn(result, results)
            results.append(result)

    def test_policy_versions_use_distinct_weights(self):
        history = [1, 4, 5, 0, 3, 7, 9, 10, 11]
        results = []
        for version in (1, 2, 3):
            agent = RSAgent(iterations=128, policy=version, rollout="policy")
            result = agent._searcher.search(history, 37)
            self.assertNotIn(result, results)
            results.append(result)

    def test_root_only_choices_share_simulations_but_rank_moves_differently(self):
        history = [1, 4, 5, 0, 3, 7, 9, 10, 11]
        results = []
        for mode in ("root_mean", "root_visits"):
            agent = RSAgent(
                iterations=128,
                policy=1,
                rollout=mode,
                leaf="nn",
                nn="lab/nn/leaf-v4-search.bin",
                c=2,
            )
            results.append(agent._searcher.search(history, 4))
        (mean, _, stats), (visits, _, other) = results
        self.assertEqual(stats, other)
        counts = {a: n for a, n, _ in stats}
        values = {a: reward / n for a, n, reward in stats}
        self.assertEqual(values[mean], max(values.values()))
        self.assertEqual(counts[visits], max(counts.values()))
        self.assertLess(counts[mean], counts[visits])

    def test_prediction_splits_top_ties(self):
        self.assertEqual(score({1: 0.5, 2: 0.5}, 2)[0], 0.5)
        self.assertEqual(score({1: 0.6, 2: 0.4}, 2)[0], 0)

    def test_teacher_scores_use_each_movers_history(self):
        history = [1, 4, 5, 0, 3, 7, 2, 9, 10, 27, 136, 11, 139]
        game = {"actions": history, "decisions": [{"t": 9, "p": 0}, {"t": 12, "p": 1}]}
        first = dict(self.probabilities(history[:9]))
        second = dict(self.probabilities(history[:12]))
        _, loss = teacher_scores(game, self.params)
        self.assertAlmostEqual(loss, -math.log(first[27] * second[139]) / 2)
        with self.assertRaisesRegex(ValueError, "logged searches"):
            teacher_scores({"actions": history, "decisions": []}, self.params)

    def test_reply_skips_consecutive_moves_and_includes_refill(self):
        actions = [1, 4, 5, 0, 3, 7, 2, 9, 10, 27, 136, 11, 139]
        record = {
            "actions": actions,
            "decisions": [{"t": 9, "p": 0}, {"t": 10, "p": 0}, {"t": 12, "p": 1}],
            "index": 0,
        }
        self.assertEqual(reply(record, 1), 12)
        self.assertIsNone(reply(record, 0))

    def test_match_scores_both_seats_for_the_policy(self):
        from lab.tournament import play_game

        # Index 1 starts the first agent in seat 1. Check the score on
        # both legs against the engine winners from the logged games.
        first, second, *_ = pair(("random", "iterations=10", 5, 1))
        spec = "rs:iterations=10,c=2,leaf=nn,mast_eps=0.25,nst=4,policy=1"
        games = [
            play_game((a, b, 5, 1, True))["game"] for a, b in [(spec, "random"), ("random", spec)]
        ]
        self.assertEqual(games[0]["actions"][:9], games[1]["actions"][:9])
        for seat, result, game in zip((1, 0), (first, second), games, strict=True):
            winner = game["winner"]
            self.assertEqual(result, 0.5 if winner is None else float(seat == winner))

    def test_match_interval_counts_deals_as_independent(self):
        result = summarize([(1, 0, 1, 1, 1, 1), (0.5, 0.5, 1, 1, 1, 1)])
        self.assertEqual(result["draws"], 2)
        self.assertEqual(result["score"], 0.5)
        self.assertIsNone(result["pair_ci95"])  # no variation across pairs
