"""Fast checks of the Rust port; skipped without the kahuna_rs wheel. The
full sweep is `lab/check_kahuna_rs.py`.

    uv run --no-project --python 3.14 --with lab/kahuna_rs/wheels/<wheel> \
        python -m unittest lab.test_kahuna_rs
"""

import importlib.machinery
import importlib.util
import json
import random
import struct
import sys
import tempfile
import types
import unittest
from unittest import mock

from lab._env import have_kahuna_rs
from meeple.games.kahuna.engine import KahunaGame

HAVE_RS = have_kahuna_rs()
HAVE_NUMPY = importlib.util.find_spec("numpy") is not None
if HAVE_RS:
    import kahuna_rs

    from lab import check_kahuna_rs as check
    from lab.rs_agent import NN_WEIGHTS, RSAgent, history, load_nn
    from lab.tactics import Report
    from lab.tournament import make_agent, play_game


def _random_game(seed: int) -> list[int]:
    rng = random.Random(seed)
    s = KahunaGame().new_initial_state()
    while not s.is_terminal():
        if s.current_player() < 0:
            o, p = zip(*s.chance_outcomes(), strict=True)
            s = s.apply_action(rng.choices(o, p)[0])
        else:
            s = s.apply_action(rng.choice(s.legal_actions()))
    return history(s)


def _random_prefix(seed: int, decisions: int) -> list[int]:
    """The history after `decisions` random player moves of a seeded game."""
    rng = random.Random(seed)
    s = KahunaGame().new_initial_state()
    n = 0
    while not s.is_terminal():
        if s.current_player() < 0:
            o, p = zip(*s.chance_outcomes(), strict=True)
            s = s.apply_action(rng.choices(o, p)[0])
        elif n >= decisions:
            break
        else:
            s = s.apply_action(rng.choice(s.legal_actions()))
            n += 1
    return history(s)


@unittest.skipUnless(HAVE_RS, "kahuna_rs wheel not installed")
class KahunaRsTest(unittest.TestCase):
    def test_engine_matches_python(self):
        for seed in range(20):
            _, step, fields = check.check_game(_random_game(seed))
            self.assertIsNone(step, f"seed {seed} step {step}: {fields}")

    def test_illegal_history_raises(self):
        with self.assertRaises(ValueError):
            kahuna_rs.trace([99])  # the first deal is a chance outcome: an island index

    def test_resampled_worlds_match_observations(self):
        games = [_random_game(seed) for seed in range(5)]
        for i, actions in enumerate(check.positions(games, 10, seed=0)):
            for viewer in (0, 1):
                sample = kahuna_rs.resample(actions, viewer, i)
                self.assertTrue(check.replays_consistently(actions, viewer, sample))

    def test_agent_plays_legal_moves(self):
        games = [_random_game(seed) for seed in range(3)]
        # The root player's tree gets every iteration, except the
        # opponent-view blocks under `ov`: of 13 blocks of 16, blocks 1, 3,
        # ..., 11.
        for spec, root_visits in (
            ("rs:iterations=200,leaf=fit", 200),
            ("rs:iterations=200,mo=1", 200),
            ("rs:iterations=200,cheat=1", 200),
            ("rs:iterations=200,mast_island=1,nst=2", 200),
            ("rs:iterations=200,mo=1,nst=2,ov=0.5", 200 - 6 * 16),
            ("rs:iterations=200,leaf=nn", 200),
            ("rs:iterations=200,leaf=nn,policy=1,nst=4", 200),
            ("rs:iterations=200,leaf=nn,rollout_plies=0", 200),
        ):
            agent = make_agent(spec)
            self.assertIsInstance(agent, RSAgent)
            for i, actions in enumerate(check.positions(games, 5, seed=1)):
                s = check.state_after(actions)
                a = agent.select_action(s, random.Random(i))
                self.assertIn(a, s.legal_actions())
                self.assertEqual(agent.last_iterations, 200)
                visits = sum(v for v, _ in agent.last_stats.values())
                self.assertEqual(visits, root_visits, spec)

    def test_margin_weight_omits_win_rate(self):
        s = check.state_after(check.positions([_random_game(0)], 1, seed=1)[0])
        for weight, logged in ((0.0, True), (0.5, False)):
            agent = make_agent(f"rs:iterations=50,margin_weight={weight}")
            agent.select_action(s, random.Random(0))
            self.assertEqual(agent.last_value is not None, logged)

    def test_nn_logit_matches_python_forward(self):
        sizes, weights = load_nn(NN_WEIGHTS)
        actions = _random_game(7)
        raw, movers, _, _ = kahuna_rs.encode_game(actions)
        n = kahuna_rs.NUM_INPUTS
        xs = [struct.unpack_from(f"<{n}f", raw, 4 * n * k) for k in range(len(movers))]
        prefixes = []
        for i in range(1, len(actions) + 1):
            s = check.state_after(actions[:i])
            if not s.is_terminal() and s.current_player() >= 0:
                prefixes.append(actions[:i])
        self.assertEqual(len(prefixes), len(xs))
        for k in range(0, len(xs), 25):
            a, at = list(xs[k]), 0
            for i, (fan_in, fan_out) in enumerate(zip(sizes, sizes[1:], strict=False)):
                w, b = weights[at : at + fan_in * fan_out], weights[at + fan_in * fan_out :]
                at += fan_in * fan_out + fan_out
                a = [
                    b[o] + sum(w[o * fan_in + j] * a[j] for j in range(fan_in))
                    for o in range(fan_out)
                ]
                if i < len(sizes) - 2:
                    a = [max(v, 0.0) for v in a]
            self.assertAlmostEqual(
                kahuna_rs.nn_logit(prefixes[k], sizes, weights), a[0], delta=1e-4
            )

    def test_forced_move_leaves_no_stats(self):
        # Seed 1 after 113 random decisions is a known forced move.
        s = check.state_after(_random_prefix(1, 113))
        legal = s.legal_actions()
        self.assertEqual(len(legal), 1)
        agent = RSAgent(iterations=10)
        agent.last_stats = {0: (1, 0.0)}
        self.assertEqual(agent.select_action(s, random.Random(0)), legal[0])
        self.assertIsNone(agent.last_stats)

    def test_game_log_replays(self):
        game = play_game(("rs:iterations=30", "greedy", 3, 1, True))["game"]
        self.assertTrue(game["decisions"])
        by_t = {d["t"]: d for d in game["decisions"]}
        s = KahunaGame().new_initial_state()
        for t, a in enumerate(game["actions"]):
            d = by_t.get(t)
            if d is not None:
                self.assertEqual(s.current_player(), d["p"])
                self.assertEqual(s.current_player(), game["a_seat"])
                visits = {act: v for act, v, _ in d["stats"]}
                self.assertEqual(visits[a], max(visits.values()))
            s = s.apply_action(a)
        self.assertTrue(s.is_terminal())
        self.assertEqual(list(s.scores), game["scores"])
        self.assertEqual(s.winner(), game["winner"])

    def test_tactics_report(self):
        report = Report()
        for i in range(2):
            report.add_game(play_game(("rs:iterations=30", "greedy", 5, i, True))["game"], 2)
        text = report.markdown(positions=3)
        self.assertIn("- Games: 2;", text)
        self.assertIn("## Turn shape by round", text)

    def test_rules_pick_by_base_visits(self):
        row = play_game(("rules:take3@rs:iterations=30", "greedy", 11, 0, False))
        self.assertIn(row["result"], {"win", "loss", "draw"})
        agent = make_agent("rules:take3@rs:iterations=30")
        s = check.state_after(_random_prefix(2, 40))
        agent._base.last_stats = {3: (5, 0.0), 7: (9, 0.0), 8: (20, 0.0)}
        self.assertEqual(agent._preferred(s, [3, 7]), 7)

    @unittest.skipUnless(HAVE_NUMPY, "needs numpy")
    def test_logged_values_align_with_positions(self):
        from lab import nn_data

        game = play_game(("rs:iterations=100", "greedy", 3, 0, True))["game"]
        values = game["values"]
        searched = {d["t"]: d for d in game["decisions"]}
        self.assertEqual([t for t, _ in values], sorted(searched))
        for t, v in values:
            # The chosen action's mean reward in [-1, 1], as a win rate.
            stats = {a: r for a, _, r in searched[t]["stats"]}
            self.assertAlmostEqual(v, (stats[game["actions"][t]] + 1) / 2, delta=1e-3)
        with tempfile.TemporaryDirectory() as tmp:
            path = f"{tmp}/game.jsonl"
            with open(path, "w") as f:
                f.write(json.dumps(game) + "\n")
            data = nn_data.build([path])
            search, mover = data["search"], data["mover"]
            have = [k for k in range(len(search)) if search[k] == search[k]]
            self.assertEqual(len(have), len(values))
            for k, (t, v) in zip(have, values, strict=True):
                self.assertAlmostEqual(float(search[k]), v, places=5)
                self.assertEqual(mover[k], searched[t]["p"])
            # A value off a decision (here a chance outcome) fails the check.
            game["values"] = [[0, 0.5]]
            with self.assertRaises(AssertionError):
                nn_data.search_values(game, len(search))

    def test_seconds_budget_stops_early(self):
        s = check.state_after(check.positions([_random_game(0)], 1, seed=2)[0])
        agent = RSAgent(iterations=10**9, seconds=0.05)
        agent.select_action(s, random.Random(0))
        self.assertLess(agent.last_iterations, 10**9)


class HaveKahunaRsTest(unittest.TestCase):
    """The gate skips only when no built extension is installed."""

    def gate(self, spec, module):
        with (
            mock.patch("importlib.util.find_spec", return_value=spec),
            mock.patch.dict(sys.modules, {"kahuna_rs": module}),
        ):
            return have_kahuna_rs()

    def test_skips_without_extension(self):
        self.assertFalse(self.gate(None, None))
        namespace = importlib.machinery.ModuleSpec("kahuna_rs", None, is_package=True)
        self.assertFalse(self.gate(namespace, None))

    def test_broken_extension_fails(self):
        origin = "/site/kahuna_rs/__init__.py"
        spec = importlib.machinery.ModuleSpec("kahuna_rs", None, origin=origin)
        with self.assertRaises(ImportError):  # sys.modules None: import fails
            self.gate(spec, None)
        with self.assertRaisesRegex(ImportError, "Searcher"):
            self.gate(spec, types.ModuleType("kahuna_rs"))


if __name__ == "__main__":
    unittest.main()
