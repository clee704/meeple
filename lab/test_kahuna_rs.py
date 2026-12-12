"""Fast checks of the Rust port; skipped without the kahuna_rs wheel. The
full sweep is `lab/check_kahuna_rs.py`.

    uv run --no-project --python 3.14 --with lab/kahuna_rs/wheels/<wheel> \
        python -m unittest lab.test_kahuna_rs
"""

import importlib.util
import random
import struct
import unittest

from lab import _env  # noqa: F401
from meeple.games.kahuna.engine import KahunaGame

HAVE_RS = importlib.util.find_spec("kahuna_rs") is not None
if HAVE_RS:
    import kahuna_rs

    from lab import check_kahuna_rs as check
    from lab.rs_agent import NN_WEIGHTS, RSAgent, history, load_nn
    from lab.tournament import make_agent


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
        for spec in (
            "rs:iterations=200,leaf=fit",
            "rs:iterations=200,mo=1",
            "rs:iterations=200,cheat=1",
            "rs:iterations=200,leaf=nn",
            "rs:iterations=200,leaf=nn,rollout_plies=0",
        ):
            agent = make_agent(spec)
            self.assertIsInstance(agent, RSAgent)
            for i, actions in enumerate(check.positions(games, 5, seed=1)):
                s = check.state_after(actions)
                a = agent.select_action(s, random.Random(i))
                self.assertIn(a, s.legal_actions())
                self.assertEqual(agent.last_iterations, 200)
                visits = sum(ch.visits for ch in agent.last_root.children.values())
                self.assertEqual(visits, 200, spec)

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

    def test_seconds_budget_stops_early(self):
        s = check.state_after(check.positions([_random_game(0)], 1, seed=2)[0])
        agent = RSAgent(iterations=10**9, seconds=0.05)
        agent.select_action(s, random.Random(0))
        self.assertLess(agent.last_iterations, 10**9)


if __name__ == "__main__":
    unittest.main()
