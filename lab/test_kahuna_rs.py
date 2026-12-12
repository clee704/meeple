"""Fast checks of the Rust port; skipped without the kahuna_rs wheel. The
full sweep is `lab/check_kahuna_rs.py`.

    uv run --no-project --python 3.14 --with lab/kahuna_rs/wheels/<wheel> \
        python -m unittest lab.test_kahuna_rs
"""

import importlib.util
import random
import unittest

from lab import _env  # noqa: F401
from meeple.games.kahuna.engine import KahunaGame

HAVE_RS = importlib.util.find_spec("kahuna_rs") is not None
if HAVE_RS:
    import kahuna_rs

    from lab import check_kahuna_rs as check
    from lab.rs_agent import RSAgent, history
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

    def test_seconds_budget_stops_early(self):
        s = check.state_after(check.positions([_random_game(0)], 1, seed=2)[0])
        agent = RSAgent(iterations=10**9, seconds=0.05)
        agent.select_action(s, random.Random(0))
        self.assertLess(agent.last_iterations, 10**9)


if __name__ == "__main__":
    unittest.main()
