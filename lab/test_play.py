"""Checks of the lobby opponent choice in `lab/play.py`.

uv run --no-project --python 3.14 --with fastapi --with uvicorn --with httpx \\
  python -m unittest lab.test_play
"""

import asyncio
import sys
import types
import unittest
from unittest import mock

try:
    from fastapi.testclient import TestClient

    from lab.play import DEFAULT_AGENTS, BotStore, _play_bots, main
    from lab.tournament import SAMPLER, seat
    from meeple.web.app import create_app
except ImportError as e:  # fastapi/uvicorn/httpx are not lab requirements
    raise unittest.SkipTest(str(e)) from None

import meeple.games  # noqa: F401  registers Kahuna


class DefaultAgentsTest(unittest.TestCase):
    def test_names_fit_an_exact_wheel(self):
        exact = types.SimpleNamespace(EXACT_SAMPLER=True, SAMPLER=SAMPLER)
        with mock.patch.dict(sys.modules, {"kahuna_rs": exact}):
            for agent in DEFAULT_AGENTS:
                self.assertEqual(seat(agent, "2026-12-12T12:00:00")[1], agent)


class BuildSeatTest(unittest.TestCase):
    def test_build_seats_are_refused(self):
        argv = ["lab.play", "--agent", "greedy@dc12b4f"]
        with (
            mock.patch.object(sys, "argv", argv),
            self.assertRaisesRegex(SystemExit, "plays only in lab.tournament"),
        ):
            main()


class OpponentTest(unittest.TestCase):
    def setUp(self):
        self.store = BotStore(specs={"greedy": "greedy", "random": "random"})
        self.client = TestClient(create_app(self.store, frontend_dist=None))

    def _create(self, **body):
        return self.client.post("/api/matches", json={"game_id": "kahuna", **body})

    def _opponent(self, created):
        state = self.client.get(
            f"/api/matches/{created['match_id']}/state",
            headers={"x-seat-token": created["token"]},
        )
        return state.json()["opponent_name"]

    def test_lobby_offers_the_opponents_only_for_kahuna(self):
        games = {g["game_id"]: g for g in self.client.get("/api/games").json()}
        self.assertEqual(games["kahuna"]["opponents"], ["greedy", "random"])
        self.assertEqual(games["kuhn"]["opponents"], [])
        kuhn = {"game_id": "kuhn"}
        self.assertEqual(self._create(**kuhn, opponent="greedy").status_code, 422)
        self.assertEqual(self._create(**kuhn).status_code, 201)
        self.assertEqual(self.store.bots, {})

    def test_chosen_opponent_takes_the_other_seat(self):
        self.assertEqual(self._opponent(self._create(opponent="random").json()), "random")
        self.assertEqual(self._opponent(self._create().json()), "greedy")
        self.assertEqual(len(self.store.bots), 2)

    def test_unknown_opponent_is_rejected(self):
        self.assertEqual(self._create(opponent="nobody").status_code, 422)
        self.assertEqual(self.store.bots, {})


class _Failing:
    def select_action(self, state, rng):
        raise RuntimeError("agent bug")


def _run_bots(store, seconds=0.5):
    async def run():
        task = asyncio.create_task(_play_bots(store))
        await asyncio.sleep(seconds)
        task.cancel()

    asyncio.run(run())


class BotLoopTest(unittest.TestCase):
    def setUp(self):
        self.store = BotStore(specs={"greedy": "greedy"})

    def _bot_to_move(self):
        match, _ = self.store.create("kahuna")
        seat, _, rng = self.store.bots[match.match_id]
        while match.state.current_player() != seat:
            match.apply(1 - seat, match.state.legal_actions()[0])
        return match, seat, rng

    def test_failing_agent_still_moves(self):
        match, seat, rng = self._bot_to_move()
        self.store.bots[match.match_id] = (seat, _Failing(), rng)
        version = match.version
        _run_bots(self.store)
        self.assertGreater(match.version, version)
        self.assertIn(match.match_id, self.store.bots)

    def test_bots_leave_with_their_matches(self):
        finished, seat, _ = self._bot_to_move()
        finished.leave(1 - seat)
        evicted, _, _ = self._bot_to_move()
        del self.store._matches[evicted.match_id]
        _run_bots(self.store)
        self.assertEqual(self.store.bots, {})


if __name__ == "__main__":
    unittest.main()
