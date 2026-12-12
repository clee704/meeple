"""Checks of the lobby opponent choice in `lab/play.py`.

uv run --no-project --python 3.14 --with fastapi --with uvicorn --with httpx \\
  python -m unittest lab.test_play
"""

import unittest

try:
    from fastapi.testclient import TestClient

    from lab.play import BotStore
    from meeple.web.app import create_app
except ImportError as e:  # fastapi/uvicorn/httpx are not lab requirements
    raise unittest.SkipTest(str(e)) from None

import meeple.games  # noqa: F401  registers Kahuna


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

    def test_lobby_offers_the_opponents(self):
        games = {g["game_id"]: g for g in self.client.get("/api/games").json()}
        self.assertEqual(games["kahuna"]["opponents"], ["greedy", "random"])

    def test_chosen_opponent_takes_the_other_seat(self):
        self.assertEqual(self._opponent(self._create(opponent="random").json()), "random")
        self.assertEqual(self._opponent(self._create().json()), "greedy")
        self.assertEqual(len(self.store.bots), 2)

    def test_unknown_opponent_is_rejected(self):
        self.assertEqual(self._create(opponent="nobody").status_code, 422)
        self.assertEqual(self.store.bots, {})


if __name__ == "__main__":
    unittest.main()
