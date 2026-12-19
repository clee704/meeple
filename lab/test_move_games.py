import json
import tempfile
import unittest
from pathlib import Path

from lab._env import have_kahuna_rs

HAVE_DEPS = have_kahuna_rs()
if HAVE_DEPS:
    import torch

    HAVE_DEPS = hasattr(torch, "nn")
if HAVE_DEPS:
    from lab.check_kahuna_rs import state_after
    from lab.move_games import generate
    from lab.move_train import MoveNet
    from meeple.games.kahuna.engine import DRAW_BLIND


@unittest.skipUnless(HAVE_DEPS, "needs torch and kahuna_rs")
class MoveGamesTest(unittest.TestCase):
    def setUp(self):
        self.directory = Path(self.enterContext(tempfile.TemporaryDirectory()))
        self.path = self.directory / "policy.pt"
        with torch.random.fork_rng(devices=[]), torch.no_grad():
            torch.manual_seed(71)
            net = MoveNet(16, 1, history=True)
            # Both players will draw blind whenever legal.
            net.head[-1].bias[DRAW_BLIND] = 100
            torch.save(dict(width=16, layers=1, history=True, current=net.state_dict()), self.path)

    def write(self, name, seed, games):
        out = self.directory / name
        generate(self.path, out, games=games, batch=2, seed=seed, device="cpu")
        return [json.loads(line) for line in out.read_text().splitlines()]

    def test_both_seats_use_current_policy_across_resets(self):
        records = self.write("games.jsonl", 37, 5)
        self.assertCountEqual([game["index"] for game in records], range(5))
        for game in records:
            actions = game["actions"]
            self.assertEqual(actions[9:13:2], [DRAW_BLIND, DRAW_BLIND])
            state = state_after(actions)
            self.assertTrue(state.is_terminal())
            self.assertEqual(state.winner(), game["winner"])

    def test_repeated_seed_reproduces_actions_and_new_seed_changes_deals(self):
        first = self.write("first.jsonl", 37, 3)
        again = self.write("again.jsonl", 37, 3)
        other = self.write("other.jsonl", 38, 3)
        self.assertEqual([r["actions"] for r in first], [r["actions"] for r in again])
        deals = {tuple(r["actions"][:9]) for r in first}
        self.assertTrue(deals.isdisjoint(tuple(r["actions"][:9]) for r in other))

    def test_refuses_to_replace_existing_games(self):
        out = self.directory / "games.jsonl"
        out.write_text("previous run")
        with self.assertRaises(FileExistsError):
            self.write(out.name, 37, 1)
        self.assertEqual(out.read_text(), "previous run")

    def test_empty_batch_or_run_leaves_no_output(self):
        out = self.directory / "games.jsonl"
        for games, batch in ((0, 2), (3, 0)):
            with (
                self.subTest(games=games, batch=batch),
                self.assertRaisesRegex(ValueError, "positive"),
            ):
                generate(self.path, out, games=games, batch=batch, seed=37, device="cpu")
            self.assertFalse(out.exists())
