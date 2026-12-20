import contextlib
import importlib.util
import io
import json
import math
import random
import tempfile
import unittest
from argparse import Namespace
from pathlib import Path

from lab._env import have_kahuna_rs

HAVE_DEPS = importlib.util.find_spec("numpy") is not None and have_kahuna_rs()
if HAVE_DEPS:
    import torch

    HAVE_DEPS = hasattr(torch, "nn")
if HAVE_DEPS:
    import kahuna_rs
    import numpy as np

    from lab.check_kahuna_rs import state_after
    from lab.check_move_inputs import audit
    from lab.move_train import BOARD_END, MOVES, MoveNet, objective, targets, train
    from lab.tournament import make_agent, play_game


@unittest.skipUnless(HAVE_DEPS, "needs torch and the kahuna_rs wheel")
class MoveTest(unittest.TestCase):
    def test_inputs_match_engine_observations_through_complete_games(self):
        stats = audit(3, seed=542)
        for seat in (0, 1):
            self.assertGreater(stats[f"alternatives_p{seat}"], 0)

    def test_history_preserves_distinctions_lost_by_mako_v1(self):
        deal = list(range(9))
        # GOLA comes from the public row or a blind draw. JOJO ends up in slot 0.
        take = deal + [136, 9, 135, 10]
        blind = deal[:6] + [9, 7, 8, 135, 6, 135, 10]
        # Pay for ALOA-BARI with either endpoint, then discard the other face down.
        refill = [135, 9, 139, 135, 10, 139, 135, 11, 139]
        aloa = deal + [0] + refill + [141, 135, 2, 139]
        bari = deal + [27] + refill + [140, 135, 2, 139]
        for a, b in ((take, blind), (aloa, bari)):
            with self.subTest(actions=a):
                left, right = (state_after(h).information_state_tensor(0) for h in (a, b))
                self.assertFalse(torch.equal(left, right))
                self.assertEqual(kahuna_rs.move_input(a), kahuna_rs.move_input(b))
                self.assertNotEqual(kahuna_rs.move_input(a, True), kahuna_rs.move_input(b, True))
                self.assertNotEqual(
                    kahuna_rs.move_input(a, expanded=True), kahuna_rs.move_input(b, expanded=True)
                )

    def test_recent_training_and_inference_use_the_same_window(self):
        with tempfile.TemporaryDirectory() as d, contextlib.redirect_stdout(io.StringIO()):
            path = Path(d) / "recent.pt"
            train(
                Namespace(
                    device="cpu",
                    seed=61,
                    history=False,
                    recent=True,
                    expanded=True,
                    batch=3,
                    steps=70,
                    width=16,
                    layers=1,
                    iterations=1,
                    snapshots=[],
                    out=path,
                )
            )
            agent = make_agent(f"move:path={path},weights=current")
            env = agent.env(1, 5, record=True)
            rows = []
            while True:
                row = np.frombuffer(env.observe(), dtype="<f4")
                rows.append(row)
                legal = np.flatnonzero(row[1 : MOVES + 1])
                if env.step([int(legal[0])]) != [-2]:
                    break
            (actions,) = env.completed()
            game = state_after([])
            cursor = 0
            for i, a in enumerate(actions):
                if not game.pending:
                    np.testing.assert_array_equal(rows[cursor], agent.input_row(actions[:i]))
                    cursor += 1
                game = game.apply_action(a)
            self.assertEqual(cursor, len(rows))
            self.assertGreater(cursor, 32)
            self.assertEqual(rows[0].size, 1 + MOVES + 13 * 31 + 1)
            self.assertAlmostEqual(sum(agent.probabilities(actions[:9])), 1, places=5)

    def test_custom_opponents_use_current_weights_and_preserve_rival_specs(self):
        from lab.move_study import matches

        rivals = ["move:path=position.pt,weights=current", "greedy"]
        self.assertEqual(
            list(matches("history.pt", False, rivals)),
            [("move:path=history.pt,weights=current", rival) for rival in rivals],
        )
        self.assertEqual(
            list(matches("history.pt", False, rivals, ema=True)),
            [("move:path=history.pt,weights=ema", rival) for rival in rivals],
        )

    def test_history_distinguishes_move_order_but_ignores_batch_padding(self):
        from lab.history_probe import probes

        torch.manual_seed(37)
        pair = next(probes(random.Random(540), 1))
        left, right = map(state_after, pair)
        for a, b in zip(left.hands, right.hands, strict=True):
            self.assertCountEqual(a, b)
        self.assertNotEqual(left.information_state_key(0), right.information_state_key(0))
        rows = [np.frombuffer(kahuna_rs.move_input(h, True), dtype="<f4") for h in pair]
        x = torch.tensor(np.stack(rows))
        self.assertTrue(torch.equal(x[0, :BOARD_END], x[1, :BOARD_END]))
        net = MoveNet(16, 1, history=True)
        p, v = net(x)
        self.assertFalse(torch.allclose(p[0].exp(), p[1].exp()))
        x[:, 0] = 1 - x[:, 0]
        torch.testing.assert_close(net(x), (p, v))
        padded = torch.nn.functional.pad(x, (0, 17))
        torch.testing.assert_close(net(padded), (p, v))

    def test_history_trains_across_game_resets_and_reloads_for_play(self):
        torch.manual_seed(41)
        initial = MoveNet(16, 1, history=True)
        with tempfile.TemporaryDirectory() as d, contextlib.redirect_stdout(io.StringIO()):
            path = Path(d) / "history.pt"
            train(
                Namespace(
                    device="cpu",
                    seed=41,
                    history=True,
                    expanded=False,
                    recent=False,
                    batch=4,
                    steps=160,
                    width=16,
                    layers=1,
                    iterations=1,
                    snapshots=[],
                    out=path,
                )
            )
            agent = make_agent(f"move:path={path},weights=current")
            self.assertFalse(
                torch.equal(initial.history.event.weight, agent.net.history.event.weight)
            )
            deal = [1, 4, 5, 0, 3, 7, 9, 10, 11]
            self.assertEqual(
                agent.probabilities(deal), agent.probabilities(deal[:3] + [8] + deal[4:])
            )
            self.assertIn(
                agent.select_action(state_after(deal), random.Random(4)),
                kahuna_rs.policy_inputs(deal)[0],
            )

    def test_holdout_freezes_current_weights_and_scales_both_searches(self):
        from lab.move_study import holdout_matches, matches

        path = Path("model.pt")
        regular = list(matches(path, search=True))
        tests = holdout_matches(path)
        self.assertEqual(tests[:2], regular[::2])
        current, average = list(matches(path, search=False))[-1]
        self.assertEqual(tests[-1], (current, average))
        self.assertEqual({a for a, _ in tests}, {"move:path=model.pt,weights=current"})
        self.assertEqual(
            [b for _, b in tests[2:-1]],
            [
                regular[0][1].replace("budget=840", "budget=4200"),
                regular[2][1].replace("iterations=960", "iterations=4800"),
            ],
        )

    def test_policy_clips_both_signs_and_charges_reverse_kl(self):
        # A move with odds 3:1 against a uniform old policy has ratio 1.5.
        # Its complement has ratio 0.5. Both gains should hit their clip.
        net = MoveNet(16, 1)
        with torch.no_grad():
            net.head[-1].weight.zero_()
            net.head[-1].bias.zero_()
            net.head[-1].bias[0] = math.log(3)
        x = torch.zeros(2, len(kahuna_rs.SelfPlay(1, 1).observe()) // 4)
        x[:, 1:3] = 1
        old = torch.full((2, MOVES), -1e9)
        old[:, :2] = -math.log(2)
        loss = objective(
            net,
            x,
            old,
            torch.tensor([0, 1]),
            torch.tensor([1.0, -1.0]),
            torch.tensor([[1.0, 0, 0], [0, 1.0, 0]]),
            0.05,
        )
        kl = 0.75 * math.log(1.5) + 0.25 * math.log(0.5)
        expected = math.log(3) - (1.2 - 0.8) / 2 + 0.15 * kl
        self.assertAlmostEqual(loss.item(), expected, places=6)

    def test_same_seat_returns_across_repeated_actions_and_reset(self):
        # Seat 0 moves twice, seat 1 ends this game, then the next is drawn.
        seats = np.array([[0], [0], [1], [0], [1], [0]])
        ends = np.array([[-2], [-2], [0], [-2], [-1], [-2]])
        values = np.array(
            [[[0.25, 0.75, 0]], [[0.5, 0.5, 0]], *([[[1, 0, 0]]] * 4)], dtype=np.float32
        )
        advantage, outcome = targets(seats, ends, values)
        np.testing.assert_allclose(advantage[:, 0], [1, 1, -2, -1, -1, 0])
        np.testing.assert_allclose(
            outcome[:, 0], [[0.9, 0.1, 0], [1, 0, 0], [0, 1, 0], [0, 0, 1], [0, 0, 1], [1, 0, 0]]
        )

    def test_incomplete_game_bootstraps_only_from_own_next_prediction(self):
        seats = np.array([[1, 0], [0, 0], [1, 1]])
        ends = np.array([[-2, -1], [-2, -2], [-2, 1]])
        values = np.array(
            [[[0, 1, 0], [1, 0, 0]], [[0, 1, 0], [1, 0, 0]], [[1, 0, 0], [0, 0, 1]]],
            dtype=np.float32,
        )
        adv, out = targets(seats, ends, values)
        np.testing.assert_allclose(adv, [[2, -1], [0, -2], [0, 1]])
        np.testing.assert_allclose(out[:, 0], [[1, 0, 0], [0, 1, 0], [1, 0, 0]])

    def test_checkpoint_changes_both_heads_and_never_plays_masked_actions(self):
        torch.manual_seed(40)
        before = MoveNet(16, 1)
        with (
            tempfile.TemporaryDirectory() as d,
            contextlib.redirect_stdout(io.StringIO()) as output,
        ):
            path = Path(d) / "test.pt"
            train(
                Namespace(
                    device="cpu",
                    seed=40,
                    history=False,
                    expanded=False,
                    recent=False,
                    batch=4,
                    steps=18,
                    width=16,
                    layers=1,
                    iterations=2,
                    snapshots=[1],
                    out=path,
                )
            )
            checkpoint = torch.load(path, map_location="cpu", weights_only=True)
            first = torch.load(path.with_stem("test-i1"), map_location="cpu", weights_only=True)
            self.assertEqual((first["iteration"], checkpoint["iteration"]), (1, 2))
            key = "head.1.weight"
            self.assertFalse(torch.equal(first["current"][key], checkpoint["current"][key]))
            torch.testing.assert_close(
                checkpoint["model"][key],
                first["model"][key].lerp(checkpoint["current"][key], 0.001),
            )
            ema = f"move:path={path}"
            current = ema + ",weights=current"
            agent = make_agent(ema)
            h = [1, 4, 5, 0, 3, 7, 9, 10, 11]
            probs = agent.probabilities(h)
            self.assertEqual(probs, agent.probabilities(h[:3] + [8] + h[4:]))
            self.assertNotEqual(probs, make_agent(current).probabilities(h))
            self.assertEqual(
                {a for a, p in enumerate(probs) if p > 0},
                set(kahuna_rs.policy_inputs(h)[0]),
            )
            game = play_game((ema, current, 531, 0, True))["game"]
            self.assertEqual(game, play_game((ema, current, 531, 0, True))["game"])
        after = MoveNet(checkpoint["width"], checkpoint["layers"])
        after.load_state_dict(checkpoint["model"])
        raw = kahuna_rs.SelfPlay(4, 37).observe()
        x = torch.from_numpy(np.frombuffer(raw, dtype="<f4").copy()).reshape(4, -1)
        legal = x[:, 1 : MOVES + 1].bool()
        p0, v0 = before(x)
        p, v = after(x)
        self.assertFalse(torch.equal(p0, p))
        self.assertFalse(torch.equal(v0, v))
        self.assertTrue((p.exp()[~legal] == 0).all())
        torch.testing.assert_close(p.exp().sum(1), torch.ones(4))
        self.assertGreater(json.loads(output.getvalue().splitlines()[-1])["selected"], 0)
