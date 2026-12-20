import contextlib
import io
import json
import math
import tempfile
import unittest
from pathlib import Path

from lab._env import have_kahuna_rs

HAVE_DEPS = have_kahuna_rs()
if HAVE_DEPS:
    import torch

    HAVE_DEPS = hasattr(torch, "nn")
if HAVE_DEPS:
    import kahuna_rs
    import numpy as np

    from lab.move_agent import MoveAgent
    from lab.move_train import MOVES, MoveNet, collect, objective, parse_args, train
    from lab.spatial_move import FEATURES, SpatialMoveNet


@unittest.skipUnless(HAVE_DEPS, "needs torch and the kahuna_rs wheel")
class SpatialTrainTest(unittest.TestCase):
    def test_spatial_defaults_and_incompatible_options(self):
        for flags, expected in [([], (512, 128, 3)), (["--spatial"], (1536, 384, 8))]:
            args = parse_args(flags)
            self.assertEqual((args.batch, args.width, args.layers), expected)
            self.assertEqual(args.steps, 202)
        for flags in (
            ["--without-moves"],
            ["--spatial", "--history"],
            ["--spatial", "--recent"],
            ["--spatial", "--expanded"],
            ["--spatial", "--width", "128"],
            ["--spatial", "--layers", "3"],
        ):
            with (
                self.subTest(flags=flags),
                contextlib.redirect_stderr(io.StringIO()),
                self.assertRaises(SystemExit),
            ):
                parse_args(flags)

    def test_policy_pays_kl_to_uniform_sources(self):
        net = SpatialMoveNet()
        with torch.no_grad():
            for layer in (net.query, net.value):
                layer.weight.zero_()
                layer.bias.zero_()
        # Two ALOA placements and one blind draw give magnet masses 1/4, 1/4, 1/2.
        raw = kahuna_rs.move_input(list(range(9)), True, True, True)
        x = torch.from_numpy(np.frombuffer(raw, dtype="<f4").copy())[None, :]
        x[:, 1 : MOVES + 1] = 0
        x[:, [1, 2, 136]] = 1
        old, _ = net(x)
        loss = objective(
            net, x, old, torch.tensor([0]), torch.tensor([0.5]), torch.tensor([[1.0, 0, 0]]), 0.05
        )
        kl = (2 * math.log(4 / 3) + math.log(2 / 3)) / 3
        self.assertAlmostEqual(loss.item(), math.log(3) - 0.5 + 0.05 * kl, places=6)

    def test_carry_matches_uninterrupted_returns_and_excludes_resolved_decisions(self):
        torch.manual_seed(37)
        net = MoveNet(16, 1, history=True, expanded=True)
        device = torch.device("cpu")
        env = kahuna_rs.SelfPlay(6, 17, True, True, True)
        carry = []
        torch.manual_seed(123)
        first, rows, _ = collect(env, net, 6, 3, device, carry=carry)
        seats = torch.stack([batch[:, 0] for batch in first[0]])
        ready = torch.stack([(seats[t + 1 :] == seat).any(0) for t, seat in enumerate(seats)])
        magnitude = first[3].abs()
        threshold = max(0.01, torch.quantile(magnitude[ready], 0.75))
        selected = {(t, i) for t, keep in rows for i in keep.tolist()}
        expected = (ready & (magnitude >= threshold)).nonzero().tolist()
        self.assertEqual(selected, {tuple(pair) for pair in expected})

        second, rows, games = collect(env, net, 6, 150, device, carry=carry)
        self.assertGreater(games, 0)
        torch.manual_seed(123)
        full, _, _ = collect(kahuna_rs.SelfPlay(6, 17, True, True, True), net, 6, 153, device)
        retained = (~ready).any(1).nonzero().flatten().tolist()
        self.assertEqual(len(second[0]), len(retained) + 150)
        for t, original in enumerate(retained):
            mask = ~ready[original]
            for part, reference in zip(second, full, strict=True):
                torch.testing.assert_close(part[t][mask], reference[original][mask])
        for t, keep in rows:
            if t < len(retained):
                self.assertFalse(ready[retained[t], keep].any())

    def test_spatial_collects_two_fewer_steps_after_the_first_iteration(self):
        flags = ["--device", "cpu", "--spatial", "--batch", "4", "--steps", "6"]
        with contextlib.redirect_stdout(io.StringIO()) as output:
            train(parse_args([*flags, "--iterations", "2"]))
        config, first, second = map(json.loads, output.getvalue().splitlines())
        self.assertEqual((config["steps"], first["steps"], second["steps"]), (6, 6, 4))

    def test_both_heads_train_and_reload_with_and_without_moves(self):
        for ablate in (False, True):
            with self.subTest(ablate=ablate), tempfile.TemporaryDirectory() as directory:
                path = Path(directory) / "spatial.pt"
                flags = ["--device", "cpu", "--spatial", "--batch", "4", "--steps", "6"]
                if ablate:
                    flags.append("--without-moves")
                args = parse_args([*flags, "--iterations", "1", "--out", str(path)])
                torch.manual_seed(args.seed)
                initial = SpatialMoveNet(history=not ablate)
                with contextlib.redirect_stdout(io.StringIO()):
                    train(args)
                current = MoveAgent(path, "current")
                average = MoveAgent(path)
                for name in ("query.weight", "key.weight", "value.weight"):
                    start = initial.state_dict()[name]
                    final = current.net.state_dict()[name]
                    self.assertFalse(torch.equal(start, final))
                    torch.testing.assert_close(
                        average.net.state_dict()[name], start.lerp(final, 0.001), atol=0, rtol=0
                    )
                changed = (
                    initial.project.weight[:, FEATURES:] != current.net.project.weight[:, FEATURES:]
                )
                self.assertEqual(changed.any().item(), not ablate)
                actions = [*range(9), 135, 9]
                row = np.frombuffer(kahuna_rs.move_input(actions, True, True, True), dtype="<f4")
                np.testing.assert_array_equal(average.input_row(actions), row)
                env = average.env(1, 19)
                expected = kahuna_rs.SelfPlay(1, 19, True, True, True)
                for game in (env, expected):
                    game.step([135])
                self.assertEqual(env.observe(), expected.observe())
                p = average.probabilities(actions)
                self.assertEqual(p, MoveAgent(path, "auto").probabilities(actions))
                self.assertEqual(p, average.probabilities([*actions[:-1], 10]))
                self.assertEqual(
                    {a for a, prob in enumerate(p) if prob}, set(np.flatnonzero(row[1 : MOVES + 1]))
                )
