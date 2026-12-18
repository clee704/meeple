"""Checks of the Rust parity check in `lab/nn_train.py`; skipped without
torch or the kahuna_rs wheel.

    uv run --no-project --python 3.14 --with torch --with numpy --with $MAC \\
        python -m unittest lab.test_nn_train
"""

import contextlib
import importlib.util
import json
import os
import stat
import tempfile
import unittest
import zlib
from unittest import mock

from lab._env import have_kahuna_rs

HAVE_DEPS = importlib.util.find_spec("numpy") is not None and have_kahuna_rs()
if HAVE_DEPS:
    import kahuna_rs
    import numpy as np
    import torch

    # lab._env stubs torch when it is missing; the stub has no `nn`.
    HAVE_DEPS = hasattr(torch, "nn")
if HAVE_DEPS:
    from lab import nn_train
    from lab.nn_train import PARITY, check_rust, mlp, publish, save_nn
    from lab.policy_train import example, train, validate
    from lab.tournament import play_game


@unittest.skipUnless(HAVE_DEPS, "needs torch and the kahuna_rs wheel")
class CheckRustTest(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.dir = tmp.name
        # check_rust uses the validation games: crc32 of the actions % 4 == 0.
        for index in range(40):
            actions = play_game(("greedy", "random", 0, index, True))["game"]["actions"]
            if zlib.crc32(np.asarray(actions, dtype=np.int16).tobytes()) % 4 == 0:
                break
        self.log = os.path.join(self.dir, "games.jsonl")
        with open(self.log, "w") as f:
            f.write(json.dumps({"actions": actions}) + "\n")

    def model(self, hidden):
        torch.manual_seed(0)
        sizes = [kahuna_rs.NUM_INPUTS, hidden, 1]
        return mlp(sizes), sizes

    def check(self, hidden, globs=None):
        model, sizes = self.model(hidden)
        path = os.path.join(self.dir, "net.bin")
        save_nn(path, model, sizes)
        return check_rust(model, path, [self.log] if globs is None else globs)

    def test_agrees(self):
        self.assertLess(self.check(8), PARITY)

    def test_net_rust_rejects(self):
        with self.assertRaisesRegex(ValueError, "widths"):
            self.check(512)

    def test_no_states(self):
        with self.assertRaisesRegex(ValueError, "no validation"):
            self.check(8, globs=[os.path.join(self.dir, "none-*.jsonl")])

    def test_nan_logit_rejected(self):
        model, sizes = self.model(8)
        with torch.no_grad():
            model[-1].bias.fill_(float("nan"))
        path = os.path.join(self.dir, "net.bin")
        save_nn(path, model, sizes)
        with self.assertRaisesRegex(ValueError, "non-finite logit"):
            check_rust(model, path, [self.log])

    def test_non_finite_weight_not_published(self):
        # One -inf input weight can leave every checked logit finite.
        model, sizes = self.model(8)
        with torch.no_grad():
            model[0].weight[0, 11] = float("-inf")
        out = os.path.join(self.dir, "net.bin")
        with open(out, "wb") as f:
            f.write(b"old")
        with self.assertRaisesRegex(ValueError, "non-finite"):
            publish(model, sizes, out, [self.log])
        with open(out, "rb") as f:
            self.assertEqual(f.read(), b"old")
        self.assertEqual(sorted(os.listdir(self.dir)), ["games.jsonl", "net.bin"])

    def test_failed_check_not_published(self):
        out = os.path.join(self.dir, "net.bin")
        with open(out, "wb") as f:
            f.write(b"old")
        wide, wide_sizes = self.model(512)
        model, sizes = self.model(8)
        cases = (
            ("widths", wide, wide_sizes, nn_train.check_rust),  # Rust rejects the net.
            ("logit diff", model, sizes, lambda *_: 2 * PARITY),
        )
        for error, net, net_sizes, check in cases:
            with self.subTest(error), mock.patch.object(nn_train, "check_rust", check):
                with self.assertRaisesRegex(ValueError, error):
                    publish(net, net_sizes, out, [self.log])
                with open(out, "rb") as f:
                    self.assertEqual(f.read(), b"old")
                self.assertEqual(sorted(os.listdir(self.dir)), ["games.jsonl", "net.bin"])

    def test_overlapping_publishes_keep_their_own_weights(self):
        out = os.path.join(self.dir, "net.bin")
        first, sizes = self.model(8)
        second, _ = self.model(8)
        with torch.no_grad():
            second[-1].bias.add_(1.0)
        check, started = nn_train.check_rust, []

        def overlapping(model, path, globs):
            # A second run publishes while the first is inside its check.
            if not started:
                started.append(path)
                publish(second, sizes, out, globs)
            return check(model, path, globs)

        with mock.patch.object(nn_train, "check_rust", overlapping):
            self.assertLess(publish(first, sizes, out, [self.log]), PARITY)
        self.assertEqual(sorted(os.listdir(self.dir)), ["games.jsonl", "net.bin"])
        want = os.path.join(self.dir, "want.bin")
        save_nn(want, first, sizes)
        with open(out, "rb") as f, open(want, "rb") as g:
            self.assertEqual(f.read(), g.read())

    def test_publish_gives_the_net_a_plain_write_mode(self):
        # Under this umask a plain write differs from an owner-only file such
        # as one from mkstemp.
        self.addCleanup(os.umask, os.umask(0o022))
        model, sizes = self.model(8)
        out = os.path.join(self.dir, "net.bin")
        publish(model, sizes, out, [self.log])
        plain = os.path.join(self.dir, "plain")
        with open(plain, "wb"):
            pass
        self.assertEqual(stat.S_IMODE(os.stat(out).st_mode), stat.S_IMODE(os.stat(plain).st_mode))


@unittest.skipUnless(HAVE_DEPS, "needs torch and the kahuna_rs wheel")
class PolicyTargetsTest(unittest.TestCase):
    def test_fine_tuning_keeps_the_parent_only_when_validation_gets_worse(self):
        sizes = [2, 1]
        parent = mlp(sizes)
        with torch.no_grad():
            parent[0].weight.copy_(torch.tensor([[0.1, -0.2]]))
        x = torch.eye(2).unsqueeze(0)
        left = [(x, torch.tensor([[1.0, 0.0]]), torch.tensor([0]))]
        right = [(x, torch.tensor([[0.0, 1.0]]), torch.tensor([1]))]
        with tempfile.TemporaryDirectory() as d, contextlib.redirect_stdout(None):
            path = os.path.join(d, "parent.bin")
            save_nn(path, parent, sizes)
            kept = train(left, right, sizes, 1, path)
            improved = train(left, left, sizes, 1, path)
            with self.assertRaisesRegex(ValueError, "dimensions"):
                train(left, left, [2, 3, 1], 1, path)
        torch.testing.assert_close(kept.state_dict(), parent.state_dict(), rtol=0, atol=0)
        self.assertLess(validate(improved, left)[0], validate(parent, left)[0])

    def test_visits_follow_action_ids_and_allow_unvisited_moves(self):
        history = [1, 4, 5, 0, 3, 7, 2, 9, 10]
        legal, _ = kahuna_rs.policy_inputs(history)
        actions = [*history, 135]
        decision = {"t": len(history), "stats": [[139, 1, 0], [135, 3, 0]]}
        _, target, chosen = example(actions, decision)
        self.assertEqual(legal[chosen], 135)
        self.assertEqual(target[chosen], 0.9375)
        self.assertEqual(target[legal.index(139)], 0.0625)
        self.assertEqual(target.sum(), 1)


if __name__ == "__main__":
    unittest.main()
