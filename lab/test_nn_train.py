"""Checks of the Rust parity check in `lab/nn_train.py`; skipped without
torch or the kahuna_rs wheel.

    uv run --no-project --python 3.14 --with torch --with numpy --with $MAC \\
        python -m unittest lab.test_nn_train
"""

import json
import os
import tempfile
import unittest
import zlib

from lab import _env  # noqa: F401

try:
    import kahuna_rs
    import numpy as np
    import torch

    HAVE_DEPS = hasattr(kahuna_rs, "Searcher") and hasattr(torch, "nn")
except ImportError:
    HAVE_DEPS = False

if HAVE_DEPS:
    from lab.nn_train import PARITY, check_rust, mlp, save_nn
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

    def check(self, hidden, globs=None):
        torch.manual_seed(0)
        sizes = [kahuna_rs.NUM_INPUTS, hidden, 1]
        model = mlp(sizes)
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


if __name__ == "__main__":
    unittest.main()
