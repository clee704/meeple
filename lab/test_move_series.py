import hashlib
import tempfile
import unittest
from pathlib import Path

from lab._env import have_kahuna_rs

if have_kahuna_rs():
    import torch

    if hasattr(torch, "nn"):
        from lab.move_series import checkpoint, select


@unittest.skipUnless(have_kahuna_rs() and hasattr(torch, "nn"), "needs torch and kahuna_rs")
class SeriesTest(unittest.TestCase):
    def test_recent_needs_both_the_margin_and_two_winning_seeds(self):
        self.assertEqual(select([0.52, 0.52, 0.50]), "recent32")
        self.assertEqual(select([0.51, 0.51, 0.51]), "expanded")
        self.assertEqual(select([0.60, 0.50, 0.49]), "expanded")

    def test_checkpoint_requires_finished_matching_training_run(self):
        with tempfile.TemporaryDirectory() as d:
            directory = Path(d)
            path = directory / "recent32-s38.pt"
            cfg = dict(iteration=3200, seed=38, expanded=True, recent=True, history=True)
            torch.save(cfg, path)
            manifest = path.with_suffix(".sha256")
            args = (directory, "recent32", 38, 0)
            with self.assertRaises(TimeoutError):
                checkpoint(*args, 3200)
            digest = hashlib.sha256(path.read_bytes()).hexdigest()
            manifest.write_text(f"{digest}  {path}\n")
            self.assertEqual(checkpoint(*args, 3200), path)
            with self.assertRaisesRegex(ValueError, "configuration"):
                checkpoint(*args, 100)
            torch.save(dict(cfg, spatial=True), path)
            digest = hashlib.sha256(path.read_bytes()).hexdigest()
            manifest.write_text(f"{digest}  {path}\n")
            with self.assertRaisesRegex(ValueError, "configuration"):
                checkpoint(*args, 3200)
            path.write_bytes(b"partial checkpoint")
            with self.assertRaisesRegex(ValueError, "checksum"):
                checkpoint(*args, 3200)
