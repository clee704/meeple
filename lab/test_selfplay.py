import struct
import unittest

from lab._env import have_kahuna_rs

if have_kahuna_rs():
    import kahuna_rs


@unittest.skipUnless(have_kahuna_rs(), "needs kahuna_rs")
class SelfPlayTest(unittest.TestCase):
    def test_games_follow_legal_masks_and_restart_after_terminal(self):
        batch = kahuna_rs.SelfPlay(2, 37)
        n, d, moves = kahuna_rs.MOVE_SHAPE
        self.assertEqual(batch.observe(), kahuna_rs.SelfPlay(2, 37).observe())
        finished = [0, 0]
        previous = [-2, -2]
        for _ in range(500):
            actions = []
            rows = struct.iter_unpack(f"<{1 + moves + n * d}f", batch.observe())
            for (seat, *row), end in zip(rows, previous, strict=True):
                if end != -2:
                    self.assertEqual(seat, 0)
                    self.assertEqual(row[moves : moves + 2], [3, 3])
                actions.append(row[:moves].index(1))
            previous = batch.step(actions)
            for i, result in enumerate(previous):
                self.assertIn(result, (-2, -1, 0, 1))
                finished[i] += result != -2
            if min(finished) >= 2:
                return
        self.fail("self-play stalled")

    def test_bad_move_in_later_game_does_not_advance_earlier_games(self):
        batch = kahuna_rs.SelfPlay(2, 37)
        before = batch.observe()
        for bad in ([135], [135, 255]):
            with self.assertRaisesRegex(ValueError, "legal"):
                batch.step(bad)
            self.assertEqual(before, batch.observe())
