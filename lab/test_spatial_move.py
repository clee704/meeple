import math
import random
import tempfile
import unittest
from collections import Counter
from pathlib import Path

from lab._env import have_kahuna_rs

if have_kahuna_rs():
    import torch

HAVE_DEPS = have_kahuna_rs() and hasattr(torch, "nn")
if HAVE_DEPS:
    import kahuna_rs
    import numpy as np

    from lab.check_kahuna_rs import state_after
    from lab.history_probe import probes
    from lab.move_search import MoveSearch
    from lab.rs_agent import history
    from lab.spatial_move import END, SpatialMoveNet, action_pairs
    from meeple.framework.chance import resolve_chance


def row(actions):
    raw = kahuna_rs.move_input(actions, True, True, True)
    return torch.from_numpy(np.frombuffer(raw, dtype="<f4").copy())


@unittest.skipUnless(HAVE_DEPS, "needs torch and kahuna_rs")
class SpatialMoveTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.manual_seed(41)
        cls.net = SpatialMoveNet().eval()

    def planes(self, actions):
        return self.net.history_planes(row(actions)[None, END:].long())[0]

    def test_payment_variants_have_unique_source_destination_pairs(self):
        pairs = action_pairs()
        self.assertEqual(len(pairs), 152)
        self.assertEqual(len(set(pairs)), 152)
        self.assertTrue(all(a != b for a, b in pairs))
        # ALOA–BARI placements paid with A or B, then removals paid with AA, BB, AB.
        self.assertEqual(pairs[:135:27], [(0, 1), (1, 0), (12, 1), (13, 0), (12, 13)])

    def test_deal_and_chance_outcomes_take_no_columns(self):
        start = list(range(9))
        self.assertFalse(self.planes(start).any())
        game = start + [0, 136, 9, 135, 10]
        expected = torch.zeros(31, 32)
        expected[[0, 24, 27], [29, 30, 31]] = -1
        expected[[1, 28, 28], [29, 30, 31]] = 1
        torch.testing.assert_close(self.planes(game), expected)
        # Changing the public refill changes the board only.
        changed = start + [0, 136, 11, 135, 10]
        self.assertFalse(torch.equal(row(changed)[:END], row(game)[:END]))
        torch.testing.assert_close(self.planes(changed), expected)
        torch.testing.assert_close(row(game), row(game[:-1] + [11]))

    def test_replace_oldest_across_a_reshuffle_and_keep_newest_last(self):
        rng = random.Random(31)
        state = resolve_chance(state_after([]), rng)
        moves = []
        while len(moves) < 35 or not state.scoring_count:
            move = rng.choice(state.legal_actions())
            moves.append((state.to_move, move))
            state = resolve_chance(state.apply_action(move), rng)
        expected = torch.zeros(31, 32)
        for i, (actor, move) in enumerate(moves[-32:]):
            source, dest = action_pairs()[move]
            if move >= 140 and actor != state.to_move:
                source = 28
            expected[source, i], expected[dest, i] = -1, 1
        torch.testing.assert_close(self.planes(history(state)), expected)

    def test_hidden_discard_uses_hand_as_source(self):
        game = [*range(9), 135, 9, 135, 2, 135, 10, 135, 11, 140, 135, 0, 144, 135, 1]
        other = game.copy()
        other[3], other[12], other[20] = 9, 10, 145
        torch.testing.assert_close(row(game), row(other))
        planes = self.planes(game)
        self.assertEqual(planes[[0, 29], 28].tolist(), [-1, 1])
        self.assertEqual(planes[[28, 29], 30].tolist(), [-1, 1])

    def test_equal_openings_and_only_the_history_arm_can_distinguish_order(self):
        torch.manual_seed(41)
        control = SpatialMoveNet(history=False).eval()
        torch.testing.assert_close(control.state_dict(), self.net.state_dict(), rtol=0, atol=0)
        opening = row(list(range(9)))[None]
        x = torch.stack([row(h) for h in next(probes(random.Random(540), 1))])
        torch.testing.assert_close(x[0, :END], x[1, :END])
        with torch.inference_mode():
            torch.testing.assert_close(self.net(opening), control(opening))
            for predictions in control(x):
                torch.testing.assert_close(predictions[0], predictions[1])
            policy, _ = self.net(x)
            self.assertFalse(torch.allclose(policy[0].exp(), policy[1].exp()))
            torch.testing.assert_close(self.net(x), self.net(torch.nn.functional.pad(x, (0, 12))))

    def test_separate_value_token_and_scaled_legal_pair_scores(self):
        x = row([*range(9), 0, 136, 9, 135, 10])[None]
        outputs = []
        with (
            torch.inference_mode(),
            self.net.norm.register_forward_hook(lambda _, args, y: outputs.append(y)),
        ):
            policy, value = self.net(x)
            embeddings = outputs[0][0]
            self.assertEqual(embeddings.shape, (32, 384))
            torch.testing.assert_close(value[0], self.net.value(embeddings[0]))
            scores = torch.full((152,), -torch.inf)
            for action in x[0, 1:153].nonzero().flatten().tolist():
                a, b = action_pairs()[action]
                q = self.net.query(embeddings[a + 1])
                k = self.net.key(embeddings[b + 1])
                scores[action] = q.dot(k) / math.sqrt(384)
            torch.testing.assert_close(policy[0].exp(), scores.softmax(0))

    def test_search_uses_averaged_weights_and_same_source_prior_as_training(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "spatial.pt"
            torch.save(
                dict(
                    spatial=True,
                    without_moves=False,
                    expanded=True,
                    recent=True,
                    history=True,
                    model=self.net.state_dict(),
                ),
                path,
            )
            search = MoveSearch(path, budget=1, depth=1)
        game = list(range(9))
        _, rows = search.decide(game, 17)
        priors = search.model.probabilities(game)
        pairs = action_pairs()
        counts = Counter(pairs[a][0] for a, _, _ in rows)
        weights = [
            math.exp(q / 0.022) * priors[a] ** (10 / 11) / counts[pairs[a][0]] ** (1 / 11)
            for a, q, _ in rows
        ]
        for weight, (_, _, p) in zip(weights, rows, strict=True):
            self.assertAlmostEqual(p, weight / sum(weights), places=6)
