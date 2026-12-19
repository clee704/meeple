import contextlib
import importlib.util
import io
import json
import math
import random
import tempfile
import unittest
from pathlib import Path

from lab._env import have_kahuna_rs

HAVE_DEPS = importlib.util.find_spec("numpy") is not None and have_kahuna_rs()
if HAVE_DEPS:
    import torch

    HAVE_DEPS = hasattr(torch, "nn")
if HAVE_DEPS:
    import kahuna_rs
    import numpy as np

    from lab.check_kahuna_rs import ISLAND, state_after
    from lab.move_belief import (
        CLASSES,
        ISLANDS,
        BeliefNet,
        BeliefSampler,
        examples,
        nll,
        train,
        unpack,
    )
    from meeple.games.kahuna.engine import KahunaGame


def game(seed):
    rng = random.Random(seed)
    s = KahunaGame().new_initial_state()
    actions = []
    while not s.is_terminal():
        a = ISLAND[rng.choice(s.pile)] if s.pending else rng.choice(s.legal_actions())
        actions.append(a)
        s = s.apply_action(a)
    return actions


def counts(s):
    other = 1 - s.to_move
    pairs = [(0, 0), (1, 0), (2, 0), (0, 1), (1, 1), (0, 2)]
    return [
        pairs.index((s.hands[other].count(name), s.hidden_discards[other].count(name)))
        for name in ISLAND
    ]


@unittest.skipUnless(HAVE_DEPS, "needs torch and the kahuna_rs wheel")
class BeliefTest(unittest.TestCase):
    def test_all_prefixes_match_engine_including_private_discards_and_shuffles(self):
        actions = game(42)
        rows, lengths = examples([actions], "cpu")
        x, y, prior = unpack(rows)
        s = KahunaGame().new_initial_state()
        i = 0
        for t, action in enumerate(actions):
            if not s.pending:
                prefix = actions[:t]
                raw = kahuna_rs.move_input(prefix, True)
                self.assertEqual(x[i, : len(raw) // 4].numpy().tobytes(), raw)
                self.assertFalse(x[i, len(raw) // 4 :].any())
                self.assertEqual(y[i].tolist(), counts(s))
                # Reconstruct the labeled state without seeing its original hidden draws.
                flow = kahuna_rs.BeliefFlow(prefix)
                world = state_after(flow.sample([y[i].tolist()], 93)[0])
                self.assertEqual(counts(world), counts(s))
                self.assertEqual(
                    world.information_state_key(s.to_move), s.information_state_key(s.to_move)
                )
                i += 1
            s = s.apply_action(action)
        self.assertEqual(lengths.tolist(), [i])
        self.assertEqual(s.scoring_count, 3)
        self.assertTrue((y >= 3).any())
        self.assertTrue(torch.isfinite(nll(prior, y)).all())
        with self.assertRaisesRegex(ValueError, "complete game"):
            kahuna_rs.belief_examples(actions[:-1])

    def test_prior_counts_duplicate_cards_and_rejects_impossible_continuations(self):
        # Both ALOA cards remain among 18 unseen cards at the first decision.
        actions = list(range(1, 10))
        flow = kahuna_rs.BeliefFlow(actions)
        prior = np.exp(flow.log_priors([[]])[0])
        expected = [math.comb(2, k) * math.comb(16, 3 - k) / math.comb(18, 3) for k in range(3)]
        np.testing.assert_allclose(prior, expected + [0] * 3)
        with self.assertRaisesRegex(ValueError, "impossible"):
            flow.log_priors([[2, 2]])
        with self.assertRaisesRegex(ValueError, "partial"):
            flow.log_priors([[0] * ISLANDS])
        with self.assertRaisesRegex(ValueError, "impossible"):
            flow.sample([[0] * ISLANDS], 0)
        self.assertEqual(flow.baseline(2, 37)[0], kahuna_rs.resample(actions, 0, 37))

    def test_teacher_forcing_matches_incremental_decoding_with_no_future_labels(self):
        torch.manual_seed(37)
        net = BeliefNet(16).eval()
        x, labels, prior = unpack(examples([game(37)], "cpu")[0][:4])
        predicted = net(x, labels, prior)
        changed = labels.clone()
        changed[:, 4:] = (changed[:, 4:] + 1) % CLASSES
        torch.testing.assert_close(predicted[:, :5], net(x, changed, prior)[:, :5])
        hidden = None
        previous = torch.full((len(x), 1), CLASSES)
        encoded = net.encode(x)
        for i in range(ISLANDS):
            step = slice(i, i + 1)
            p, hidden = net.decode(encoded[:, step], previous, prior[:, step], hidden)
            torch.testing.assert_close(predicted[:, step], p)
            previous = labels[:, step]
        with torch.no_grad():
            net.head.weight.zero_()
            net.head.bias.zero_()
        torch.testing.assert_close(net(x, labels, prior), prior)

    def test_network_can_force_a_legal_pair_but_cannot_draw_a_visible_copy(self):
        net = BeliefNet(16)
        with torch.no_grad():
            net.head.bias[2] = 1000
        with tempfile.TemporaryDirectory() as d:
            path = Path(d) / "pair.pt"
            torch.save(dict(width=16, model=net.state_dict()), path)
            sampler = BeliefSampler(path)
        for first in (0, 1):
            deal = list(range(first, first + 9))
            worlds = sampler.sample(deal, 8, random.Random(37))
            for world in worlds:
                self.assertEqual(world[:3] + world[6:], deal[:3] + deal[6:])
                if first:
                    self.assertEqual(world[3:6].count(0), 2)
                else:
                    self.assertLessEqual(world[3:6].count(0), 1)

    def test_training_and_seeded_samples_ignore_original_hidden_identities(self):
        args = dict(device="cpu", seed=37, epochs=2, width=16, batch=128)
        with tempfile.TemporaryDirectory() as d, contextlib.redirect_stdout(io.StringIO()) as logs:
            val, data, out = (Path(d) / name for name in ("val.jsonl", "data.jsonl", "model.pt"))
            test = Path(d) / "test.jsonl"
            unseen = [game(i) for i in (99, 123)]
            test.write_text("".join(json.dumps(dict(actions=g)) + "\n" for g in unseen))
            val.write_text(json.dumps(dict(actions=game(12))) + "\n")
            data.write_text("".join(json.dumps(dict(actions=game(i))) + "\n" for i in (37, 42)))
            with self.assertRaisesRegex(ValueError, "overlap"):
                train(data, data, out, **args)
            for overlap in (data, val):
                with self.assertRaisesRegex(ValueError, "test games overlap"):
                    train(data, val, out, test=overlap, **args)
            train(data, val, out, test=test, **args)
            sampler = BeliefSampler(out)
        _, first, last, selected, report = map(json.loads, logs.getvalue().splitlines())
        self.assertEqual(selected["valid_nll"], min(first["valid_nll"], last["valid_nll"]))
        gains = []
        with torch.inference_mode():
            for actions in unseen:
                x, y, prior = unpack(examples([actions], "cpu")[0])
                gain = nll(prior, y) - nll(sampler.net(x, y, prior), y)
                gains.append(gain.mean().item())
        self.assertAlmostEqual(report["nll_improvement"], sum(gains) / 2, places=6)
        self.assertAlmostEqual(report["nll_improvement_se"], abs(gains[0] - gains[1]) / 2, places=6)
        torch.manual_seed(37)
        self.assertFalse(torch.equal(BeliefNet(16).head.weight, sampler.net.head.weight))
        # Change seat one's initial deal, later blind draw and private discard together.
        a = [0, 1, 2, 3, 4, 5, 6, 7, 8, 135, 9, 135, 2, 135, 10, 135, 11, 140, 135, 0, 144, 135, 1]
        b = a.copy()
        b[3], b[12], b[20] = 9, 10, 145
        worlds = sampler.sample(a, 12, random.Random(42))
        self.assertEqual(worlds, sampler.sample(b, 12, random.Random(42)))
        self.assertGreater(len({tuple(w) for w in worlds}), 1)
        for world in worlds:
            self.assertEqual(kahuna_rs.move_input(world, True), kahuna_rs.move_input(a, True))
