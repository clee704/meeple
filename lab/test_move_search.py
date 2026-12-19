import math
import random
import tempfile
import unittest
from pathlib import Path

from lab._env import have_kahuna_rs

if have_kahuna_rs():
    import torch

    if hasattr(torch, "nn"):
        import kahuna_rs

        from lab.check_kahuna_rs import state_after
        from lab.move_search import MoveSearch
        from lab.move_train import MoveNet
        from lab.rs_agent import history
        from lab.tournament import make_agent, play_game
        from meeple.framework.chance import resolve_chance
        from meeple.games.kahuna.engine import DRAW_BLIND, SKIP

MAKO = Path(__file__).parent / "nn" / "mako-v1.pt"


def before_scoring(seed, first=False):
    rng = random.Random(seed)
    s = resolve_chance(state_after([]), rng)
    while True:
        after = resolve_chance(s.apply_action(rng.choice(s.legal_actions())), rng)
        if after.is_terminal() or (first and after.scoring_count):
            return s
        s = after


@unittest.skipUnless(have_kahuna_rs() and hasattr(torch, "nn"), "needs torch and kahuna_rs")
class MoveSearchTest(unittest.TestCase):
    def test_root_update_uses_all_legal_moves_and_ignores_hidden_hand(self):
        agent = MoveSearch(MAKO, budget=1, depth=3)
        deal = list(range(9))
        move, rows = agent.decide(deal, 23)
        self.assertEqual((move, rows), agent.decide(deal[:3] + [9] + deal[4:], 23))
        self.assertCountEqual([a for a, _, _ in rows], state_after(deal).legal_actions())
        self.assertIn(move, [a for a, _, p in rows if p > 0])
        prior = agent.model.probabilities(deal)
        mass = [prior[a] ** (10 / 11) * math.exp(q / 0.022) for a, q, _ in rows]
        for weight, (_, _, p) in zip(mass, rows, strict=True):
            self.assertAlmostEqual(p, weight / sum(mass), places=6)

    def test_shared_worlds_and_leaf_perspectives_match_single_evaluations(self):
        deal = list(range(9))
        legal = sorted(state_after(deal).legal_actions())
        agent = MoveSearch(MAKO, budget=len(legal) + 1, depth=1)
        _, rows = agent.decide(deal, 72)
        rng = random.Random(72)
        worlds = kahuna_rs.BeliefFlow(deal).baseline(2, rng.getrandbits(64))
        self.assertNotEqual(worlds[0], worlds[1])
        # Replay each candidate separately from both worlds, including refills.
        expected = dict.fromkeys(legal, 0.0)
        for world in worlds:
            root = state_after(world)
            for a in legal:
                child = resolve_chance(root.apply_action(a), rng)
                x = torch.from_numpy(agent.model.input_row(history(child)))
                with torch.inference_mode():
                    _, outcome = agent.model.net(x[None, :])
                win, loss, _ = outcome.softmax(1)[0].tolist()
                expected[a] += (win - loss if child.to_move == 0 else loss - win) / 2
        for a, q, _ in rows:
            self.assertAlmostEqual(q, expected[a], places=5)

    def test_rollout_policy_drives_both_seats_through_blind_draws(self):
        agent = MoveSearch(MAKO, budget=1, depth=2)
        with torch.no_grad():
            head = agent.model.net.head[-1]
            head.bias[DRAW_BLIND] = 200
            head.weight[-3:].zero_()
            head.bias[-3:] = torch.tensor([math.log(2), 0, 0])
        # The next player always draws blind. P(win) - P(loss) is 1/4 for the leaf mover.
        _, rows = agent.decide(list(range(9)), 9)
        values = {a: v for a, v, _ in rows}
        self.assertAlmostEqual(values[0], -0.25)
        self.assertAlmostEqual(values[SKIP], 0.25)

    def test_belief_checkpoint_changes_the_hand_seen_after_a_skip(self):
        from lab.move_belief import BeliefNet

        with tempfile.TemporaryDirectory() as directory, torch.no_grad():
            net = BeliefNet(16)
            # Choose one copy of each of the earliest feasible islands, filling the hand.
            net.head.bias[1] = 200
            path = Path(directory) / "belief.pt"
            torch.save(dict(width=16, model=net.state_dict()), path)
            agent = make_agent(f"move-search:path={MAKO},budget=1,depth=1,belief={path}")
            _, rows = agent.decide(list(range(9)), 17)
            world = [0, 1, 2, 0, 1, 2, 6, 7, 8, SKIP]
            x = torch.from_numpy(agent.model.input_row(world))
            _, outcome = agent.model.net(x[None, :])
            win, loss, _ = outcome.softmax(1)[0].tolist()
            skip_value = next(q for a, q, _ in rows if a == SKIP)
            self.assertAlmostEqual(skip_value, loss - win, places=5)

    def test_history_keeps_the_three_new_face_up_cards_and_pads_shorter_rows(self):
        s = before_scoring(0, first=True)
        self.assertEqual(s.legal_actions(), [136, SKIP])
        with tempfile.TemporaryDirectory() as directory:
            net = MoveNet(16, 1, history=True, expanded=True)
            path = Path(directory) / "history.pt"
            torch.save(
                dict(width=16, layers=1, history=True, expanded=True, current=net.state_dict()),
                path,
            )
            agent = MoveSearch(path, budget=1, depth=1)
        seen = []
        agent.model.net.register_forward_pre_hook(lambda _, args: seen.append(args[0]))
        agent.decide(history(s), 41)
        root, leaves = seen
        self.assertEqual(leaves.shape, (2, root.shape[1] + 4))
        self.assertTrue((leaves[0, -3:] > 0).all())
        self.assertTrue((leaves[1, -3:] == 0).all())

    def test_finished_rollouts_keep_tiebreak_win_loss_and_draw(self):
        agent = MoveSearch(MAKO, budget=5, depth=3)
        # In game 23, placing and then skipping ties the score but wins the final round.
        for seed, expected in (
            (23, {26: 1, SKIP: -1}),
            (119, {35: -1, 97: -1, 72: 0, SKIP: -1}),
        ):
            s = before_scoring(seed)
            _, rows = agent.decide(history(s), 31)
            self.assertEqual({a: q for a, q, _ in rows}, expected)
        forced = before_scoring(23).apply_action(26)
        rng = random.Random(55)
        before = rng.getstate()
        self.assertEqual(agent.select_action(forced, rng), SKIP)
        self.assertEqual(rng.getstate(), before)

    def test_budgets_are_positive_whole_numbers(self):
        for kwargs in (dict(depth=0), dict(budget=-1), dict(depth=1.5)):
            with self.assertRaisesRegex(ValueError, "positive integers"):
                MoveSearch(MAKO, **kwargs)

    def test_tournament_repeats_search_against_the_frozen_policy(self):
        job = (f"move-search:path={MAKO},budget=1,depth=2", "mako-v1", 65203, 1, True)
        game = play_game(job)["game"]
        self.assertEqual(game, play_game(job)["game"])
        self.assertEqual(state_after(game["actions"]).winner(), game["winner"])
