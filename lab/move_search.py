"""One regularized policy update with MoveNet rollouts. See PLANNING.md."""

import math
import random

import kahuna_rs
import numpy as np
import torch

from lab.check_kahuna_rs import state_after
from lab.move_agent import MoveAgent
from lab.move_train import MOVES
from lab.rs_agent import history
from meeple.ai.base import Agent
from meeple.framework.chance import resolve_chance


class MoveSearch(Agent):
    """Round the rollout budget up to whole deals. Depth includes the candidate."""

    def __init__(self, path, weights="auto", budget=32, depth=2, belief=None):
        if not all(isinstance(n, int) and n > 0 for n in (budget, depth)):
            raise ValueError("budget and depth must be positive integers")
        self.budget = budget
        self.depth = depth
        self.model = MoveAgent(path, weights)
        self.belief = None
        if belief is not None:
            from lab.move_belief import BeliefSampler

            self.belief = BeliefSampler(belief)

    def select_action(self, state, rng):
        legal = state.legal_actions()
        if len(legal) == 1:
            return legal[0]
        return self.decide(history(state), rng.getrandbits(64))[0]

    @torch.inference_mode()
    def decide(self, actions, seed):
        """Return the sampled action and (action, mean signed value, probability) rows."""
        rng = random.Random(seed)
        root = self.model.input_row(actions)
        viewer = int(root[0])
        legal = np.flatnonzero(root[1 : MOVES + 1]).tolist()
        logp, _ = self.model.net(torch.from_numpy(root[None, :]))
        count = math.ceil(self.budget / len(legal))
        if self.belief is None:
            worlds = kahuna_rs.BeliefFlow(actions).baseline(count, rng.getrandbits(64))
        else:
            worlds = self.belief.sample(actions, count, rng)
        q = self._rollouts(worlds, legal, viewer, rng)

        # Ataraxos supplement, Eqs. 7–8. Only a uniform magnet cancels out.
        alpha, beta = 0.002, 0.02
        scores = q + beta * logp[0, legal].double()
        if hasattr(self.model.net, "log_magnet"):
            mask = torch.from_numpy(root[None, 1 : MOVES + 1]).bool()
            scores += alpha * self.model.net.log_magnet(mask)[0, legal].double()
        probs = (scores / (alpha + beta)).softmax(0).tolist()
        move = rng.choices(legal, weights=probs)[0]
        return move, list(zip(legal, q.tolist(), probs, strict=True))

    def _rollouts(self, worlds, legal, viewer, rng):
        # Flat indices keep each terminal return in its original (deal, action) slot.
        live = []
        for world in worlds:
            s = state_after(world)
            for _ in legal:
                live.append((len(live), s))
        returns = torch.empty(len(live), dtype=torch.float64)
        moves = legal * len(worlds)
        for ply in range(1, self.depth + 1):
            ongoing = []
            for (index, s), move in zip(live, moves, strict=True):
                child = resolve_chance(s.apply_action(move), rng)
                if child.is_terminal():
                    winner = child.winner()
                    returns[index] = 0 if winner is None else (1 if winner == viewer else -1)
                else:
                    ongoing.append((index, child))
            live = ongoing
            if not live:
                break

            # A refill or reshuffle can make histories differ in length within one ply.
            rows = [self.model.input_row(history(s)) for _, s in live]
            x = np.zeros((len(rows), max(map(len, rows))), dtype=np.float32)
            for row, dest in zip(rows, x, strict=True):
                dest[: len(row)] = row
            batch = torch.from_numpy(x)
            policy, outcome = self.model.net(batch)
            if ply == self.depth:
                win, loss, _ = outcome.softmax(1).unbind(1)
                values = torch.where(batch[:, 0] == viewer, win - loss, loss - win)
                returns[[index for index, _ in live]] = values.double()
            else:
                generator = torch.Generator().manual_seed(rng.getrandbits(64))
                moves = torch.multinomial(policy.exp(), 1, generator=generator).flatten().tolist()
        return returns.view(len(worlds), len(legal)).mean(0)
