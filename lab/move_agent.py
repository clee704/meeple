"""Sample the move network directly to isolate learning from search."""

import kahuna_rs
import numpy as np
import torch

from lab.move_train import move_network
from lab.rs_agent import history
from meeple.ai.base import Agent


class MoveAgent(Agent):
    def __init__(self, path, weights="ema"):
        if weights not in ("current", "ema", "auto"):
            raise ValueError("choose current, ema or auto weights")
        checkpoint = torch.load(path, map_location="cpu", weights_only=True)
        if weights == "auto":
            weights = "ema" if checkpoint.get("spatial") else "current"
        self.include_history = checkpoint.get("history", False)
        self.expanded = checkpoint.get("expanded", False)
        self.recent = checkpoint.get("recent", False)
        self.net = move_network(checkpoint).eval()
        self.net.load_state_dict(checkpoint["model" if weights == "ema" else "current"])

    def env(self, count, seed, record=False):
        return kahuna_rs.SelfPlay(
            count, seed, self.include_history, self.expanded, self.recent, record
        )

    def input_row(self, actions):
        if self.expanded or self.recent:
            raw = kahuna_rs.move_input(actions, self.include_history, self.expanded, self.recent)
        elif self.include_history:
            raw = kahuna_rs.move_input(actions, True)
        else:
            raw = kahuna_rs.move_input(actions)
        return np.frombuffer(raw, dtype="<f4").copy()

    @torch.inference_mode()
    def probabilities(self, actions):
        x = torch.from_numpy(self.input_row(actions))
        logp, _ = self.net(x[None, :])
        return logp[0].exp().tolist()

    def select_action(self, state, rng):
        legal = state.legal_actions()
        if len(legal) == 1:
            return legal[0]
        p = self.probabilities(history(state))
        return rng.choices(legal, weights=[p[a] for a in legal])[0]
