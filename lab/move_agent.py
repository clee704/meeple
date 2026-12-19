"""Sample the move network directly to isolate learning from search."""

import kahuna_rs
import numpy as np
import torch

from lab.move_train import MoveNet
from lab.rs_agent import history
from meeple.ai.base import Agent


class MoveAgent(Agent):
    def __init__(self, path, weights="ema"):
        if weights not in ("current", "ema"):
            raise ValueError("choose current or ema weights")
        checkpoint = torch.load(path, map_location="cpu", weights_only=True)
        self.net = MoveNet(
            checkpoint["width"], checkpoint["layers"], checkpoint.get("history", False)
        ).eval()
        self.net.load_state_dict(checkpoint["model" if weights == "ema" else "current"])

    @torch.inference_mode()
    def probabilities(self, actions):
        if self.net.history is None:
            raw = kahuna_rs.move_input(actions)
        else:
            raw = kahuna_rs.move_input(actions, True)
        x = torch.from_numpy(np.frombuffer(raw, dtype="<f4").copy())
        logp, _ = self.net(x[None, :])
        return logp[0].exp().tolist()

    def select_action(self, state, rng):
        legal = state.legal_actions()
        if len(legal) == 1:
            return legal[0]
        p = self.probabilities(history(state))
        return rng.choices(legal, weights=[p[a] for a in legal])[0]
