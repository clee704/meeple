"""Search experiments for Kahuna, separate from the rated ISMCTS ladder."""

from pathlib import Path

import kahuna_rs

from lab.rs_agent import history, load_nn, load_policy
from meeple.ai.base import Agent

MODELS = Path(__file__).with_name("nn")


class Planner(Agent):
    def __init__(self, method, budget, width=4, eta=50, alpha=0.002, plies=10, belief=1):
        self.method = method
        self.budget = budget
        self.width = width
        self.solver = kahuna_rs.Planner(
            load_policy(3),
            load_nn(MODELS / "leaf-v4-search.bin"),
            plies,
            eta,
            alpha,
            load_nn(MODELS / "belief-v1.bin")
            if belief and method not in ("gravel", "shallow")
            else None,
        )

    def decide(self, actions, seed):
        return self.solver.search(actions, seed, self.method, self.budget, self.width)

    def select_action(self, state, rng):
        legal = state.legal_actions()
        if len(legal) == 1:
            return legal[0]
        return self.decide(history(state), rng.getrandbits(64))[0]
