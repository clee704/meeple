"""`ISMCTSAgent` (single tree) run by the Rust port in `lab/kahuna_rs/`.

Python passes the full action history; Rust replays it with its own engine
and searches. Same parameters and defaults as `ISMCTSAgent` without
`trees`/`parallel`, plus `mo`: true (or 1, as `lab.tournament` passes it)
searches with one tree per player, keyed by that player's observations
(multiple-observer ISMCTS), instead of one tree keyed by the root player's,
and `cheat`: true (or 1) searches the true state, both hands included, with
nothing hidden in the tree keys, as a diagnostic; it excludes `mo`.
Build the wheel as `lab/kahuna_rs/README.md` describes.
"""

import json
from pathlib import Path

import kahuna_rs

from lab import _env  # noqa: F401  (sys.path + torch stub)
from lab.ismcts import Node, _player_key
from meeple.ai.base import Agent
from meeple.framework.game import CHANCE
from meeple.games.kahuna.engine import KahunaState

_WEIGHTS = Path(__file__).with_name("value_weights.json")


def history(state: KahunaState) -> list[int]:
    """Every action from the initial state, chance outcomes included."""
    actions = []
    node = state.log
    while node is not None:
        actions.append(node.action)
        node = node.parent
    actions.reverse()
    return actions


class RSAgent(Agent):
    def __init__(
        self,
        iterations: int = 1000,
        seconds: float | None = None,
        c: float = 1.0,
        rollout: str = "trunc",
        rollout_plies: int = 10,
        eval_scale: float = 10.0,
        margin_weight: float = 0.0,
        resample_every: int = 16,
        mast_eps: float = 0.5,
        leaf: str = "fit",
        mo: bool = False,
        cheat: bool = False,
    ):
        # Weights are read here so a refit needs no rebuild.
        weights = json.loads(_WEIGHTS.read_text())
        self._searcher = kahuna_rs.Searcher(
            iterations=iterations,
            seconds=seconds,
            c=c,
            rollout=rollout,
            rollout_plies=rollout_plies,
            eval_scale=eval_scale,
            margin_weight=margin_weight,
            resample_every=resample_every,
            mast_eps=mast_eps,
            leaf=leaf,
            coef=weights["coef"],
            intercept=weights["intercept"],
            mo=bool(mo),
            cheat=bool(cheat),
        )
        self.last_root: Node | None = None
        self.last_iterations = 0

    def select_action(self, state: KahunaState, rng) -> int:
        # Reset so a forced move does not leave the previous decision's
        # root for the tournament log.
        self.last_root = None
        legal = state.legal_actions()
        if len(legal) == 1:
            return legal[0]
        me = state.current_player()
        action, self.last_iterations, stats = self._searcher.search(
            history(state), rng.getrandbits(64)
        )
        # The root's player children, in `ISMCTSAgent.last_root`'s shape.
        root = Node(CHANCE)
        for a, visits, reward in stats:
            child = root.children[_player_key(me, a, me)] = Node(me)
            child.visits, child.reward = visits, reward
        self.last_root = root
        return action
