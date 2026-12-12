"""`ISMCTSAgent` (single tree) run by the Rust port in `lab/kahuna_rs/`.

Python passes the full action history; Rust replays it with its own engine
and searches. Same parameters and defaults as `ISMCTSAgent` without
`trees`/`parallel`, plus `mo`: true (or 1, as `lab.tournament` passes it)
searches with one tree per player, keyed by that player's observations
(multiple-observer ISMCTS), instead of one tree keyed by the root player's,
and `cheat`: true (or 1) searches the true state, both hands included, with
nothing hidden in the tree keys, as a diagnostic; it excludes `mo`.
`mast_island`: true (or 1) keys MAST's face-up draws by the island in the
slot instead of the slot. `nst=N` (0 off) adds N-gram selection to the
rollouts: an action's MAST mean is averaged with the mean of (previous player
action, action) once that pair has N samples.
`leaf="nn"` scores leaves with the value net in `lab/nn/leaf.bin`
(`lab/nn_train.py`), or the file given as `nn`.
Build the wheel as `lab/kahuna_rs/README.md` describes.
"""

import json
import struct
from array import array
from pathlib import Path

import kahuna_rs

from lab import _env  # noqa: F401  (sys.path + torch stub)
from lab.ismcts import Node, _player_key
from meeple.ai.base import Agent
from meeple.framework.game import CHANCE
from meeple.games.kahuna.engine import KahunaState

_WEIGHTS = Path(__file__).with_name("value_weights.json")
NN_WEIGHTS = Path(__file__).parent / "nn" / "leaf.bin"


def load_nn(path) -> tuple[list[int], list[float]]:
    """Layer widths and flat weights from a `lab/nn_train.py` file."""
    data = Path(path).read_bytes()
    if data[:4] != b"KNN1":
        raise ValueError(f"{path}: not a leaf net")
    (n,) = struct.unpack_from("<I", data, 4)
    sizes = list(struct.unpack_from(f"<{n}I", data, 8))
    weights = array("f")
    weights.frombytes(data[8 + 4 * n :])
    if struct.pack("=I", 1) != struct.pack("<I", 1):
        weights.byteswap()
    return sizes, weights.tolist()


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
        mast_island: bool = False,
        nst: int = 0,
        nn: str | None = None,
    ):
        # Weights are read here so a refit needs no rebuild.
        weights = json.loads(_WEIGHTS.read_text())
        nn_sizes, nn_weights = load_nn(nn or NN_WEIGHTS) if leaf == "nn" else (None, None)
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
            mast_island=bool(mast_island),
            nst=int(nst),
            nn_sizes=nn_sizes,
            nn_weights=nn_weights,
        )
        self.last_root: Node | None = None
        self.last_iterations = 0
        # The chosen root action's mean reward as a win rate for the mover,
        # (mean + 1) / 2 with draws at 0.5; None after a forced move, and
        # always None with margin_weight, whose shaped rewards exceed +-1.
        self.last_value: float | None = None
        self._win_rate_rewards = margin_weight == 0.0

    def select_action(self, state: KahunaState, rng) -> int:
        # Reset so a forced move does not leave the previous decision's
        # root for the tournament log.
        self.last_root = None
        self.last_value = None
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
            if a == action and visits and self._win_rate_rewards:
                self.last_value = (reward / visits + 1) / 2
        self.last_root = root
        return action
