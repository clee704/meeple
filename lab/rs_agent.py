"""SO-ISMCTS for Kahuna, run by the Rust crate in `lab/kahuna_rs/`.

Single-observer ISMCTS (Cowling et al. 2012): one tree per decision, shared
across determinizations. Every edge is keyed by what the root player
observes of the action, so the opponent's face-down discards and blind draws
collapse into one child each. Decision nodes use UCB1 with availability
counts (subset-armed bandit); chance nodes sample from the determinized pile.
Python passes the full action history; Rust replays it with its own engine,
samples hidden cards (`kahuna_rs.resample`) and searches.

`iterations` (and optionally `seconds`, whichever ends first) bound each
decision. `c` is the UCB1 exploration constant. `rollout` is "random" (to
terminal) or "trunc" (up to `rollout_plies` player actions, stopping at a
scoring, then tanh(evaluate / eval_scale)). `margin_weight` adds a small
score-difference tiebreak to terminal rewards. `resample_every` > 1 reuses
each determinization for that many iterations (determinizing costs about as
much as a full random rollout). `mast_eps` > 0 makes rollout plies pick the
legal action with the best average reward so far in this search (MAST, per
player and action id) with probability 1 - mast_eps, and a uniform random
one otherwise. `leaf` "fit" replaces the truncated rollout's evaluate with
lab/value.py's fitted win probability p, as 2p - 1; "heuristic" keeps
evaluate. Defaults are the strongest settings measured (lab/NOTES.md): at
2,000 iterations c=1.0 beats 0.7 (0.56 over 600 games), which beats 0.4,
and leaf "fit" beats "heuristic" (0.72 over 180 games).

`mo`: true (or 1, as `lab.tournament` passes it)
searches with one tree per player, keyed by that player's observations
(multiple-observer ISMCTS), instead of one tree keyed by the root player's,
and `cheat`: true (or 1) searches the true state, both hands included, with
nothing hidden in the tree keys, as a diagnostic; it excludes `mo`.
`mast_island`: true (or 1) keys MAST's face-up draws by the island in the
slot instead of the slot. `nst=N` (0 off) adds N-gram selection to the
rollouts: an action's MAST mean is averaged with the mean of (previous player
action, action) once that pair has N samples. `ov=F` (0 off, needs `mo`)
makes a share F of the sampled worlds opponent-view worlds (#37): the root
player's hidden cards are redrawn from the opponent's view, and only the
opponent's tree learns from them, while the other worlds train only
the root player's tree. Replies still pool different opponent hands and
can fall back to root-trained MAST. `ov=1` leaves the root player's tree empty (tests only).
`leaf="nn"` scores leaves with the value net in `lab/nn/leaf.bin`
(`lab/nn_train.py`), or the file given as `nn`.
`policy=N` selects policy-vN.bin for all opponent moves using only
the mover's observations. It excludes `mo`, `ov` and `cheat`.
With `policy=1,rollout=policy`, the same network samples the root player's
rollout moves from that player's observations. Tree selection stays UCB.
`policy=1,rollout=root_mean` uses UCB only to allocate simulations at the
root. After the candidate action both seats sample from the policy. The
highest mean reward wins. `rollout=root_visits` uses the same simulations
and returns the most visited move, like the full tree.
`policy=1,rollout_plies=0` evaluates the leaf after resolving pending chance.
Build the wheel as `lab/kahuna_rs/README.md` describes.
"""

import json
import struct
from array import array
from pathlib import Path

import kahuna_rs

from lab import _env  # noqa: F401  (sys.path + torch stub)
from meeple.ai.base import Agent
from meeple.games.kahuna.engine import KahunaState

_WEIGHTS = Path(__file__).with_name("value_weights.json")
NN_WEIGHTS = Path(__file__).parent / "nn" / "leaf.bin"


def load_nn(path) -> tuple[list[int], list[float]]:
    """Layer widths and flat weights from a `lab/nn_train.py` file."""
    data = Path(path).read_bytes()
    if data[:4] != b"KNN1":
        raise ValueError(f"{path}: not a KNN1 net")
    (n,) = struct.unpack_from("<I", data, 4)
    sizes = list(struct.unpack_from(f"<{n}I", data, 8))
    weights = array("f")
    weights.frombytes(data[8 + 4 * n :])
    if struct.pack("=I", 1) != struct.pack("<I", 1):
        weights.byteswap()
    return sizes, weights.tolist()


def load_policy(version: int) -> tuple[list[int], list[float]]:
    if isinstance(version, int) and version > 0:
        path = NN_WEIGHTS.with_name(f"policy-v{int(version)}.bin")
        if path.is_file():
            return load_nn(path)
    raise ValueError(f"unknown opponent policy {version!r}")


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
        ov: float = 0.0,
        nn: str | None = None,
        policy: int = 0,
    ):
        # Weights are read here so a refit needs no rebuild.
        weights = json.loads(_WEIGHTS.read_text())
        nn_sizes, nn_weights = load_nn(nn or NN_WEIGHTS) if leaf == "nn" else (None, None)
        policy_sizes, policy_weights = load_policy(policy) if policy != 0 else (None, None)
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
            ov=float(ov),
            nn_sizes=nn_sizes,
            nn_weights=nn_weights,
            policy_sizes=policy_sizes,
            policy_weights=policy_weights,
        )
        # Each searched root action's (visits, summed reward); None after a
        # forced move.
        self.last_stats: dict[int, tuple[int, float]] | None = None
        self.last_iterations = 0
        # The chosen root action's mean reward as a win rate for the mover,
        # (mean + 1) / 2 with draws at 0.5; None after a forced move, and
        # always None with margin_weight, whose shaped rewards exceed +-1.
        self.last_value: float | None = None
        self._win_rate_rewards = margin_weight == 0.0

    def select_action(self, state: KahunaState, rng) -> int:
        # Reset so a forced move does not leave the previous decision's
        # stats for the tournament log.
        self.last_stats = None
        self.last_value = None
        legal = state.legal_actions()
        if len(legal) == 1:
            return legal[0]
        action, self.last_iterations, stats = self._searcher.search(
            history(state), rng.getrandbits(64)
        )
        self.last_stats = {a: (visits, reward) for a, visits, reward in stats}
        visits, reward = self.last_stats.get(action, (0, 0.0))
        if visits and self._win_rate_rewards:
            self.last_value = (reward / visits + 1) / 2
        return action
