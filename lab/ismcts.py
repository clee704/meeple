"""Single-observer ISMCTS (SO-ISMCTS, Cowling et al. 2012) for Kahuna.

One tree per decision, shared across determinizations. Every edge is keyed
by what the *root player* observes of the action (`_LogNode.observed`), so
the opponent's face-down discards and blind draws collapse into one child
each. Decision nodes use UCB1 with availability counts (subset-armed
bandit); chance nodes sample from the determinized pile.

Stateless across calls, as `meeple.ai.base.Agent` requires.
"""

import math
import random
import time

from lab import _env  # noqa: F401  (sys.path + torch stub)
from meeple.ai.base import Agent
from meeple.framework.game import CHANCE
from meeple.games.kahuna.engine import ISLANDS, KahunaState, _LogNode
from meeple.games.kahuna.heuristic import evaluate


class Node:
    """Tree node; also holds the stats of the edge that leads into it.
    `reward` is summed from the perspective of `mover`, the player who chose
    the edge (CHANCE for chance edges, whose stats are never read)."""

    __slots__ = ("children", "visits", "reward", "avail", "mover")

    def __init__(self, mover: int):
        self.children: dict[str, Node] = {}
        self.visits = 0
        self.reward = 0.0
        self.avail = 0
        self.mover = mover


def _player_key(actor: int, action: int, viewer: int) -> str:
    # Same masking as the engine's log, without applying the action.
    return _LogNode(None, actor, action, None).observed(viewer)


def _sample_chance(state: KahunaState, rng: random.Random) -> KahunaState:
    # Uniform over the pile's cards == chance_outcomes() distribution.
    return state.apply_action(ISLANDS.index(rng.choice(state.pile)))


class ISMCTSAgent(Agent):
    def __init__(
        self,
        iterations: int = 1000,
        seconds: float | None = None,
        c: float = 0.4,
        rollout: str = "trunc",
        rollout_plies: int = 20,
        eval_scale: float = 10.0,
        margin_weight: float = 0.0,
        resample_every: int = 16,
    ):
        """`iterations` (and optionally `seconds`, whichever ends first)
        bound each decision. `rollout` is "random" (to terminal) or "trunc"
        (`rollout_plies` random plies, stopping early at a scoring, then
        tanh(evaluate / eval_scale)). `margin_weight` adds a small
        score-difference tiebreak to terminal rewards. `resample_every` > 1
        reuses each determinization for that many iterations (determinizing
        costs about as much as a full random rollout). Defaults are the
        strongest settings measured at 0.25 s/decision (lab/NOTES.md)."""
        self.iterations = iterations
        self.seconds = seconds
        self.c = c
        self.rollout = rollout
        self.rollout_plies = rollout_plies
        self.eval_scale = eval_scale
        self.margin_weight = margin_weight
        self.resample_every = resample_every
        self.last_root: Node | None = None
        self.last_iterations = 0

    # --- reward -----------------------------------------------------------

    def _terminal_reward(self, s: KahunaState) -> tuple[float, float]:
        w = s.winner()
        r0 = 0.0 if w is None else (1.0 if w == 0 else -1.0)
        if self.margin_weight and s.premature_winner is None:
            r0 += self.margin_weight * math.tanh((s.scores[0] - s.scores[1]) / 3.0)
        return (r0, -r0)

    def _rollout(self, s: KahunaState, rng: random.Random) -> tuple[float, float]:
        if self.rollout == "random":
            while not s.is_terminal():
                if s.pending:
                    s = _sample_chance(s, rng)
                else:
                    s = s.apply_action(rng.choice(s._legal_actions))
            return self._terminal_reward(s)
        start_scoring = s.scoring_count
        plies = 0
        while not s.is_terminal():
            if s.pending:
                s = _sample_chance(s, rng)
                continue
            if plies >= self.rollout_plies or s.scoring_count != start_scoring:
                break
            s = s.apply_action(rng.choice(s._legal_actions))
            plies += 1
        if s.is_terminal():
            return self._terminal_reward(s)
        r0 = math.tanh(evaluate(s, 0) / self.eval_scale)
        return (r0, -r0)

    # --- search -----------------------------------------------------------

    def _iterate(self, s: KahunaState, root: Node, me: int, rng: random.Random):
        node = root
        path: list[Node] = []
        expanded = False
        while not s.is_terminal() and not expanded:
            if s.pending:
                s = _sample_chance(s, rng)
                key = s.log.observed(me)
                child = node.children.get(key)
                if child is None:
                    child = node.children[key] = Node(CHANCE)
                    expanded = True
                path.append(child)
                node = child
                continue
            mover = s.to_move
            by_key: dict[str, list[int]] = {}
            for a in s._legal_actions:
                by_key.setdefault(_player_key(mover, a, me), []).append(a)
            untried = []
            for key in by_key:
                child = node.children.get(key)
                if child is None:
                    untried.append(key)
                else:
                    child.avail += 1
            if untried:
                key = rng.choice(untried)
                child = node.children[key] = Node(mover)
                child.avail = 1
                expanded = True
            else:
                best, key = -math.inf, None
                c = self.c
                for k in by_key:
                    ch = node.children[k]
                    u = ch.reward / ch.visits + c * math.sqrt(math.log(ch.avail) / ch.visits)
                    if u > best:
                        best, key = u, k
                child = node.children[key]
            s = s.apply_action(rng.choice(by_key[key]))
            path.append(child)
            node = child
        reward = self._terminal_reward(s) if s.is_terminal() else self._rollout(s, rng)
        for n in path:
            n.visits += 1
            if n.mover != CHANCE:
                n.reward += reward[n.mover]

    def search(self, state: KahunaState, rng: random.Random) -> Node:
        me = state.current_player()
        root = Node(CHANCE)
        deadline = None if self.seconds is None else time.perf_counter() + self.seconds
        i = 0
        world = state
        while i < self.iterations:
            if i % self.resample_every == 0:
                world = state.resample_from_infostate(me, rng)
            self._iterate(world, root, me, rng)
            i += 1
            if deadline is not None and time.perf_counter() >= deadline:
                break
        self.last_iterations = i
        return root

    def select_action(self, state: KahunaState, rng: random.Random) -> int:
        legal = state.legal_actions()
        if len(legal) == 1:
            return legal[0]
        me = state.current_player()
        root = self.search(state, rng)
        self.last_root = root
        best, best_visits = [], -1
        for a in legal:
            ch = root.children.get(_player_key(me, a, me))
            v = ch.visits if ch is not None else 0
            if v > best_visits:
                best, best_visits = [a], v
            elif v == best_visits:
                best.append(a)
        return rng.choice(best)
