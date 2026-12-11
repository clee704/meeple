"""An agent plus rules of thumb from lab/TACTICS.md, to measure whether a
rule helps on its own.

Tournament spec: `rules:NAME[,NAME...][@BASE]`, e.g. `rules:timing` (greedy
base) or `rules:take3@ismcts:seconds=0.25`. Each rule sees the state and the
base agent's choice and returns None, a replacement action, or a list of
allowed actions from which the base agent's preferred one is taken; the first
rule that answers wins.
"""

from lab import _env  # noqa: F401
from lab.ismcts import ISMCTSAgent, _player_key
from meeple.ai.base import Agent
from meeple.ai.heuristic import HeuristicAgent
from meeple.games.kahuna.engine import (
    DRAW_BLIND,
    FACEUP_BASE,
    ISLANDS,
    NUM_BRIDGES,
    REMOVE_AA_BASE,
    SKIP,
)
from meeple.games.kahuna.graph import BRIDGES
from meeple.games.kahuna.heuristic import evaluate


def _is_draw(action: int) -> bool:
    return action == DRAW_BLIND or FACEUP_BASE <= action < SKIP


def _is_remove(action: int) -> bool:
    return REMOVE_AA_BASE <= action < DRAW_BLIND


def _is_place(action: int) -> bool:
    return action < REMOVE_AA_BASE


def _greedy_among(s, actions: list[int]) -> int | None:
    """Greedy's choice restricted to `actions`; ties go to the first."""
    p = s.current_player()
    return max(actions, key=lambda a: evaluate(s.apply_action(a), p), default=None)


def _control(s) -> tuple:
    return tuple(s._controller(i) for i in ISLANDS)


def timing(s, greedy_action: int) -> int | None:
    """Rule 9: with one card left in the pile and face-up row, take it when
    ahead in islands (firing the scoring); skip when behind before scoring 3."""
    if not (_is_draw(greedy_action) or greedy_action == SKIP):
        return None
    if len(s.pile) + sum(f is not None for f in s.face_up) != 1:
        return None
    p = s.current_player()
    lead = s._controlled_islands(p) - s._controlled_islands(1 - p)
    legal = s.legal_actions()
    if lead > 0:
        return next((a for a in legal if _is_draw(a)), None)
    if lead < 0 and s.scoring_count == 2 and SKIP in legal:
        return SKIP
    return None


def noremove1(s, greedy_action: int) -> int | None:
    """Rule 8: no removals before scoring 1."""
    if s.scoring_count > 0 or not _is_remove(greedy_action):
        return None
    return [a for a in s.legal_actions() if not _is_remove(a)]


def holdhand(s, greedy_action: int) -> int | None:
    """Rule 7: after scoring 1, place a bridge only when it changes who controls
    an island; otherwise end the turn the way greedy would."""
    if s.scoring_count == 0 or not _is_place(greedy_action):
        return None
    if _control(s.apply_action(greedy_action)) != _control(s):
        return None
    return [a for a in s.legal_actions() if a >= DRAW_BLIND]


def keep2(s, greedy_action: int) -> int | None:
    """Softer rule 7: after scoring 1, a placement that changes no island's
    control must leave at least 2 cards in hand."""
    if s.scoring_count == 0 or not _is_place(greedy_action):
        return None
    if len(s.hands[s.current_player()]) - 1 >= 2:
        return None
    return holdhand(s, greedy_action)


SMALL = {"ALOA", "LALE"}


def small1(s, greedy_action: int) -> int | None:
    """Rule 3: before scoring 1, when greedy places a bridge, place one that
    touches ALOA or LALE if any is legal."""
    if s.scoring_count > 0 or not _is_place(greedy_action):
        return None
    small = [a for a in s.legal_actions() if _is_place(a) and SMALL & set(BRIDGES[a % NUM_BRIDGES])]
    if not small or greedy_action in small:
        return None
    return small


def take3(s, base_action: int) -> list[int] | None:
    """With one card left in the pile and face-up row before scoring 3, never
    skip: whoever takes that card gets the game's last turn."""
    if base_action != SKIP or s.scoring_count != 2:
        return None
    if len(s.pile) + sum(f is not None for f in s.face_up) != 1:
        return None
    return [a for a in s.legal_actions() if a != SKIP]


RULES = {
    "timing": timing,
    "noremove1": noremove1,
    "holdhand": holdhand,
    "keep2": keep2,
    "small1": small1,
    "take3": take3,
}


class RuleAgent(Agent):
    def __init__(self, names: list[str], base: Agent | None = None):
        unknown = set(names) - RULES.keys()
        if unknown:
            raise ValueError(f"unknown rules {sorted(unknown)}; known: {sorted(RULES)}")
        self._base = base or HeuristicAgent(evaluate)
        self._rules = [RULES[n] for n in names]

    def select_action(self, state, rng):
        if isinstance(self._base, ISMCTSAgent):
            self._base.last_root = None
        action = self._base.select_action(state, rng)
        for rule in self._rules:
            override = rule(state, action)
            if isinstance(override, list):
                override = self._preferred(state, override)
            if override is not None:
                return override
        return action

    def _preferred(self, state, actions: list[int]) -> int | None:
        root = getattr(self._base, "last_root", None)
        if root is None:
            return _greedy_among(state, actions)
        me = state.current_player()

        def visits(a):
            ch = root.children.get(_player_key(me, a, me))
            return ch.visits if ch is not None else 0

        return max(actions, key=visits, default=None)
