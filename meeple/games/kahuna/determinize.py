"""ISMCTS determinization for Kahuna (`KahunaState.resample_from_infostate`):
sample a full state from the posterior over the worlds consistent with
everything a viewer has observed, by replaying the state's public action log
from a fresh initial state with the hidden identities re-sampled.

The viewer's masked log hides the identity behind two kinds of event: the
opponent's blind draws (including their initial deal) and the opponent's
face-down discards. The generative model the viewer conditions on: every
chance draw takes a uniformly random card from the pile, every opponent
face-down discard takes a uniformly random card from the opponent's hand,
and every other opponent action is taken as given (no opponent model), so
an open play only requires its card to be in hand. A world's weight is the
product, over every draw, seen or hidden, of the pile's count of the drawn
island at that moment, times the product, over hidden discards, of the
hand's count of the discarded island; pile and hand sizes are the same in
every world, so the denominators cancel. Seen draws carry weight too: a
visible card is likelier to have been left in the pile by the opponent's
earlier draws when more of its copies were there.

1. `_compile` flattens the masked log into the viewer's-eye card flow:
   ops that move known identities and the two decision ops for the
   opponent's hidden identities.
2. `_prepare` filters forward. The viewer always knows the multiset U of
   cards outside its visible zones (pile + opponent hand + opponent's
   face-down discards since the last reshuffle), so the hidden state is
   just (opponent hand H, those discards X), with pile = U - H - X. Walking
   the ops, it keeps every reachable state's total prefix weight: seen
   draws multiply by the pile count (dropping states without the card),
   decisions branch with their weights, open plays drop hands without the
   card, and a reshuffle folds X and the open discards into the new pile.
   The pass depends only on (log, viewer), so it is cached for ISMCTS,
   which resamples many times from one root.
   After each decision op, a table of more than `CAP` states is thinned
   (`_thin`); see `CAP`. Histories with many blind draws or hidden discards
   in one epoch would otherwise grow without bound. The cap is large
   enough that sampling is exact on every history measured.
3. `_sample` samples backward: a final state in proportion to its weight,
   then, op by op, the predecessor in proportion to its forward weight times
   the transition weight, which reads off each hidden identity.
4. `_apply` re-applies the whole log through the real engine with every
   hidden identity forced to its sampled value; `apply_action`'s legality
   checks backstop the construction.

Opponent decisions are deliberately not modeled — belief-weighted
determinization belongs in `ai/`, layered over this sampler (see the
`State.resample_from_infostate` contract).
"""

import random
from bisect import bisect_right
from collections import Counter
from dataclasses import dataclass
from fractions import Fraction
from itertools import accumulate

from meeple.framework.game import CHANCE, Action
from meeple.games.kahuna.engine import (
    BRIDGES,
    DECK,
    DISCARD_BASE,
    DRAW_BLIND,
    FACEUP_BASE,
    NUM_FACEUP_SLOTS,
    PLACE_B_BASE,
    REMOVE_AA_BASE,
    REMOVE_AB_BASE,
    REMOVE_BB_BASE,
    SKIP,
    KahunaGame,
    KahunaState,
    _LogNode,
)
from meeple.games.kahuna.graph import ISLANDS

_NUM_ISLANDS = len(ISLANDS)
_ISLAND_INDEX = {island: index for index, island in enumerate(ISLANDS)}
_EMPTY = (0,) * _NUM_ISLANDS


def resample_from_infostate(state: KahunaState, viewer: int, rng: random.Random) -> KahunaState:
    global _cached
    cached = _cached  # read once: another thread may replace it
    if cached is None or cached[0] is not state.log or cached[1] != viewer:
        entries: list[_LogNode] = []
        node = state.log
        while node is not None:
            entries.append(node)
            node = node.parent
        entries.reverse()
        cached = (state.log, viewer, entries, _filter(_compile(entries, viewer), 1.0, CAP))
        _cached = cached
    _, _, entries, prepared = cached
    draw_choices, discard_choices = _sample(prepared, rng)
    return _apply(entries, viewer, draw_choices, discard_choices)


# The last (log, viewer, entries, prepared pass), so repeated resampling
# from one ISMCTS root filters only once. Holding the log node itself
# makes the identity check safe: the node can't be freed and reused.
_cached: tuple | None = None


def _spent_cards(action: Action) -> tuple[str, ...]:
    """Which card(s) a place/remove action pays — the identities are part
    of the action encoding (see the engine's module docstring)."""
    a, b = BRIDGES[action % len(BRIDGES)]
    if action < PLACE_B_BASE:
        return (a,)
    if action < REMOVE_AA_BASE:
        return (b,)
    if action < REMOVE_BB_BASE:
        return (a, a)
    if action < REMOVE_AB_BASE:
        return (b, b)
    return (a, b)


# One op per card movement the viewer can reason about, in log order:
#   ("draw_seen", island)           observed deal/draw: pile -> a visible zone
#   ("draw_hidden",)                DECISION: pile -> opponent hand
#   ("gain", island)                witnessed face-up take -> opponent hand
#   ("spend", cards)                opponent's open play: hand -> discards
#   ("shed", cards)                 viewer's open play / face-down discard -> discards
#   ("discard_hidden", index)       DECISION: opponent hand -> hidden discards
#                                   (index: the log entry's)
#   ("reshuffle",)                  all discards become the new (empty) pile
_Op = tuple


@dataclass
class _Flow:
    ops: list[_Op]
    deck: Counter  # the initial pile


def _compile(entries: list[_LogNode], viewer: int) -> _Flow:
    face_up: list[str | None] = [None] * NUM_FACEUP_SLOTS
    ops: list[_Op] = []
    previous_was_reshuffle = False

    for index, entry in enumerate(entries):
        if entry.actor == CHANCE:
            card = ISLANDS[entry.action]
            destination = entry.destination
            if destination.startswith("reshuffle:"):
                destination = destination.removeprefix("reshuffle:")
                if not previous_was_reshuffle:
                    ops.append(("reshuffle",))
                previous_was_reshuffle = True
            else:
                previous_was_reshuffle = False
            if destination == f"hand{1 - viewer}":
                ops.append(("draw_hidden",))
            else:
                if destination.startswith("faceup"):
                    face_up[int(destination[len("faceup") :])] = card
                ops.append(("draw_seen", card))
            continue
        previous_was_reshuffle = False
        action = entry.action
        if FACEUP_BASE <= action < SKIP:
            slot = action - FACEUP_BASE
            if entry.actor != viewer:
                ops.append(("gain", face_up[slot]))
            face_up[slot] = None
        elif action in (DRAW_BLIND, SKIP):
            continue
        elif action >= DISCARD_BASE:
            if entry.actor == viewer:
                ops.append(("shed", (ISLANDS[action - DISCARD_BASE],)))
            else:
                ops.append(("discard_hidden", index))
        else:
            cards = _spent_cards(action)
            ops.append(("spend", cards) if entry.actor != viewer else ("shed", cards))
    return _Flow(ops, Counter(DECK))


# A hidden state: (opponent hand, opponent's face-down discards since the
# last reshuffle), each a tuple of per-island counts.
_State = tuple[tuple[int, ...], tuple[int, ...]]


def _shifted(counts: tuple[int, ...], island: int, delta: int) -> tuple[int, ...]:
    return counts[:island] + (counts[island] + delta,) + counts[island + 1 :]


# The most states a forward table keeps after a decision op. Sampling is
# exact while every table fits, which covers every history measured: the
# largest table seen, over 278 discard-heavy histories, held 884,238
# states. Exactness costs time and memory: a history whose largest table
# held 542,220 states took 18.6 s and 535 MiB here (0.09 s and about
# 25 MiB in the Rust port). Beyond the cap the pass is a deterministic
# particle approximation, and `_filter` redoes it exactly when later
# evidence rules out every kept state. This sorts `(hand, hidden)` tuples
# while the Rust port sorts packed keys, so their thinned tables differ
# once the cap is reached.
CAP = 1 << 20


def _thin(table: dict[_State, float], cap: int) -> dict[_State, float]:
    """Deterministic systematic resampling down to at most `cap` states:
    with step = total / cap, the points (k + 1/2) * step, k < cap, fall on
    the states' cumulative weights in key order, and each state hit keeps
    hits * step. The total stays the same and each kept weight is within one
    step of the original. A table within the cap is returned as is."""
    if len(table) <= cap:
        return table
    total = sum(table.values())
    step = total / cap
    kept: dict[_State, float] = {}
    cumulative, point = 0, 0
    for key in sorted(table):
        cumulative += table[key]
        first = point
        while point < cap and (2 * point + 1) * step / 2 < cumulative:
            point += 1
        if point > first:
            kept[key] = (point - first) * step
    return kept


@dataclass
class _Prepared:
    ops: list[_Op]
    unknown: list[tuple[int, ...]]  # U before each op
    before: dict[int, dict[_State, float]]  # forward table before each decision op
    final: dict[_State, float]
    final_states: list[_State]  # `final`'s states...
    final_cumulative: list[float]  # ...and their cumulative weights


def _filter(flow: _Flow, one, cap: int) -> _Prepared:
    """`_prepare` thinned to `cap`, redone exactly if thinning ruled out
    every final state."""
    prepared = _prepare(flow, one, cap)
    if not prepared.final:
        prepared = _prepare(flow, one, None)
    if not prepared.final:
        raise ValueError("no world is consistent with the log")
    return prepared


def _prepare(flow: _Flow, one, cap: int | None) -> _Prepared:
    """Forward filtering, thinning to `cap` states unless it is None.
    `one` sets the weight type: 1.0 for sampling, `Fraction(1)` for exact
    probabilities."""
    unknown = [flow.deck[island] for island in ISLANDS]
    open_discards = [0] * _NUM_ISLANDS  # since the last reshuffle
    table: dict[_State, float] = {(_EMPTY, _EMPTY): one}
    unknown_before: list[tuple[int, ...]] = []
    before: dict[int, dict[_State, float]] = {}
    for position, op in enumerate(flow.ops):
        unknown_before.append(tuple(unknown))
        kind = op[0]
        following: dict[_State, float] = {}
        if kind == "draw_seen":
            island = _ISLAND_INDEX[op[1]]
            for (hand, hidden), weight in table.items():
                count = unknown[island] - hand[island] - hidden[island]
                if count:
                    following[hand, hidden] = weight * count
            unknown[island] -= 1
        elif kind == "gain":
            island = _ISLAND_INDEX[op[1]]
            for (hand, hidden), weight in table.items():
                following[_shifted(hand, island, 1), hidden] = weight
            unknown[island] += 1
        elif kind == "spend":
            for (hand, hidden), weight in table.items():
                for card in op[1]:
                    island = _ISLAND_INDEX[card]
                    if not hand[island]:
                        break
                    hand = _shifted(hand, island, -1)
                else:
                    following[hand, hidden] = weight
            for card in op[1]:
                unknown[_ISLAND_INDEX[card]] -= 1
                open_discards[_ISLAND_INDEX[card]] += 1
        elif kind == "shed":
            following = table
            for card in op[1]:
                open_discards[_ISLAND_INDEX[card]] += 1
        elif kind == "reshuffle":
            # The pile is empty here (scoring triggers on depletion), so
            # X = U - H and each hand maps to one state.
            for (hand, _hidden), weight in table.items():
                following[hand, _EMPTY] = weight
            for island in range(_NUM_ISLANDS):
                unknown[island] += open_discards[island]
                open_discards[island] = 0
        elif kind == "draw_hidden":
            before[position] = table
            for (hand, hidden), weight in table.items():
                for island in range(_NUM_ISLANDS):
                    count = unknown[island] - hand[island] - hidden[island]
                    if count:
                        key = (_shifted(hand, island, 1), hidden)
                        following[key] = following.get(key, 0) + weight * count
        else:  # discard_hidden
            before[position] = table
            for (hand, hidden), weight in table.items():
                for island in range(_NUM_ISLANDS):
                    if hand[island]:
                        key = (_shifted(hand, island, -1), _shifted(hidden, island, 1))
                        following[key] = following.get(key, 0) + weight * hand[island]
        if kind in ("draw_seen", "draw_hidden", "discard_hidden"):
            total = sum(following.values())
            following = {key: weight / total for key, weight in following.items()}
        if cap is not None and kind in ("draw_hidden", "discard_hidden"):
            following = _thin(following, cap)
        table = following
    return _Prepared(
        flow.ops, unknown_before, before, table, list(table), list(accumulate(table.values()))
    )


def _predecessors(
    prepared: _Prepared, position: int, state: _State
) -> list[tuple[str | None, _State, float]]:
    """The (hidden identity or None, state before, weight) of every way into
    `state` at op `position`; weights are proportional to the posterior."""
    op, unknown = prepared.ops[position], prepared.unknown[position]
    kind = op[0]
    hand, hidden = state
    if kind == "gain":
        return [(None, (_shifted(hand, _ISLAND_INDEX[op[1]], -1), hidden), 1)]
    if kind == "spend":
        for card in op[1]:
            hand = _shifted(hand, _ISLAND_INDEX[card], 1)
        return [(None, (hand, hidden), 1)]
    if kind == "reshuffle":
        return [(None, (hand, tuple(u - h for u, h in zip(unknown, hand, strict=True))), 1)]
    if kind not in ("draw_hidden", "discard_hidden"):
        return [(None, state, 1)]
    table = prepared.before[position]
    options = []
    for island in range(_NUM_ISLANDS):
        if kind == "draw_hidden" and hand[island]:
            previous = (_shifted(hand, island, -1), hidden)
            count = unknown[island] - previous[0][island] - hidden[island]
        elif kind == "discard_hidden" and hidden[island]:
            previous = (_shifted(hand, island, 1), _shifted(hidden, island, -1))
            count = previous[0][island]
        else:
            continue
        weight = table.get(previous, 0)
        if weight and count:
            options.append((ISLANDS[island], previous, weight * count))
    return options


def _pick(options: list, rng: random.Random):
    """An option's last element is its weight."""
    threshold = rng.random() * sum(option[-1] for option in options)
    for option in options[:-1]:
        threshold -= option[-1]
        if threshold < 0:
            return option
    return options[-1]


def _sample(prepared: _Prepared, rng: random.Random) -> tuple[list[str], dict[int, str]]:
    """Backward sampling. Returns the hidden draw identities in op order
    and the hidden discard identities by log-entry index."""
    cumulative = prepared.final_cumulative
    index = bisect_right(cumulative, rng.random() * cumulative[-1])
    state = prepared.final_states[min(index, len(cumulative) - 1)]
    draw_choices: list[str] = []
    discard_choices: dict[int, str] = {}
    for position in reversed(range(len(prepared.ops))):
        island, state, _ = _pick(_predecessors(prepared, position, state), rng)
        op = prepared.ops[position]
        if op[0] == "draw_hidden":
            draw_choices.append(island)
        elif op[0] == "discard_hidden":
            discard_choices[op[1]] = island
    draw_choices.reverse()
    return draw_choices, discard_choices


def _posterior(flow: _Flow, cap: int = CAP) -> dict[tuple[str, ...], Fraction]:
    """The exact probability `_sample` gives each assignment of hidden
    identities (one island per decision op, in op order); for tests."""
    prepared = _filter(flow, Fraction(1), cap)
    result: dict[tuple[str, ...], Fraction] = {}

    def walk(position: int, state: _State, probability: Fraction, suffix: tuple) -> None:
        if position < 0:
            result[suffix] = result.get(suffix, 0) + probability
            return
        options = _predecessors(prepared, position, state)
        total = sum(weight for _, _, weight in options)
        for island, previous, weight in options:
            prefix = (island,) if island is not None else ()
            walk(position - 1, previous, probability * weight / total, prefix + suffix)

    total = sum(prepared.final.values())
    for state, weight in prepared.final.items():
        walk(len(flow.ops) - 1, state, weight / total, ())
    return result


def _apply(
    entries: list[_LogNode],
    viewer: int,
    draw_choices: list[str],
    discard_choices: dict[int, str],
) -> KahunaState:
    """Replays the log with the hidden identities forced; the engine's
    legality checks raise `ValueError` on any sampler bug rather than
    letting a wrong world through."""
    state = KahunaGame().new_initial_state()
    draw_iter = iter(draw_choices)
    for index, entry in enumerate(entries):
        if entry.actor == CHANCE:
            if entry.destination == f"hand{1 - viewer}":
                action = ISLANDS.index(next(draw_iter))
            else:
                action = entry.action
        elif index in discard_choices:
            action = DISCARD_BASE + ISLANDS.index(discard_choices[index])
        else:
            action = entry.action
        state = state.apply_action(action)
    return state
