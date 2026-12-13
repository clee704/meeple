"""Tests for `KahunaState.resample_from_infostate` (`determinize.py`).

States are always built by applying actions from the real initial state —
the determinizer replays the state's action log, which hand-assembled
states (as used in test_engine.py) don't carry.
"""

import random
from collections import Counter
from fractions import Fraction

import pytest

from meeple.framework.chance import resolve_chance
from meeple.framework.game import CHANCE
from meeple.games.kahuna import determinize
from meeple.games.kahuna.engine import (
    DECK,
    DISCARD_BASE,
    DRAW_BLIND,
    FACEUP_BASE,
    SKIP,
    KahunaGame,
    KahunaState,
)
from meeple.games.kahuna.graph import ISLANDS


def _deal(
    p0_cards: tuple[str, ...], p1_cards: tuple[str, ...], face_up: tuple[str, ...]
) -> KahunaState:
    state = KahunaGame().new_initial_state()
    for island in (*p0_cards, *p1_cards, *face_up):
        state = state.apply_action(ISLANDS.index(island))
    return state


_DEAL = (("ALOA", "BARI", "COCO"), ("DUDA", "ELAI", "FAAA"), ("GOLA", "HUNA", "IFFI"))


def _play_random(game_seed: int, plies: int) -> KahunaState:
    rng = random.Random(game_seed)
    state = resolve_chance(KahunaGame().new_initial_state(), rng)
    for _ in range(plies):
        if state.is_terminal():
            break
        state = resolve_chance(state.apply_action(rng.choice(state.legal_actions())), rng)
    return state


def _assert_consistent(sample: KahunaState, state: KahunaState, viewer: int) -> None:
    opponent = 1 - viewer
    # The defining property: the sampled world is indistinguishable to the
    # viewer, down to its own replayed log.
    assert sample.information_state_key(viewer) == state.information_state_key(viewer)
    # Everything the viewer sees is reproduced exactly...
    assert sample.hands[viewer] == state.hands[viewer]
    assert sample.hidden_discards[viewer] == state.hidden_discards[viewer]
    public = (
        "bridges face_up discard to_move pending pending_reason scores scoring_count "
        "previous_turn_was_skip final_turns_remaining premature_winner final_round_winner "
        "round_points faceup_takes played_card_this_turn discarded_this_turn"
    )
    for name in public.split():
        assert getattr(sample, name) == getattr(state, name), name
    # ...hidden zones keep their observed sizes, and no card is lost or
    # duplicated in the redistribution.
    assert len(sample.hands[opponent]) == len(state.hands[opponent])
    assert len(sample.hidden_discards[opponent]) == len(state.hidden_discards[opponent])
    assert len(sample.pile) == len(state.pile)
    cards = (
        sample.pile
        + sample.discard
        + sample.hands[0]
        + sample.hands[1]
        + sample.hidden_discards[0]
        + sample.hidden_discards[1]
        + tuple(card for card in sample.face_up if card is not None)
    )
    assert sorted(cards) == sorted(DECK)


@pytest.mark.parametrize("game_seed", range(3))
def test_resampled_worlds_match_the_viewers_information_state(game_seed):
    rng = random.Random(game_seed)
    state = resolve_chance(KahunaGame().new_initial_state(), rng)
    ply = 0
    while not state.is_terminal():
        if ply % 5 == 0:
            for viewer in (0, 1):
                _assert_consistent(
                    state.resample_from_infostate(viewer, random.Random(ply)), state, viewer
                )
        state = resolve_chance(state.apply_action(rng.choice(state.legal_actions())), rng)
        ply += 1
    for viewer in (0, 1):  # terminal states resample too
        _assert_consistent(state.resample_from_infostate(viewer, random.Random(0)), state, viewer)


def _brute_force(flow: determinize._Flow) -> dict[tuple[str, ...], Fraction]:
    """The exact posterior over hidden identities (one island per decision
    op, in op order), by direct simulation of the generative model on
    concrete zones: every draw takes a uniform card from the pile, every
    hidden discard a uniform card from the hand, and open plays need their
    cards in hand. Constant denominators are dropped, then normalized."""
    weights: Counter = Counter()

    def run(position, pile, hand, discards, weight, choices):
        if position == len(flow.ops):
            weights[choices] += weight
            return
        op = flow.ops[position]
        kind = op[0]
        if kind == "draw_seen":
            if pile[op[1]]:
                weight *= pile[op[1]]
                run(position + 1, pile - Counter([op[1]]), hand, discards, weight, choices)
        elif kind == "draw_hidden":
            for island in pile:
                after = (pile - Counter([island]), hand + Counter([island]))
                run(position + 1, *after, discards, weight * pile[island], (*choices, island))
        elif kind == "discard_hidden":
            for island in hand:
                after = (hand - Counter([island]), discards + Counter([island]))
                run(position + 1, pile, *after, weight * hand[island], (*choices, island))
        elif kind == "gain":
            run(position + 1, pile, hand + Counter([op[1]]), discards, weight, choices)
        elif kind == "spend":
            if Counter(op[1]) <= hand:
                after = (hand - Counter(op[1]), discards + Counter(op[1]))
                run(position + 1, pile, *after, weight, choices)
        elif kind == "shed":
            run(position + 1, pile, hand, discards + Counter(op[1]), weight, choices)
        else:  # reshuffle: scoring only triggers on an empty pile
            if not pile:
                run(position + 1, discards, hand, Counter(), weight, choices)

    run(0, Counter(flow.deck), Counter(), Counter(), 1, ())
    total = sum(weights.values())
    return {choices: Fraction(weight, total) for choices, weight in weights.items()}


def _entries(state: KahunaState) -> list:
    entries = []
    node = state.log
    while node is not None:
        entries.append(node)
        node = node.parent
    return entries[::-1]


def _flow_of(state: KahunaState, viewer: int) -> determinize._Flow:
    return determinize._compile(_entries(state), viewer)


def _counts(cards: tuple[str, ...]) -> tuple[int, ...]:
    held = Counter(cards)
    return tuple(held[island] for island in ISLANDS)


@pytest.mark.parametrize("viewer", (0, 1))
@pytest.mark.parametrize("game_seed", range(3))
def test_true_hidden_state_keeps_positive_forward_weight(game_seed, viewer):
    # Against the engine's ground truth: the opponent's real (hand, face-down
    # discards) must be a reachable state before every hidden choice and at
    # the end, which a mistranslated op in `_compile` would break.
    rng = random.Random(game_seed)
    states = [KahunaGame().new_initial_state()]
    while not states[-1].is_terminal():
        state = states[-1]
        if state.pending:
            outcomes = state.chance_outcomes()
            action = rng.choices([o for o, _ in outcomes], [p for _, p in outcomes])[0]
        else:
            action = rng.choice(state.legal_actions())
        states.append(state.apply_action(action))
    entries, opponent = _entries(states[-1]), 1 - viewer
    prepared = determinize._prepare(determinize._compile(entries, viewer), 1.0, determinize.CAP)

    def truth(state: KahunaState) -> tuple:
        return _counts(state.hands[opponent]), _counts(state.hidden_discards[opponent])

    hidden = [
        index
        for index, entry in enumerate(entries)
        if entry.actor == CHANCE
        and entry.destination.removeprefix("reshuffle:") == f"hand{opponent}"
    ] + [
        index
        for index, entry in enumerate(entries)
        if entry.actor == opponent and entry.action >= DISCARD_BASE
    ]
    decisions = [
        position
        for kind in ("draw_hidden", "discard_hidden")
        for position, op in enumerate(prepared.ops)
        if op[0] == kind
    ]
    assert len(hidden) == len(decisions) > 0
    for index, position in zip(hidden, decisions, strict=True):
        assert prepared.before[position].get(truth(states[index]), 0) > 0
    assert prepared.final.get(truth(states[-1]), 0) > 0


def test_thinning_keeps_the_total_within_a_step_per_state():
    # Mostly small weights, plus one heavy state that takes many points. A
    # small cap keeps the table small.
    cap = 4096
    table = {key: Fraction(key % 7 + 1) for key in range(3 * cap)}
    table[5] = Fraction(20_000)
    total = sum(table.values())
    kept = determinize._thin(table, cap)
    assert len(kept) <= cap
    assert sum(kept.values()) == total
    for key, weight in table.items():
        assert abs(kept.get(key, 0) - weight) <= total / cap


def test_blind_draws_after_discarding_stay_within_the_cap(monkeypatch):
    # Seat 0 discards its whole hand face down and draws blind while seat 1
    # waits: without thinning, seat 1's tables pass a small cap of 4096
    # within a few turns and keep growing (to 84,204 states here, which the
    # real cap keeps exact). Resampling must take the thinned pass.
    cap = 4096
    rng = random.Random(0)
    state = resolve_chance(KahunaGame().new_initial_state(), rng)
    for _ in range(12):
        legal = state.legal_actions()
        if state.to_move == 0:
            discards = [action for action in legal if action >= DISCARD_BASE]
            action = discards[0] if discards else DRAW_BLIND if DRAW_BLIND in legal else legal[0]
        else:
            action = SKIP if SKIP in legal else legal[0]
        state = resolve_chance(state.apply_action(action), rng)
    exact = determinize._prepare(_flow_of(state, viewer=1), 1.0, None)
    assert max(map(len, [*exact.before.values(), exact.final])) > cap
    monkeypatch.setattr(determinize, "CAP", cap)
    monkeypatch.setattr(determinize, "_cached", None)
    for seed in range(5):
        _assert_consistent(state.resample_from_infostate(1, random.Random(seed)), state, 1)
    prepared = determinize._cached[3]
    assert prepared.final
    assert max(map(len, [*prepared.before.values(), prepared.final])) <= cap


def test_thinning_that_rules_out_every_world_is_redone_exactly():
    # A cap of 1 thins the hand to the likelier BARI (3/4 against ALOA's
    # 1/4), which three seen BARIs then rule out; only ALOA is consistent.
    flow = determinize._Flow(
        [("draw_hidden",)] + [("draw_seen", "BARI")] * 3, Counter({"ALOA": 1, "BARI": 3})
    )
    assert not determinize._prepare(flow, Fraction(1), 1).final
    assert determinize._posterior(flow, cap=1) == {("ALOA",): 1}
    # A log no world fits fails the exact pass too.
    inconsistent = determinize._Flow([("draw_seen", "COCO")], Counter({"ALOA": 1}))
    with pytest.raises(ValueError, match="no world is consistent"):
        determinize._posterior(inconsistent, cap=1)


def test_resampling_survives_thinning_that_rules_out_every_world(monkeypatch):
    state, viewer = _play_random(0, 10), 1
    monkeypatch.setattr(determinize, "CAP", 1)
    monkeypatch.setattr(determinize, "_cached", None)
    assert not determinize._prepare(_flow_of(state, viewer), 1.0, determinize.CAP).final
    for seed in range(3):
        sample = state.resample_from_infostate(viewer, random.Random(seed))
        _assert_consistent(sample, state, viewer)


# Six cards, two per island: hidden draws on both sides of a reshuffle,
# hidden discards (one possibly of a pair, one returning into the new pile),
# open plays of one and two cards, a witnessed take and the viewer's own play.
_MIXED_OPS = [("draw_hidden",)] * 3 + [("draw_seen", "COCO"), ("gain", "COCO")]
_MIXED_OPS += [("draw_seen", "BARI"), ("spend", ("BARI",)), ("discard_hidden", 7)]
_MIXED_OPS += [("shed", ("BARI",)), ("draw_seen", "ALOA"), ("reshuffle",), ("draw_seen", "BARI")]
_MIXED_OPS += [("draw_hidden",), ("spend", ("COCO", "ALOA")), ("discard_hidden", 14)]
_MIXED = determinize._Flow(_MIXED_OPS, Counter(("ALOA", "BARI", "COCO") * 2))
# Two hidden discards in one epoch, so which came last is itself hidden and
# a pair in hand doubles one order's weight.
_TWO_DISCARDS = determinize._Flow(
    [("draw_hidden",)] * 3 + [("discard_hidden", 3), ("discard_hidden", 4)],
    Counter({"ALOA": 3, "BARI": 1}),
)


@pytest.mark.parametrize("flow", [_MIXED, _TWO_DISCARDS], ids=["mixed", "two_discards"])
def test_sampler_matches_the_exact_posterior_on_a_small_deck(flow):
    expected = _brute_force(flow)
    assert len(expected) > 1
    assert determinize._posterior(flow) == expected


def test_samples_follow_the_exact_posterior():
    # `_posterior` checks the weights `_sample` reads; this checks that the
    # random picks follow them.
    prepared, rng, count = determinize._prepare(_MIXED, 1.0, None), random.Random(0), 5000
    frequencies: Counter = Counter()
    for _ in range(count):
        draws, discards = determinize._sample(prepared, rng)
        draw_iter = iter(draws)
        frequencies[
            tuple(
                next(draw_iter) if op[0] == "draw_hidden" else discards[op[1]]
                for op in _MIXED.ops
                if op[0] in ("draw_hidden", "discard_hidden")
            )
        ] += 1
    expected = determinize._posterior(_MIXED)
    assert set(frequencies) <= set(expected)
    for choices, probability in expected.items():
        spread = (float(probability) * (1 - float(probability)) / count) ** 0.5
        assert abs(frequencies[choices] / count - probability) < 5 * spread + 1e-3


def test_seen_draws_weigh_the_opponents_deal():
    # Issue #32: with six distinct islands visible to seat 1 after the deal,
    # seat 0's first card is a given visible island with probability 1/18
    # (one copy left to be seen, against two of an unseen island), not the
    # prior 1/12.
    posterior = determinize._posterior(_flow_of(_deal(*_DEAL), viewer=1))
    for island in ("DUDA", "GOLA"):
        marginal = sum(p for choices, p in posterior.items() if choices[0] == island)
        assert marginal == Fraction(1, 18)


def test_hidden_information_actually_varies_across_samples():
    # The opponent's whole hand is hidden from viewer 1 (initial deal +
    # blind draws); a determinizer that peeked at the true state or pinned
    # hidden draws to their true outcomes would sample one hand forever.
    state = _deal(*_DEAL)
    state = state.apply_action(DRAW_BLIND)
    state = state.apply_action(ISLANDS.index("JOJO"))  # p0's draw, masked for p1
    hands = {
        tuple(sorted(state.resample_from_infostate(1, random.Random(seed)).hands[0]))
        for seed in range(40)
    }
    assert len(hands) > 1
    assert all(len(hand) == 4 for hand in hands)


def test_witnessed_faceup_take_stays_in_the_opponents_hand():
    state = _deal(*_DEAL)
    state = state.apply_action(FACEUP_BASE + 0)  # p0 takes GOLA in full view of p1
    state = state.apply_action(ISLANDS.index("JOJO"))  # refill slot 0
    assert state.to_move == 1
    for seed in range(25):
        sample = state.resample_from_infostate(1, random.Random(seed))
        assert "GOLA" in sample.hands[0]


def test_facedown_discard_may_shed_a_witnessed_take():
    # p0 takes GOLA and HUNA in full view (reaching the hand limit), then
    # discards face-down. The viewer can't tell *what* was discarded, so
    # consistent worlds both keep and shed the witnessed GOLA: witnessed
    # takes are pinned by the card flow, not by a hard rule.
    state = _deal(*_DEAL)
    state = state.apply_action(FACEUP_BASE + 0)  # p0 takes GOLA
    state = state.apply_action(ISLANDS.index("JOJO"))
    state = state.apply_action(SKIP)  # p1
    state = state.apply_action(FACEUP_BASE + 1)  # p0 takes HUNA -> 5 cards
    state = state.apply_action(ISLANDS.index("KAHU"))
    state = state.apply_action(SKIP)  # p1
    state = state.apply_action(DISCARD_BASE + ISLANDS.index("GOLA"))  # hidden from p1
    state = state.apply_action(DRAW_BLIND)
    state = state.apply_action(ISLANDS.index("LALE"))
    with_gola = [
        "GOLA" in state.resample_from_infostate(1, random.Random(seed)).hands[0]
        for seed in range(60)
    ]
    assert any(with_gola) and not all(with_gola)


def test_resample_works_at_a_chance_node():
    state = _deal(*_DEAL).apply_action(DRAW_BLIND)
    assert state.current_player() == CHANCE
    sample = state.resample_from_infostate(1, random.Random(0))
    assert sample.current_player() == CHANCE
    assert sample.information_state_key(1) == state.information_state_key(1)


def test_resample_is_deterministic_under_a_fixed_seed():
    state = _play_random(game_seed=3, plies=30)
    samples = [state.resample_from_infostate(0, random.Random(42)) for _ in range(2)]
    assert samples[0].hands == samples[1].hands
    assert samples[0].pile == samples[1].pile
    assert samples[0].hidden_discards == samples[1].hidden_discards


def test_resampled_state_supports_a_full_playthrough():
    state = _play_random(game_seed=3, plies=40)
    sample = state.resample_from_infostate(0, random.Random(7))
    rng = random.Random(9)
    while not sample.is_terminal():
        sample = resolve_chance(sample.apply_action(rng.choice(sample.legal_actions())), rng)
    assert len(sample.returns()) == 2
