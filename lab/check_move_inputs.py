"""Compare both Rust transformer inputs with the Python mover's observations."""

import argparse
import random
from collections import Counter

import kahuna_rs
import numpy as np

from lab.check_kahuna_rs import ISLAND, state_after
from meeple.games.kahuna.engine import (
    DISCARD_BASE,
    FACEUP_BASE,
    NUM_ACTIONS,
    NUM_FACEUP_SLOTS,
    SKIP,
    KahunaGame,
    KahunaState,
)
from meeple.games.kahuna.graph import BRIDGES, ISLAND_BRIDGES, ISLANDS, MAJORITY


def position(s: KahunaState, expanded=False) -> np.ndarray:
    """Reconstruct the selected layout using only visible fields."""
    me = s.to_move
    other = 1 - me
    mask = np.zeros(NUM_ACTIONS, dtype="<f4")
    mask[list(s.legal_actions())] = 1
    turn = np.zeros(31 if expanded else 29, dtype="<f4")
    turn[:10] = (
        len(s.hands[me]),
        len(s.hands[other]),
        len(s.pile) / 8,
        sum(card is not None for card in s.face_up),
        s.scoring_count,
        s.scores[me] - s.scores[other],
        -1 if s.final_turns_remaining is None else s.final_turns_remaining,
        s.played_card_this_turn,
        s.discarded_this_turn,
        s.previous_turn_was_skip,
    )
    if expanded:
        turn[10:12] = s.scores[me], s.scores[other]
    islands = np.zeros((len(ISLANDS), len(turn)), dtype="<f4")
    for name, i in ISLAND.items():
        owners = [s.bridges[j] for j in ISLAND_BRIDGES[name]]
        mine, theirs = owners.count(me), owners.count(other)
        islands[i, :10] = (
            MAJORITY[name],
            mine,
            theirs,
            mine + 1 == MAJORITY[name],
            theirs + 1 == MAJORITY[name],
            s.hands[me].count(name),
            s.faceup_takes[other][i],
            s.discard.count(name) + s.hidden_discards[me].count(name),
            s.face_up.count(name),
            owners.count(None),
        )
        islands[i, 26:29] = [card == name for card in s.face_up]
        if expanded:
            islands[i, 7] = s.discard.count(name)
            islands[i, 29:] = s.faceup_takes[me][i], s.hidden_discards[me].count(name)
    for (a, b), owner in zip(BRIDGES, s.bridges, strict=True):
        for i, j in ((ISLAND[a], ISLAND[b]), (ISLAND[b], ISLAND[a])):
            if owner is None:
                islands[i, 10:13] += islands[j, 3:6]
            else:
                islands[i, 14 + j] = 1 if owner == me else -1
                if owner == other:
                    islands[i, 13] += islands[j, 5]
    return np.concatenate(([me], mask, turn, islands.ravel()), dtype="<f4")


def decode(ids: np.ndarray) -> str:
    """Recover the exact information key from the event stream alone."""
    n = len(ISLANDS)
    moves = NUM_ACTIONS + NUM_FACEUP_SLOTS * n
    hand = 1 + 2 * moves
    unknown = hand + n
    # The first card of the game always goes to seat zero.
    me = int(ids[-1] == unknown)
    slots = [None] * NUM_FACEUP_SLOTS
    entries = []
    for token in ids[::-1].tolist():
        if not token.is_integer() or not 1 <= token < kahuna_rs.HISTORY_VOCAB:
            raise ValueError(f"invalid event {token}")
        code = int(token)
        if code == unknown:
            entry = f"chance:hand{1 - me}"
        elif code > unknown:
            group, card = divmod(code - unknown - 1, n)
            shuffle, slot = divmod(group, NUM_FACEUP_SLOTS)
            slots[slot] = card
            prefix = "reshuffle:" if shuffle else ""
            entry = f"chance:{prefix}faceup{slot}={ISLANDS[card]}"
        elif code >= hand:
            entry = f"chance:hand{me}={ISLANDS[code - hand]}"
        else:
            relative, action = divmod(code - 1, moves)
            if action >= NUM_ACTIONS:
                slot, card = divmod(action - NUM_ACTIONS, n)
                if slots[slot] != card:
                    raise ValueError("face-up take names a different card from the public deal")
                slots[slot] = None
                action = FACEUP_BASE + slot
            elif FACEUP_BASE <= action < SKIP:
                raise ValueError("face-up take missing the card")
            if relative and action == DISCARD_BASE:
                entry = f"{1 - me}:discard"
            else:
                entry = f"{me ^ relative}:{action}"
        entries.append(entry)
    return f"p{me}|" + ";".join(entries)


def inputs(actions):
    return (
        kahuna_rs.move_input(actions),
        kahuna_rs.move_input(actions, True),
        kahuna_rs.move_input(actions, expanded=True),
        kahuna_rs.move_input(actions, expanded=True, recent=True),
    )


def check(s, actions, seed, policies):
    expected = position(s)
    rows = inputs(actions)
    plain, full, expanded, recent = rows
    if plain != expected.tobytes() or not full.startswith(plain):
        raise ValueError(f"position or legal mask mismatch at {actions}")
    ids = np.frombuffer(full, dtype="<f4", offset=len(plain))
    key = s.information_state_key(s.to_move)
    if decode(ids) != key:
        raise ValueError(f"history mismatch at {actions}")
    entries = key.split("|")[1].split(";")
    moves = [i for i, entry in enumerate(entries) if not entry.startswith("chance:")]
    suffix = ids[: len(entries) - moves[-32:][0]].tobytes() if moves else bytes(4)
    if expanded != position(s, True).tobytes() or recent != expanded + suffix:
        raise ValueError(f"expanded position or recent history mismatch at {actions}")

    sample = kahuna_rs.resample(actions, s.to_move, seed)
    if sample == actions:
        return False
    if state_after(sample).information_state_key(s.to_move) != key:
        raise ValueError(f"resampling changed the observation at {actions}")
    if inputs(sample) != rows:
        raise ValueError(f"hidden information changed the input at {actions}")
    for policy in policies:
        if policy.probabilities(actions) != policy.probabilities(sample):
            raise ValueError(f"hidden information changed the policy at {actions}")
    return True


def audit(games, seed, policies=()):
    rng = random.Random(seed)
    stats = Counter()
    for game in range(games):
        s = KahunaGame().new_initial_state()
        actions = []
        while not s.is_terminal():
            if s.pending:
                action = ISLAND[rng.choice(s.pile)]
            else:
                stats["decisions"] += 1
                stats["events"] += len(actions)
                stats["longest"] = max(stats["longest"], len(actions))
                if check(s, actions, rng.getrandbits(63), policies):
                    stats[f"alternatives_p{s.to_move}"] += 1
                if policies:
                    action = policies[(game + s.to_move) % 2].select_action(s, rng)
                else:
                    action = rng.choice(s.legal_actions())
            actions.append(action)
            s = s.apply_action(action)
    return dict(stats)


if __name__ == "__main__":
    from lab.tournament import make_agent

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--games", type=int, default=256)
    parser.add_argument("--seed", type=int, default=542)
    parser.add_argument("--policies", nargs=2, help="alternate two move networks and check both")
    args = parser.parse_args()
    if args.games < 1:
        parser.error("need at least one game")
    print(audit(args.games, args.seed, [make_agent(p) for p in args.policies or ()]))
