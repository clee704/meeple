"""Measure how much visible draw order changes a frozen move distribution."""

import argparse
import json
import random
import statistics

import kahuna_rs
import numpy as np

from lab.tournament import make_agent
from meeple.games.kahuna.engine import DISCARD_BASE, FACEUP_BASE, SKIP


def history(cards, first, discard):
    """Seat zero skips. Seat one takes all three face-up cards in either order."""
    actions = cards[:9]
    for turn, slot in enumerate((first, 1, 2 - first)):
        actions.append(SKIP)
        if turn == 2:
            actions.append(DISCARD_BASE + discard)
        actions.extend((FACEUP_BASE + slot, cards[9 + slot]))
    return actions


def probes(rng, count):
    deck = list(range(12)) * 2
    for _ in range(count):
        cards = rng.sample(deck, 12)
        while len(set(cards[6:9])) < 3:
            cards = rng.sample(deck, 12)
        pair = []
        for first in (0, 2):
            actions = history(cards, first, cards[3])
            # The opponent could instead have discarded their first visible take.
            other = history(cards, first, cards[6 + first])
            if kahuna_rs.move_input(actions, True) != kahuna_rs.move_input(other, True):
                raise ValueError("the hidden discard changed the mover's input")
            pair.append(actions)
        yield pair


def measure(agent, pairs):
    changes = []
    switches = 0
    for a, b in pairs:
        p, q = (np.asarray(agent.probabilities(h)) for h in (a, b))
        changes.append(float(np.abs(p - q).sum() / 2))
        switches += int(p.argmax() != q.argmax())
    return dict(
        mean_tv=statistics.mean(changes),
        median_tv=statistics.median(changes),
        top_move_changes=switches,
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("policies", nargs="+")
    parser.add_argument("--seed", type=int, default=540)
    parser.add_argument("--pairs", type=int, default=2048)
    args = parser.parse_args()
    if args.pairs < 1:
        parser.error("need at least one pair")
    pairs = list(probes(random.Random(args.seed), args.pairs))
    for spec in args.policies:
        result = measure(make_agent(spec), pairs)
        print(json.dumps(dict(policy=spec, seed=args.seed, pairs=args.pairs, **result)), flush=True)


if __name__ == "__main__":
    main()
