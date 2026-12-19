"""Frozen comparisons of decision-time searches with common networks."""

import argparse
import json
from concurrent.futures import ProcessPoolExecutor
from itertools import repeat
from pathlib import Path

from lab.policy_matches import BASE, play_pair, summarize
from lab.rollout_study import SINGLE_THRESHOLD, compare

RACE = "plan:method=race,budget=840,eta=250"
PAIRED = RACE.replace("race", "paired")
HALVE = RACE.replace("race", "halve")
ATARA = "plan:method=ataraxos,budget=960,eta=50"
MATCHED = "plan:method=ataraxos,budget=960,eta=250"
COUPLED = MATCHED.replace("ataraxos", "coupled")
GRAVEL = "plan:method=gravel,budget=8,width=2,plies=2,eta=120"
SHALLOW = "plan:method=shallow,budget=760,width=2,plies=7,eta=60"
TREE = BASE + ",iterations=960,policy=3,rollout=policy"
SHORT = "plan:method=ataraxos,budget=1200,eta=120,plies=7"
LEARNED = "plan:method=learned,budget=960,width=2,eta=120"


def scale(spec):
    """Multiply just the work limit for the replication."""
    terms = spec.split(",")
    for i, term in enumerate(terms):
        k, _, v = term.partition("=")
        if k in ("budget", "iterations"):
            terms[i] = f"{k}={int(v) * 5}"
            return ",".join(terms)
    raise ValueError(spec)


RIVALS = [ATARA, MATCHED, SHORT, GRAVEL, SHALLOW, LEARNED, TREE]
GROUPS = {
    "main": (517, [(RACE, b) for b in RIVALS]),
    "large": (518, [(scale(RACE), scale(b)) for b in (MATCHED, GRAVEL, LEARNED, TREE)]),
    "allocation": (519, [(PAIRED, COUPLED), (HALVE, MATCHED)]),
    "coupling": (519, [(PAIRED, HALVE), (COUPLED, MATCHED)]),
    "ranking": (519, [(RACE, PAIRED)]),
    "belief": (519, [(RACE, RACE + ",belief=0")]),
}
THRESHOLD = SINGLE_THRESHOLD * sum(len(matches) for _, matches in GROUPS.values())

# Separate follow-up after the ranking comparison reached practical equivalence.
EFFICIENCY = {
    "half": (521, [(PAIRED.replace("840", "420"), b) for b in (MATCHED, LEARNED)]),
    "repeat": (522, [(PAIRED, b) for b in (MATCHED, LEARNED)]),
}
EFFICIENCY_THRESHOLD = SINGLE_THRESHOLD * sum(len(matches) for _, matches in EFFICIENCY.values())


def sanity(workers, out):
    seed = 520
    n = 60
    with out.open("x") as f, ProcessPoolExecutor(workers) as pool:
        for a in (RACE, *RIVALS[:-1]):
            for b in ("random", "greedy"):
                rows = list(pool.map(play_pair, repeat(a), repeat(b), repeat(seed), range(n)))
                result = dict(a=a, b=b, seed=seed, pairs=n, **summarize(rows))
                print(json.dumps(result), file=f, flush=True)
                print(a, b, result["score"], flush=True)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("group", choices=[*GROUPS, *EFFICIENCY, "sanity"])
    p.add_argument("--workers", type=int, required=True)
    p.add_argument("--out", type=Path, required=True)
    args = p.parse_args()
    if args.group == "sanity":
        sanity(args.workers, args.out)
    elif args.group in EFFICIENCY:
        seed, matches = EFFICIENCY[args.group]
        compare(args.group, args.workers, args.out, None, seed, matches, EFFICIENCY_THRESHOLD)
    else:
        seed, matches = GROUPS[args.group]
        compare(args.group, args.workers, args.out, None, seed, matches, THRESHOLD)


if __name__ == "__main__":
    main()
