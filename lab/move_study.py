"""Compare a frozen move checkpoint with fixed opponents on paired deals."""

import argparse
import json
from concurrent.futures import ProcessPoolExecutor
from itertools import repeat
from pathlib import Path

from lab.plan_study import PAIRED, TREE
from lab.policy_matches import BASE, play_pair, summarize


def matches(checkpoint, search):
    agent = f"move:path={checkpoint}"
    current = agent + ",weights=current"
    opponents = (
        (PAIRED, TREE)
        if search
        else ("random", "greedy", BASE + ",iterations=64,policy=3,rollout=policy")
    )
    for opponent in opponents:
        yield current, opponent
        yield agent, opponent
    if not search:
        yield current, agent


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("checkpoint", type=Path)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--workers", type=int, default=6)
    p.add_argument("--pairs", type=int, default=200)
    p.add_argument("--seed", type=int, default=530)
    p.add_argument(
        "--search", action="store_true", help="play the two higher-budget searches from plan_study"
    )
    args = p.parse_args()
    if args.pairs < 2:
        p.error("need at least two pairs")
    with args.out.open("x") as out, ProcessPoolExecutor(args.workers) as pool:
        for a, b in matches(args.checkpoint, args.search):
            rows = list(
                pool.map(play_pair, repeat(a), repeat(b), repeat(args.seed), range(args.pairs))
            )
            result = dict(a=a, b=b, pairs=args.pairs, seed=args.seed, **summarize(rows))
            print(json.dumps(result), file=out, flush=True)
            print(a, b, result["score"], flush=True)


if __name__ == "__main__":
    main()
