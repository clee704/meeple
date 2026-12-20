"""Compare a frozen move checkpoint with fixed opponents on paired deals."""

import argparse
import json
from concurrent.futures import ProcessPoolExecutor
from itertools import repeat
from pathlib import Path

from lab.plan_study import PAIRED, TREE, scale
from lab.policy_matches import BASE, play_pair, summarize
from lab.rollout_study import SINGLE_THRESHOLD, compare


def matches(checkpoint, search, opponents=None, *, ema=False):
    agent = f"move:path={checkpoint}"
    current = agent + ",weights=current"
    if opponents:
        for opponent in opponents:
            yield (agent + ",weights=ema" if ema else current), opponent
        return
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


def holdout_matches(checkpoint):
    average = f"move:path={checkpoint}"
    rivals = (PAIRED, TREE, scale(PAIRED), scale(TREE), average)
    return [(average + ",weights=current", b) for b in rivals]


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("checkpoint", type=Path)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--workers", type=int, default=6)
    p.add_argument("--pairs", type=int, help="fixed sample size per match (default 200)")
    p.add_argument("--seed", type=int, help="deal seed (default 530, or 533 for the holdout)")
    modes = p.add_mutually_exclusive_group()
    modes.add_argument(
        "--opponent",
        action="append",
        help="play against this spec (repeatable), using current weights by default",
    )
    p.add_argument("--ema", action="store_true", help="use averaged weights with --opponent")
    modes.add_argument(
        "--search", action="store_true", help="play the two higher-budget searches from plan_study"
    )
    modes.add_argument(
        "--holdout", action="store_true", help="test current weights with sequential intervals"
    )
    args = p.parse_args()
    if args.ema and not args.opponent:
        p.error("--ema requires --opponent")
    if args.holdout:
        if args.pairs is not None:
            p.error("the holdout uses sequential stopping, omit --pairs")
        tests = holdout_matches(args.checkpoint)
        seed = 533 if args.seed is None else args.seed
        compare("holdout", args.workers, args.out, None, seed, tests, SINGLE_THRESHOLD * len(tests))
        return
    pairs = 200 if args.pairs is None else args.pairs
    seed = 530 if args.seed is None else args.seed
    if pairs < 2:
        p.error("need at least two pairs")
    with args.out.open("x") as out, ProcessPoolExecutor(args.workers) as pool:
        for a, b in matches(args.checkpoint, args.search, args.opponent, ema=args.ema):
            rows = list(pool.map(play_pair, repeat(a), repeat(b), repeat(seed), range(pairs)))
            result = dict(a=a, b=b, pairs=pairs, seed=seed, **summarize(rows))
            print(json.dumps(result), file=out, flush=True)
            print(a, b, result["score"], flush=True)


if __name__ == "__main__":
    main()
