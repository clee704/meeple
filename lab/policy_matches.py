"""Compare the fixed policy with the existing searches on paired deals."""

import argparse
import json
import math
import statistics
from concurrent.futures import ProcessPoolExecutor

from lab.tournament import play_game

# The time limit stops each search well before the iteration cap. The tiny
# positive ov runs the split code without allocating any opponent blocks.
BASE = "rs:c=2,leaf=nn,nn=lab/nn/leaf-v4-search.bin,mast_eps=0.25,nst=4"
CONTROLS = {
    "default": "",
    "ov": ",mo=1,ov=0.25",
    "split": ",mo=1,ov=0.000001",
    "greedy": "greedy",
    "random": "random",
}


def pair(job):
    name, budget, seed, index = job
    base = f"{BASE},{budget}"
    a = base + ",policy=1"
    b = CONTROLS[name]
    if b.startswith(",") or not b:
        b = base + b
    return play_pair(a, b, seed, index)


def play_pair(a, b, seed, index, *, count_searches=False):
    """Play both legs and report the two scores and timings from A's side."""
    # Keep the tournament's chance and per-seat streams fixed. Switching
    # agent order with the same index swaps seats on the same deal.
    first = play_game((a, b, seed, index, count_searches))
    second = play_game((b, a, seed, index, count_searches))
    scores = {"win": 1, "draw": 0.5, "loss": 0}
    row = (
        scores[first["result"]],
        1 - scores[second["result"]],
        first["a_time"] + second["b_time"],
        first["a_calls"] + second["b_calls"],
        first["b_time"] + second["a_time"],
        first["b_calls"] + second["a_calls"],
    )
    if not count_searches:
        return row
    # A plays opposite seats on the two legs. Forced moves have no search.
    searches = [[], []]
    for reverse, leg in enumerate((first, second)):
        for d in leg["game"]["decisions"]:
            searches[d["p"] ^ leg["a_seat"] ^ reverse].append(d["n"])
    return (*row, *(v for ns in searches for v in (sum(ns), len(ns))))


def summarize(rows):
    results = [v for row in rows for v in row[:2]]
    means = [(x + y) / 2 for x, y, *_ in rows]
    score = statistics.mean(means)
    margin = 1.96 * statistics.stdev(means) / math.sqrt(len(means))
    _, _, ta, na, tb, nb = map(sum, zip(*rows, strict=True))
    return {
        "wins": results.count(1),
        "losses": results.count(0),
        "draws": results.count(0.5),
        "score": score,
        "pair_ci95": [max(0, score - margin), min(1, score + margin)] if margin else None,
        "seconds_per_call": [ta / na, tb / nb],
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("controls", nargs="+", choices=CONTROLS)
    parser.add_argument("--pairs", type=int, default=200)
    limit = parser.add_mutually_exclusive_group()
    limit.add_argument("--seconds", type=float, default=0.012)
    limit.add_argument("--iterations", type=int)
    parser.add_argument("--workers", type=int, default=7)
    parser.add_argument("--seed", type=int, default=421)
    args = parser.parse_args()
    if args.pairs < 2 or not 0 < args.seconds < math.inf:
        parser.error("need at least two pairs and a positive finite budget")
    if args.iterations is not None and not 1 <= args.iterations <= 100000:
        parser.error("use 1..100000 iterations for the split control")
    budget = (
        f"iterations={args.iterations}"
        if args.iterations
        else f"iterations=100000,seconds={args.seconds}"
    )
    with ProcessPoolExecutor(args.workers) as pool:
        for name in args.controls:
            jobs = [(name, budget, args.seed, i) for i in range(args.pairs)]
            rows = list(pool.map(pair, jobs))
            print(json.dumps({"control": name, **summarize(rows)}), flush=True)


if __name__ == "__main__":
    main()
