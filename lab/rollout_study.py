"""Compare four rollout choices with seat swaps and sequential stopping (#37)."""

import argparse
import itertools
import json
import math
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

from lab.policy_matches import BASE, play_pair

VARIANTS = {
    "original": "",
    "opponent": ",policy=1",
    "symmetric": ",policy=1,rollout=policy",
    "zero": ",policy=1,rollout_plies=0",
}
BUDGETS = {
    "time": ("iterations=100000,seconds=0.06", 460),
    "count": ("iterations=512", 461),
}
MATCHES = list(itertools.combinations(VARIANTS, 2))
# Two tails for every matchup under both budgets. The threshold applies
# throughout the run, including when a comparison gets extra deals.
THRESHOLD = 2 * len(MATCHES) * len(BUDGETS) / 0.05
FRACTIONS = (1 / 64, 1 / 32, 1 / 16, 1 / 8, 1 / 4, 1 / 2, 3 / 4, 0.95)


def lower(counts):
    """Invert a mixture of one-sided tests for the mean pair score.

    For candidate mean m, each bet multiplies capital by (1-f) + f*x/m
    on a deal with score x. At the true conditional mean this nonnegative
    factor has expectation one. The equally weighted mixture therefore
    crosses THRESHOLD with probability at most 1/THRESHOLD, at any look.
    """
    lo, hi = 0.0, 1.0
    for _ in range(45):
        m = (lo + hi) / 2
        capital = 0.0
        for f in FRACTIONS:
            log_value = sum(n * math.log(1 - f + f * i / (4 * m)) for i, n in enumerate(counts))
            # A single bet this large already rejects m. Avoid overflow.
            capital += math.exp(min(log_value, 30))
        if capital >= THRESHOLD * len(FRACTIONS):
            lo = m
        else:
            hi = m
    return lo


def interval(counts):
    # A draw in just one leg gives a quarter-step in the two-game average.
    return lower(counts), 1 - lower(counts[::-1])


def verdict(lo, hi):
    if lo > 0.5:
        return "first"
    if hi < 0.5:
        return "second"
    if lo >= 0.47 and hi <= 0.53:
        return "tie"
    return "continue"


def play(job):
    match, budget, seed, index = job
    a, b = (f"{BASE},{budget}{VARIANTS[name]}" for name in match)
    return play_pair(a, b, seed, index, count_searches=True)


def report(rows):
    results = [v for row in rows for v in row[:2]]
    counts = [0] * 5
    for x, y, *_ in rows:
        counts[int(2 * (x + y))] += 1
    lo, hi = interval(counts)
    _, _, ta, na, tb, nb, ia, sa, ib, sb = map(sum, zip(*rows, strict=True))
    return {
        "pairs": len(rows),
        "pair_counts": counts,
        "wld": [results.count(x) for x in (1, 0, 0.5)],
        "score": sum(results) / len(results),
        "interval": [lo, hi],
        "verdict": verdict(lo, hi),
        "seconds_per_call": [ta / na, tb / nb],
        "iterations_per_search": [ia / sa, ib / sb],
    }


def study(mode, workers, out):
    budget, seed = BUDGETS[mode]
    pending = {match: [] for match in MATCHES}
    start = 0
    with out.open("x") as f, ProcessPoolExecutor(workers) as pool:
        while pending:
            end = start + (200 if start == 0 else 100)
            jobs = [(m, budget, seed, i) for i in range(start, end) for m in pending]
            # Interleave matchups so time-limited players see similar load.
            for (match, *_), result in zip(jobs, pool.map(play, jobs), strict=True):
                pending[match].append(result)
                if match == jobs[-1][0] and len(pending[match]) % 25 == 0:
                    print(
                        f"{len(pending[match])} deals for {len(pending)} active matches", flush=True
                    )
            for match, rows in list(pending.items()):
                result = report(rows)
                line = json.dumps({"mode": mode, "seed": seed, "match": match, **result})
                print(line, file=f, flush=True)
                print(line, flush=True)
                if result["verdict"] != "continue":
                    del pending[match]
            start = end


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=BUDGETS)
    parser.add_argument("--workers", type=int, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    study(args.mode, args.workers, args.out)


if __name__ == "__main__":
    main()
