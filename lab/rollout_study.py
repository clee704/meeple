"""Compare rollout choices or root-only searches with paired deals (#37)."""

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
    "root_mean": ",policy=1,rollout=root_mean",
    "root_visits": ",policy=1,rollout=root_visits",
}
for version in (1, 2, 3):
    VARIANTS[f"tree{version}"] = f",policy={version},rollout=policy"
    VARIANTS[f"root{version}"] = f",policy={version},rollout=root_mean"
BUDGETS = {
    "time": ("iterations=100000,seconds=0.06", 460),
    "count": ("iterations=512", 461),
}
MATCHES = list(itertools.combinations(("original", "opponent", "symmetric", "zero"), 2))
ROOT_MATCHES = [("root_mean", "symmetric"), ("root_visits", "symmetric")]
ROOT_SEEDS = {"time": 470, "count": 471}
# Two tails per comparison, including all looks at extra deals.
SINGLE_THRESHOLD = 2 / 0.05
THRESHOLD = len(MATCHES) * len(BUDGETS) * SINGLE_THRESHOLD
FRACTIONS = (1 / 64, 1 / 32, 1 / 16, 1 / 8, 1 / 4, 1 / 2, 3 / 4, 0.95)


def lower(counts, threshold):
    """Invert a mixture of one-sided tests for the mean pair score.

    For candidate mean m, each bet multiplies capital by (1-f) + f*x/m
    on a deal with score x. At the true conditional mean this nonnegative
    factor has expectation one. The equally weighted mixture therefore
    crosses the threshold with probability at most 1/threshold, at any look.
    """
    steps = len(counts) - 1
    lo, hi = 0.0, 1.0
    for _ in range(45):
        m = (lo + hi) / 2
        capital = 0.0
        for f in FRACTIONS:
            log_value = sum(n * math.log(1 - f + f * i / (steps * m)) for i, n in enumerate(counts))
            # A single bet this large already rejects m. Avoid overflow.
            capital += math.exp(min(log_value, 30))
        if capital >= threshold * len(FRACTIONS):
            lo = m
        else:
            hi = m
    return lo


def interval(counts, threshold=THRESHOLD):
    # A draw in just one leg gives a quarter-step in the two-game average.
    return lower(counts, threshold), 1 - lower(counts[::-1], threshold)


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
    if budget is None:
        # Fully specified agents can have different units of work.
        return play_pair(*match, seed, index)
    a, b = (f"{BASE},{budget}{VARIANTS[name]}" for name in match)
    return play_pair(a, b, seed, index, count_searches=True)


def report(rows, threshold=THRESHOLD):
    results = [v for row in rows for v in row[:2]]
    counts = [0] * 5
    for x, y, *_ in rows:
        counts[int(2 * (x + y))] += 1
    lo, hi = interval(counts, threshold)
    _, _, ta, na, tb, nb, *searches = map(sum, zip(*rows, strict=True))
    result = {
        "pairs": len(rows),
        "pair_counts": counts,
        "wld": [results.count(x) for x in (1, 0, 0.5)],
        "score": sum(results) / len(results),
        "interval": [lo, hi],
        "verdict": verdict(lo, hi),
        "seconds_per_call": [ta / na, tb / nb],
    }
    if searches:
        ia, sa, ib, sb = searches
        result["iterations_per_search"] = [ia / sa, ib / sb]
    return result


def study(mode, workers, out, *, root_only=False):
    if mode == "root20k":
        # Independent check of the primary proposal at the play page's budget.
        budget, seed = "iterations=20000", 474
        matches = [("root_mean", "symmetric")]
        threshold = SINGLE_THRESHOLD
    else:
        budget, seed = BUDGETS[mode]
        matches = ROOT_MATCHES if root_only else MATCHES
        if root_only:
            seed = ROOT_SEEDS[mode]
        threshold = len(matches) * len(BUDGETS) * SINGLE_THRESHOLD
    compare(mode, workers, out, budget, seed, matches, threshold)


def compare(mode, workers, out, budget, seed, matches, threshold):
    pending = {match: [] for match in matches}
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
                result = report(rows, threshold)
                line = json.dumps({"mode": mode, "seed": seed, "match": match, **result})
                print(line, file=f, flush=True)
                print(line, flush=True)
                if result["verdict"] != "continue":
                    del pending[match]
            start = end


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "mode",
        choices=(*BUDGETS, "root20k"),
        help="root20k runs the mean rule alone at 20,000 iterations",
    )
    parser.add_argument(
        "--root-only", action="store_true", help="compare both root rules with the two-sided tree"
    )
    parser.add_argument("--workers", type=int, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    study(args.mode, args.workers, args.out, root_only=args.root_only)


if __name__ == "__main__":
    main()
