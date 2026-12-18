"""Test two rounds of learning from the two-sided tree on the same paired deals."""

import argparse
import json
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

from lab.rollout_study import SINGLE_THRESHOLD, compare, interval, play, report

BUDGET = "iterations=4096"
SEED = 484
BEFORE = ("root1", "tree1")
AFTER = ("root3", "tree3")
MATCHES = {
    "same2": [("root2", "tree2")],
    "cross2": [("root2", "tree1"), ("tree2", "tree1")],
    "cross3": [("root3", "tree2"), ("tree3", "tree2"), ("tree3", "tree1")],
}
# Three same-generation comparisons, five across generations and one change.
THRESHOLD = 9 * SINGLE_THRESHOLD


def change(before, after):
    """Pair the two matchups by deal. A change of -1 to +1 maps to bins 0 to 8."""
    counts = [0] * 9
    for (a, b, *_), (c, d, *_) in zip(before, after, strict=True):
        counts[4 + int(2 * (c + d - a - b))] += 1
    lo, hi = (2 * x - 1 for x in interval(counts, THRESHOLD))
    if lo > 0:
        verdict = "narrower"
    elif hi < 0:
        verdict = "wider"
    elif lo >= -0.04 and hi <= 0.04:
        verdict = "within four points"
    else:
        verdict = "continue"
    return {
        "pairs": len(before),
        "change_counts": counts,
        "change": sum((i - 4) * n for i, n in enumerate(counts)) / (4 * len(before)),
        "interval": [lo, hi],
        "verdict": verdict,
    }


def gap(workers, out, before):
    """Extend both matches together so the score change uses the same deals."""
    after = []
    end = max(2400, len(before))
    with out.open("x") as f, ProcessPoolExecutor(workers) as pool:
        while True:
            summaries = {}
            for match, rows in ((BEFORE, before), (AFTER, after)):
                jobs = ((match, BUDGET, SEED, i) for i in range(len(rows), end))
                for row in pool.map(play, jobs):
                    rows.append(row)
                    if len(rows) % 100 == 0:
                        print(match, len(rows), flush=True)
                summaries[match] = report(rows, THRESHOLD)
            summaries["change"] = change(before, after)
            for match, result in summaries.items():
                line = json.dumps({"mode": "gap", "seed": SEED, "match": match, **result})
                print(line, file=f, flush=True)
                print(line, flush=True)
            if all(r["verdict"] != "continue" for r in summaries.values()):
                return
            end += 100


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=(*MATCHES, "gap"))
    parser.add_argument("--workers", type=int, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    if args.mode == "gap":
        gap(args.workers, args.out, [])
    else:
        compare(args.mode, args.workers, args.out, BUDGET, SEED, MATCHES[args.mode], THRESHOLD)


if __name__ == "__main__":
    main()
