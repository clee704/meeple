"""Elo ratings for the Kahuna agents from the head-to-head lines in `lab/results/*.jsonl`.

    uv run --no-project --python 3.14 --with numpy python -m lab.elo [--specs]

Names come from `lab.versions.name()` at each run's start time (`when - wall_sec`)
and each seat's `a_exact`/`b_exact` flag, for an `X@C` seat (`lab/builds.py`)
the name of X;
unnamed agents (time budgets, nets not in `NETS`, `ismcts:`, `rules:`, `llm:`)
are skipped.

Fit: Bradley-Terry maximum likelihood on the Elo scale, one virtual draw added
to every pair that played, `greedy` anchored at 1000; the interval is 1.96
standard errors from the inverse Fisher information with the anchor fixed.
After the table, a line checks the ratings against the games. A pair can
contradict them only if it lies on a cycle of played pairs, so a ladder of
single matches always fits.
"""

import argparse
import json
from collections import defaultdict
from datetime import datetime, timedelta
from pathlib import Path

import numpy as np

from lab.builds import split_build
from lab.versions import name

RESULTS = Path(__file__).parent / "results"
ANCHOR, ANCHOR_ELO = "greedy", 1000.0
K = np.log(10) / 400


def start_time(row: dict) -> str:
    when = datetime.fromisoformat(row["when"])
    return (when - timedelta(seconds=row.get("wall_sec", 0))).isoformat(timespec="seconds")


def load(paths) -> tuple[dict, dict]:
    """Per ordered pair (a, b) with a < b: [games, a's score]; and name -> raw specs."""
    pairs, specs = defaultdict(lambda: [0, 0.0]), defaultdict(set)
    for path in paths:
        for line in Path(path).read_text().splitlines():
            if not line.strip():
                continue
            row = json.loads(line)
            start = start_time(row)
            a = name(split_build(row["a"])[0], start, row.get("a_exact", False))
            b = name(split_build(row["b"])[0], start, row.get("b_exact", False))
            if a is None or b is None or a == b:
                continue
            specs[a].add(row["a"])
            specs[b].add(row["b"])
            score = row["wins"] + row["draws"] / 2
            if a > b:
                a, b, score = b, a, row["games"] - score
            pairs[a, b][0] += row["games"]
            pairs[a, b][1] += score
    return dict(pairs), dict(specs)


def connected(pairs: dict, root: str) -> set:
    seen, todo = {root}, [root]
    while todo:
        x = todo.pop()
        for a, b in pairs:
            for y, z in ((a, b), (b, a)):
                if y == x and z not in seen:
                    seen.add(z)
                    todo.append(z)
    return seen


def _fit(pairs: dict, anchor: str) -> tuple[list, np.ndarray, np.ndarray]:
    """The agents connected to `anchor`, their Elo offsets from it, and the
    offsets' covariance, zero in the anchor's row and column."""
    names = sorted(connected(pairs, anchor))
    idx = {n: i for i, n in enumerate(names)}
    rows = [(idx[a], idx[b], g + 1, s + 0.5) for (a, b), (g, s) in pairs.items() if a in idx]
    free = [i for i, n in enumerate(names) if n != anchor]
    r = np.zeros(len(names))
    for _ in range(100):
        grad, info = np.zeros(len(names)), np.zeros((len(names), len(names)))
        for i, j, n, s in rows:
            p = 1 / (1 + 10 ** (-(r[i] - r[j]) / 400))
            grad[i] += K * (s - n * p)
            grad[j] -= K * (s - n * p)
            w = K * K * n * p * (1 - p)
            info[i, i] += w
            info[j, j] += w
            info[i, j] -= w
            info[j, i] -= w
        sub = info[np.ix_(free, free)]
        step = np.linalg.solve(sub, grad[free]) if free else np.zeros(0)
        r[free] += step
        if not free or np.abs(step).max() < 1e-9:
            break
    cov = np.zeros((len(names), len(names)))
    if free:
        cov[np.ix_(free, free)] = np.linalg.inv(sub)
    return names, r, cov


def fit(pairs: dict, anchor: str = ANCHOR) -> dict:
    """name -> (elo, 95% half-width) for the agents connected to `anchor`."""
    names, r, cov = _fit(pairs, anchor)
    half = 1.96 * np.sqrt(np.diag(cov))
    return {n: (ANCHOR_ELO + r[i], half[i]) for i, n in enumerate(names)}


def misfit(pairs: dict, anchor: str = ANCHOR) -> tuple[float, int, list]:
    """Pearson chi-squared of the fit, its degrees of freedom (the number of
    independent cycles of played pairs), and the pairs whose standardized
    residual exceeds 2 as (a, b, games, a's score, expected score), worst first.

    Residuals use the fit's counts, virtual draw included, so a pair on no
    cycle fits exactly. Standardizing divides by the root of 1 minus the pair's
    leverage, the share of its variance the fit absorbs; without it, a cycle
    can fail the chi-squared test while every pair looks within 2. The virtual
    draw also sets a shutout's gap, so a shutout on a cycle whose other path
    implies a much larger gap fails the check, and the ratings along that
    cycle are off too."""
    names, r, cov = _fit(pairs, anchor)
    idx = {n: i for i, n in enumerate(names)}
    chi2, rated, off = 0.0, 0, []
    for (a, b), (g, s) in pairs.items():
        if a not in idx:
            continue
        i, j = idx[a], idx[b]
        rated += 1
        p = 1 / (1 + 10 ** (-(r[i] - r[j]) / 400))
        var = (g + 1) * p * (1 - p)
        z = (s + 0.5 - (g + 1) * p) / np.sqrt(var)
        chi2 += z * z
        lev = K * K * var * (cov[i, i] + cov[j, j] - 2 * cov[i, j])
        on_cycle = b in connected({k: v for k, v in pairs.items() if k != (a, b)}, a)
        if on_cycle and abs(z) > 2 * np.sqrt(1 - lev):
            off.append((abs(z) / np.sqrt(1 - lev), (a, b, g, s / g, p)))
    return chi2, rated - len(names) + 1, [row for _, row in sorted(off, reverse=True)]


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--specs", action="store_true", help="list the raw specs behind each name")
    args = ap.parse_args()
    pairs, specs = load(sorted(RESULTS.glob("*.jsonl")))
    ratings = fit(pairs)
    games, opps = defaultdict(int), defaultdict(set)
    for (a, b), (g, _) in pairs.items():
        games[a] += g
        games[b] += g
        opps[a].add(b)
        opps[b].add(a)
    print("| name | Elo | ±95% | games | opponents |")
    print("|---|---:|---:|---:|---:|")
    for n, (elo, half) in sorted(ratings.items(), key=lambda kv: -kv[1][0]):
        print(f"| {n} | {elo:.0f} | {half:.0f} | {games[n]} | {len(opps[n])} |")
    chi2, df, off = misfit(pairs)
    print(f"\nFit: chi-squared {chi2:.1f} on {df} degrees of freedom.")
    for a, b, n, score, p in off:
        print(f"{a} vs {b}: {score:.3f} over {n} games, expected {p:.3f}")
    rest = sorted(set(specs) - set(ratings))
    if rest:
        print(f"\nNot connected to {ANCHOR}: " + ", ".join(rest))
    if args.specs:
        print()
        for n in sorted(specs):
            print(f"{n}: " + "; ".join(sorted(specs[n])))


if __name__ == "__main__":
    main()
