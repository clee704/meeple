"""Measure noise in the difference between two plausible action values."""

import argparse
import json
import math
import random
import statistics
from concurrent.futures import ProcessPoolExecutor

import kahuna_rs

from lab.rs_agent import load_policy
from lab.tournament import make_agent


def measure(game):
    # Select the position and the action pair before observing any search values.
    rng = random.Random(f"{game['seed']}:{game['index']}:variance")
    t = rng.choice(game["decisions"])["t"]
    prefix = game["actions"][:t]
    prior = dict(kahuna_rs.policy_probs(prefix, *load_policy(3)))
    a, b = sorted(prior, key=prior.get, reverse=True)[:2]
    seeds = [rng.getrandbits(64) for _ in range(32)]
    result = []
    for method in ("ataraxos", "coupled"):
        agent = make_agent(f"plan:method={method},budget=960,eta=250")
        diffs = []
        for seed in seeds:
            _, rows = agent.decide(prefix, seed)
            values = {action: q for action, q, _ in rows}
            diffs.append(values[a] - values[b])
        result.append(statistics.variance(diffs))
    return result


def summarize(rows):
    independent, coupled = map(statistics.mean, zip(*rows, strict=True))
    change = [b - a for a, b in rows]
    delta = statistics.mean(change)
    margin = 1.96 * statistics.stdev(change) / math.sqrt(len(rows))
    return {
        "games": len(rows),
        "independent": independent,
        "coupled": coupled,
        "difference": delta,
        "approx_ci95": [delta - margin, delta + margin],
    }


def games(paths):
    for path in paths:
        with open(path) as f:
            for line in f:
                yield json.loads(line)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("logs", nargs="+")
    parser.add_argument("--workers", type=int, required=True)
    args = parser.parse_args()
    with ProcessPoolExecutor(args.workers) as pool:
        print(json.dumps(summarize(list(pool.map(measure, games(args.logs))))))


if __name__ == "__main__":
    main()
