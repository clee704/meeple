"""Predict one recorded reply per game, conditional on the mover's logged hand."""

import argparse
import json
import math
import random
import statistics

import kahuna_rs

from lab.rs_agent import POLICY_WEIGHTS, load_nn
from lab.tournament import make_agent
from meeple.games.kahuna.engine import DRAW_BLIND, SKIP


def reply(game, seat):
    """Sample the first choice after a turn change, allowing intervening deals."""
    actions = game["actions"]
    ds = game["decisions"]
    trace = kahuna_rs.trace(actions)
    choices = []
    for d, following in zip(ds, ds[1:], strict=False):
        t, u = d["t"], following["t"]
        if d["p"] == seat or following["p"] != seat or not DRAW_BLIND <= actions[t] <= SKIP:
            continue
        # Only chance outcomes may intervene, even when a forced player
        # action would use the same numeric id as a chance outcome.
        if all(head[1] for head, *_ in trace[t + 1 : u]):
            choices.append(u)
    return random.Random(1234 + game["index"]).choice(choices) if choices else None


def score(probabilities, actual):
    best = max(probabilities.values())
    p = probabilities[actual]
    return (p == best) / list(probabilities.values()).count(best), -math.log(p)


def evaluate(path, count, side):
    params = load_nn(POLICY_WEIGHTS)
    reference = make_agent(
        "rs:iterations=512,c=2,leaf=nn,nn=lab/nn/leaf-v4-search.bin,mast_eps=0.25,nst=4"
    )
    rows = {"uniform": [], "independent": [], "policy": []}
    with open(path) as f:
        for line in f:
            game = json.loads(line)
            index = game["index"]
            if index >= count:
                continue
            t = reply(game, game["a_seat"] ^ (side == "b"))
            if t is None:
                continue
            history = game["actions"][:t]
            actual = game["actions"][t]
            policy = dict(kahuna_rs.policy_probs(history, *params))
            _, n, stats = reference._searcher.search(history, 1111 + index)
            visits = {a: v / n for a, v, _ in stats}
            rows["uniform"].append(score(dict.fromkeys(policy, 1 / len(policy)), actual))
            rows["independent"].append(score(visits, actual))
            rows["policy"].append(score(policy, actual))
    if len(rows["policy"]) < 2:
        raise ValueError("need at least two games with replies to compare")
    for name, results in rows.items():
        accuracy, loss = map(statistics.mean, zip(*results, strict=True))
        print(f"{name}  n={len(results)}  accuracy={accuracy:.4f}  log loss={loss:.4f}")
    for i, metric in enumerate(("accuracy", "log loss")):
        diffs = [a[i] - b[i] for a, b in zip(rows["policy"], rows["independent"], strict=True)]
        margin = 1.96 * statistics.stdev(diffs) / math.sqrt(len(diffs))
        print(f"policy minus independent {metric}  {statistics.mean(diffs):+.4f} ± {margin:.4f}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("log")
    parser.add_argument("--count", type=int, default=500)
    parser.add_argument("--side", choices=("a", "b"), default="b")
    args = parser.parse_args()
    evaluate(args.log, args.count, args.side)


if __name__ == "__main__":
    main()
