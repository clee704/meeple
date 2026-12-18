"""Predict recorded moves conditional on the mover's logged hand."""

import argparse
import json
import math
import random
import statistics

import kahuna_rs

from lab.rs_agent import load_policy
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


def teacher_scores(game, params):
    """Mean top-choice credit and loss across all searches by both seats."""
    actions = game["actions"]
    rows = []
    for decision in game["decisions"]:
        t = decision["t"]
        probs = dict(kahuna_rs.policy_probs(actions[:t], *params))
        rows.append(score(probs, actions[t]))
    if not rows:
        raise ValueError("every teacher game needs logged searches")
    return tuple(map(statistics.mean, zip(*rows, strict=True)))


def compare_policies(path, versions):
    params = {v: load_policy(v) for v in versions}
    results = {v: [] for v in params}
    decisions = 0
    with open(path) as f:
        for line in f:
            game = json.loads(line)
            decisions += len(game["decisions"])
            for v, weights in params.items():
                results[v].append(teacher_scores(game, weights))
    previous = None
    for v, games in results.items():
        if len(games) < 2:
            raise ValueError("need at least two teacher games")
        print(f"policy-v{v}  games={len(games)}  decisions={decisions}")
        for i, metric in enumerate(("accuracy", "log loss")):
            print(f"  {metric} {statistics.mean(g[i] for g in games):.5f}")
            if previous is not None:
                diff = [a[i] - b[i] for a, b in zip(games, previous, strict=True)]
                margin = 1.96 * statistics.stdev(diff) / math.sqrt(len(diff))
                print(f"  change {statistics.mean(diff):+.5f} ± {margin:.5f}")
        previous = games


def evaluate(path, count, side):
    params = load_policy(1)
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
    parser.add_argument("--count", type=int)
    parser.add_argument("--side", choices=("a", "b"))
    parser.add_argument("--policies", type=int, nargs="+", help="score all searches by both seats")
    args = parser.parse_args()
    if args.policies:
        if args.count is not None or args.side:
            parser.error("--policies uses all games and both seats")
        compare_policies(args.log, args.policies)
    else:
        evaluate(args.log, 500 if args.count is None else args.count, args.side or "b")


if __name__ == "__main__":
    main()
