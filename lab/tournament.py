"""Seeded head-to-head Kahuna matches between two agents, parallel across games.

    python3 lab/tournament.py A B [--games N] [--seed S] [--workers W]

Agent specs: `random`, `greedy`, or `ismcts[:key=value,...]` with keys from
ISMCTSAgent's constructor, e.g. `ismcts:iterations=200,rollout=trunc`.
Agent A takes seat 0 in even-numbered games and seat 1 in odd ones.
Appends one JSON line per run to lab/results/<date>.jsonl.
"""

import argparse
import json
import math
import multiprocessing as mp
import os
import random
import time

from lab import _env  # noqa: F401
from lab.ismcts import ISMCTSAgent
from meeple.ai.base import Agent
from meeple.ai.heuristic import HeuristicAgent
from meeple.games.kahuna.engine import KahunaGame
from meeple.games.kahuna.heuristic import evaluate

RESULTS = os.path.join(os.path.dirname(os.path.abspath(__file__)), "results")


class RandomAgent(Agent):
    def select_action(self, state, rng):
        return rng.choice(state.legal_actions())


def _coerce(value: str):
    for kind in (int, float):
        try:
            return kind(value)
        except ValueError:
            pass
    return None if value == "None" else value


def make_agent(spec: str) -> Agent:
    name, _, args = spec.partition(":")
    if name == "random":
        return RandomAgent()
    if name == "greedy":
        return HeuristicAgent(evaluate)
    if name == "ismcts":
        kwargs = {}
        for item in filter(None, args.split(",")):
            k, v = item.split("=")
            kwargs[k] = _coerce(v)
        return ISMCTSAgent(**kwargs)
    raise ValueError(f"unknown agent spec {spec!r}")


def play_game(job: tuple[str, str, int, int]) -> dict:
    """One game; returns A's result, per-agent decision time and counts."""
    spec_a, spec_b, seed, index = job
    a_seat = index % 2
    agents = {a_seat: make_agent(spec_a), 1 - a_seat: make_agent(spec_b)}
    chance_rng = random.Random(f"{seed}:{index}:chance")
    rngs = {p: random.Random(f"{seed}:{index}:p{p}") for p in (0, 1)}
    times = {0: 0.0, 1: 0.0}
    calls = {0: 0, 1: 0}
    s = KahunaGame().new_initial_state()
    while not s.is_terminal():
        p = s.current_player()
        if p < 0:
            outcomes, probs = zip(*s.chance_outcomes(), strict=True)
            s = s.apply_action(chance_rng.choices(outcomes, probs)[0])
            continue
        t = time.perf_counter()
        action = agents[p].select_action(s, rngs[p])
        times[p] += time.perf_counter() - t
        calls[p] += 1
        s = s.apply_action(action)
    w = s.winner()
    result = "draw" if w is None else ("win" if w == a_seat else "loss")
    b_seat = 1 - a_seat
    return {
        "result": result,
        "a_seat": a_seat,
        "scores": list(s.scores),
        "a_time": times[a_seat],
        "a_calls": calls[a_seat],
        "b_time": times[b_seat],
        "b_calls": calls[b_seat],
    }


def wilson(successes: float, n: int, z: float = 1.96) -> tuple[float, float]:
    if n == 0:
        return (0.0, 1.0)
    p = successes / n
    denom = 1 + z * z / n
    centre = (p + z * z / (2 * n)) / denom
    half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / denom
    return (centre - half, centre + half)


def run(spec_a: str, spec_b: str, games: int, seed: int, workers: int) -> dict:
    jobs = [(spec_a, spec_b, seed, i) for i in range(games)]
    start = time.time()
    with mp.Pool(workers) as pool:
        rows = pool.map(play_game, jobs, chunksize=1)
    wall = time.time() - start
    wins = sum(r["result"] == "win" for r in rows)
    losses = sum(r["result"] == "loss" for r in rows)
    draws = games - wins - losses
    # Draws count as half a win for the interval and the score.
    lo, hi = wilson(wins + 0.5 * draws, games)
    a_calls = sum(r["a_calls"] for r in rows) or 1
    b_calls = sum(r["b_calls"] for r in rows) or 1
    return {
        "a": spec_a,
        "b": spec_b,
        "games": games,
        "seed": seed,
        "wins": wins,
        "losses": losses,
        "draws": draws,
        "score": round((wins + 0.5 * draws) / games, 3),
        "ci95": [round(lo, 3), round(hi, 3)],
        "a_wins_by_seat": [
            sum(r["result"] == "win" and r["a_seat"] == k for r in rows) for k in (0, 1)
        ],
        "a_sec_per_call": round(sum(r["a_time"] for r in rows) / a_calls, 4),
        "b_sec_per_call": round(sum(r["b_time"] for r in rows) / b_calls, 4),
        "wall_sec": round(wall, 1),
        "workers": workers,
        "when": time.strftime("%Y-%m-%dT%H:%M:%S"),
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("a")
    ap.add_argument("b")
    ap.add_argument("--games", type=int, default=40)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--workers", type=int, default=os.cpu_count())
    ap.add_argument("--tag", default="")
    args = ap.parse_args()
    out = run(args.a, args.b, args.games, args.seed, args.workers)
    if args.tag:
        out["tag"] = args.tag
    os.makedirs(RESULTS, exist_ok=True)
    with open(os.path.join(RESULTS, time.strftime("%Y-%m-%d") + ".jsonl"), "a") as f:
        f.write(json.dumps(out) + "\n")
    print(json.dumps(out))


if __name__ == "__main__":
    main()
