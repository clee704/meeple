"""Seeded head-to-head Kahuna matches between two agents, parallel across games.

    python3 -m lab.tournament A B [--games N] [--seed S] [--workers W] [--log PATH]

Agent specs: `random`, `greedy`, `rules:NAME,...[@BASE]` (BASE, default
greedy, plus rules from lab/rules.py), or `ismcts[:key=value,...]` with keys
from ISMCTSAgent's constructor, e.g. `ismcts:iterations=200,rollout=trunc`, or
`llm[:model=M,cli=claude|codex,effort=E,log=PATH]` (lab/llm.py).
A version name from lab/versions.py (e.g. `nn2-search-20k-c2`) runs its
canonical `rs:` spec; result lines keep that spec in `a`/`b` and the names
(or null) in `a_name`/`b_name`. A name its seat would not get is rejected:
`-exact` needs a kahuna_rs wheel with the exact sampler, and a sampling name
without it a checkout from before `versions.EXACT_COMMIT`.
Agent A takes seat 0 in even-numbered games and seat 1 in odd ones.
`--workers 1` plays in this process, as an `ismcts` agent with `trees` > 1
and `parallel` needs for its own pool.
Appends one JSON line per run to lab/results/<date>.jsonl. With `--log`,
also writes one JSON line per game to PATH: every action from the initial
state (chance outcomes included, so the game replays exactly) and, for each
searched decision, the root's visits and mean reward per legal action. For
`rs:` agents it adds `values`, [action index, value] per searched decision:
the chosen root action's mean reward as the mover's win rate in [0, 1]
(`RSAgent.last_value`). Both record `commit`: `--commit`, else `git
rev-parse --short HEAD`, else null.
"""

import argparse
import json
import math
import multiprocessing as mp
import os
import random
import subprocess
import time

from lab import (
    _env,  # noqa: F401
    versions,
)
from lab.ismcts import ISMCTSAgent, _player_key
from lab.llm import LLMAgent
from lab.rules import RuleAgent
from meeple.ai.base import Agent
from meeple.ai.heuristic import HeuristicAgent
from meeple.ai.random_agent import RandomAgent
from meeple.games.kahuna.engine import KahunaGame
from meeple.games.kahuna.heuristic import evaluate

RESULTS = os.path.join(os.path.dirname(os.path.abspath(__file__)), "results")
# This code's Python determinizer samples the exact posterior; old builds lack
# the constant, so their result rows carry no `a_exact`/`b_exact`. `rs:`
# seats go by their wheel's own flag instead (`exact_sampler`).
EXACT_SAMPLER = True
# Specs that select an agent with its defaults; anything else bare is a version name.
BARE_KINDS = ("random", "greedy", "ismcts", "rs", "llm")


def _coerce(value: str):
    for kind in (int, float):
        try:
            return kind(value)
        except ValueError:
            pass
    return None if value == "None" else value


def resolve(spec: str) -> str:
    """The canonical spec of a version name (`lab.versions`); other specs unchanged."""
    if ":" in spec or spec in BARE_KINDS:
        return spec
    return versions.spec(spec)


def exact_sampler(spec: str) -> bool:
    """Whether the seat for resolved `spec` samples worlds exactly. An `rs:`
    seat asks the loaded kahuna_rs wheel, whose file name is reused across
    builds, so an old wheel (without the flag) counts as the old sampler.
    A `rules:` seat with a base goes by its base."""
    kind, _, args = spec.partition(":")
    base = args.partition("@")[2] if kind == "rules" else ""
    if base:
        return exact_sampler(resolve(base))
    if kind != "rs":
        return EXACT_SAMPLER
    import kahuna_rs  # imported here because it needs the wheel

    return getattr(kahuna_rs, "EXACT_SAMPLER", False)


def seat(arg: str, start: str) -> tuple[str, str | None, bool]:
    """The resolved spec, version name and exact-sampler flag of the seat for
    `arg` in a run started at `start` (ISO). Raises ValueError when `arg` is
    a version name this seat would not get, since its sampler differs; a
    `rules:` seat's base is checked the same way."""
    kind, _, args = arg.partition(":")
    if kind == "rules" and "@" in args:
        seat(args.partition("@")[2], start)
    spec = resolve(arg)
    exact = exact_sampler(spec)
    got = versions.name(spec, start, exact)
    if spec != arg and got != arg:
        if arg.endswith("-exact") and not exact:
            raise ValueError(
                f"{arg} needs the exact sampler, which the loaded kahuna_rs wheel lacks;"
                f" build it at {versions.EXACT_COMMIT} or later"
            )
        if got and got == f"{arg}-exact":
            raise ValueError(
                f"{arg} names the old sampler; run it from a checkout of a commit"
                f" before {versions.EXACT_COMMIT} (this code runs it as {got})"
            )
        raise ValueError(f"{arg} is not a canonical version name; this seat is {got}")
    return spec, got, exact


def make_agent(spec: str) -> Agent:
    name, _, args = resolve(spec).partition(":")
    if name == "random":
        return RandomAgent()
    if name == "greedy":
        return HeuristicAgent(evaluate)
    if name == "rules":
        names, _, base = args.partition("@")
        return RuleAgent(names.split(","), make_agent(base) if base else None)
    if name == "llm":
        return LLMAgent(**dict(item.split("=") for item in filter(None, args.split(","))))
    if name == "ismcts":
        kwargs = {}
        for item in filter(None, args.split(",")):
            k, v = item.split("=")
            kwargs[k] = _coerce(v)
        return ISMCTSAgent(**kwargs)
    if name == "rs":
        # Imported here because it needs the kahuna_rs wheel.
        from lab.rs_agent import RSAgent

        kwargs = {}
        for item in filter(None, args.split(",")):
            k, v = item.split("=")
            kwargs[k] = _coerce(v)
        return RSAgent(**kwargs)
    raise ValueError(f"unknown agent spec {spec!r}")


def _root_stats(state, agent: ISMCTSAgent, t: int) -> dict:
    me = state.current_player()
    stats = []
    for a in state.legal_actions():
        ch = agent.last_root.children.get(_player_key(me, a, me))
        if ch is not None and ch.visits:
            stats.append([a, ch.visits, round(ch.reward / ch.visits, 3)])
    return {"t": t, "p": me, "n": agent.last_iterations, "stats": stats}


def play_game(job: tuple[str, str, int, int, bool]) -> dict:
    """One game; returns A's result, per-agent decision time and counts,
    and with the log flag set, the replayable game record under "game"."""
    spec_a, spec_b, seed, index, log = job
    a_seat = index % 2
    agents = {a_seat: make_agent(spec_a), 1 - a_seat: make_agent(spec_b)}
    chance_rng = random.Random(f"{seed}:{index}:chance")
    rngs = {p: random.Random(f"{seed}:{index}:p{p}") for p in (0, 1)}
    times = {0: 0.0, 1: 0.0}
    calls = {0: 0, 1: 0}
    actions: list[int] = []
    decisions: list[dict] = []
    values: list[list] = []
    s = KahunaGame().new_initial_state()
    while not s.is_terminal():
        p = s.current_player()
        if p < 0:
            outcomes, probs = zip(*s.chance_outcomes(), strict=True)
            action = chance_rng.choices(outcomes, probs)[0]
        else:
            agent = agents[p]
            if isinstance(agent, ISMCTSAgent):
                agent.last_root = None
            t = time.perf_counter()
            action = agent.select_action(s, rngs[p])
            times[p] += time.perf_counter() - t
            calls[p] += 1
            if log and getattr(agent, "last_root", None) is not None:
                decisions.append(_root_stats(s, agent, len(actions)))
            if log and getattr(agent, "last_value", None) is not None:
                values.append([len(actions), round(agent.last_value, 4)])
        actions.append(action)
        s = s.apply_action(action)
    w = s.winner()
    result = "draw" if w is None else ("win" if w == a_seat else "loss")
    b_seat = 1 - a_seat
    row = {
        "result": result,
        "a_seat": a_seat,
        "scores": list(s.scores),
        "a_time": times[a_seat],
        "a_calls": calls[a_seat],
        "b_time": times[b_seat],
        "b_calls": calls[b_seat],
    }
    if log:
        row["game"] = {
            "a": spec_a,
            "b": spec_b,
            "seed": seed,
            "index": index,
            "a_seat": a_seat,
            "winner": w,
            "scores": list(s.scores),
            "actions": actions,
            "decisions": decisions,
            "values": values,
        }
    return row


def wilson(successes: float, n: int, z: float = 1.96) -> tuple[float, float]:
    if n == 0:
        return (0.0, 1.0)
    p = successes / n
    denom = 1 + z * z / n
    centre = (p + z * z / (2 * n)) / denom
    half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / denom
    return (centre - half, centre + half)


def git_commit() -> str | None:
    """This checkout's short commit, or None without git or `.git`."""
    try:
        out = subprocess.run(
            ["git", "rev-parse", "--short", "HEAD"],
            cwd=os.path.dirname(os.path.abspath(__file__)),
            capture_output=True,
            text=True,
            check=True,
        )
    except (OSError, subprocess.CalledProcessError):
        return None
    return out.stdout.strip() or None


def _own_pool(spec: str) -> bool:
    """Whether the agent of `spec` starts its own process pool per search."""
    name, _, args = resolve(spec).partition(":")
    if name == "rules":  # the base agent after `@` searches for it
        base = args.partition("@")[2]
        return bool(base) and _own_pool(base)
    if name != "ismcts":
        return False
    agent = make_agent(spec)
    return agent.trees > 1 and agent.parallel


def run(
    spec_a: str,
    spec_b: str,
    games: int,
    seed: int,
    workers: int,
    log_path: str | None = None,
    commit: str | None = None,
) -> dict:
    if workers < 1:
        raise ValueError(f"--workers must be at least 1, not {workers}")
    start = time.time()
    begun = time.strftime("%Y-%m-%dT%H:%M:%S", time.localtime(start))
    spec_a, name_a, exact_a = seat(spec_a, begun)
    spec_b, name_b, exact_b = seat(spec_b, begun)
    # Pool workers are daemonic and cannot start the agent's own pool.
    if workers > 1 and (_own_pool(spec_a) or _own_pool(spec_b)):
        raise ValueError("an agent with trees>1,parallel=1 needs --workers 1")
    jobs = [(spec_a, spec_b, seed, i, log_path is not None) for i in range(games)]
    rows = []
    log = None
    if log_path:
        os.makedirs(os.path.dirname(os.path.abspath(log_path)), exist_ok=True)
        log = open(log_path, "a")  # noqa: SIM115  (closed below; written as games finish)
    pool = mp.Pool(workers) if workers > 1 else None
    try:
        played = pool.imap_unordered(play_game, jobs, chunksize=1) if pool else map(play_game, jobs)
        for row in played:
            game = row.pop("game", None)
            if log and game:
                game["commit"] = commit
                log.write(json.dumps(game) + "\n")
                log.flush()
            rows.append(row)
    finally:
        if pool:
            pool.terminate()
        if log:
            log.close()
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
        "a_name": name_a,
        "b_name": name_b,
        "a_exact": exact_a,
        "b_exact": exact_b,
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
        "commit": commit,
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
    ap.add_argument("--log", default=None, help="append per-game records to this JSONL file")
    ap.add_argument(
        "--commit", default=None, help="code version to record (default: git's short HEAD)"
    )
    args = ap.parse_args()
    commit = args.commit or git_commit()
    out = run(args.a, args.b, args.games, args.seed, args.workers, args.log, commit)
    if args.tag:
        out["tag"] = args.tag
    if args.log:
        out["log"] = args.log
    os.makedirs(RESULTS, exist_ok=True)
    with open(os.path.join(RESULTS, time.strftime("%Y-%m-%d") + ".jsonl"), "a") as f:
        f.write(json.dumps(out) + "\n")
    print(json.dumps(out))


if __name__ == "__main__":
    main()
