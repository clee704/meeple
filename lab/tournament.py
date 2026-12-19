"""Seeded head-to-head Kahuna matches between two agents, parallel across games.

    python3 -m lab.tournament A B [--games N] [--seed S] [--workers W] [--log PATH]

Agent specs: `random`, `greedy`, `rules:NAME,...[@BASE]` (BASE, default
greedy, plus rules from lab/rules.py), `rs[:key=value,...]` with keys from
RSAgent's constructor (lab/rs_agent.py), e.g. `rs:iterations=200,rollout=trunc`,
`plan:method=NAME,budget=N,...` (lab/planner.py),
`move:path=PATH[,weights=ema|current]` (lab/move_agent.py),
`move-search:path=PATH[,budget=N,depth=N,belief=PATH]` (lab/move_search.py),
or `llm[:model=M,cli=claude|codex,effort=E,log=PATH]` (lab/llm.py).
A version name from lab/versions.py (e.g. `nn2-search-20k-c2`) runs its
canonical `rs:` spec; result lines keep that spec in `a`/`b` and the names
(or null) in `a_name`/`b_name`. In-process `rs:` seats need a kahuna_rs
wheel built from this checkout, so they sample exactly, and a sampling name
without `-exact` is rejected there: it runs at commits before 0af4e09
(`python -m lab.versions NAME`). `X@C` runs agent X from the build of
commit C (`lab/builds.py`), named by the sampler of that build's wheel.
Agent A takes seat 0 in even-numbered games and seat 1 in odd ones.
`--workers 1` plays in this process.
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
    builds,
    versions,
)
from lab.llm import LLMAgent
from lab.rules import RuleAgent
from meeple.ai.base import Agent
from meeple.ai.heuristic import HeuristicAgent
from meeple.ai.random_agent import RandomAgent
from meeple.games.kahuna.engine import KahunaGame
from meeple.games.kahuna.heuristic import evaluate

RESULTS = os.path.join(os.path.dirname(os.path.abspath(__file__)), "results")
# Specs that select an agent with its defaults; anything else bare is a version name.
BARE_KINDS = ("random", "greedy", "rs", "llm")
# The kahuna_rs sampler revision (the wheel's `SAMPLER`) that `-exact` names mean.
SAMPLER = 1


def _coerce(value: str):
    for kind in (int, float):
        try:
            return kind(value)
        except ValueError:
            pass
    return None if value == "None" else value


def resolve(spec: str) -> str:
    """The canonical spec of a version name (`lab.versions`), also before `@C`;
    other specs unchanged."""
    inner, build = builds.split_build(spec)
    if build is not None:
        return f"{resolve(inner)}@{build}"
    if ":" in spec or spec in BARE_KINDS:
        return spec
    return versions.spec(spec)


def exact_sampler(spec: str) -> bool:
    """Whether the seat for resolved `spec` samples worlds exactly. An `rs:`
    seat does, and raises ValueError unless the loaded kahuna_rs wheel
    reports this code's `SAMPLER`: wheel file names are reused across builds,
    and wheels from 0af4e09 up to 4138cbb sample exactly without reporting
    it, so no other wheel can be named. An `X@C` seat asks the wheel of C's
    build, which `lab.builds.prepare` refuses to make for those commits: one
    with this code's `SAMPLER` samples exactly, one with neither `SAMPLER`
    nor `EXACT_SAMPLER` has the old sampler, and any other raises ValueError.
    A `rules:` seat with a base goes by its base; other seats sample no
    hidden cards, so they count as exact."""
    inner, build = builds.split_build(spec)
    kind, _, args = inner.partition(":")
    base = args.partition("@")[2] if kind == "rules" else ""
    if base:
        base = resolve(base)
        return exact_sampler(f"{base}@{build}" if build else base)
    if kind not in ("rs", "plan", "move-search"):
        return True
    if build:
        sampler, flag = builds.sampler(build)
    else:
        import kahuna_rs  # imported here because it needs the wheel

        sampler = getattr(kahuna_rs, "SAMPLER", None)
        flag = getattr(kahuna_rs, "EXACT_SAMPLER", False)
    if sampler == SAMPLER:
        return True
    if not build:
        raise ValueError(
            "the loaded kahuna_rs wheel was built from other sampler code;"
            " rebuild it from this checkout (lab/kahuna_rs/README.md)"
        )
    if sampler is None and not flag:
        return False
    raise ValueError(f"the wheel of build {build} has a sampler this code cannot name")


def seat(arg: str, start: str) -> tuple[str, str | None, bool]:
    """The resolved spec, version name and exact-sampler flag of the seat for
    `arg` in a run started at `start` (ISO). Raises ValueError when `arg` is
    a version name this seat would not get, since its sampler differs; a
    `rules:` seat's base is checked the same way. An `X@C` seat is named as
    X if X is that name's canonical spec (`lab.versions.name`), else not."""
    own, build = builds.split_build(arg)
    kind, _, args = own.partition(":")
    base = args.partition("@")[2] if kind == "rules" else ""
    if base:
        seat(f"{base}@{build}" if build else base, start)
    spec = resolve(arg)
    exact = exact_sampler(spec)
    got = versions.name(spec, start, exact)
    if resolve(own) != own and got != own:
        if own.endswith("-exact") and not exact:
            raise ValueError(
                f"{own} needs the exact sampler, which build {build} lacks;"
                f" use a build of {versions.EXACT_COMMIT} or later"
            )
        if got and got == f"{own}-exact":
            raise ValueError(
                f"{own} names the old sampler; run it at, or as {own}@C from a build of,"
                f" the commit C that `python -m lab.versions {own}` prints"
                f" (this seat runs it as {got})"
            )
        raise ValueError(f"{own} is not a canonical version name; this seat is {got}")
    return spec, got, exact


def make_agent(spec: str) -> Agent | builds.BuildAgent:
    inner, build = builds.split_build(spec)
    if build is not None:
        kind, _, args = inner.partition(":")
        names, _, base = args.partition("@")
        if kind == "rules" and base:  # resolve the base as `seat` checked it, here
            inner = f"rules:{names}@{resolve(base)}"
        return builds.BuildAgent(resolve(inner), build)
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
    if name == "move":
        from lab.move_agent import MoveAgent

        return MoveAgent(**dict(item.split("=", 1) for item in args.split(",")))
    if name in ("rs", "plan", "move-search"):
        # Imported here because it needs the kahuna_rs wheel.
        from lab.rs_agent import RSAgent

        kwargs = {}
        for item in filter(None, args.split(",")):
            k, v = item.split("=")
            kwargs[k] = _coerce(v)
        if name == "move-search":
            from lab.move_search import MoveSearch

            return MoveSearch(**kwargs)
        if name == "plan":
            from lab.planner import Planner

            return Planner(**kwargs)
        return RSAgent(**kwargs)
    raise ValueError(f"unknown agent spec {spec!r}")


def _root_stats(state, agent, t: int) -> dict:
    """The log record of `agent`'s (an `RSAgent`) last search."""
    me = state.current_player()
    stats = []
    for a in state.legal_actions():
        visits, reward = agent.last_stats.get(a, (0, 0.0))
        if visits:
            stats.append([a, visits, round(reward / visits, 3)])
    return {"t": t, "p": me, "n": agent.last_iterations, "stats": stats}


def play_game(job: tuple[str, str, int, int, bool]) -> dict:
    """One game; returns A's result, per-agent decision time and counts,
    and with the log flag set, the replayable game record under "game".
    It does not check version names against the seat's sampler: take the
    specs from `seat()`, as `run` does."""
    spec_a, spec_b, seed, index, log = job
    a_seat = index % 2
    agents = {a_seat: make_agent(spec_a), 1 - a_seat: make_agent(spec_b)}
    chance_rng = random.Random(f"{seed}:{index}:chance")
    rngs = {p: random.Random(f"{seed}:{index}:p{p}") for p in (0, 1)}
    for p, agent in agents.items():
        if isinstance(agent, builds.BuildAgent):
            agent.start(p, f"{seed}:{index}:p{p}", log)  # seeds its own copy of rngs[p]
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
            t = time.perf_counter()
            if isinstance(agent, builds.BuildAgent):
                action = agent.move(s, actions)
            else:
                action = agent.select_action(s, rngs[p])
            times[p] += time.perf_counter() - t
            calls[p] += 1
            if isinstance(agent, builds.BuildAgent):
                record = agent.last_record
            elif getattr(agent, "last_stats", None) is not None:
                record = _root_stats(s, agent, len(actions))
            else:
                record = None
            if log and record is not None:
                decisions.append(record)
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
