"""Evaluate six frozen policies, learn hidden cards and compare search on fresh deals."""

import argparse
import contextlib
import hashlib
import json
import multiprocessing
import statistics
import time
from concurrent.futures import ProcessPoolExecutor
from itertools import repeat
from pathlib import Path

import torch

from lab import move_belief, move_games
from lab.policy_matches import play_pair, summarize
from lab.rollout_study import SINGLE_THRESHOLD, compare


def checkpoint(directory, variant, seed, deadline, iterations):
    """Wait for the trainer's digest before loading a checkpoint on a shared disk."""
    path = directory / f"{variant}-s{seed}.pt"
    manifest = path.with_suffix(".sha256")
    print(f"Waiting for {manifest}", flush=True)
    while True:
        lines = manifest.read_text().splitlines() if manifest.exists() else []
        digest = next((s.split()[0] for s in lines if s.endswith(f"  {path}")), None)
        if digest:
            break
        if time.monotonic() >= deadline:
            raise TimeoutError(f"missing digest for {path}")
        time.sleep(30)
    if hashlib.sha256(path.read_bytes()).hexdigest() != digest:
        raise ValueError(f"checksum mismatch for {path}")
    data = torch.load(path, map_location="cpu", weights_only=True)
    recent = variant == "recent32"
    if (
        data["iteration"] != iterations
        or data["seed"] != seed
        or data.get("spatial")
        or not data["expanded"]
        or data["recent"] != recent
        or data["history"] != recent
    ):
        raise ValueError(f"unexpected training configuration in {path}")
    return path


def match(pool, log, a, b, seed, pairs):
    rows = list(pool.map(play_pair, repeat(a), repeat(b), repeat(seed), range(pairs)))
    result = dict(a=a, b=b, pairs=pairs, seed=seed, **summarize(rows))
    line = json.dumps(result)
    print(line, file=log, flush=True)
    print(line, flush=True)
    return result


def select(scores):
    if statistics.mean(scores) > 0.51 and sum(s > 0.5 for s in scores) >= 2:
        return "recent32"
    return "expanded"


def validation(directory, out, workers, deadline, smoke):
    scores = []
    with (out / "policies.jsonl").open("x") as log:
        for seed in (37, 38, 39):
            agents = []
            deals = 550 + seed - 37
            for variant in ("expanded", "recent32"):
                path = checkpoint(directory, variant, seed, deadline, 1 if smoke else 3200)
                agent = f"move:path={path},weights=current"
                with ProcessPoolExecutor(workers) as pool:
                    for weak in ("random", "greedy"):
                        match(pool, log, agent, weak, deals + 20, 2 if smoke else 100)
                    match(pool, log, agent, "mako-v1", deals, 2 if smoke else 2500)
                    if agents:
                        row = match(pool, log, agent, agents[0], deals, 2 if smoke else 2500)
                        scores.append(row["score"])
                agents.append(agent)
    chosen = directory / f"{select(scores)}-s37.pt"
    result = dict(selected=str(chosen), recent_scores=scores, mean=statistics.mean(scores))
    (out / "selection.json").write_text(json.dumps(result) + "\n")
    print(json.dumps(result), flush=True)
    return chosen


def belief(path, out, workers, smoke):
    torch.set_num_threads(workers)
    for name, seed, count in (("train", 560, 10000), ("valid", 561, 500), ("test", 562, 1000)):
        move_games.generate(
            path,
            out / f"{name}.jsonl",
            games=4 if smoke else count,
            batch=128,
            seed=seed,
            device="cpu",
        )
    model = out / "belief.pt"
    with (out / "belief.jsonl").open("x") as f, contextlib.redirect_stdout(f):
        move_belief.train(
            out / "train.jsonl",
            out / "valid.jsonl",
            model,
            test=out / "test.jsonl",
            device="cpu",
            seed=37,
            epochs=1 if smoke else 8,
            batch=512,
            width=96,
        )
    print((out / "belief.jsonl").read_text(), flush=True)
    torch.set_num_threads(1)
    return model


def search(path, model, out, workers, smoke):
    direct = f"move:path={path},weights=current"
    prefix = f"move-search:path={path},depth=4,budget="
    base = prefix + "64"
    learned = f"{base},belief={model}"
    with (out / "calibration.jsonl").open("x") as log, ProcessPoolExecutor(workers) as pool:
        for agent in (base, learned):
            for weak in ("random", "greedy"):
                match(pool, log, agent, weak, 563, 2 if smoke else 60)
        # Estimate the sampler overhead on separate deals, then freeze both budgets.
        trial = match(pool, log, learned, base, 564, 2 if smoke else 2 * workers)
        left, right = trial["seconds_per_call"]
        adjusted = prefix + str(max(1, round(64 * left / right)))
        tests = [(base, direct), (learned, direct), (learned, base)]
        if adjusted != base:
            tests.append((learned, adjusted))
        if smoke:
            for a, b in tests:
                match(pool, log, a, b, 565, 2)
            return
    compare(
        "move-search",
        workers,
        out / "search.jsonl",
        None,
        565,
        tests,
        SINGLE_THRESHOLD * len(tests),
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--directory", type=Path, default=Path("lab/selfplay"))
    parser.add_argument("--out", type=Path, required=True, help="fresh results directory")
    parser.add_argument("--workers", type=int, default=6)
    parser.add_argument("--wait-hours", type=int, default=0)
    parser.add_argument("--smoke", action="store_true", help="test with one-iteration checkpoints")
    args = parser.parse_args()
    if args.workers < 1 or args.wait_hours < 0:
        parser.error("need positive workers and nonnegative wait time")
    args.out.mkdir()
    deadline = time.monotonic() + args.wait_hours * 3600
    chosen = validation(args.directory, args.out, args.workers, deadline, args.smoke)
    model = belief(chosen, args.out, args.workers, args.smoke)
    search(chosen, model, args.out, args.workers, args.smoke)


if __name__ == "__main__":
    multiprocessing.set_start_method("spawn")
    main()
