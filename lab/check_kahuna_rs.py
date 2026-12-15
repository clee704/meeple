"""Differential checks of the Rust port in `lab/kahuna_rs/` against the
Python engine. Needs the kahuna_rs wheel:

    uv run --no-project --python 3.14 --with lab/kahuna_rs/wheels/<wheel> \
        python -m lab.check_kahuna_rs {engine,determinize}

`engine` replays every game in lab/selfplay/p2-*.jsonl and scale-*.jsonl in
both engines and compares the full state after every action; it fails on any
mismatch or when there are no games. `determinize`
checks that worlds sampled in Rust replay in Python with the viewer's
observations unchanged.
"""

import argparse
import contextlib
import glob
import json
import math
import random
import sys

import kahuna_rs

from lab import (
    _env,  # noqa: F401  (sys.path + torch stub)
    value,
)
from meeple.games.kahuna.engine import ISLANDS, KahunaGame, KahunaState
from meeple.games.kahuna.heuristic import evaluate

ISLAND = {name: i for i, name in enumerate(ISLANDS)}
REASON = {"setup": 0, "turn": 1, "reshuffle": 2}
FIELDS = (
    ("to_move", "pending", "pending_reason", "terminal", "legal", "winner"),
    ("bridges", "hand0", "hand1", "pile", "face_up", "discard", "hidden0", "hidden1")
    + ("faceup_takes0", "faceup_takes1"),
    ("score0", "score1", "scoring_count", "previous_turn_was_skip", "final_turns_remaining")
    + ("premature_winner", "final_round_winner", "played_card_this_turn", "discarded_this_turn"),
    ("evaluate0", "evaluate1", "logit"),
)
WEIGHTS = json.loads(value._WEIGHTS.read_text())


def _counts(cards) -> list[int]:
    counts = [0] * len(ISLANDS)
    for card in cards:
        counts[ISLAND[card]] += 1
    return counts


def _none(x, default=-1):
    return default if x is None else x


def _destination(zone: str) -> int:
    return int(zone[4:]) if zone.startswith("hand") else 2 + int(zone[6:])


def snapshot(s: KahunaState) -> tuple:
    """`s` in the shape of `kahuna_rs.trace`'s snapshots."""
    terminal = s.is_terminal()
    winner = _none(s.winner()) if terminal else -2
    head = (
        s.to_move,
        [_destination(zone) for zone in s.pending],
        REASON[s.pending_reason],
        terminal,
        [] if terminal or s.pending else list(s.legal_actions()),
        winner,
    )
    zones = (
        [_none(b) for b in s.bridges],
        _counts(s.hands[0]),
        _counts(s.hands[1]),
        _counts(s.pile),
        [-1 if c is None else ISLAND[c] for c in s.face_up],
        _counts(s.discard),
        _counts(s.hidden_discards[0]),
        _counts(s.hidden_discards[1]),
        list(s.faceup_takes[0]),
        list(s.faceup_takes[1]),
    )
    counters = (
        s.scores[0],
        s.scores[1],
        s.scoring_count,
        s.previous_turn_was_skip,
        _none(s.final_turns_remaining),
        _none(s.premature_winner),
        _none(s.final_round_winner),
        s.played_card_this_turn,
        s.discarded_this_turn,
    )
    values = (evaluate(s, 0), evaluate(s, 1), value.logit(s))
    return head, zones, counters, values


def diff(py: tuple, rs: tuple) -> list[str]:
    """Names of the snapshot fields that differ (floats within 1e-9)."""
    out = []
    for group, (pg, rg) in enumerate(zip(py, rs, strict=True)):
        for name, p, r in zip(FIELDS[group], pg, rg, strict=True):
            close = math.isclose(p, r, rel_tol=1e-9, abs_tol=1e-9) if group == 3 else p == r
            if not close:
                out.append(f"{name}: py={p!r} rs={r!r}")
    return out


def check_game(actions: list[int]) -> tuple[int, int | None, list[str]]:
    """Steps compared, and the first mismatching step with its fields."""
    trace = kahuna_rs.trace(actions, WEIGHTS["coef"], WEIGHTS["intercept"])
    s = KahunaGame().new_initial_state()
    for step, action in enumerate([None, *actions]):
        if action is not None:
            s = s.apply_action(action)
        fields = diff(snapshot(s), trace[step])
        if fields:
            return step + 1, step, fields
    return len(trace), None, []


def replays_consistently(actions: list[int], viewer: int, sample: list[int]) -> bool:
    """Whether `sample` is legal in the Python engine and shows `viewer`
    exactly what `actions` does."""
    s = t = KahunaGame().new_initial_state()
    for a in actions:
        s = s.apply_action(a)
    for a in sample:
        t = t.apply_action(a)
    return s.information_state_key(viewer) == t.information_state_key(viewer)


def load_games() -> list[list[int]]:
    games = []
    paths = sorted(glob.glob("lab/selfplay/p2-*.jsonl") + glob.glob("lab/selfplay/scale-*.jsonl"))
    for path in paths:
        with open(path) as f:
            for line in f:
                # The last line may still be being written.
                with contextlib.suppress(json.JSONDecodeError):
                    games.append(json.loads(line)["actions"])
    return games


def positions(games: list[list[int]], count: int, seed: int) -> list[list[int]]:
    """`count` prefixes ending at a player decision with a choice."""
    rng = random.Random(seed)
    out = []
    while len(out) < count:
        actions = rng.choice(games)
        cut = rng.randrange(len(actions))
        s = KahunaGame().new_initial_state()
        for a in actions[:cut]:
            s = s.apply_action(a)
        if not s.is_terminal() and not s.pending and len(s.legal_actions()) > 1:
            out.append(actions[:cut])
    return out


def state_after(actions: list[int]) -> KahunaState:
    s = KahunaGame().new_initial_state()
    for a in actions:
        s = s.apply_action(a)
    return s


def run_engine(games: list[list[int]]):
    # Exits nonzero so scripts can rely on the check; the replay logs are
    # gitignored, so a clean checkout has none to compare.
    if not games:
        sys.exit("engine: no games in lab/selfplay/p2-*.jsonl or scale-*.jsonl")
    steps = mismatched = 0
    for index, actions in enumerate(games):
        n, step, fields = check_game(actions)
        steps += n
        if step is not None:
            mismatched += 1
            print(f"game {index} step {step}: {'; '.join(fields)}")
    print(f"engine: {len(games)} games, {steps} states, {mismatched} games with a mismatch")
    if mismatched:
        sys.exit(1)


def run_determinize(games: list[list[int]], count: int):
    if not games:
        sys.exit("determinize: no games in lab/selfplay/p2-*.jsonl or scale-*.jsonl")
    bad = 0
    for i, actions in enumerate(positions(games, count, seed=1)):
        for viewer in (0, 1):
            sample = kahuna_rs.resample(actions, viewer, i * 2 + viewer)
            if not replays_consistently(actions, viewer, sample):
                bad += 1
                print(f"position {i} viewer {viewer}: inconsistent world")
    print(f"determinize: {count} positions x 2 viewers, {bad} inconsistent")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("check", choices=["engine", "determinize"])
    ap.add_argument("--positions", type=int, default=300)
    args = ap.parse_args()
    games = load_games()
    if args.check == "engine":
        run_engine(games)
    else:
        run_determinize(games, args.positions)


if __name__ == "__main__":
    main()
