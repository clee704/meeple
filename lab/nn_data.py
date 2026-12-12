"""Build the `leaf="nn"` dataset from logged games.

Every state with a player to move (not terminal, no chance pending) of every
game in the given JSONL globs, encoded by the Rust port from that player's
view (`kahuna_rs.encode_game`), labeled with the game's final result for
that player: 1 for a win, 0 for a loss, 0.5 for a draw. A game goes to
validation when the CRC32 of its actions is 0 mod 4, so the split stays put
when files are added. Inputs are exact in float16 (see `nn.rs`). `search`
holds the logged search value of each position (`values` in
`lab/tournament.py` logs: the chosen action's win rate for the mover), NaN
where none was logged.

    uv run --no-project --python 3.14 --with numpy --with $MAC \\
        python -m lab.nn_data 'lab/selfplay/rs-*.jsonl' 'lab/selfplay/p2-*.jsonl' \\
        'lab/selfplay/scale-*.jsonl' -o lab/selfplay/nn-data.npz
"""

import argparse
import glob
import json
import zlib
from pathlib import Path

import kahuna_rs
import numpy as np

_FIT = Path(__file__).with_name("value_weights.json")
DEFAULT_GLOBS = ("lab/selfplay/rs-*.jsonl", "lab/selfplay/p2-*.jsonl", "lab/selfplay/scale-*.jsonl")


def _games(patterns):
    paths = sorted({p for pattern in patterns for p in glob.glob(pattern)})
    for path in paths:
        if Path(path).name.startswith("llm-"):
            continue
        with open(path) as f:
            for line in f:
                try:
                    rec = json.loads(line)
                except json.JSONDecodeError:  # a file still being written
                    continue
                if "actions" in rec:
                    yield path, rec


def search_values(rec: dict, n: int) -> np.ndarray:
    """The record's logged search values over its `n` positions, NaN where
    none. Position k is the k-th state with a player to move, so a value at
    action index t (the state before `actions[t]`) must land on one."""
    out = np.full(n, np.nan, dtype=np.float32)
    values = rec.get("values")
    if not values:
        return out
    at = {}
    for t, (head, *_) in enumerate(kahuna_rs.trace(rec["actions"])):
        if not head[3] and not head[1]:  # not terminal, no chance pending
            at[t] = len(at)
    assert len(at) == n, f"{len(at)} decisions, {n} positions"
    for t, v in values:
        assert t in at, f"value at action {t}, not a decision"
        out[at[t]] = v
    return out


def build(patterns) -> dict[str, np.ndarray]:
    fit = json.loads(_FIT.read_text())
    xs, ys, movers, logits, games, val, seen, search = [], [], [], [], [], [], [], []
    fit_logs = set(fit["logs"])
    files = set()
    for g, (path, rec) in enumerate(_games(patterns)):
        files.add(path)
        raw, mover, fit_logit, winner = kahuna_rs.encode_game(
            rec["actions"], fit["coef"], fit["intercept"]
        )
        logged = -1 if rec["winner"] is None else rec["winner"]
        if winner != logged:
            raise ValueError(f"{path}: replayed winner {winner}, logged {logged}")
        mover = np.frombuffer(mover, dtype=np.uint8).astype(np.int8)  # Vec<u8> arrives as bytes
        x = np.frombuffer(raw, dtype="<f4").reshape(len(mover), kahuna_rs.NUM_INPUTS)
        x16 = x.astype(np.float16)
        assert np.array_equal(x16.astype(np.float32), x), "inputs not exact in float16"
        y = (
            np.full(len(mover), 0.5, dtype=np.float32)
            if winner < 0
            else (mover == winner).astype(np.float32)
        )
        # The fitted logit is player 0's; turn it to the mover's.
        z = np.asarray(fit_logit, dtype=np.float32) * np.where(mover == 0, 1, -1)
        xs.append(x16)
        ys.append(y)
        movers.append(mover)
        logits.append(z)
        games.append(np.full(len(mover), g, dtype=np.int32))
        is_val = zlib.crc32(np.asarray(rec["actions"], dtype=np.int16).tobytes()) % 4 == 0
        val.append(np.full(len(mover), is_val))
        seen.append(np.full(len(mover), Path(path).name in fit_logs))
        search.append(search_values(rec, len(mover)))
    print(f"{len(files)} files, {len(xs)} games, {sum(map(len, ys))} positions")
    return {
        "x": np.concatenate(xs),
        "y": np.concatenate(ys),
        "mover": np.concatenate(movers),
        "fit_logit": np.concatenate(logits),
        "game": np.concatenate(games),
        "val": np.concatenate(val),
        # From a log `value_weights.json` was fitted on: in-sample for the linear leaf.
        "fit_seen": np.concatenate(seen),
        "search": np.concatenate(search),
    }


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument(
        "globs", nargs="*", default=list(DEFAULT_GLOBS), help="JSONL game logs; llm-* is skipped"
    )
    ap.add_argument("-o", "--out", default="lab/selfplay/nn-data.npz")
    args = ap.parse_args()
    data = build(args.globs)
    np.savez(args.out, **data)
    print(
        f"wrote {args.out}: validation {data['val'].mean():.3f} of positions, "
        f"search values on {np.isfinite(data['search']).mean():.3f}"
    )


if __name__ == "__main__":
    main()
