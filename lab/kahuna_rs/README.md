# kahuna_rs

A Rust port of the Kahuna engine (`meeple/games/kahuna/engine.py`), the two
leaf evaluators (`heuristic.py`'s `evaluate` and `lab/value.py`'s fitted
logit), the hidden-card sampler and the single-tree ISMCTS, built as a Python
extension. The sampler and the search were ported from Python originals
(`meeple/games/kahuna/determinize.py` and `lab/ismcts.py`) that have since
been removed, so this crate is their only implementation. `lab/rs_agent.py`
wraps it as `RSAgent`; `lab/tournament.py` takes it as
`rs[:key=value,...]`, for example `rs:iterations=2000,leaf=fit`.

Python passes the full action history (player actions and chance outcomes)
and Rust replays it with its own engine, so nothing else crosses the
boundary. The fitted weights come from `lab/value_weights.json` when the
agent is made, so a refit needs no rebuild. Searches release the GIL.

The search followed the Python one step for step with its own random stream
(xoshiro256++), so a seed did not reproduce Python's moves; the results
below compared the two by distribution and strength.

`mo=1` (for example `rs:iterations=20000,c=2.0,mo=1`) switches to
multiple-observer ISMCTS (Cowling, Powley and Whitehouse 2012): one tree
per player, each keyed by that player's observations, so the opponent
neither sees the root player's blind draws nor ignores its own. Each
iteration walks both trees over one world sampled for the root player; the
player to move selects in its own tree and the other tree follows, and the
root player's tree makes the decision. Every world still holds the root
player's real hand. Without `mo` the search is unchanged, move for move.

`cheat=1` (for example `rs:iterations=20000,c=2.0,cheat=1`), a diagnostic,
starts every iteration from the true state, both hands included, in one tree
whose keys hide nothing; it cannot be combined with `mo`.

`leaf=nn` (for example `rs:iterations=20000,c=2.0,leaf=nn`, optionally with
`nn=<path>`) scores rollout leaves with a small MLP instead of the fitted
logit: `src/nn.rs` encodes the full state from the mover's view (bridge
owners, per-island counts and control, both hands, the face-up row, pile and
discard sizes, scoring round, scores, turn phase and seat) and runs a plain
f32 forward pass. `lab/rs_agent.py` loads `lab/nn/leaf.bin` unless `nn`
names another file. `lab/nn_data.py` builds the dataset from log globs with
`encode_game` and `lab/nn_train.py` trains the net with PyTorch, prints
validation log-loss and accuracy against a constant and the linear leaf, and
checks the Rust forward pass against the model. With `rollout_plies=0` the
net scores each newly expanded node directly.

## Build

Needs rustup's toolchain in `~/.cargo/bin`; maturin runs through uvx. From
this directory, build the wheel for this machine:

```bash
export PATH=$HOME/.cargo/bin:$PATH
uvx maturin build --release -o wheels
```

On macOS, append `-- -C link-arg=-Wl,-fixup_chains`: chained fixups work
around the Xcode linker (ld-27106) leaving the string table misaligned, which
dyld rejects on import.

For a machine without a Rust toolchain, cross-compile its wheel with zig and
its Rust target triple, for example Linux x86_64:

```bash
rustup target add x86_64-unknown-linux-gnu
uvx --with ziglang maturin build --release --zig --target x86_64-unknown-linux-gnu -o wheels
```

`python3 -m lab.builds prepare COMMIT` builds an older commit's wheels the
same way (`lab/NOTES.md`, Running): one for this machine, and one more for
each `--target TRIPLE`.

Cargo's own settings, such as `RUSTFLAGS` or a `[target.<triple>]` table in
`~/.cargo/config.toml`, apply to these builds. A Linux x86_64 wheel runs on
any x86_64 CPU by default. If the CPU that will run it supports x86-64-v3
(AVX2, FMA, BMI2 and others), export this before building; in one test,
search then took 16% less time per decision. With glibc 2.33 or later,
`/lib64/ld-linux-x86-64.so.2 --help` lists `x86-64-v3 (supported, searched)`
on such a CPU.

```bash
export CARGO_TARGET_X86_64_UNKNOWN_LINUX_GNU_RUSTFLAGS="-C target-cpu=x86-64-v3"
```

That wheel crashes with an illegal-instruction error on a CPU without
x86-64-v3.

The wheels (abi3, Python 3.9 and later) land in the gitignored `wheels/`.
Every build reuses their file names, and uv caches an install by file name,
so add `--reinstall-package kahuna-rs` to the first `uv run` after a rebuild.

## Run

From the repository root:

```bash
MAC=lab/kahuna_rs/wheels/kahuna_rs-0.1.0-cp39-abi3-macosx_11_0_arm64.whl
uv run --no-project --python 3.14 --with $MAC \
    python -m lab.tournament rs:iterations=2000 greedy --games 100 --workers 6

LINUX=lab/kahuna_rs/wheels/kahuna_rs-0.1.0-cp39-abi3-manylinux2014_x86_64.manylinux_2_17_x86_64.whl
offload run --sync lab/kahuna_rs/wheels -- uv run --no-project --python 3.14 --with $LINUX \
    python -m lab.tournament rs:iterations=2000 rs:iterations=500 --games 100 --workers 12
```

## Checks

```bash
uv run --no-project --python 3.14 --with $MAC python -m unittest lab.test_kahuna_rs
uv run --no-project --python 3.14 --with $MAC python -m lab.check_kahuna_rs engine
uv run --no-project --python 3.14 --with $MAC python -m lab.check_kahuna_rs determinize
```

`cargo test` runs the Rust unit tests, including a check that each `mo`
tree masks the other player's blind draws and face-down discards.
`lab/test_kahuna_rs.py` skips without the wheel. `lab/check_kahuna_rs.py`
reads the game logs in `lab/selfplay/`.

## Results (2026-12-11)

On the Mac (Apple silicon, shared with other jobs):

- Engine: all 1,517 games in `lab/selfplay/p2-*.jsonl` and `scale-*.jsonl`
  agree in all 276,071 states: player to move, pending deals, legal actions
  in order, bridges, hands, pile, face-up row, discards, scores, the
  end-of-game counters, winner, `evaluate` for both players and the fitted
  logit (floats within 1e-9).
- Determinizer: 300 positions, both viewers: every Rust-sampled world
  replays in the Python engine with the viewer's information-state key
  unchanged. Both samplers draw from the exact posterior (forward filtering
  once per search root, backward sampling per world). Rerun on 2026-12-12
  after the port: on 6 positions where the opponent's hand is uncertain, the
  mean count per island over 2,000 worlds from each sampler differs by at
  most 2.42 standard errors (72 comparisons).
- Strength: `rs:iterations=500` scored 0.500 against
  `ismcts:iterations=500` over 200 games (100-100, 95% CI 0.431-0.569).
- Speed, one search at a time on the same 20 positions, runs alternated:

  | iterations | Python | Rust | ratio |
  |---|---|---|---|
  | 1,000 | 6,371/s | 599,838/s | 94 |
  | 2,000 | 6,249/s | 616,158/s | 99 |

On the server, `rs:iterations=2000` took 0.013 s per decision with 4 games
in parallel.
