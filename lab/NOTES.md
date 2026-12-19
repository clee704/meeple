# Kahuna lab

Lean standalone lab on top of `meeple`'s Kahuna engine. Branch `kahuna-lab`
(= `phase4-heuristic` + merge of `origin/phase4-determinizers`). Outside the
lab, it speeds up Kahuna state copies and bridge counting
(`meeple/games/kahuna/engine.py`) and lets a match store offer a choice of
AI opponents in the lobby (`meeple/web/`, `frontend/`). Lab code uses the
standard library plus the Rust extension (`rs:` agents), numpy (leaf fits, Elo, net
data), torch (training and playing neural policies) and the web app's dependencies (`lab.play`).
The Python ISMCTS (`lab/ismcts.py`) and the Python hidden-card sampler
(`meeple/games/kahuna/determinize.py`) were removed in favor of the Rust
port, so older tables that list `ismcts` describe that removed agent.

## Running

All commands from the repo root, with any Python 3.11+ (developed on
`/opt/homebrew/bin/python3` 3.14, no torch). `lab/_env.py` puts the repo root
on `sys.path` and stubs `torch` if it is missing. `rs:` specs need the
kahuna_rs wheel (`lab/kahuna_rs/README.md`): run them with
`uv run --no-project --python 3.14 --with <wheel> python` in place of
`python3`. Tests that need the wheel skip without it.

    python3 -m unittest discover -s lab -t .            # tests
    python3 -m lab.tournament greedy random --games 100
    python3 -m lab.tournament rs:iterations=100000,seconds=0.25 greedy --games 40
    python3 -m lab.tournament rs:iterations=1000 rs:iterations=200 --workers 10
    python3 -m lab.tournament rs rs --games 10 --log lab/selfplay/x.jsonl
    python3 -m lab.tactics lab/selfplay/*.jsonl --positions 30 --out lab/selfplay/report.md

To play [Mako v1](MOVE_TRAINING.md) in the browser, build the
[native wheel](kahuna_rs/README.md#build) and set `WHEEL` to its path.
Build the frontend once with `(cd frontend && npm ci && npm run build)`.
Start the lab app from the repo root and select **mako-v1** in the Kahuna
lobby. To make it the only opponent, append `--agent mako-v1`.

    uv run --with "$WHEEL" python -m lab.play

The [default list](play.py) still starts with the 20,000-iteration NN4
search. Installations without PyTorch or a recent wheel omit Mako.
Repeated `--agent` options set a custom list, first as default. The lobby
and match screen show each named opponent's Elo at startup.

To pit the LLM player against the search:

    python3 -m lab.tournament llm:model=sonnet,log=lab/selfplay/x-moves.jsonl greedy --games 4

After rebuilding a wheel, add `--reinstall-package kahuna-rs` to `uv run`
once; uv otherwise may reuse the cached build of the same file name.

Versions have names (`lab/versions.py`), such as `nn2-search-20k-c2` for
`rs:iterations=20000,c=2.0,leaf=nn,nn=lab/nn/leaf-v2-search.bin`; anything
that takes an agent spec also takes a name. `python3 -m lab.versions NAME`
prints the spec, the first commit that runs it and the steps to run it from
that commit. Seats that sample worlds exactly (from `EXACT_COMMIT` in
`lab/versions.py` on; the result row's `a_exact`/`b_exact`, from the
loaded wheel's `SAMPLER`) have names ending in `-exact`, e.g.
`nn2-search-20k-c2-exact`; a sampling name without it means the old
sampler and runs only at commits before 0af4e09. `lab.tournament` runs
in-process `rs:` seats only on a wheel that reports this code's `SAMPLER`
(wheels from 0af4e09 up to 4138cbb sample exactly without reporting it) and
rejects a name whose sampler the seat lacks, so two names play each other in
one checkout only when both are on the same side of the change (`cheat`
names fit either); builds of older commits (below) play across it. Rate
every named version in `lab/results/` (Bradley-Terry, greedy fixed at 1000;
see "Elo" under Results):

    uv run --no-project --python 3.14 --with numpy python -m lab.elo

On the Linux server (stdlib only, so no project environment is built; `rs:`
agents need the Linux wheel, synced because `wheels/` is gitignored):

    offload run --name kahuna-x --sync lab/kahuna_rs/wheels -- \
      uv run --no-project --python 3.14 \
      --with lab/kahuna_rs/wheels/kahuna_rs-0.1.0-cp39-abi3-manylinux2014_x86_64.manylinux_2_17_x86_64.whl \
      python -m lab.tournament A B --games 200 --workers 12 --seed N \
      --log lab/selfplay/NAME.jsonl

To play a version from an older commit C against today's code (e.g. the old
sampler against the exact one), build C once into the gitignored
`lab/builds/C/` (its tree, its wheel for this machine, and one wheel per other
`--target`) and append `@C` to a name or spec. That side runs from C's sources
and wheel in a subprocess and is named by the sampler of C's wheel: `-exact`
if it reports this code's `SAMPLER`, the old sampler's name if it reports no
marker. So `nn4-search-20k-c2-mast0.25-nst4@dc12b4f` is rated as
`nn4-search-20k-c2-mast0.25-nst4`. A spec gets a name only if it is that
name's canonical spec (`python -m lab.versions NAME` prints it), since C's
build fills in omitted settings with C's defaults and files: so
`rs:iterations=200@C` plays unrated. `prepare` refuses commits that contain
0af4e09 but not fad95a6, whose wheels sample exactly without reporting
`SAMPLER`, and fails when the wheel it built for this machine does not import,
as 3b8cd13's macOS wheel does not. A build stops at the first action C's
engine rejects. Build seats play only in `lab.tournament`. To play a build on
the Linux server, prepare it with `--target x86_64-unknown-linux-gnu` and add
`--sync lab/builds`.

    python3 -m lab.builds prepare dc12b4f
    uv run --no-project --python 3.14 --reinstall-package kahuna-rs \
      --with lab/kahuna_rs/wheels/kahuna_rs-0.1.0-cp39-abi3-macosx_11_0_arm64.whl \
      python -m lab.tournament nn4-search-20k-c2-mast0.25-nst4@dc12b4f \
      nn4-search-20k-c2-mast0.25-nst4-exact --games 4 --log lab/selfplay/x.jsonl

`--log` appends one JSON line per game (every action including chance
outcomes, plus root visits and mean value per legal action at each searched
decision); `lab/selfplay/` is gitignored because the games replay exactly
from the seeds with iteration budgets, at the commit in the result line's
`commit` field when it has one. The sampler fix at 3858b25 changed the
random stream of `rs:` agents, so `rs:` games from before it replay only at
an older commit. f47d1b6 made the evaluator score a terminal tiebreak win
as a win, which changes greedy's last moves, so greedy games from before it
also replay only at an older commit. `lab.tactics` replays the logs and writes the Markdown
report used for `lab/TACTICS.md`.

Agent specs: `random`, `greedy` (`HeuristicAgent(evaluate)`), or
`rs:key=value,...` for the Rust search with any `RSAgent` constructor
argument (`iterations`, `seconds`, `c`, `rollout`=`random`|`trunc`,
`rollout_plies`, `eval_scale`, `margin_weight`, `resample_every`, `mast_eps`,
`leaf`, `mo`, `cheat`, `mast_island`, `nst`, `nn`; `lab/rs_agent.py`). Spec strings
mean the defaults at the time of the run, so older result lines that omit a
parameter used older defaults. Each run appends a JSON line to
`lab/results/<date>.jsonl` (`score` = (wins + draws/2)/games; `ci95` is a
Wilson interval on that; `*_sec_per_call` averages over every call,
including forced single-action calls).

## Design

- SO-ISMCTS, first in Python (`lab/ismcts.py`, since removed) and now in
  the Rust port (`lab/kahuna_rs/src/search.rs`). Each iteration samples a
  world with `lab/kahuna_rs/src/determinize.rs` and walks one shared tree.
  Edges are keyed by `_LogNode.observed(root_player)`: for player actions the
  key is computed without applying the action (same masking code); for chance
  it is read from the new log entry. Opponent face-down discards collapse to
  one `p:discard` child (the real discard is drawn uniformly among the
  determinization's legal discards); opponent blind draws collapse to
  `chance:handN`.
- Decision nodes: UCB1 with availability counts; unexpanded keys first, one
  expansion per iteration. Chance nodes: sample uniformly from the
  determinized pile (equals `chance_outcomes()`).
- Each edge stores reward from the perspective of the player who chose it,
  so multi-action turns (place, place, draw, ...) back up correctly without
  alternating signs.
- Reward: `winner()` -> +1/-1/0 (premature ends included), optional
  `margin_weight * tanh(score diff / 3)`.
- Rollouts: `random` to terminal, or `trunc` = up to `rollout_plies` random
  decision plies, stopping at the next scoring, then
  `tanh(evaluate(s, 0) / eval_scale)`.
- Final move: most-visited root child; forced moves skip search.
- Cost per iteration in Python (midgame, M-series core): determinization ~1.4 ms,
  full random rollout ~1.5 ms, 20-ply truncated ~0.5 ms.

## Results

Raw lines in `lab/results/`. 40 games per row unless noted, seats alternated,
seed 0, 10 workers on a 10-core Mac (per-call times are under full load).
`trunc` = 20-ply truncated rollout; `re=k` = `resample_every=k`.

| A | B | A W-L-D | A score (95% CI) | A s/call |
|---|---|---|---|---|
| greedy | random (100 games) | 100-0-0 | 1.00 (0.96-1.00) | 0.0002 |
| ismcts 50 it, trunc | greedy | 26-14-0 | 0.65 (0.50-0.78) | 0.17 |
| ismcts 200 it, random rollout | greedy | 37-3-0 | 0.93 (0.80-0.97) | 0.99 |
| ismcts 200 it, trunc | greedy | 39-1-0 | 0.98 (0.87-1.00) | 0.65 |
| 0.25 s, trunc | 0.25 s, random rollout | 33-7-0 | 0.83 (0.68-0.91) | 0.25 |
| 0.25 s, trunc, re=4 | 0.25 s, trunc, re=1 | 29-11-0 | 0.73 (0.57-0.84) | 0.25 |
| 0.25 s, trunc, re=4, rollout_plies=0 (pure leaf eval) | 0.25 s, trunc, re=4 | 0-40-0 | 0.00 (0.00-0.09) | 0.25 |
| 0.25 s, trunc, re=16 | 0.25 s, trunc, re=4 | 27-13-0 | 0.68 (0.52-0.80) | 0.25 |
| ismcts 1000 it, trunc, re=4 | ismcts 200 it, trunc, re=4 | 35-5-0 | 0.88 (0.74-0.95) | 1.35 |
| 0.25 s, re=16, rollout_plies=40 | 0.25 s, re=16 (20 plies) | 15-25-0 | 0.38 (0.24-0.53) | 0.25 |
| 0.25 s, re=64 | 0.25 s, re=16 | 21-19-0 | 0.53 (0.38-0.67) | 0.25 |
| 0.25 s, re=16, c=1.2 | 0.25 s, re=16, c=0.7 | 11-29-0 | 0.28 (0.16-0.43) | 0.25 |
| 0.25 s, re=16, c=0.4 | 0.25 s, re=16, c=0.7 | 25-15-0 | 0.63 (0.47-0.76) | 0.25 |
| 0.25 s, re=16, c=0.4, eval_scale=3 | same, eval_scale=10 | 9-31-0 | 0.23 (0.12-0.38) | 0.25 |
| 0.25 s, re=16, c=0.4, rollout_plies=10 | same, 20 plies | 23-17-0 | 0.58 (0.42-0.72) | 0.25 |
| **tuned**: 0.25 s, re=16, c=0.4 | greedy | 40-0-0 | 1.00 (0.91-1.00) | 0.25 |
| **tuned** | initial: 0.25 s, trunc, re=1, c=0.7 | 35-5-0 | 0.88 (0.74-0.95) | 0.25 |

Findings:

- Greedy is a weak yardstick: 200 iterations already win 93-98%. Use
  ISMCTS-vs-ISMCTS at equal wall time from here on.
- Truncated 20-ply rollouts + heuristic beat full random rollouts at equal
  time (33-7). Pure leaf evaluation (0 plies) loses every game, and a sharper
  squash (`eval_scale=3`) is worse, so `evaluate` alone misjudges positions;
  ~10-20 random plies of lookahead are what make it usable.
- Determinizing is as expensive as a rollout; reusing each determinization
  for 16 iterations wins at 0.25 s (64 ties 16). This may not hold at larger
  budgets, where more distinct worlds matter more. Re-check in phase 2.
- Less exploration helps (c 0.4 > 0.7 > 1.2).
- Strength scales with budget (1000 it beats 200 it 35-5), so phase 2's
  extra compute should pay off.
- No draws occurred; seat balance is roughly even.
- Single-comparison rows at n=40 have wide intervals; rows near 0.55-0.65
  (c=0.4, plies=10, re=64) are not significant.

### Phase 2: MAST rollouts

MAST keeps, per search, the average reward of each (player, action id) over
the iterations that played it; with `mast_eps=e` a rollout ply takes the best
legal action by that table with probability 1 - e and a random one otherwise
(untried actions count as 1.0). 200 games per row, 0.25 s/decision, 10 workers
on the Mac, all with `re=16, c=0.4`.

| A | B | A W-L-D | A score (95% CI) |
|---|---|---|---|
| MAST e=0.5, 20 plies | no MAST, 20 plies | 131-68-1 | 0.66 (0.59-0.72) |
| MAST e=0.2, 20 plies | MAST e=0.5, 20 plies | 98-102-0 | 0.49 (0.42-0.56) |
| MAST e=0.5, 40 plies | MAST e=0.5, 20 plies | 61-139-0 | 0.31 (0.25-0.37) |
| MAST e=0.5, 10 plies | MAST e=0.5, 20 plies | 133-66-1 | 0.67 (0.60-0.73) |
| MAST e=0.5, 5 plies | MAST e=0.5, 10 plies | 63-136-1 | 0.32 (0.26-0.39) |
| 500 it, MAST e=0.5, 10 plies | 500 it, MAST e=0.5, 20 plies | 118-82-0 | 0.59 (0.52-0.66) |
| 2,000 it, MAST, 20 plies, c=0.25 (server) | same, c=0.4 | 64-135-1 | 0.32 (0.26-0.39) |
| MAST e=0.5, 10 plies, c=0.7 | same, c=0.4 | 101-98-1 | 0.51 (0.44-0.58) |
| 2,000 it, MAST e=0.5, 10 plies, c=0.7 (server) | same, c=0.4 | 119-80-1 | 0.60 (0.53-0.66) |
| 2,000 it, MAST e=0.5, 10 plies, c=1.0 (server) | same, c=0.7 | 112-88-0 | 0.56 (0.49-0.63) |
| same, 400 more games, seed 41 (server) | same, c=0.7 | 222-178-0 | 0.56 (0.51-0.60) |
| both c=1.0 rows, 600 games | same, c=0.7 | 334-266-0 | 0.56 (0.52-0.60) |

Findings:

- MAST is the largest single gain so far; its rate (0.2 vs 0.5) does not
  matter.
- With MAST, 10 rollout plies is the clear optimum at equal time (5 and 20
  both lose about 1:2 to it). It also wins at equal iterations (500 it row,
  0.33 vs 0.45 s/call), so shorter rollouts give better values per iteration
  as well as more iterations.
- Lower exploration stops helping at 2,000 iterations: c=0.25 loses to 0.4
  about 1:2 (2.4 s/call on the server, 80 min for 200 games with 12 workers).
  Higher exploration helps there: c=0.7 beats 0.4 (0.60), and the two tie at
  0.25 s. c=1.0 beats 0.7 at 2,000 iterations: 334-266 over 600 games
  (0.56, two-sided p = 0.006).
- The first player (seat 0) wins about 58% of games: 578 of the 1,000 games
  above, consistent across rows (109-120 per 200).

`RSAgent` keeps the tuned defaults of `ISMCTSAgent` (`rollout="trunc"`,
`rollout_plies=10`, `mast_eps=0.5`, `resample_every=16`, `c=1.0`,
`eval_scale=10`, and `leaf="fit"` since phase 3). Rows before the 600-game
c result used c=0.7 by default.

### Phase 3: fitted leaf value

`lab/value_fit.py` replays the logged self-play games (1,423 games, 166,037
positions with no chance event pending) and fits a logistic model of player
0's win probability on 48 player-0-minus-player-1 features: score, island
control and threats (total, per island, and by scoring stage and pile size),
bridges, hand size and the side to move (`lab/value.py`). On a quarter of
the games held out by game, its log-loss is 0.410; the current leaf
tanh(evaluate / 10), read as a probability, scores 0.515, and evaluate at its
best scale (about 17) 0.477. `leaf=fit` uses the fitted p at truncated
rollout leaves as 2p - 1. A card in hand is worth about 0.55 log-odds, about
two thirds of a point of score (0.87); `evaluate` gives it a hundredth of a
point.

Local screening rows: 500 iterations, Mac, 6 workers.

| A | B | A W-L-D | A score (95% CI) |
|---|---|---|---|
| leaf=fit | leaf=heuristic | 45-15-0 | 0.75 (0.63-0.84) |
| leaf=fit, 0 plies | leaf=fit, 10 plies | 3-117-0 | 0.03 (0.01-0.07) |
| leaf=fit, 4 plies | leaf=fit, 10 plies | 46-74-0 | 0.38 (0.30-0.47) |
| leaf=fit, 20 plies | leaf=fit, 10 plies | 42-78-0 | 0.35 (0.27-0.44) |
| leaf=fit, c=0.7 | leaf=fit, c=1.0 | 67-53-0 | 0.56 (0.47-0.64) |
| leaf=fit, c=1.4 | leaf=fit, c=1.0 | 60-60-0 | 0.50 (0.41-0.59) |

Server rows: 2,000 iterations, 12 workers, both stopped early once the
answer was clear and the Rust search made the server's time better spent.

| A | B | A W-L-D | A score (95% CI) |
|---|---|---|---|
| leaf=fit | leaf=heuristic | 129-51-0 | 0.72 (0.65-0.78) |
| c=1.4, leaf=heuristic | c=1.0, leaf=heuristic | 61-63-0 | 0.49 (0.41-0.58) |

`leaf="fit"` is now the default. c stays at 1.0: 1.4 ties it both with the
fitted leaf locally and with the heuristic leaf on the server. Logs:
`lab/selfplay/p2-2k-fit-vs-heur.jsonl`, `lab/selfplay/p2-2k-c14-vs-c10.jsonl`.

### Rust search

`lab/kahuna_rs/` ports the engine, the determinizer, both leaf evaluators
and the single-tree search to Rust as a Python extension; `rs:` in
`lab/tournament.py` plays it (`lab/rs_agent.py`). Build, run and check
commands are in `lab/kahuna_rs/README.md`. It agrees with the Python engine
on all 276,071 states of 1,517 logged games, its sampled worlds are
consistent with the viewer's observations, and it plays the Python search
to a tie at equal iterations (100-100 at 500). It runs about 95 times
faster: about 600,000 iterations/s at 1,000-2,000 iterations and 490,000/s
at 100,000 on the Mac mini, against about 6,300/s for Python.

Round 3 self-play crashed twice with "no world consistent with the log
sampled in 20 attempts". The sampler picked the opponent's hidden draws
without looking ahead, so a pick that left a later play without its card
surfaced only when the search reached that play, and positions where the
plays force most hidden draws ran out of the step budget. At the worst
logged position 44% of attempts failed; at 20,000 iterations the search
resamples about 1,250 times per decision, so 20 failures in a row happened.
3858b25 keeps only draws that leave every later play coverable and adds one
long search before giving up. That position now fails 0% of attempts, and a
scan of every position in the 70,172 logged games finds failing attempts in
one game only, where the long search succeeds. The pruning removes only
branches that hold no consistent world. b69bc3d ports the same check and
long search to the Python sampler.

### Rust scaling and c

Rust search with the fitted leaf, 200 games per row, 12 workers on the Linux
server. Each decision takes about 0.005 s at 2,000 iterations, 0.055 s at
20,000 and 0.63 s at 200,000 there. Results are in
`lab/results/2026-12-11.jsonl` and logs in `lab/selfplay/rs-*.jsonl`.

| A | B | A W-L-D | A score (95% CI) |
|---|---|---|---|
| 500 | 125 | 170-30-0 | 0.85 (0.79-0.89) |
| 2k | 500 | 158-42-0 | 0.79 (0.73-0.84) |
| 20k | 2k | 93-107-0 | 0.47 (0.40-0.53) |
| 20k, leaf=heuristic | 2k, leaf=heuristic | 96-104-0 | 0.48 (0.41-0.55) |
| 200k | 20k | 97-102-1 | 0.49 (0.42-0.56) |
| 2k, c=2 | 2k, c=1 | 96-104-0 | 0.48 (0.41-0.55) |
| 20k, c=0.5 | 20k, c=1 | 86-113-1 | 0.43 (0.37-0.50) |
| 20k, c=2 | 20k, c=1 | 124-76-0 | 0.62 (0.55-0.68) |
| 20k, c=3 | 20k, c=2 | 105-95-0 | 0.53 (0.46-0.59) |
| 20k, c=2 | 2k, c=1 | 121-77-2 | 0.61 (0.54-0.68) |
| 20k, resample_every=1 | 20k, resample_every=16 | 100-99-1 | 0.50 (0.43-0.57) |
| 20k, 20 plies | 20k, 10 plies | 92-108-0 | 0.46 (0.39-0.53) |
| 200k, c=4 | 200k, c=2 | 120-79-1 | 0.60 (0.53-0.67) |
| 200k, c=8 | 200k, c=4 | 109-91-0 | 0.55 (0.48-0.61) |
| 200k, c=4 | 20k, c=2 | 77-123-0 | 0.39 (0.32-0.45) |
| 50k, c=3 | 20k, c=2 | 97-103-0 | 0.49 (0.42-0.55) |
| 20k, c=2 | 5k, c=1.5 | 117-82-1 | 0.59 (0.52-0.65) |

- At c=1, strength stops rising at about 2,000 iterations: 20,000 and
  200,000 tie the budget below them. The heuristic leaf shows the same
  plateau, so the fitted leaf does not cause it.
- The best c grows with the budget: about 1 at 2,000 iterations, 2 to 3 at
  20,000, and at least 4 at 200,000. At c=2, 20,000 iterations beats
  2,000 at c=1.
- 20,000 iterations at c=2 beats 5,000 at c=1.5 and ties 50,000 at c=3,
  and 200,000 iterations at c=4 loses to it, so more search past about
  20,000 iterations does not help and eventually hurts even with a retuned
  c. Separate trees per player (below) do not change this.
- Rollout length and resampling every iteration make no difference at
  20,000.
- Player 0, who moves first, wins 1,809 of the 3,000 games in which both
  sides search at least 2,000 iterations (0.60). At 125 to 500 iterations
  the seats are even.

### Separate trees (MO-ISMCTS)

`mo=1` keeps one tree per player, each keyed by what that player can see:
the mover selects in its own tree and the other tree follows the move as
that player observes it. Both trees use the same sampled worlds, which
always hold the root player's real hand. The 2,000-iteration row ran on
the Mac (log `lab/selfplay/rs-mo-2k-screen.jsonl`); the others are on the
server, 200 games each.

| A | B | A W-L-D | A score (95% CI) |
|---|---|---|---|
| 2k, mo | 2k | 107-93-0 | 0.535 (0.47-0.60) |
| 20k, c=2, mo | 20k, c=2 | 88-110-2 | 0.445 (0.38-0.51) |
| 200k, c=4, mo | 20k, c=2 | 87-113-0 | 0.435 (0.37-0.50) |

Separate trees do not help at 20,000 iterations, and 200,000 iterations
with them still lose to 20,000 with one tree (single tree: 0.39). So
strategy fusion in the opponent's nodes does not explain the plateau by
itself. The opponent's tree still learns only from worlds that hold the
root player's real hand, so hidden information may still be the cause.

### Cheat diagnostic

`cheat=1` searches the true state: both hands are visible and only future
draws are sampled. It runs on the server, 200 games per row, to show whether
hidden information causes the plateau.

| A | B | A W-L-D | A score (95% CI) |
|---|---|---|---|
| 20k, c=2, cheat | 20k, c=2 | 125-74-1 | 0.627 (0.56-0.69) |
| 20k, c=2, cheat | 2k, c=1, cheat | 121-79-0 | 0.605 (0.54-0.67) |
| 200k, c=4, cheat | 20k, c=2, cheat | 102-97-1 | 0.512 (0.44-0.58) |

- Seeing the opponent's hand is worth about as much as going from 2,000 to
  20,000 iterations.
- With both hands visible, 20,000 iterations beat 2,000 by the same margin
  as without (0.61), and 200,000 still only tie 20,000. Hidden information
  explains why 200,000 iterations lose (0.39 without cheating) but not why
  they fail to gain. The evaluation (leaf, rollouts, MAST) or the chance
  branching that keeps the tree shallow limits strength past 20,000.

### Value net leaf

`leaf=nn` scores the end of each rollout with a small MLP (`lab/nn_data.py`,
`lab/nn_train.py`, Rust forward pass in `lab/kahuna_rs/src/nn.rs`). Its 183
inputs are the raw state from the mover's view (bridge owners, control, both
hands, face-up row, round and points); the target is the final result for
the player to move. Training data: every state with a player to move in the
`rs-*`, `p2-*` and `scale-*` logs plus 30,000 self-play games at 2,000
iterations, c=1, and 5,000 at 20,000, c=2 (`lab/selfplay/nn-*-selfplay.jsonl`),
4.59 million positions from 41,330 games, a quarter of the games held out.

| Leaf | Validation log-loss | Accuracy |
|---|---|---|
| constant | 0.693 | 0.504 |
| linear (`value.py`) | 0.440 | 0.771 |
| net 64x64 (dropout 0.6) | 0.424 | 0.782 |
| net 128x128 (dropout 0.1, lr 1e-3) | 0.422 | 0.782 |

`lab/nn/leaf.bin` is the 128x128 net (`leaf-v1-128.bin`); `leaf-v0.bin` is
the first 64x64 net, trained on the logs alone (0.426 on its own split, no
better than the linear leaf). Games, 200 each; the 2,000-iteration rows ran
on the Mac, the rest on the server:

| A | B | A W-L-D | A score (95% CI) | s/decision A, B |
|---|---|---|---|---|
| 2k, net v0 | 2k | 108-92-0 | 0.54 (0.47-0.61) | 0.007, 0.005 |
| 2k, net v0, no rollout | 2k | 9-191-0 | 0.045 (0.02-0.08) | 0.004, 0.005 |
| 2k, linear, no rollout | 2k | 13-186-1 | 0.068 (0.04-0.11) | 0.002, 0.005 |
| 20k, c=2, net 64 | 20k, c=2 | 106-94-0 | 0.53 (0.46-0.60) | 0.087, 0.058 |
| 20k, c=2, net 128 | 20k, c=2 | 124-76-0 | 0.62 (0.55-0.68) | 0.110, 0.058 |
| 20k, c=2, net 128 (seed 121) | 20k, c=2 | 122-78-0 | 0.61 (0.54-0.68) | 0.109, 0.058 |
| 200k, c=4, net 128 | 20k, c=2, net 128 | 109-90-1 | 0.55 (0.48-0.62) | 1.21, 0.11 |
| 20k, c=3, net 128 | 20k, c=2, net 128 | 103-95-2 | 0.52 (0.45-0.59) | 0.114, 0.113 |
| 20k, c=1.5, net 128 | 20k, c=2, net 128 | 100-99-1 | 0.50 (0.43-0.57) | n/a |
| 20k, c=2, net 256 | 20k, c=2, net 128 | 105-95-0 | 0.53 (0.46-0.59) | 0.174, 0.114 |

- The 128x128 net beats the linear leaf at equal iterations, 246-154 over
  400 games (0.615). It doubles the time per decision, but more time does
  not help the linear leaf past 20,000 iterations, so the gain comes from
  the evaluation.
- With the net, 200,000 iterations no longer lose to 20,000 (0.39 with the
  linear leaf) but gain little.
- Without rollouts both leaves lose almost every game: a win predictor at
  78% accuracy misses short-term tactics that 10 random plies still find.
- The 64x64 and 128x128 nets differ by 0.001 in log-loss but play
  differently, so validation log-loss is a weak guide to strength; test in
  games.
- c between 1.5 and 3 makes no difference with the net; c=2 stays.
- A 256x256 net (0.423 log-loss, best at epoch 2; `leaf-v1-256.bin`) is no
  better than 128x128 in games and costs 1.5 times as much per decision.

Round 2 added self-play by the v1 net agent, logged with search values (the
chosen action's win rate): 3,000 games at 20,000 iterations, c=2, and 20,000
at 2,000, c=1 (`lab/selfplay/nn-v1-*-selfplay.jsonl`). That made 7.10
million positions from 64,330 games, 35% with a search value
(`lab/selfplay/nn-data-v2.npz`). Three 128x128 nets were trained on the same
data, differing only in the label where a search value exists (`--target`):

| v2 label | Validation log-loss | A W-L-D vs v1, 20k, c=2 | A score (95% CI) |
|---|---|---|---|
| final result | 0.4201 | 214-185-1 (400 games) | 0.536 (0.49-0.59) |
| mean of result and search value | 0.4194 | 441-358-1 (800) | 0.552 (0.52-0.59) |
| search value | 0.4202 | 449-349-2 (800) | 0.562 (0.53-0.60) |

- The search values predict the final result better than any net: log-loss
  0.406 and accuracy 0.792 at 20,000 iterations, 0.413 and 0.784 at 2,000,
  against about 0.43 for the nets on the same positions.
- All three v2 nets beat v1, by similar margins; log-loss again does not
  separate them. `lab/nn/leaf.bin` is now the search-value net
  (`leaf-v2-search.bin`).
- The first player wins about 60% of self-play games: 1,843 of 3,000 at
  20,000 iterations (61%), 11,883 of 20,000 at 2,000 (59%).

Round 3 repeated the loop with the v2 search-value agent: 3,054 self-play
games at 20,000 iterations, c=2, and 20,480 at 2,000, c=1
(`lab/selfplay/nn-v2-*-selfplay*.jsonl`; the first runs stopped at the
sampler crash, and the `-b` runs topped them up after the fix). The v3
dataset adds them to the v2 one: 9.68 million positions from 87,864 games,
52% with a search value (`lab/selfplay/nn-data-v3.npz`). The v3 net (same
128x128 settings, `--target search`, validation log-loss 0.4207 on the new
split) beats v2 446-353-1 over 800 games at 20,000 iterations, c=2: 0.558
(0.52-0.59), the same gain as round 2.

Round 4 did the same with v3: 3,000 games at 20,000 iterations and 20,000
at 2,000 (`lab/selfplay/nn-v3-*-selfplay.jsonl`), making the v4 dataset 12.2
million positions from 110,864 games, 62% with a search value. v4 (log-loss
0.4199 on its split) beats v3 827-766-7 over 1,600 games: 0.519
(0.495-0.543), about +13 Elo. The loop is levelling off at this net size:
round by round the gain went 0.562, 0.558, 0.519. `lab/nn/leaf.bin` is now
v4 (`leaf-v4-search.bin`, `nn4-search`), which costs the same per move.

A 256x256 net trained on the same v4 data and labels (`leaf-v4-search-256.bin`,
`nn4-search-256`; log-loss 0.4204, 0.4294 on positions with a search value
against 0.4296 for v4) loses to v4 386-413-1 over 800 games: 0.483
(0.449-0.518), at 1.45 times the time per move. Width did not help on 4.6
million positions or on 12.2 million.

Rollout length and MAST epsilon (the chance of a uniform random rollout
move instead of the MAST choice) had not been tuned since the Python search.
With v4 at 20,000 iterations, c=2, on the server:

| A | B | A W-L-D | A score (95% CI) | s/decision A, B |
|---|---|---|---|---|
| 5 plies | 10 plies | 186-213-1 | 0.466 (0.418-0.515) | 0.098, 0.113 |
| 20 plies | 10 plies | 179-220-1 | 0.449 (0.401-0.498) | 0.136, 0.112 |
| MAST eps 0.75 | eps 0.5 | 158-242-0 | 0.395 (0.348-0.444) | 0.110, 0.112 |
| MAST eps 0.25 | eps 0.5 | 417-380-3 (800 games) | 0.523 (0.488-0.558) | 0.115, 0.114 |
| MAST eps 0.1 | eps 0.25 | 198-201-1 | 0.496 (0.448-0.545) | 0.115, 0.115 |

- 10 plies stays.
- More random rollouts lose clearly; less random ones gain at most a little
  (eps 0.25 is about +16 Elo over 0.5, not significant, and 0.1 ties
  0.25). The defaults stay at 0.5 so that existing names keep their
  meaning; `nn4-search-20k-c2-mast0.25` is the best point estimate.
- The eps 0.75 loss shows that rollout quality matters, so a better rollout
  policy (contextual MAST, a learned policy) is the next lever.

a0e7e6d added two rollout-policy options, both off by default:
`mast_island=1` (name suffix `-island`) keys a face-up draw by the island
of the card in the slot instead of the slot, and `nst=N` (`-nstN`) adds
N-gram selection (Tak, Winands and Bjornsson 2012): MAST also keeps
statistics for (previous rollout move, move) pairs and, once a pair has N
samples, averages its mean with the move's own. Same settings as above:

| A | B | A W-L-D | A score (95% CI) |
|---|---|---|---|
| island keys | slot keys | 203-197-0 | 0.507 (0.459-0.556) |
| NST 4 | off | 426-373-1 (800 games) | 0.533 (0.498-0.567) |
| MAST eps 0.25, NST 4 | eps 0.5, off | 428-370-2 (800 games) | 0.536 (0.502-0.571) |
| MAST eps 0.25, NST 2 | eps 0.25, NST 4 | 197-203-0 | 0.492 (0.444-0.541) |
| MAST eps 0.25, NST 8 | eps 0.25, NST 4 | 188-210-2 | 0.472 (0.424-0.521) |

- Island keys make no difference. NST gains about +23 Elo at 3% more time
  per move; with MAST eps 0.25 the gain is about +25 Elo and significant.
  The two gains do not add up.
- `nn4-search-20k-c2-mast0.25-nst4` (Elo 2656) ties
  `nn4-search-20k-c2-nst4` (2661) as the strongest agent in that round; the two have not
  played each other. Its `-exact` twin is the play page's default opponent.

### Elo

`lab.elo` fits one Bradley-Terry rating per named version to every result
line, with one virtual draw per pair, greedy fixed at 1000, and a 95%
interval from the Fisher information. Versions that only beat greedy 400-0
were linked by a ladder of closer matches on 2026-12-12: fit-125 beat fit-30
0.948, fit-500 beat fit-125 0.865 and fit-2k beat fit-500 0.74, which cut
the intervals above greedy from about ±350 to about ±100. Most of that
interval is the ladder's and is shared by every version above it, so
differences between nearby versions are tighter: v2 over v1 (+45) rests on
800 direct games at 0.562. Selected ratings:

| Version | Elo | ±95% |
|---|---:|---:|
| mako-v1 | 2833 | 107 |
| nn4-search-20k-c2-mo-ov0.25-mast0.25-nst4-exact | 2676 | 105 |
| nn4-search-20k-c2-mast0.25-nst4 | 2656 | 103 |
| nn4-search-20k-c2-mast0.25 | 2654 | 107 |
| nn4-search-20k-c2-mast0.25-nst4-exact | 2648 | 105 |
| nn4-search-20k-c2 | 2638 | 104 |
| nn3-search-20k-c2 | 2628 | 104 |
| nn4-search-256-20k-c2 | 2626 | 107 |
| nn2-search-20k-c2 | 2594 | 103 |
| nn1-20k-c2 | 2551 | 104 |
| fit-20k-c2 | 2457 | 103 |
| fit-2k-c1 | 2371 | 99 |
| fit-500-c1 | 2175 | 93 |
| heur-2k-c1 | 2170 | 106 |
| fit-125-c1 | 1861 | 85 |
| fit-30-c1 | 1342 | 50 |
| greedy | 1000 | 0 |

Most ratings rest on chains of single matches, and a chain fits any results
exactly. To test the chain, `nn4-search-20k-c2-mast0.25-nst4` played four
agents it had not met on 2026-12-12, 400 games each, with seeds 70 to 73.
The expected score comes from the ratings before these games:

| Opponent | Expected | Score |
|---|---:|---:|
| nn2-search-20k-c2 | 0.612 | 0.546 |
| nn1-20k-c2 | 0.671 | 0.631 |
| fit-20k-c2 | 0.769 | 0.776 |
| fit-2k-c1 | 0.841 | 0.850 |

The chain holds against the fit agents. Against the older nets the agent
scores less than expected: counting the uncertainty of the expected score as
well as the match's, 1.8 standard errors less against `nn2-search-20k-c2`
and 1.1 less against `nn1-20k-c2`. Neither is significant. A net that gains
more against its parent than against older nets would look like this, but
these games cannot tell that from chance. The ratings above include them.
`lab.elo` prints its fit check after the table: on all rated games, a
chi-squared of 12.3 on 14 degrees of freedom. The degrees of freedom count
the cycles of played pairs, the only places where games can contradict the
ratings. `lab.elo` lists the pairs whose standardized residual exceeds 2;
the only one is the nn2 match above, at 2.02 (1.9 before the exact sampler's
games below added a cycle through it).

On 2026-12-16 four top-rated rollout settings played a round-robin with the
exact sampler at 4d247ce, 1,200 games per pair, seeds 401 to 406 (logs
`lab/selfplay/rr4-*.jsonl`): MAST eps 0.25 with `nst=4` (the play page's
default), `nst=4` with the default MAST eps of 0.5, MAST eps 0.25 without
N-grams, and MAST eps 0.25 with `nst=2`.

| A | B | A score (95% CI) |
|---|---|---|
| mast0.25-nst4 | nst4 | 0.520 (0.491-0.548) |
| mast0.25-nst4 | mast0.25 | 0.537 (0.509-0.566) |
| mast0.25-nst4 | mast0.25-nst2 | 0.492 (0.464-0.521) |
| nst4 | mast0.25 | 0.543 (0.515-0.571) |
| nst4 | mast0.25-nst2 | 0.488 (0.460-0.516) |
| mast0.25 | mast0.25-nst2 | 0.476 (0.448-0.505) |

The three N-gram settings rate within 6 Elo of each other (2642 to 2648),
and the setting without N-grams rates 21 to 27 below them (2621). The three
cycles these games added raised the chi-squared from 9.5 on 11 degrees of
freedom to 12.3 on 14, so the ratings still fit. The play page's default
stays.

### Exact sampler

The exact sampler (#32) played the old one on 2026-12-13 through build seats
(`@dc12b4f`), on the server with seeds 351 and 352 (logs
`lab/selfplay/xb-*.jsonl`). The old side ran from the build of dc12b4f;
results name 516d4d3, whose play code matches the commit that ran them.
Squash merges keep 516d4d3 and `EXACT_COMMIT` (fad95a6) off master; they
stay fetchable only through the `feat/kahuna-cross-build` and
`fix/kahuna-exact-determinization` branches, so keep both.

| Match | Games | Score of the first | 95% |
|---|---:|---:|---|
| `nn4-search-20k-c2-mast0.25-nst4` (old) vs its `-exact` twin | 800 | 0.518 | 0.483-0.553 |
| `nn4-search-20k-c2-mast0.25-nst4-exact` vs `nn2-search-20k-c2` (old) | 400 | 0.590 | 0.541-0.637 |

The direct match puts the exact sampler 13 Elo below the old one (-37 to
+12), and against `nn2-search-20k-c2` it scored 0.590 where the old agent
scored 0.546 ("Elo"); neither difference is significant. The fit rates the
exact agent 2648 against the old one's 2656. At 20,000 iterations, the old
sampler's bias costs no measurable strength.

### Opponent-view worlds

Every sampled world holds the root player's real hand, so with `mo=1` the
opponent's tree learns replies to cards it cannot see (#37). `ov=F` (needs
`mo`) makes a share F of the 16-iteration world blocks opponent-view worlds:
the sampler, run with the opponent as viewer over the sampled world's
history, redraws the root player's hidden cards and keeps the opponent's.
Only the opponent's tree learns in these blocks, and the root player moves
by the rollout policy, since its hand there is not its real one. In the
other blocks only the root player's tree learns; the opponent moves by its
tree's visit counts where its tree has a child for every legal move, and
otherwise by the rollout policy. MAST and N-gram statistics are kept apart
for the two kinds of block. With `ov=0.5` each tree gets about half the
iterations. This follows the "two-step" self-determinization in chapter 7
of Whitehouse's [thesis](https://etheses.whiterose.ac.uk/id/eprint/8117/)
(2014), which runs the two kinds as phases one after the other. A search
caches the opponent-view sampler per history and stops adding to the cache
once it holds 512 MiB. At 20,000 iterations with the
heuristic leaf on the Mac, `ov=0.5` took a median 1.46 times as long as
`ov=0` on 300 positions from logged games, and at most 0.15 s; a
discard-heavy test history took 0.65 s against 0.04 s and peaked at 395 MiB.

Matches on the server at b72127a, seeds 411 to 418 (logs
`lab/selfplay/k37s4-*.jsonl`, `k37s5-*` and `k37s6-*`). "Current" is
`nn4-search-20k-c2-mast0.25-nst4-exact`, or the same settings at 200,000
iterations and c=4. Squash merges keep b72127a off master; it stays
fetchable through the `feat/kahuna-opponent-worlds` branch, so keep it.

| A | B | Games | A W-L-D | A score (95% CI) | s per decision, A / B |
|---|---|---:|---|---|---|
| 20k, c=2, `mo=1,ov=0.125` | current | 1,200 | 645-555-0 | 0.537 (0.509-0.566) | 0.121 / 0.108 |
| 20k, c=2, `mo=1,ov=0.25` | current | 2,400 | 1,290-1,108-2 | 0.538 (0.518-0.558) | 0.133 / 0.108 |
| 20k, c=2, `mo=1,ov=0.5` | current | 1,200 | 617-582-1 | 0.515 (0.486-0.543) | 0.154 / 0.110 |
| 20k, c=2, `mo=1,ov=0.75` | current | 1,200 | 576-623-1 | 0.480 (0.452-0.509) | 0.165 / 0.111 |
| 20k, c=2, `mo=1,ov=0.5` | 20k, c=2, `mo=1` | 1,200 | 709-489-2 | 0.592 (0.564-0.619) | 0.140 / 0.110 |
| 200k, c=4, `mo=1,ov=0.5` | current, 200k, c=4 | 1,200 | 624-576-0 | 0.520 (0.492-0.548) | 1.44 / 1.16 |

The `ov=0.25` row is two runs of 1,200 games (0.539 and 0.537), and the
200,000-iteration row is two runs: 0.560 over the first 400 games and 0.500
over 800 more. `ov=0.5` beats `mo=1` alone by 64 Elo, so it wins back what
separate trees lose. Against the current single-tree agent at 20,000
iterations, smaller shares do better: `ov=0.125` and `ov=0.25` gain 26 Elo
(12 to 40 for the pooled `ov=0.25` runs) at 12% and 23% more time per
decision, `ov=0.5` gains 10 and `ov=0.75` loses 14. The thesis found 3/8 to
7/8 best against opponents that infer hidden roles from moves; the current
agent infers nothing, which may be why a smaller share is better here.
Shares below 0.5 are untested at 200,000 iterations, and the play page's
default stays without `ov`.

### Fixed opponent policy

[`policy=1`](POLICY.md) uses only the mover's observations for every
opponent choice, including rollouts. In 1,200 held-out games it predicted
41.2% of the default bot's replies, given its hand. Independent search
at 512 iterations predicted 34.3%. At 12 ms per move the policy scored
33.3% against the default. See [the experiment](POLICY.md) for training,
prediction and paired matches. In the [rollout study](ROLLOUTS.md),
`policy=1,rollout=policy` samples the AI's own rollout moves too. It
scored 53.61% against the default at 60 ms and 65.25% at 512 iterations.
It also beat `policy=1` alone at both budgets. Skipping rollouts lost
to every alternative at both budgets.

### Regularized search

The [paired rollout study](PLANNING.md) compares Kahuna adaptations of
Ataraxos and Gravel with root search using common random numbers and
sequential halving. With the v3 policy and NN4 frozen,
`plan:method=paired,budget=840,eta=250` beat both tuned controls in the
repeat. At 420 evaluations it tied both within three percentage points
at about 47% of their decision time. The uncertainty-based ranking
variant tied the v3 tree at the larger budget.

The [move training experiment](MOVE_TRAINING.md) trained a shared policy
and outcome transformer in 77.9 minutes on one RTX 5070. Sampling its
current weights without search scored 67.88% against paired search at
4,200 evaluations and 66.38% against the v3 tree at 4,800 iterations.
Both results use fresh deals and one training seed. This policy plays
as `mako-v1`. The [history experiment](HISTORY.md) compares it with a
transformer that also reads the entire visible move sequence.
The [follow-up](MOVE_SERIES.md) restores missing position features,
tests a 32-action window across three seeds and uses the chosen
policy to learn hidden cards and search.

The [Gravel validation on Kuhn](GRAVEL.md) shares the mirror update and
regularized backup with Kahuna. It checks exact and learned continuation
values against exhaustive best responses.

### Time scaling

Tuned defaults at 1 s against 0.25 s per decision, 200 games, seed 50, 10
workers on the Mac: 139-60-1, score 0.70 (0.63-0.76). Strength still rises
steeply with time past 0.25 s, so a faster engine buys strength directly.

A Linux wheel built for x86-64-v3 (`lab/kahuna_rs/README.md`, Build) runs
faster on the server. In 24 seeded games of
`nn4-search-20k-c2-mast0.25-nst4-exact` against itself, run twice with each
wheel, it took 0.099 s per decision against 0.118 s and chose the same
moves.

### LLM player

`lab/llm.py` asks a model for each decision, through the `claude` CLI
(`llm:model=sonnet`, `opus` or a full model ID) or the Codex CLI
(`llm:cli=codex,model=gpt-6.2-astra,effort=xhigh`). The system prompt holds the
rules from `RULES.md` (about 1,870 words); each decision gets a text position
(islands, all bridge lines, hands, face-up row, discards, the opponent's last
turn) and the numbered legal actions, and the reply ends with
`MOVE: <number>`. `ismcts 300 it` is about the 0.25 s level, the weakest
search setting; its games use seed 61, the greedy games seed 60.

| A | B | A W-L-D | Final scores (A-B) | s/decision | $/game |
|---|---|---|---|---|---|
| Sonnet 5.5 | greedy | 3-1-0 | 9-0, 9-0, 2-0, 1-2 | 8.5 | 0.82 |
| Sonnet 5.5 | ismcts 300 it | 0-4-0 | 0-3, 0-6, 0-3, 0-3 | 8.9 | 0.90 |
| Opus 5.5 | ismcts 300 it | 1-3-0 | 0-3, 1-3, 0-6, 4-0 | 14.1 | 2.22 |
| Fable 5.2 | ismcts 300 it | 1-3-0 | 11-0, 0-4, 1-3, 0-3 | 14.7 | 4.39 |
| Astra (gpt-6.2-astra, xhigh, Codex) | ismcts 300 it | 2-2-0 | 2-3, 3-1, 2-3, 13-0 | 15.9 | n/a |

Costs are the CLI's estimates at API prices; the CLI did not recognize the
Fable 5.2 ID, so its price is unverified. Astra ran on the Codex
subscription, which reports no cost. Over 1,167 decisions no model gave an
illegal or unparseable move. Astra split its games with the search (both wins
as the second player), Opus and Fable each took one, and Sonnet took none,
but 4 games cannot separate the models. All of them lose at least half their
games to the weakest search, so none is strong or cheap enough for
the benchmark ladder. Sonnet's stated reasons look one move ahead: it takes
the bridge that wins control now and does not weigh the opponent's reply. An
LLM could later explain search moves in plain words for the tactics work.

## Known weaknesses

- The Elo fit adds one virtual draw to each pair, which also sets a
  shutout's gap: about 1,160 Elo at 400 games and 920 at 100. A shutout on
  a cycle whose other path implies a much larger gap drags the ratings
  around it and fails the fit check. If the top agent beat `random` 400-0,
  `random` would rise from 79 to 200 (#34).
- Python speed: about 5k iterations/s per core on the Mac mini since the
  engine copy fix (2.5k before); time-budget rows above predate it. The Rust
  search runs about 95 times faster.
- The value net predicts the winner of only 78% of positions and is trained
  on final results alone; pure leaf evaluation, linear or net, still loses
  badly to 10-ply rollouts.
- SO-ISMCTS tree has no opponent-information-set modeling: the opponent's
  moves are chosen with the root player's knowledge of the determinization
  (strategy fusion / non-locality), so it can over-predict opponent plays.
  `mo=1` alone separates the trees but did not raise strength; with `ov=0.25`
  the opponent's tree also learns from worlds drawn from its own view,
  which gains 26 Elo ("Opponent-view worlds"). Replies still pool hands
  and can fall back to root-trained MAST. [The fixed policy](POLICY.md)
  avoids both effects at a cost in search speed. Both options are off by default.
- The MAST key is the player and action index only: a face-up draw is keyed
  by slot rather than by the card's island, and nothing about the position
  enters the key.
- Uniform random determinizations: no inference about the opponent's hand
  from their past choices (e.g. what they kept or did not play).
- Rollout policy is uniform random, including dumb skips/discards.
- Per-call times above are with 10 games in parallel on 10 cores, so they
  understate single-game speed.
- Root parallelization exists only in the Python agent and is untested at
  equal compute; tournament-level parallelism is the better use of cores for
  measurement.

## Next steps

Priority is playing strength. Tactics wait until the player is strong; strong
play may have no simple rule.

1. Improve the value net, testing each version in games at 20,000
   iterations, c=2 against the previous one:
   - Repeat the self-play and retrain loop while it gains: round 2 (v1
     self-play, search-value labels) gained about 0.56. Round 3 self-play by
     v2 gained 0.558 for v3, round 4 only 0.519 for v4, so more rounds at
     this net size add little, and a 256x256 net on the v4 data
     lost to v4 (0.483). The dataset grows by about 2.5 million positions
     a round; if it outgrows the Mac, drop the oldest logs (`rs-*`, `p2-*`,
     `scale-*`).
   - Speed up the forward pass (SIMD, f16) if inference cost starts to
     limit it; a 256x256 net and other values of c did not help.
2. Contextual MAST is done: island keys did nothing, and NST with MAST eps
   0.25 gained about +25 Elo (`nn4-search-20k-c2-mast0.25-nst4`). The
   search settings are now tuned for v4.
3. Hidden information: seeing the opponent's hand is worth about 0.63
   against the same search ("Cheat diagnostic"). Try opponent-hand
   inference in determinizations. Sampling the root player's hand from the
   opponent's view for the opponent's tree (`ov`, #37) is built: with a
   share of 0.125 or 0.25 it gains 26 Elo over the single tree at 20,000
   iterations ("Opponent-view worlds"). The sampler draws the
   opponent's hidden cards from the exact posterior given every card the
   viewer has seen drawn, played or discarded, with each hidden draw and
   face-down discard uniformly random (#32): forward filtering over the
   opponent's possible hands, then backward sampling. It is exact while
   every forward table fits the cap of 2^20 (1,048,576) states and a
   particle approximation beyond, redone exactly when later evidence
   rules out every kept state. An opening with five face-down discards
   before the first reshuffle reaches 884,238 states and filters exactly
   (0.09 s, 88 MiB, release build); one with six reaches 1,122,576, thins
   once, and gives the opponent's last blind draw a 12.6% chance of being
   ALOA against the exact 2/13 (15.4%). The old cap of 4,096 states was
   exceeded in 1 of 800 self-play positions measured. Against the old
   sampler it showed no measurable change in strength ("Exact sampler").
   - Next for the sampler, in its own PR: a lumped filter. Islands that no
     op has mentioned yet are interchangeable, so the filter can count how
     many of them have each (hand, hidden) pattern instead of listing every
     assignment. On the five-discard opening this shrinks the largest table
     from 884,238 to 6,536 states. It helps less once most islands have
     been mentioned (not measured), so it still needs a cap. It would also
     keep time budgets: the filter runs before a `seconds=` search checks
     its deadline, so a discard-heavy history can overrun the budget. And
     it would bound memory, since backward sampling keeps every forward
     table: a history in which one player draws blind and discards face
     down every turn for three rounds peaks at 872 MiB RSS for a
     2,000-iteration move, while resampling every position of 400 logged
     games with `nn4-search-20k-c2-mast0.25-nst4` on one side (43,708
     positions) peaks at 22 MiB and takes at most 1 ms.
   - Test weighting worlds by the opponent's past moves separately from
     [using the policy for future replies](POLICY.md). Currently a play
     only shows that its cards were in hand. The sampler assumes each card
     is equally likely to be discarded face down. For future moves the
     default search drops a random legal card, `mo=1` searches the choice,
     and the fixed policy samples the discard by card identity.
     Plan: draw a batch of worlds from the exact sampler, weight each by
     the policy net's probability of the opponent's past moves in it, and
     resample. Soften the net and mix it with uniform so that a move it
     dislikes cannot rule out the true world. The filter, lumped or not,
     stays as it is. The cheat diagnostic (0.627) bounds the gain; one
     match against the unweighted sampler measures it. In the 1,200 games
     of "Exact sampler", 43% had at least one face-down discard, about 1.1
     per game for both players together.
4. Other strength ideas not yet tried: progressive bias from the net at
   expansion.
5. Give each new version a name in `lab/versions.py`, enough games
   against its predecessor to keep it in the Elo table, and 400 games
   against a rated agent other than its predecessor, such as
   `nn2-search-20k-c2` or `fit-20k-c2`, so that a cycle checks its rating
   ("Elo").
6. [The first policy net](POLICY.md) predicts replies well enough to test
   another use. Try scoring the opponent's past choices once per sampled
   history (step 3). Measure how well the resulting weights predict the
   recorded hand before testing match strength. Keep the rollout policy
   fixed for that comparison.
7. Tactics, after the player is stronger: rules read off self-play
   frequencies did not make greedy stronger (`lab/TACTICS.md`, "Rule
   checks"; `lab/rules.py`), and forbidding skips in rule 10's position did
   not help the search (0.505). The c=1.0 games are not yet in the tactics
   report, and the endgame face-up card choice is unclassified.

## Status / checkpoint

Phase 1 and phase 2 tuning are committed on `kahuna-lab`, with the tactics
write-up `lab/TACTICS.md` (ten rules and their checks) and rule-following
agents in `lab/rules.py`. Defaults are MAST 0.5, 10-ply rollouts and c=1.0.
`lab/play.py` serves the meeple web app for human games against the search
(2 s per move by default), and `lab/llm.py` adds an LLM player.
Phase 3 added the fitted leaf (`lab/value.py`, now the default) and the
Rust search (`lab/kahuna_rs/`, `rs:` agents). The strongest setting found
is `rs:iterations=20000,c=2.0` (about 0.05 s per move), and the LAN play
page ran it until the value net. Separate trees (`mo=1`) and seeing both
hands (`cheat=1`) do not make more search pay off. The value net leaf
(`rs:iterations=20000,c=2.0,leaf=nn`, `lab/nn/leaf.bin`) beats it 0.615
over 400 games at about 0.11 s per move. Round 2 retrained the net on
search values from its own self-play; that version, `nn2-search-20k-c2`
(Elo 2594), beats v1 0.562 over 800 games. Round 3 repeated it:
`nn3-search-20k-c2` (Elo 2628) beats v2 0.558 over 800 games. Agents are
named and rated by Elo (`lab/versions.py`, `lab/elo.py`), and the play
page's lobby offers several of them with their Elo. 3858b25 fixed the
sampler crash that stopped round 3 self-play. Round 4 gained only 0.519
(`nn4-search-20k-c2`, Elo 2638, now `leaf.bin`). A 256x256 net on the v4
data, other rollout lengths and other MAST epsilons did not beat it
significantly. N-gram selection in rollouts (a0e7e6d) with MAST eps 0.25
gained about +25 Elo: `nn4-search-20k-c2-mast0.25-nst4` (Elo 2656) ties
`nn4-search-20k-c2-nst4` (Elo 2661) in that round. The sampler
now draws hidden cards from the exact posterior, and runs from then on are
named `-exact`; the play page's default is
`nn4-search-20k-c2-mast0.25-nst4-exact` (Elo 2648), which plays as
strongly as the old sampler's agent ("Exact sampler"). Opponent-view worlds
with a small share (`mo=1,ov=0.125` or `ov=0.25`) beat it by 26 Elo at
20,000 iterations ("Opponent-view worlds"); the other rollout settings of
the round-robin in "Elo" do not beat it significantly.

[Mako v1](MOVE_TRAINING.md) now leads the rated ladder at 2,833 Elo.
It beat the top opponent-view search 424–176 and the lobby default
450–150. Select `mako-v1` in the [lab lobby](#running) to play the
position policy. The [history comparison](HISTORY.md) uses separate
paired deals outside the ladder.
