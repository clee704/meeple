# Kahuna lab (phase 1)

Lean standalone lab on top of `meeple`'s Kahuna engine. Branch `kahuna-lab`
(= `phase4-heuristic` + merge of `origin/phase4-determinizers`). Nothing under
`meeple/` is changed; lab code is stdlib-only and uncommitted.

## Running

All commands from the repo root, with any Python 3.11+ (developed on
`/opt/homebrew/bin/python3` 3.14, no torch). `lab/_env.py` puts the repo root
on `sys.path` and stubs `torch` if it is missing.

    python3 -m unittest lab.test_ismcts                 # tests (~10 s)
    python3 -m lab.tournament greedy random --games 100
    python3 -m lab.tournament ismcts:iterations=100000,seconds=0.25 greedy --games 40
    python3 -m lab.tournament ismcts:iterations=1000 ismcts:iterations=200 --workers 10

Agent specs: `random`, `greedy` (`HeuristicAgent(evaluate)`), or
`ismcts:key=value,...` with any `ISMCTSAgent` constructor argument
(`iterations`, `seconds`, `c`, `rollout`=`random`|`trunc`, `rollout_plies`,
`eval_scale`, `margin_weight`, `resample_every`). Each run appends a JSON line to
`lab/results/<date>.jsonl` (`score` = (wins + draws/2)/games; `ci95` is a
Wilson interval on that; `*_sec_per_call` averages over every call,
including forced single-action calls).

## Design

- SO-ISMCTS (`lab/ismcts.py`). Each iteration determinizes with
  `state.resample_from_infostate(root_player, rng)` and walks one shared tree.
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
- Cost per iteration (midgame, M-series core): determinization ~1.4 ms,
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

Defaults in `ISMCTSAgent` are the tuned settings (`rollout="trunc"`,
`rollout_plies=20`, `resample_every=16`, `c=0.4`, `eval_scale=10`).

## Known weaknesses

- Python speed: ~1-1.5k iterations/s per core; 0.25 s is only ~300 iterations.
- Truncated-rollout value depends on the hand-tuned `evaluate`; pure eval is
  poor, so leaf values are noisy.
- SO-ISMCTS tree has no opponent-information-set modeling: the opponent's
  moves are chosen with the root player's knowledge of the determinization
  (strategy fusion / non-locality), so it can over-predict opponent plays.
- Uniform random determinizations: no inference about the opponent's hand
  from their past choices (e.g. what they kept or did not play).
- Rollout policy is uniform random, including dumb skips/discards.
- Per-call times above are with 10 games in parallel on 10 cores, so they
  understate single-game speed.
- No root parallelization yet (optional item not done; tournament-level
  parallelism was the better use of cores for measurement).

## Next steps

Phase 2 (high-budget self-play, 12-thread Linux server):
1. Re-tune `resample_every` and `c` at the target budget (e.g. 2-5 s or
   5-20k iterations), ISMCTS vs ISMCTS, 200+ games per comparison for
   tighter intervals; use `--workers 12`.
2. Add root parallelization (independent trees per process, summed root
   visits) for per-move strength, or keep one game per core for throughput.
3. Log every self-play game (action log + root visit distributions) as
   JSONL; this is the raw material for phase 3 and for training a policy/value
   net later.
4. Cheap strength wins to try first: epsilon-greedy rollout policy using
   `evaluate`, progressive bias from `evaluate` at expansion, MO-ISMCTS
   (separate trees per player) to reduce strategy fusion.
5. Keep a fixed benchmark ladder (greedy, tuned-0.25 s, tuned-1 s) to track
   Elo across versions.

Phase 3 (tactics extraction):
1. From logged games, find positions where the top root move had a large
   visit margin and differs from greedy's move; these are "non-obvious"
   decisions worth explaining.
2. Cluster those by feature (island majorities, hand size, cards left in the
   pile, scoring phase, skip/discard/remove choices) and summarize each
   cluster as a rule of thumb; validate a rule by building a rule-augmented
   greedy agent and measuring it against plain greedy.

## Status / checkpoint

Phase 1 complete: branch + merge, `ismcts.py`, `tournament.py`, tests
(pass), runs above. Nothing committed beyond the merge commit. Next action:
phase 2 step 1 on the Linux server.
