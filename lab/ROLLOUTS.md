# Which moves should the policy choose?

Using [policy-v1](POLICY.md) for **both players in rollouts** won all
six of its matchups across two budgets. Against the original it scored
53.61% at 60 ms per decision and 65.25% at 512 iterations. Skipping
rollouts lost all six of its matchups. The study covered 15,400 games.

## What changes

The AI always uses UCB to choose its own moves in the search tree. After
expanding a node, it can play up to ten more player actions, stopping at
scoring or game end. NN4 estimates the value of the resulting position.
Terminal positions use the game result. The zero variant resolves any
pending chance outcomes and evaluates immediately.

| Variant | Opponent in tree | AI in rollout | Opponent in rollout | Extra `rs:` options |
|---|---|---|---|---|
| original | UCB | MAST | MAST | none |
| opponent | policy | MAST | policy | `policy=1` |
| symmetric | policy | policy | policy | `policy=1,rollout=policy` |
| zero | policy | none | none | `policy=1,rollout_plies=0` |

The policy samples legal moves using each mover's observations of the
sampled deal. Both seats use the same weights and separate random streams.
MAST uses move rewards from this search, with 25% random exploration and
`nst=4` for action pairs. Every variant uses the exact sampler, reuses a
deal for 16 iterations and sets `c=2`.

## Equal time

These 9,000 games used 60 ms per search on a Linux server. Both tables
report A's wins, losses and draws, score including half credit for draws,
and simultaneous 95% interval. Each player took both seats.
[Cumulative results](rollout-time.jsonl) include every look.

| A | B | A W–L–D | A score | Interval | Winner |
|---|---|---:|---:|---:|---|
| original | opponent | 674–524–2 | 56.25% | 50.60%–61.91% | original |
| original | symmetric | 1483–1714–3 | 46.39% | 42.87%–49.98% | symmetric |
| original | zero | 282–118–0 | 70.50% | 61.33%–78.75% | original |
| opponent | symmetric | 1573–1820–7 | 46.37% | 43.00%–49.80% | symmetric |
| opponent | zero | 260–140–0 | 65.00% | 55.48%–73.80% | opponent |
| symmetric | zero | 277–123–0 | 69.25% | 59.51%–77.94% | symmetric |

Symmetric averaged 5,992 iterations per search against the original's
13,118. Its score interval of 50.02%–57.13% just clears 50%. The size
of the advantage remains uncertain. Using the policy only for the
opponent scored 43.75% against the original.

The direct comparison between symmetric and opponent holds the opponent
model fixed. Changing the AI's rollout moves from MAST to the same policy
gave 53.63% head to head (50.20%–57.00%). Skipping rollouts let zero
run 17,834 iterations against symmetric's 5,712, yet zero scored only
30.75%. With this value network, simulating a continuation before
evaluation helps even when the extra work leaves time for fewer iterations
per decision. This experiment compared a ten-ply limit with zero. The
best length for policy rollouts remains open.

## Equal iterations

These 6,400 games used 512 iterations per search on a Mac.
[Cumulative results](rollout-count.jsonl) include every look.

| A | B | A W–L–D | A score | Interval | Winner |
|---|---|---:|---:|---:|---|
| original | opponent | 1870–2125–5 | 46.81% | 43.68%–49.97% | opponent |
| original | symmetric | 139–261–0 | 34.75% | 25.11%–45.63% | symmetric |
| original | zero | 291–108–1 | 72.88% | 63.66%–81.00% | original |
| opponent | symmetric | 324–475–1 | 40.56% | 33.87%–47.60% | symmetric |
| opponent | zero | 301–98–1 | 75.38% | 66.64%–83.07% | opponent |
| symmetric | zero | 337–62–1 | 84.38% | 76.11%–90.77% | symmetric |

The closest match took 2,000 deals. The opponent policy alone scored
53.19% against the original (50.03%–56.32%). The interval leaves room
for a very small benefit. In the symmetric versus original match the
two players averaged 12.05 and 2.75 ms per call, including forced moves.
Equal iteration counts give the more expensive player more time.
Using the policy on both sides scored 59.44% against opponent-only here.
The two budgets ran on different machines. Timed results depend on the
machine and its load. These games measure the four bots against one
another. They leave performance against people untested.

As a separate check, symmetric and zero each won all 120 games against
greedy and all 120 against random at 512 iterations. These 480 games
used `lab.policy_matches.play_pair` with seed 462 and indices 0–59.

## Design and reproduction

The [plan on #37](https://github.com/clee704/meeple/issues/37#issuecomment-7846172674)
defines six pairings at two budgets. Each deal gets two games with seats
swapped and the same chance and seat seeds. Its score is the average of
the two games. Start with 200 deals per pairing, then add 100 fresh deals
at a time until the interval excludes 50% or fits inside the practical
tie range of 47%–53%. A directional result takes priority if both apply.

The [runner](rollout_study.py) uses confidence sequences so that looking
again after more games preserves the 95% coverage across all 12 matches.
For a candidate mean `m` and deal score `x`, multiply `1 − f + f x/m`
across deals for each of eight fractions `f`, then average the eight
products. This has expected value one at the true conditional mean,
assuming fresh deals and stable playing conditions. The probability of
ever reaching 480 is at most 1/480. Invert this test for the lower bound
and repeat on `1 − x` for the upper bound. Allocating half the error to
each tail is conservative relative to pooling both directions at 240.
Neither the two games on a deal nor different pairings need to be
independent of each other.

Build the [release wheel](kahuna_rs/README.md#build) at `d5d65cb` and
run from the repo root with Python 3.14 and fresh output paths. The Mac
run uses seed 461. The Linux run uses seed 460, an x86-64-v3 build, and
a 100,000-iteration cap per timed search.

    python -m lab.rollout_study count --workers 8 --out count.jsonl
    python -m lab.rollout_study time --workers 12 --out time.jsonl

Each JSONL row is cumulative. Use the final row per matchup. The five
`pair_counts` bins count deals scoring 0, ¼, ½, ¾ and 1. The timing field
includes forced moves, while `iterations_per_search` excludes them.
