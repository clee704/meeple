# Which moves should the policy choose?

Using [policy-v1](POLICY.md) for **both players in rollouts** won all
six of its matchups across two budgets. Against the original it scored
53.61% at 60 ms per decision and 65.25% at 512 iterations. Skipping
rollouts lost all six of its matchups. The study covered 15,400 games.
The [root-only follow-up](#root-only-search) tests starting the
two-sided rollout immediately after each candidate move.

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

## What the budgets cost

These are timings for the build used in the matches. See
[faster two-sided search](#faster-two-sided-search) for the subsequent
optimization and its effect on play and self-play.

An iteration is one simulation in the search for a single action. It
visits the tree, may run a rollout, and updates the tree with the
result. The search starts over at the next action. A turn often takes
several actions. A forced move skips search.

In the original versus symmetric matches, 512 iterations took 2.75
and 12.05 ms per action on the Mac. In 60 ms on the Linux server, they
completed 13,118 and 5,992 iterations per search. The symmetric search
therefore ran about 12 times as many iterations in the timed match as in
the 512-iteration match. The cost per iteration varies by position
and the policy caches reply distributions within each search. Scaling
the 512-iteration time linearly gives a poor estimate for longer searches.

### Interactive play

The [play page](play.py) uses 20,000 iterations per action by default.
Both variants ran faster with one game on the server. These are small samples
using the same setup as below, with one worker and six games per variant
at 512 iterations and two each at the other budgets.

| Budget | Original ms/action | Symmetric ms/action | Original iterations/search | Symmetric iterations/search |
|---|---:|---:|---:|---:|
| 512 iterations | 1.7 | 6.6 | 512 | 512 |
| 60 ms | 59.8 | 59.0 | 21,336 | 10,920 |
| 20,000 iterations | 67.0 | 232.1 | 20,000 | 20,000 |

The bot loop sleeps 200 ms between checks. For the first action of a
turn, the wait depends on when the player moved. Each additional bot
action normally incurs the whole delay again. The table measures time
spent choosing an action and excludes that delay and network latency.
At 60 ms per search, the bot spent about 110 ms thinking per turn.
At 20,000 iterations, the original spent about 122 ms thinking per
turn and symmetric about 426 ms.

### Generating training games

These separate self-play timings used the Linux server with 12 workers.
Each row uses one variant for both seats. Times include forced moves.
The last column estimates elapsed minutes for a data set the size of
the policy's original training and validation logs. It divides the time
spent choosing actions in one game by 12 and multiplies by 7,200, before
scheduling and logging overhead.

| Variant | Budget per search | ms/action | Seconds/game | Minutes/7,200 games |
|---|---|---:|---:|---:|
| original | 512 iterations | 2.58 | 0.28 | 2.8 |
| symmetric | 512 iterations | 10.33 | 1.11 | 11.1 |
| original | 2,000 iterations | 10.10 | 1.06 | 10.6 |
| symmetric | 2,000 iterations | 37.84 | 4.00 | 40.0 |
| original | 60 ms | 59.38 | 6.34 | 63.4 |
| symmetric | 60 ms | 59.88 | 6.36 | 63.6 |
| original | 20,000 iterations | 102.77 | 11.27 | 112.7 |
| symmetric | 20,000 iterations | 348.57 | 38.33 | 383.3 |

The [original six batches](results/2026-12-16.jsonl) of 1,200 games
each took 109 minutes in total at 20,000 iterations with related MAST
variants. Training [policy-v1](POLICY.md#reproduction) again from those
logs on the Mac took 22.5 seconds including 10.4 seconds preparing the
data and 11.3 seconds fitting the model for 12 epochs. The model file
matched byte for byte. Both policy variants use those same weights.
Changing search budgets affects the cost of generating new examples
and can change their quality. It adds no work to fitting the same logs.

To reproduce the timings, use the study's Linux wheel and the
`BASE` and `VARIANTS` settings in [the runner](rollout_study.py) at
`020ce90`. Use the 100,000-iteration cap for 60 ms searches. Call
`lab.tournament.play_game((spec, spec, 463, i, True))` for consecutive
indices from zero. Use 120, 60, 48 and 24 games per variant at 512,
2,000, 60 ms and 20,000 respectively. Divide the sum of `a_time` and
`b_time` by total calls for action time or by games for game time.

## Faster two-sided search

`6cec2a4` reuses the [policy network's first-layer sums](POLICY.md)
and reserves its cache for tree replies. It keeps the weights, action
order, ten-ply limit and random streams from `15bb3c9`. The strength
results above used the same Rust search as `15bb3c9`. More iterations at the same time
budget can change the moves, so these timings measure speed alone.

| Symmetric search | Before | After | Change |
|---|---:|---:|---:|
| Linux, 512 iterations | 6.53 ms | 4.13 ms | −37% |
| Linux, 2,000 iterations | 23.86 ms | 15.82 ms | −34% |
| Linux, 20,000 iterations | 227.13 ms | 162.96 ms | −28% |
| Linux, 60 ms | 9,083 | 11,264 | +24% |
| Linux, 60 ms, 12 workers | 6,718 | 8,435 | +26% |
| Mac, 512 iterations | 6.45 ms | 4.46 ms | −31% |
| Mac, 20,000 iterations | 221.13 ms | 169.24 ms | −23% |
| Mac, 60 ms | 10,207 | 11,591 | +14% |

The fixed budgets measure time per search and the 60 ms rows count mean
iterations per search. Each build saw the same positions. For zero-based
line number `i` of `lab/selfplay/rr4-def-vs-mast.jsonl`, use the actions
before decision `(31 * i) % len(decisions)` and search seed `i`.
Start at line 256, beyond the positions used to test prototypes. Use 96
positions on Linux and 64 on the Mac with one worker, and 192 on Linux
with 12 workers. Run both builds twice in opposite orders (four passes
under load), taking the median of the batch means. All timed searches
have a 100,000-iteration cap. The positions here differ from the complete
games in the original cost table.

For complete self-play games, the two builds produced identical logs
in all 120 games at 512 iterations and all 24 games at 20,000. The
12-worker run used seed 463 as above. At 512 iterations, search time
per game fell from 1.11 to 0.75 seconds. At 20,000 it fell from
39.18 to 29.12 seconds, which puts 7,200 games at about 291 minutes
on 12 workers, down from 392. This projection excludes scheduling
and logging overhead. Training on the same logs is unchanged.

The two Mac builds also agreed exactly on input features and probability
vectors for all 12,894 decisions on lines 256–375. On the same series of
positions as the timings, all four variants agreed on chosen action,
visits and summed rewards at fixed budgets (256 positions at 512
iterations, 64 at 2,000 and eight at 20,000 per variant).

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

## Root-only search

Keep the optimized two-sided tree. The proposed root-only mean rule
finished in a practical tie at 512 iterations and lost at both 60 ms
and 20,000 iterations. These comparisons and the visits control below
covered 24,000 games.

The tree lets the AI explore its own later moves, including a second
card on the same turn. The root-only versions evaluate the first action
assuming both players follow policy-v1 thereafter. The AI still plans
again at the next real decision.

All three use UCB to allocate simulations at the root. The tree
(`policy=1,rollout=policy`) grows until it reaches a new node. The
root-only variants start the rollout after one candidate action, even
on a repeat visit. All three resample hidden cards every 16 iterations
and use c=2, a ten-action rollout limit and the NN4 leaf. The tree can
look further ahead before evaluating the position.

- `policy=1,rollout=root_mean` returns the action with the highest
  mean reward, excluding actions that received no simulations.
- `policy=1,rollout=root_visits` uses the same simulations and returns
  the most visited action, matching the tree's final choice rule.

Each row gives the root-only bot's results against the tree. The
[planned comparisons](https://github.com/clee704/meeple/issues/37#issuecomment-7850482765)
use the paired deals and stopping rule above, with a threshold of 160
per direction for simultaneous 95% coverage across four comparisons.

| Budget | Root choice | W–L–D | Score | Interval | Result |
|---|---|---:|---:|---:|---|
| 512 iterations | Mean | 4794–5002–4 | 48.94% | 47.05%–50.84% | Practical tie |
| 512 iterations | Visits | 5990–6401–9 | 48.34% | 46.701%–49.996% | Tree wins |
| 60 ms | Mean | 248–349–3 | 41.58% | 33.87%–49.70% | Tree wins |
| 60 ms | Visits | 340–460–0 | 42.50% | 35.98%–49.17% | Tree wins |

At [512 iterations](root-count.jsonl), the mean rule's interval fits
inside the 47%–53% tie range. The visits rule's upper bound fell just
below 50% after 6,200 paired deals. The two root rules did not play
each other, so the two results do not establish which rule is better.

In the [timed matches](root-time.jsonl), root-only completed 7,236
iterations per search against the tree's 7,222 with the mean rule and
7,272 against 7,234 with the visits rule. The difference was under 1%
in each match. The visits control shows that the tree's advantage
persists with the same final choice rule. These tests cannot separate
the benefit of planning later moves from the extra depth before NN4
evaluates a position.

Both root-only variants also won all 120 games each against greedy and
random at 512 iterations (seed 472, paired deals 0–59). Use the release
wheel at `eceee60` with the same platforms and iteration cap as above.
The Mac run uses seed 471 and Linux uses seed 470.

    python -m lab.rollout_study count --root-only --workers 8 --out root-count.jsonl
    python -m lab.rollout_study time --root-only --workers 12 --out root-time.jsonl

### Play budget

The [separate check](https://github.com/clee704/meeple/issues/37#issuecomment-7851005614)
gave each search 20,000 iterations, the play page's default count. Root-only
mean [won 150, lost 249 and drew one](root-20k.jsonl) against the two-sided
tree, scoring 37.6% (separate 95% interval 29.5%–46.5%). It took 229 ms
per action against the tree's 256 ms with 12 workers. Keep the tree at
this budget. Saving about 10% of the time came with a large loss in
playing strength.

On the [96 Linux positions](#faster-two-sided-search) with one worker,
root-only mean and the tree averaged 146 and 163 ms per search. They
chose different moves in 33 positions. The two root-only rules disagreed
in just two. At 512 iterations the corresponding counts were 55 and 17,
and the mean rule took 3.95 ms against 4.14 ms for the tree. This check
used each position once per budget and variant with the search order
rotating between tree, mean and visits. The two root rules gave identical
visit counts and summed rewards for every action on every position.

Use `680097f` on Linux to reproduce the play-budget match. Seed 474
gives fresh deals. The same stopping rule uses a threshold of 40 per
direction for this single comparison.

    python -m lab.rollout_study root20k --workers 12 --out root-20k.jsonl

## Does learning from the tree close the gap?

**Two [training rounds](POLICY.md#learning-from-the-two-sided-tree) closed
about a third of the gap at 4,096 iterations.** With v1 the root-only
player scored 41.41% against the full tree. With v3 it scored 44.16%.
The deficit to 50% fell from 8.59 to 5.84 percentage points. Keep the
tree for strength. Use `policy=3,rollout=policy` to try the latest one.

We replayed the same 5,400 deals with both seat assignments for each
generation, 21,600 games in total. The [paired change](distill-gap.jsonl)
was **+2.75 points** (simultaneous 95% interval +0.17 to +5.35). The
interval barely excludes zero. The direction is clearer than the size
of the gain. Only the v1-to-v3 change was tested. The smaller v2 sample
answers whether the tree still wins at that generation.

### Main matches

Each tree used UCB for the AI's later decisions. Root-only used the
highest mean at the root and sampled both sides thereafter. The policy
was shared between simulated seats within each agent. All agents used
4,096 iterations, half the teacher budget, with the same NN4 leaf.

| A | B | Games | A score | Simultaneous 95% interval | Result |
|---|---|---:|---:|---:|---|
| Root v1 | Tree v1 | 10,800 | 41.41% | 39.56–43.32% | Tree v1 |
| [Root v2](distill-same2.jsonl) | Tree v2 | 600 | 39.83% | 32.14–48.16% | Tree v2 |
| Root v3 | Tree v3 | 10,800 | 44.16% | 42.33–46.04% | Tree v3 |
| [Root v2](distill-cross2.jsonl) | Tree v1 | 800 | 42.00% | 35.37–48.90% | Tree v1 |
| [Root v3](distill-cross3.jsonl) | Tree v2 | 600 | 41.33% | 34.10–49.03% | Tree v2 |
| Tree v2 | Tree v1 | 3,200 | 53.64% | 50.20–57.02% | Tree v2 |
| Tree v3 | Tree v1 | 3,800 | 53.09% | 50.0008–56.15% | Tree v3 |
| Tree v3 | Tree v2 | 4,600 | 49.93% | 47.08–52.79% | Practical tie |

The first update improved tree strength. The second improved prediction
of its teacher while the two trees finished within the 47–53% tie range.
Both updated root-only players also lost to the preceding generation's
tree. At v3 the Mac averaged 56.6 ms per action for root-only and 58.9 ms
for the tree with eight workers, including forced moves.

The [plan](https://github.com/clee704/meeple/issues/37#issuecomment-7851877681)
uses seed 484 and a threshold of 360 per direction across the eight
matches and the change. For each deal subtract the v1 root-only pair
score from the v3 score. Map the difference `d` to `(1 + d) / 2` for
the confidence sequence above, then convert the bounds back. The nine
`change_counts` bins run from −1 to +1 in quarter steps. Starting at
2,400 paired deals for both generations, extend by 100 until both
matches resolve and the change interval excludes zero or lies within
±4 points. The other six matches start at 200 pairs.

### Direct checks

In two [separate tests](https://github.com/clee704/meeple/issues/37#issuecomment-7855975035)
on fresh deals, root-only improved against its earlier self and lost
to the v3 tree at the play budget. With 12 Linux workers at 20,000
iterations, root-only took 229 ms per action against the tree's 253 ms.

| A | B | Iterations | Games | A score | Simultaneous 95% interval |
|---|---|---:|---:|---:|---:|
| [Root v3](distill-roots.jsonl) | Root v1 | 4,096 | 2,800 | 53.29% | 50.05–56.48% |
| [Root v3](distill-play.jsonl) | Tree v3 | 20,000 | 600 | 42.50% | 35.54–49.77% |

These two checks use their own threshold of 80 per direction. As baseline
checks, each of the four v2 and v3 agents also won all 120 games against
greedy and all 120 against random at 512 iterations (seed 486, pairs 0–59).

### Reproduction

Use the wheels and platforms from the previous root-only study with the
v2 and v3 weights in this checkout. Run the first two commands on the
Mac and the others on Linux. Use fresh output paths.

    python -m lab.distill_study gap --workers 8 --out distill-gap.jsonl
    python -m lab.distill_study same2 --workers 8 --out distill-same2.jsonl
    python -m lab.distill_study cross2 --workers 12 --out distill-cross2.jsonl
    python -m lab.distill_study cross3 --workers 12 --out distill-cross3.jsonl

```sh
python -c '
from pathlib import Path
from lab.rollout_study import compare
for name, n, other in [("play", 20000, "tree3"), ("roots", 4096, "root1")]:
    compare(name, 12, Path(f"distill-{name}.jsonl"), f"iterations={n}", 487, [("root3", other)], 80)
'
```
