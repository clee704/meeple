# What does full visible history add in Kahuna?

We trained a second transformer with the same board features as
[Mako v1](MOVE_TRAINING.md) and access to the full sequence of events
visible to the acting player. Both policies sample a legal move directly.
Neither uses search.

**Keep Mako v1 for play.** In the fixed-size repeat the history policy
scored 51.07% when we matched self-play decisions. It took 26% longer
to train and 19% longer per action. At the checkpoint closest to Mako's
training time it scored 46.29%. Both comparisons concern one training
seed. More deals reduce uncertainty about these frozen policies, but
independent training runs would be needed to establish a general
advantage for either architecture.
The [input audit](#input-audit) also found that the history model
recovers facts Mako omits. The match cannot isolate the effect of order.

## Matches against Mako v1

Mako always uses its final current weights after 3,200 iterations
(77.85 minutes). Scores belong to the history model. Each pair plays
the same opening deal from both seats with the same random streams.
A draw counts as half.

| History training | Minutes | Pairs | Wins / losses / draws | Score | Simultaneous interval |
|---|---:|---:|---:|---:|---:|
| 2,400 iterations | 73.63 | 1,700 | 1,594 / 1,803 / 3 | 46.93% | 43.99–49.88% |
| 3,200 iterations | 98.10 | 6,000 | 6,187 / 5,801 / 12 | 51.61% | 50.03–53.18% |

The [protocol](https://github.com/clee704/meeple/issues/37#issuecomment-7872393192)
chose the earlier checkpoint as an approximate match for training time
from a four-iteration pilot. It ended up 5.4% short of Mako's training
time. The later checkpoint matched Mako's 992,870,400 self-play decisions
and cost 26.0% more time. Both comparisons used fresh deals on seed 538
and the [paired sequential test](ROLLOUTS.md#design-and-reproduction)
with threshold 80 per tail for simultaneous 95% coverage. We checked at
200 pairs and every 100 pairs thereafter until each interval excluded
50% or lay inside 47–53%. [All looks](history-holdout.jsonl) are
cumulative. The two results cleared the threshold narrowly.

### Fixed-size repeat

Stopping when an interval clears 50% can inflate the apparent margin.
We [fixed the repeat size](https://github.com/clee704/meeple/issues/37#issuecomment-7873833715)
before playing any of the new deals. We reused both checkpoints and
played each against Mako on all 10,000 pairs from seed 541.

| History iterations | Wins / losses / draws | History score | Adjusted interval | History / Mako ms |
|---|---:|---:|---:|---:|
| 2,400 | 9,243 / 10,728 / 29 | 46.29% | 45.51–47.07% | 0.617 / 0.520 |
| 3,200 | 10,202 / 9,775 / 23 | 51.07% | 50.28–51.85% | 0.617 / 0.521 |

The [raw results](history-repeat.jsonl) contain ordinary 95% intervals.
The table uses the mean of the pair scores ±2.2414 standard errors,
giving approximate 95% simultaneous coverage across the two repeat
matches. Times are per action including forced moves, excluding model
loading. The later model's advantage was small and both results agree
in direction with the earlier test.

## Learning curves

Here each opponent has the **same iteration count** as the history
model. Each [match](history-matches.jsonl) used 400 paired deals on seed
537. These scores describe the training run. We reused those deals at
each checkpoint and reserved different seeds for the final tests.

| Iterations | Mako minutes | History minutes | History score |
|---:|---:|---:|---:|
| 100 | 2.44 | 3.10 | 50.13% |
| 400 | 9.67 | 12.24 | 36.50% |
| 800 | 19.41 | 24.50 | 43.44% |
| 1,600 | 38.81 | 49.06 | 47.38% |
| 2,400 | 58.22 | 73.63 | 55.25% |
| 3,200 | 77.85 | 98.10 | 53.25% |

The history model fell behind early and caught up late. The final
checkpoint [won all 200 games](history-sanity.jsonl) against each of
random and greedy on seed 539. Those opponents do little to distinguish
the two models.

## What the model sees

Mako already has a summary of past play, including the other player's
visible takes since the latest shuffle. The new [encoder](kahuna_rs/src/selfplay.rs)
also records one event per player action or chance outcome, from the
opening deal to the current decision. It encodes the actor relative to
the viewer and records a face-up take with its slot and island. The
opponent's initial cards, blind draws and face-down discard identities
stay hidden. The two players share one network.

Each of the 13 board tokens uses two heads of cross-attention over
these events before the existing three transformer layers. The keys
and values combine an event embedding with a learned embedding for
how many events ago it occurred. Shorter histories in the batch have
masked padding. History resets on a new game and survives reshuffles.
The [implementation](move_train.py) uses 677,435 parameters, up 9.2%
from 620,571. The difference in capacity is a potential confound.

Both runs started from scratch with seed 37, 1,536 simultaneous games
and 202 steps per iteration on one RTX 5070. We kept the optimizer,
losses and schedules fixed. The history run completed 9,021,732 games
at 168,679 player decisions per second, with 4,572 MiB peak reserved
GPU memory. Times include warm-up, collection and learning. The
[training records](history-learning.jsonl) give totals, average loss
and peak memory per 100 iterations and digests of the six checkpoints.
The full logs and checkpoints are local under `lab/selfplay/`.

### Input audit

Both networks get the same turn token and twelve island tokens. The
seat in the training row selects the return target. The network reads
the tokens from the mover's perspective and masks illegal moves at the
output. Both representations retain the three public slots separately
so the policy can tell which card each take action selects.

Mako's [position features](kahuna_rs/src/policy.rs) summarize some of
the past. They differ from the [documented fixed tensor](../meeple/games/kahuna/RULES.md#information-state-tensor-for-deep-cfr)
in three ways that lose information in addition to event order.

| Visible distinction | What Mako v1 retains |
|---|---|
| Who took which cards face up since the shuffle | Only the opponent's counts. You can hold GOLA after taking it publicly or drawing it blind. Only the public take tells your opponent you acquired it. |
| Public plays and your own face-down discards | One combined count per island. Playing ALOA on ALOA–BARI and discarding BARI face down looks the same as swapping the payments. |
| Both point totals | The lead. Scores of 1–0 and 2–1 look alike. The lead suffices for scoring from here. |

The number of opposing face-down discards is recoverable. Subtract
both hand sizes, the draw pile size, the face-up row size and the
combined spent count from 24. The full history also reveals the mover's
seat through the initial deal order. All of this is observable.

The [audit](check_move_inputs.py) rebuilt all 530 values of each position
row, including the seat and legal mask, from the Python engine. It
decoded the extra events back into the mover's exact
`information_state_key`, including hidden draw and discard placeholders.
For each decision it also sampled an alternative legal history, checked
the key again and compared both inputs byte for byte.

| Games | Decisions | Decisions with a different hidden history | Mismatches |
|---|---:|---:|---:|
| 256 random games | 32,011 | 30,133 | 0 |
| 64 games between the final policies | 6,662 | 6,604 | 0 |

Both trained policies gave identical probabilities on all 6,604 pairs
in the second run. The longest prefix across both runs had 207 events.
The 292 age embeddings also cover a conservative upper bound of 278
events. Three decks give at most 72 chance outcomes, 66 draws after
the six starting cards, 72 actions spending cards and 68 skips
(one before each draw and two final turns).

Keep the v1 encoding for its frozen weights. A follow-up position
baseline should separate public and private discards, keep both players'
take counts and scores, and retain slot identity. To test event order
alone, give both models the same event content and capacity and
withhold only the order from one.

With the [wheel and history checkpoint](#reproduction), run

```sh
export OMP_NUM_THREADS=1
uv run --with "$WHEEL" python -m lab.check_move_inputs --games 256 --seed 542
uv run --with "$WHEEL" python -m lab.check_move_inputs --games 64 --seed 543 \
    --policies mako-v1 move:path=lab/selfplay/history-37.pt,weights=current
```

### A check on draw order

Suppose an opponent takes three different face-up cards, with a hidden
discard just before taking the third. We know they still have the last
card. They might have discarded the first. The [probe](history_probe.py)
swaps the first and last takes, keeping each refill with its original
slot. The other player skips. The two sequences end with the same hands,
board, row and position features. We also check that changing the actual
discard to the first observed take leaves the viewer's input unchanged.

Across [2,048 such pairs](history-probe.jsonl), Mako gave identical
probabilities in each pair. The final history network changed its
highest-probability move in 26 pairs. The mean total variation distance
between the two action distributions was 0.0149 (median 0.0070). The
network reacts to the order of these events. This check cannot say
whether the changes are good moves or explain the match scores.

## Reproduction

Build the [native wheel](kahuna_rs/README.md#build) on each machine and
set `WHEEL` to its path. The training code was 9ec7b60, with Linux
x86-64-v3, Python 3.12 and PyTorch 2.12.1 with CUDA 13.0. For the full
study use 4286746 or later. The [position run](MOVE_TRAINING.md#reproduction)
provides the intermediate Mako checkpoints. For the two final tests,
the released Mako weights are sufficient. Use fresh output paths.

```sh
mkdir -p lab/selfplay
dir=lab/selfplay
export OMP_NUM_THREADS=4
uv run --no-project --python 3.12 --with torch==2.12.1 --with numpy \
    --with "$WHEEL" python -u -m lab.move_train --history --batch 1536 \
    --iterations 3200 --seed 37 --snapshots 100 400 800 1600 2400 \
    --out "$dir/history-37.pt" | tee "$dir/history-37.jsonl"
```

We evaluated on an Apple M4 with one OpenMP thread per process. Copy
the files to the same paths on the test machine. The early curve used
three workers through iteration 800 and seven thereafter. Some other
matches ran concurrently, so timings describe these workloads.

```sh
export OMP_NUM_THREADS=1
dir=lab/selfplay
run_study() {
    uv run --with "$WHEEL" python -m lab.move_study "$@"
}
for i in 100 400 800 1600 2400 3200
do
    suffix=-i$i
    if [ "$i" = 3200 ]; then suffix=; fi
    workers=7
    if [ "$i" -le 800 ]; then workers=3; fi
    run_study "$dir/history-37$suffix.pt" --pairs 400 --workers "$workers" \
        --seed 537 --opponent "move:path=$dir/moves-37-a$suffix.pt,weights=current" \
        --out "$dir/history-curve-i$i.jsonl"
done
run_study "$dir/history-37.pt" --opponent random --opponent greedy \
    --workers 7 --seed 539 --pairs 100 --out "$dir/history-sanity.jsonl"
uv run --with "$WHEEL" python -c '
from pathlib import Path
from lab.rollout_study import compare
for i, suffix in [(2400, "-i2400"), (3200, "")]:
    a = f"move:path=lab/selfplay/history-37{suffix}.pt,weights=current"
    out = Path(f"lab/selfplay/history-holdout-i{i}.jsonl")
    compare(f"history{i}", 8, out, None, 538, [(a, "mako-v1")], 80)'
for suffix in -i2400 ''
do
    run_study "$dir/history-37$suffix.pt" --opponent mako-v1 --seed 541 \
        --workers 8 --pairs 10000 --out "$dir/history-repeat$suffix.jsonl"
done
uv run --with "$WHEEL" python -m lab.history_probe mako-v1 \
    move:path=lab/selfplay/history-37.pt,weights=current
```

To check an earlier draw-order result, replace `history-37.pt` with the
corresponding snapshot. The probe uses seed 540. To play the local
history checkpoint in the lab, use
`uv run --with "$WHEEL" python -m lab.play --agent mako-v1 --agent move:path=lab/selfplay/history-37.pt,weights=current`.
