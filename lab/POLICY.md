# Fixed opponent policy for Kahuna

The model in [#37](https://github.com/clee704/meeple/issues/37) predicts
the default bot's replies better than a fresh 512-iteration search. It
lost to the default at 12 ms per move. In a [larger study](ROLLOUTS.md),
modeling only the opponent beat the default at 512 iterations and lost
at 60 ms. **Using the policy for both players in rollouts** beat the
default at both budgets. The [root-only comparison](ROLLOUTS.md#root-only-search)
also favors keeping UCB for the AI's later tree decisions at 60 ms and
20,000 iterations. The default stays unchanged. To try the
two-sided version, add `policy=1,rollout=policy` to an `rs:` spec without
`mo`, `ov` or `cheat`. Use `policy=1` alone for the opponent-only version.

The root samples a deal as usual. In the tree and rollouts, the opponent
samples a legal action from a fixed network using its own observations.
The simulation applies the action in that same deal. The root's rewards
never update this policy. The full-state leaf net still evaluates the end of a rollout.
A separate random stream samples each reply. The search caches the first
4,096 opponent distributions in the tree and samples afresh on every
visit. Rollouts reuse a buffer and compute the distribution directly.

The first 16 inputs encode the action kind and the position. For adjacent
legal moves of the same kind, the network computes their contribution to
the first layer once. It then adds the features of each move's islands in
the original order, preserving the floating-point sums. See the
[speed and equivalence checks](ROLLOUTS.md#faster-two-sided-search).

The model uses a summary of the mover's history. It remembers the other
seat's face-up takes since the last shuffle, losing their order and earlier
takes. It also groups some distinct moves, e.g. paying AA or AB to remove
the same bridge can give identical inputs. The two hidden-hand examples
from [the review](https://github.com/clee704/meeple/pull/40#discussion_r4972825666)
and a private discard give identical probabilities within each pair.
Changing a public take changes the probabilities even after a refill
makes the rows identical again.

## Training

One 44–32–16–1 ReLU network scores each legal action.
A softmax over the scores gives the distribution. To predict the move the
search actually plays while retaining some of its alternatives, the training
target gives 75% weight to that move and 25% to normalized visits.
The six NN4 round-robin logs (seeds 401–406) provided 694,112 decisions in
6,471 training games and 78,250 in 729 validation games. The split uses
CRC32 of the action bytes modulo 10, with zero for validation. Epoch 12
had the lowest validation log loss (1.536 nats). Evaluation logs had no
complete games in common with these logs.

## Prediction

Each predictor sees the same recorded hand for one randomly selected
reply per game. This isolates the choice of move.
In matches the policy sees a sampled hand. Each cell gives the top choice
match rate (ties split credit) and mean log loss in nats (lower is better).

| Target bot | Seed | Games | Uniform | Independent 512 | Fixed policy |
|---|---|---:|---:|---:|---:|
| Default | 417 | 500 | 10.8% / 2.423 | 34.2% / 2.257 | 39.4% / 1.731 |
| #40, ov=0.25 | 417 | 500 | 10.5% / 2.446 | 35.6% / 2.272 | 42.3% / 1.682 |
| Default | 418 | 1,200 | 10.8% / 2.410 | 34.3% / 2.243 | 41.2% / 1.684 |
| #40, ov=0.125 | 418 | 1,200 | 10.2% / 2.445 | 35.0% / 2.275 | 40.0% / 1.726 |

On the first row, [#40's internal predictor](https://github.com/clee704/meeple/issues/37#issuecomment-7829956664)
previously scored 26.6% / 2.452. On seed 418 against the default, the
policy gained 6.9 percentage points over independent search (approximate
paired 95% interval 3.6 to 10.3 points). These logs measure related bots.
Human play remains untested.

## Initial playing strength tests

The matches ran on a Mac with NN4, c=2, MAST epsilon 0.25 and nst=4.
Each pair swaps seats on the same opening deal and random streams.
Draws count half. The approximate 95% intervals use the standard error
of the pair means. The split control sets `mo=1,ov=0.000001`, so the
search uses #40's split code with zero opponent training blocks.

| Budget per move | Control | Seed | Policy W–L–D | Score (95% interval) |
|---|---|---:|---:|---:|
| 512 iterations | Default | 422 | 156–144–0 | 52.0% (46.8–57.2) |
| 12 ms | Default | 424 | 133–267–0 | 33.3% (28.5–38.0) |
| 12 ms | #40, ov=0.25 | 424 | 106–292–2 | 26.8% (22.5–31.0) |
| 12 ms | Split, no training | 424 | 92–308–0 | 23.0% (19.1–26.9) |
| 60 ms | Default | 425 | 57–71–0 | 44.5% (36.3–52.7) |

At 512 iterations the policy also won all 120 games each against greedy
and random (seed 423). The first implementation (991a424) scored 18.5%,
15.6% and 13.8% in the three 12 ms comparisons (seed 421). Specializing
the network's inner loop (c4de1c9) cut the time for 2,000 iterations
from 30.8 to 15.4 ms on 50 logged positions, still above the default's
5.9 ms. The benchmark used the first 50 games of the seed-401 log,
decision number (31 × game offset) modulo the number of searches, and
the median of three times for the batch. All 5,356 reply distributions
in those games and 150 seeded searches matched across the optimization. Timed results depend
on machine load. The [rollout study](ROLLOUTS.md) uses fresh games
to resolve the 512-iteration and 60 ms comparisons.

## Reproduction

Use the release wheel as in [Running](NOTES.md#running). The trainer also
needs PyTorch and NumPy. It compares the exported model with Rust before
writing it. The commands below assume the original self-play logs are
in `lab/selfplay`. For each prediction run, add `--side a` for the #40
target. The match script uses `lab.tournament.play_game` and prints
paired results separately from the Elo ladder.

    python -m lab.policy_train 'lab/selfplay/rr4-*.jsonl' --out lab/selfplay/retrained.bin
    python -m lab.policy_eval lab/selfplay/k37s6-ov0.25-vs-def-20k-b.jsonl
    python -m lab.policy_eval lab/selfplay/k37s6-ov0.125-vs-def-20k.jsonl --count 1200
    python -m lab.policy_matches default --iterations 512 --pairs 150 --workers 3 --seed 422
    python -m lab.policy_matches random greedy --iterations 512 --pairs 60 --seed 423
    python -m lab.policy_matches default ov split --seed 424
    python -m lab.policy_matches default --seconds 0.06 --pairs 64 --workers 3 --seed 425
