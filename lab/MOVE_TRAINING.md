# Kahuna move training on one GPU

One RTX 5070 trained a shared move policy from scratch in **77.9 minutes**.
The two seats learned by self-play. At evaluation the policy samples
a legal move directly. It uses no tree, rollouts or opponent-hand
samples. On [fresh deals](#fresh-deals) this policy scored **66–68%**
against the two [older searches](PLANNING.md) at their larger budgets.
The policy took 0.56 ms per call and the searches took 66–74 ms.
The final current policy is playable as **mako-v1** in the [lab
lobby](NOTES.md#running). It also serves as a baseline for measuring
the value of adding search to this network.

## Mako v1 against the 20,000-iteration agents

Mako scored 70.67% against the highest-rated opponent and 75.00% against
the lobby default. The two [rated matches](results/2026-12-19.jsonl)
put Mako first on the ladder at **2,833 Elo** (approximate 95% margin
±107, two opponents). The earlier leader's pre-match rating was 2,675.

| Opponent | Wins by seat (of 300 each) | W / L / D | Score | Adjusted interval | Mako / opponent ms |
|---|---:|---:|---:|---:|---:|
| NN4, 25% opponent-view worlds | 234 / 190 | 424 / 176 / 0 | 70.67% | 66.04–74.90% | 0.6 / 137.8 |
| NN4, lobby default | 242 / 208 | 450 / 150 / 0 | 75.00% | 70.54–78.98% | 0.5 / 97.7 |

The [experimental v3 tree](mako-tree.jsonl) at 20,000 iterations came
closer. Mako scored **59.88%** (239 wins, 160 losses, one draw) in 200
paired deals, taking 0.59 ms per action to the tree's 310 ms. The
adjusted interval was 50.58–68.48%. The result cleared the stopping
threshold narrowly. This sequential test stays outside the rated ladder.

The [protocol](https://github.com/clee704/meeple/issues/37#issuecomment-7872348069)
allocated 5% error across three comparisons. The first two each used 600
independent deals, alternating seats, with a two-sided 98.33% Wilson
interval. The raw tournament rows retain their ordinary 95% intervals.
For the third we used the [same stopping rule as the earlier matches](#fresh-deals)
with a threshold of 120 per tail.
Timing includes forced actions and excludes loading. Other CPU work
overlapped these matches. Each opponent used a fixed iteration count.

The tournament used the raw spec on 53bc8fb before the catalog assigned
a name. The ladder resolves that spec on load. The [inference file](nn/mako-v1.pt)
in c07f16f matches all 620,571 current parameters exactly. Run
`python -m lab.versions mako-v1` for the spec. To reproduce the games
with the native wheel, run from the repository root. Each tournament
appends a row to the ladder, so use a separate checkout for repeats.

```sh
export OMP_NUM_THREADS=1
uv run --with "$WHEEL" python -m lab.tournament mako-v1 \
    nn4-search-20k-c2-mo-ov0.25-mast0.25-nst4-exact --games 600 --workers 8 --seed 534
uv run --with "$WHEEL" python -m lab.tournament mako-v1 \
    nn4-search-20k-c2-mast0.25-nst4-exact --games 600 --workers 8 --seed 535
mkdir -p lab/selfplay
uv run --with "$WHEEL" python -c '
from pathlib import Path
from lab.plan_study import TREE
from lab.rollout_study import compare
from lab.versions import spec
tree = TREE.replace("iterations=960", "iterations=20000")
compare("position20k", 8, Path("lab/selfplay/position-tree.jsonl"),
        None, 536, [(spec("mako-v1"), tree)], 120)'
```

## Playing strength

At each checkpoint we freeze the current weights and their exponential
moving average (EMA). Each table entry scores 400 games on 200 deals,
playing each deal from both seats. A draw counts as half. Times are
cumulative minutes of training, including the first iteration.

| Iteration | Minutes | Current vs greedy | vs tree 64 | vs tree 960 | vs paired 840 | vs EMA |
|---:|---:|---:|---:|---:|---:|---:|
| 100 | 2.44 | 94% | 15.38% | 0.75% | 0.75% | 100% |
| 400 | 9.67 | 100% | 90.50% | 14.25% | 14.75% | 100% |
| 800 | 19.41 | 100% | 97.75% | 46.75% | 42.25% | 99.75% |
| 1,600 | 38.81 | 100% | 99.50% | 64.13% | 64.50% | 87.75% |
| 2,400 | 58.22 | 100% | 99.88% | 75.75% | 68.13% | 58.63% |
| 3,200 | 77.85 | 100% | 100% | 85.00% | 79.50% | 56.00% |

| Iteration | EMA vs random | vs greedy | vs tree 64 | vs tree 960 | vs paired 840 |
|---:|---:|---:|---:|---:|---:|
| 100 | 54.50% | 0.50% | 0% | 0% | 0% |
| 400 | 86.50% | 6.50% | 0% | 0% | 0% |
| 800 | 99.00% | 40.50% | 5.00% | 0% | 0% |
| 1,600 | 100% | 100% | 89.75% | 22.38% | 25.00% |
| 2,400 | 100% | 100% | 99.75% | 63.88% | 57.25% |
| 3,200 | 100% | 100% | 100% | 77.38% | 74.00% |

The current weights won all games against random and first passed both
the 960-iteration tree and 840-evaluation paired search at the
1,600-iteration checkpoint. The EMA starts from
the random initialization. Its coefficient on that initial parameter
vector is 0.999 raised to the iteration count, still 45% at 800 and
about 4% at 3,200. By then the direct score gap had narrowed considerably.

The [learning curve protocol](https://github.com/clee704/meeple/issues/37#issuecomment-7864967370)
uses one training seed (37) and the same deals at every checkpoint.
Seed 530 covers random, greedy, the small tree and the direct comparison
between weights. We [added the stronger controls](https://github.com/clee704/meeple/issues/37#issuecomment-7865096790)
on seed 532 after the current weights passed the small tree at 400.
The [match records](move-matches.jsonl) include approximate 95% intervals
from the standard error across pairs, unadjusted for multiple comparisons.
A null interval means all pairs had the same score. There were 26,400
games across the 66 fixed-size matches.

The run completed 9,280,452 games and 992,870,400 player decisions.
Collection took 2,341.2 seconds. Updating the network 643,636 times on
248,217,688 selected positions took another 2,330.1 seconds. Including
warm-up, that is 212,548 decisions per second. Peak reserved GPU memory
was 2,278 MiB. The [training log](move-learning.jsonl) gives the
configuration, then totals, average loss and peak reserved memory per
100 iterations. The checkpoint rows include SHA-256 digests of the
original files. The full checkpoints stay in the local `lab/selfplay/`
directory. [Mako v1](nn/mako-v1.pt) contains the final current weights
and model dimensions with the EMA removed. The named agent selects
`weights=current`. See [Running](NOTES.md#running) to play it.

### Fresh deals

We [fixed the final test](https://github.com/clee704/meeple/issues/37#issuecomment-7865283792)
before evaluating the 1,600, 2,400 and 3,200 checkpoints. Every row
shows the current policy at iteration 3,200. Timing is milliseconds
per call, including forced actions and excluding model loading.

| Opponent | Pairs | Score | Simultaneous interval | Policy ms | Opponent ms |
|---|---:|---:|---:|---:|---:|
| Paired, 840 evaluations | 200 | 77.63% | 69.53–84.71% | 0.53 | 13.29 |
| Tree, 960 iterations | 200 | 78.00% | 70.50–84.79% | 0.53 | 14.84 |
| Paired, 4,200 evaluations | 200 | 67.88% | 58.72–76.15% | 0.56 | 66.32 |
| Tree, 4,800 iterations | 200 | 66.38% | 57.65–74.45% | 0.56 | 74.46 |
| EMA at 3,200 | 700 | 55.64% | 50.70–60.61% | 0.47 | 0.47 |

The [3,000 games](move-holdout.jsonl) used seed 533 and the
[paired sequential test](ROLLOUTS.md#design-and-reproduction) with a
per-tail threshold of 200 for 95% simultaneous coverage across five
matches. We checked after 200 pairs and every 100 additional pairs,
stopping a match when the interval excluded 50% or lay wholly inside
47–53%. Each row in the data is cumulative. Scores at stopping can
overstate the effect. The lower bound against the EMA cleared 50% by
less than one point.

These tests measure the strength of individual checkpoints against agents
using the older v3 policy and NN4 leaf. They cannot isolate the effect
of adding search to the new policy or estimate variation across training
seeds. They also leave Ataraxos's separate belief training and its use
in search untested. The [Gravel validation](GRAVEL.md) measures
exploitability in a different game.

## Throughput pilot

Each run starts from fresh weights with seed 37. One iteration plays
202 player actions per game and trains for one epoch on the selected
positions. Counts include forced moves and exclude automatic draws.
Collection includes simulation, batched inference, transfers and target
construction. Learning includes optimization and updating the moving
average. Timings exclude process startup and checkpoint writing.

| Hardware | Parameters | Games in parallel | Iterations | Decisions/s | Peak reserved |
|---|---:|---:|---:|---:|---:|
| M4 CPU | 620,571 | 128 | 3 | 12,282 | — |
| RTX 5070 | 620,571 | 128 | 5 | 26,614 | 248 MiB |
| RTX 5070 | 620,571 | 512 | 5 | 103,528 | 680 MiB |
| RTX 5070 | 620,571 | 1,536 | 5 | 208,927 | 2,274 MiB |
| RTX 5070 | 620,571 | 3,072 | 6 | 238,135 | 4,924 MiB |
| RTX 5070 | 4,789,915 | 1,536 | 6 | 80,549 | 3,452 MiB |
| RTX 5070 | 620,571 | 1,536 | 100 | 214,292 | 2,276 MiB |

Throughput divides all decisions after the first iteration by their
combined elapsed time. The peak includes the first iteration and measures
the PyTorch CUDA allocator. The driver, runtime and other processes use
additional memory. The server's GPU has 12,227 MiB. The CPU row uses the
Mac's CPU with four OpenMP threads. [Raw measurements](move-pilot.jsonl)
start each run with its configuration, then give one row per iteration.

The sustained run completed 253,219 games in 145.3 seconds
including warm-up. It generated 31,027,200 player decisions, selected
7,756,801 of them and applied 20,171 optimizer updates.
Collection took 72.3 seconds and learning took 73.0 seconds.
At this rate, one billion decisions would take 1.30 hours. The
larger model would take about 3.5 hours at its short-run rate. These
projections cover only move learning. The number of decisions needed
for a strong agent is still unknown.

## Method and limits

[move_train.py](move_train.py) adapts the move learner in
[Ataraxos, supplement §§S3.2 and S3.4](https://static-content.springer.com/esm/art%3A10.1038%2Fs41586-026-11036-y/MediaObjects/41586_2026_11036_MOESM1_ESM.pdf#page=9).
Both seats use the same transformer. The [Rust simulator](kahuna_rs/src/selfplay.rs)
supplies one turn token, twelve island tokens and a legal-action mask.
Its inputs summarize the acting seat's information. Setup is a chance deal.
After each game the simulator reports the winner with the engine's
tiebreak and deals a new game in that slot.

* The policy and outcome heads predict legal moves and win/loss/draw
  probabilities. Each seat's next decision can follow immediately or
  come several actions later. We compute returns along that seat's own
  sequence with λ = 0.5 for advantages and 0.8 for outcomes. A final
  decision without a successor or terminal result gets zero advantage.
* Retain the highest quartile of absolute advantages with magnitude at
  least 0.01. Make one Adam update per nonempty simulator step using
  the clipped policy loss, KL penalties to the collection policy and
  uniform legal moves, and the outcome cross-entropy. Use the schedules
  and gradient clip from Table S7. Update the evaluation weights with
  decay 0.999 after each iteration.
* The throughput pilot saved only the average. The longer run saves
  both sets of weights for evaluation. Mako v1 uses the current weights.

### How closely does Mako follow Ataraxos?

Mako adapts the **move learner**. The [paper](https://www.nature.com/articles/s41586-026-11036-y)
also trains a separate model of hidden information and uses it to
search at play time. The [Stratego supplement, §§S2.2–S3.7](https://static-content.springer.com/esm/art%3A10.1038%2Fs41586-026-11036-y/MediaObjects/41586_2026_11036_MOESM1_ESM.pdf#page=10)
gives the details for that game.

| Component | Ataraxos in Stratego | Mako v1 in Kahuna |
|---|---|---|
| Setup | Learned placements | Random deal under the rules |
| Observation | Board features and the last 32 moves | [Position summary](HISTORY.md#input-audit). The second model adds the entire observed game. |
| Move transformer | 8 layers, width 384, 8 heads, 14.7M parameters | 3 layers, width 128, 4 heads, 620,571 parameters |
| Move training | 16 GPUs, regularization toward uniform piece choice then uniform move for that piece | 1 GPU, regularization toward uniform legal actions |
| Evaluation | Moving average of the weights | Final current weights |
| Belief | Separate generative model trained on final self-play | None in the playable agent |
| Choosing a move | Sample hidden configurations, evaluate moves by rollout and value, update the root policy once | Sample the legal policy directly. The outcome head trains alongside it and has no role in choosing the move. |

The [earlier search experiment](PLANNING.md#design-and-reproduction)
implements the regularized root update with a v3 rollout policy, NN4
leaf evaluator and a scorer that reweights candidate hands. Mako does
not call it. A full Kahuna adaptation still needs a model trained on
final-policy games to sample consistent hidden cards from the mover's
observations. Then use the move network for both players' rollouts and
its value head for the leaves. Compare that search against the same
frozen policy alone, reporting strength and time per decision. The
paper's 1,000 rollouts of depth 40 are Stratego settings.

## Reproduction

Build a release [wheel](kahuna_rs/README.md#build) and set `WHEEL` to
its path. The throughput pilot used 03187f4. The longer training run used
22c9e19 with the x86-64-v3 simulator from f7b1c64. Use ac5663d or later
to run the whole experiment, including the tests on fresh deals.
The GPU runs used PyTorch 2.12.1 with CUDA 13.0 and bfloat16 autocast.
Use a new output path for each checkpoint.

```sh
export OMP_NUM_THREADS=4
train_moves() {
    uv run --no-project --python 3.12 --with torch==2.12.1 --with numpy \
        --with "$WHEEL" python -m lab.move_train "$@"
}
for n in 128 512 1536
do
    train_moves --batch "$n" --iterations 5
done
train_moves --batch 3072 --iterations 6
train_moves --batch 1536 --width 256 --layers 6 --iterations 6
mkdir -p lab/selfplay
train_moves --batch 1536 --iterations 100 --out lab/selfplay/check-moves.pt
train_moves --seed 37 --batch 1536 --iterations 3200 --snapshots 100 400 800 1600 2400 \
    --out lab/selfplay/moves-37-a.pt | tee lab/selfplay/moves-37-a.jsonl
```

For the local CPU check, use the native wheel and run
`train_moves --device cpu --batch 128 --iterations 3`. CUDA timing and
training trajectories can vary across runs.

For evaluation copy the weights to the test machine and use its native
wheel. The matches use Python 3.12, PyTorch 2.12.1 and one OpenMP thread
per worker on an Apple M4. The [agent](move_agent.py) samples a legal
action from each softmax without lookahead. The Rust encoder rebuilds
the same observation as in training. A forced action skips the network.

```sh
export OMP_NUM_THREADS=1
study_moves() {
    uv run --with "$WHEEL" python -m lab.move_study "$@"
}
dir=lab/selfplay
for i in 100 400 800 1600 2400 3200
do
    path=$dir/moves-37-a-i$i.pt
    if [ "$i" = 3200 ]; then path=$dir/moves-37-a.pt; fi
    study_moves "$path" --out "$dir/move-eval-s37-i$i.jsonl"
    study_moves "$path" --seed 532 --workers 7 --search --out "$dir/move-search-s37-i$i.jsonl"
done
study_moves "$dir/moves-37-a.pt" --workers 8 --holdout --out "$dir/move-holdout.jsonl"
```
