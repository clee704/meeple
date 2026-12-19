# Kahuna move training on one GPU

The home server has enough capacity for the first stage of the
[search study](PLANNING.md). Use the RTX 5070 for batched self-play
and the CPU for tests. Start with 1,536 simultaneous games. Doubling the
batch yielded a modest throughput gain and changed the number of samples
behind each gradient step. The larger network fit comfortably too.

## Measured throughput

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
* This pilot uses a smaller architecture, a single GPU and a Kahuna
  observation summary. The seat-specific setup policy from Stratego
  has no analogue here. The output checkpoint contains only the moving
  average for evaluation. After 100 iterations it still carries about
  90% of its initialization weight.

This is a capacity test. It does not measure playing strength or the cost
of training an autoregressive belief network, search, tournaments or
Gravel's public-belief expert iteration. Measure each of those separately
before deciding whether to rent capacity. Next, compare policy strength
at multiple checkpoints and across seeds before fixing a training budget.

## Reproduction

Build a release [wheel](kahuna_rs/README.md#build) from 03187f4. The
Linux wheel used x86-64-v3. Set `WHEEL` to the local wheel path.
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
```

For the local CPU check, use the native wheel and run
`train_moves --device cpu --batch 128 --iterations 3`. CUDA timing and
training trajectories can vary across runs.
