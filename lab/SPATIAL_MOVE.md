# Testing 32 moves of spatial history in Kahuna

Does adding 32 moves to a fixed transformer improve direct play? The
[earlier study](MOVE_SERIES.md) adds cross-attention and 56,864 weights.
It addresses a different question. Keep its checkpoints and scores separate.

## What follows the paper

[Ataraxos](https://www.nature.com/articles/s41586-026-11036-y) plays
Stratego. Its [supplement, S2.2 and Table S10](https://static-content.springer.com/esm/art%3A10.1038%2Fs41586-026-11036-y/MediaObjects/41586_2026_11036_MOESM1_ESM.pdf#page=10)
and [implementation](https://github.com/AtaraxosAI/stratego/blob/92db29e8ffc323b1b8a2804b5c3f84695d036b05/pyengine/networks/move_transformer.py#L67-L144)
specify the move network. Our [implementation](spatial_move.py) uses
the same encoder and policy and value equations.

* One column per player action records −1 at the source and +1 at the
  destination. The [history kernel](https://github.com/AtaraxosAI/stratego/blob/92db29e8ffc323b1b8a2804b5c3f84695d036b05/src/env/cuda/infostate_kernels.cu#L19-L75)
  puts the newest move last and pads on the left with zeros.
* A linear projection maps each location to 384 numbers. Prepend a
  zero vector for the value token and add learned positions initialized
  with a truncated normal distribution (standard deviation 0.1).
* Each of eight blocks adds self-attention over normalized tokens
  (8 heads of width 48), then a feedforward network on normalized tokens
  (384 → 1,536 → 384 with ReLU). Both additions are residual connections.
  Dropout is zero. Layer normalization follows the last block.
* For each action, take the dot product of its source query and destination
  key, divide by √384, mask illegal actions and apply softmax. A separate
  projection of the value token gives win, loss and draw logits. Both
  seats sample the same policy from their own observations.
* [Training](move_train.py) uses the [published settings](https://static-content.springer.com/esm/art%3A10.1038%2Fs41586-026-11036-y/MediaObjects/41586_2026_11036_MOESM1_ESM.pdf#page=13)
  for clipped PPO, the old-policy penalty, decay schedules, return
  targets, advantage filtering and gradient clipping. Each iteration
  shuffles the selected simulator steps for one epoch. AdamW uses zero
  weight decay. The [buffer](https://github.com/AtaraxosAI/stratego/blob/92db29e8ffc323b1b8a2804b5c3f84695d036b05/pyengine/core/buffer.py#L164-L192)
  gives 202 steps initially and 200 fresh steps after that. Evaluation uses
  the exponential moving average with decay 0.999 per training iteration.

## Where Kahuna differs

The 31 locations are 12 islands, 12 copies for payments, three face-up
slots, the deck, hand, discard and turn. They replace Stratego's 92
playable squares. Each location has 31 position fields and 32 moves.
The signed columns record player actions only. Setup, blind card
identities, refills and reshuffles have no separate channels. Their
visible consequences enter through the expanded position, which already
includes counts of public takes since the shuffle. The comparison
therefore measures the extra value of action order and identities beyond
that summary. A slot number alone cannot recover every earlier card or
the actor at every step.

For the ALOA–BARI bridge, spending ALOA encodes ALOA → BARI and
spending BARI reverses the pair. Removing it with two ALOA cards uses
ALOA′ → BARI. Two BARI cards use BARI′ → ALOA. One of each uses
ALOA′ → BARI′. The remaining actions use deck or row slot → hand,
hand → turn for skipping, and island → discard. An opponent's private
discard always uses hand → discard. All 152 policy actions have unique
pairs. The [tests](test_spatial_move.py) check masking, direction, order,
truncation across reshuffles, history ablation and both output heads.

Kahuna deals cards randomly and a seat can act several times in a row.
The trainer carries unfinished decisions to the next batch by seat and
game and uses only ready targets for the 75th percentile. It stores
uncompressed log probabilities. The paper's reference distribution
chooses a movable source uniformly, then a legal destination uniformly.
The [released code](https://github.com/AtaraxosAI/stratego/blob/92db29e8ffc323b1b8a2804b5c3f84695d036b05/pyengine/core/rl.py#L565-L578)
also supports uniform legal actions and defaults to that setting.
We follow the paper's description in training and in optional search.
The source groups depend on the Kahuna mapping above.

This tests the move learner on one GPU at a reduced training budget.
The paper used 16 GPUs. Setup learning, a separately trained belief
model and decision-time search fall outside this comparison.

## Fixed comparison

Both arms have 14,530,179 parameters, the same initialization per seed,
1,536 environments, and 3,200 iterations (983,043,072 fresh decisions
per run). The control zeroes the 32 columns. Both receive the same
position fields and action mask. Self-play trajectories may diverge.
Compare only the final averaged policies on 2,500 deals per seed, each
played with swapped seats. Record per-seed score (one point per win,
half per draw), 95% intervals over paired deals, and time per call.
Report the equal-weight mean of the three training seeds and the
variation between seeds. Deal intervals describe frozen agents and
cannot establish generalization across training seeds.

From the repository root on Linux, set `WHEEL` to the path of the
[native wheel](kahuna_rs/README.md#build) and run in Bash with a fresh
output directory. Intermediate checkpoints are for diagnosis only.

```bash
set -eo pipefail
out=lab/selfplay/spatial32
mkdir -p lab/selfplay
mkdir "$out"
run_spatial() {
  uv run --no-project --python 3.12 --with torch==2.12.1 --with numpy \
    --with "$WHEEL" python -u -m "lab.$@"
}
for seed in 61 62 63; do
  export OMP_NUM_THREADS=4
  for arm in moves control; do
    extra=()
    if [[ "$arm" == control ]]; then extra=(--without-moves); fi
    stem="$out/$arm-s$seed"
    run_spatial move_train --spatial "${extra[@]}" --seed "$seed" --iterations 3200 \
      --snapshots 100 400 800 1600 2400 --out "$stem.pt" | tee "$stem.jsonl"
    sha256sum "$stem"*.pt > "$stem.sha256"
  done
  export OMP_NUM_THREADS=1
  run_spatial move_study "$out/moves-s$seed.pt" --ema --workers 4 --pairs 2500 \
    --seed "$((600 + seed))" --opponent "move:path=$out/control-s$seed.pt,weights=ema" \
    --out "$out/paired-s$seed.jsonl"
done
```

## Implementation checks

With identical weights and Kahuna features, the [authors' encoder](https://github.com/AtaraxosAI/stratego/blob/92db29e8ffc323b1b8a2804b5c3f84695d036b05/pyengine/networks/transformer_basics.py)
and move heads agreed with our network to within 0.0000004 absolute
probability on 128 decisions per arm (CPU, float32, seed 41). This
check used their forward methods with the math attention backend,
our 31 locations and our legal-action mapping. It bypassed both
game-specific input encoders. It checks the numerical translation of
the transformer, independently of the tests of the Kahuna encoding.

A separate CPU run used eight environments, two iterations per arm and
six paired deals. It verified training, saving, loading and paired play.
Those games do not estimate playing strength.
