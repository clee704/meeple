# Position features, recent history and search in Kahuna

The [input audit](HISTORY.md#input-audit) identified three distinctions
that Mako v1 loses. The expanded position keeps both players' scores,
both sets of face-up takes since the last shuffle, and separate counts
for openly spent cards and the mover's own private discards. It retains
slot identity and score difference. Each of the 13 tokens now has 31
fields. Old checkpoints keep the original 29.

The recent model uses the same expanded position plus the last 32
player actions. A blind draw and its masked outcome occupy two event
tokens but count as one action. The window includes refills and
reshuffles following those actions. It excludes the initial deal.
At the opening a single padding token keeps the attention axis
nonempty. The two variants have 620,827 and 677,691 parameters.
This comparison measures the practical cost and benefit of adding
recent history. The extra capacity could also affect the result.

The [spatial comparison](SPATIAL_MOVE.md) holds the model size fixed
and encodes 32 signed moves as in Ataraxos. It uses separate checkpoints.

## Pilot with frozen Mako v1

A separate network trained on 1,024 Mako v1 games improved prediction
of the opponent's hand and face-down discards. On 256 held-out games
(26,385 decisions), average joint negative log likelihood fell from
2.106 to 1.961 nats, **6.85%**. The paired improvement was 0.144 nats
per decision (approximate 95% interval 0.124–0.164). Each game gets
equal weight after averaging over its decisions. The conditional Brier
score fell from 0.1162 to 0.1075. Both metrics favor smaller values.
The first of five epochs had the lowest loss on 128 validation games.

The pilot found no clear playing advantage from learned beliefs.
Both searches used Mako's policy and outcome head, 32 rollouts rounded
up to whole deals, and depth two including the candidate. Both won all
120 games against each of random and greedy. Each row below covers
200 paired deals on seed 558. The ordinary approximate 95% intervals
use the variation across deal pairs, without a multiple-test correction.

| First agent | Opponent | Score | Interval | Milliseconds per call |
|---|---|---:|---:|---:|
| Search with learned beliefs | Direct Mako | 43.88% | 39.21–48.54% | 13.97 / 0.44 |
| Search with card flow | Direct Mako | 48.38% | 43.79–52.96% | 12.81 / 0.45 |
| Search with learned beliefs | Search with card flow | 50.38% | 45.61–55.14% | 15.98 / 14.51 |

The [pilot records](move-search-pilot.jsonl) include a single opening
at 1,000 rollouts of depth 40. The two searches took 4.53 and 5.04
seconds. Other work overlapped these CPU runs. They establish that
the larger configuration runs, with no strength estimate at that cost.
The same file includes early checks of the expanded position policy
against the original position policy at equal iteration counts. Both
use training seed 37. At 100 iterations the expanded policy scored
24% on 100 paired deals. At 400 iterations it scored 45.75% on 200
paired deals (approximate 95% interval 40.95–50.55%) and won all 400
games against each of random and greedy. The later check reuses the
first 100 deals of seed 544. The main study uses separate seeds.

## What the belief model learns

The [training rows](kahuna_rs/src/belief_flow.rs) contain every player
decision from complete games. The encoder gets the original board
tokens and the mover's full masked history. An autoregressive decoder
generates the opponent's hand and private discard counts together,
island by island. Given a prefix of those counts, the card-flow filter
supplies the probabilities of legal next counts. The [network](move_belief.py)
adds learned corrections in log space. Training uses the true preceding
counts. Sampling uses the model's own preceding draws.

The completed counts determine the remaining pile composition.
The filter reconstructs a compatible earlier history conditional on
the counts, using its original hidden-discard assumptions. Its existing
state cap can lose rare assignments in discard-heavy games. Training
fails if the true assignment loses support. Keeping full visible
history in the belief network gives it access to more past information
than either move policy.

The [search](move_search.py) samples worlds once per decision, tries
every legal candidate in each and runs the same policy for both seats
from each mover's perspective. The leaf value is win probability minus
loss probability, signed for the root player. Terminal states use the
actual winner. We average over worlds and sample from one regularized
root update with the [Ataraxos coefficients](PLANNING.md#design-and-reproduction).

## Main study

The [selection protocol](https://github.com/clee704/meeple/issues/37#issuecomment-7874380188)
specifies three independent training seeds and 2,500 paired deals per
seed per comparison. It chooses recent history if its average score
against expanded position exceeds 51% and it wins on at least two seeds.
The [driver](move_series.py) uses seed 37 of the chosen architecture
to generate new games for belief training, validation and testing.
The [search protocol](https://github.com/clee704/meeple/issues/37#issuecomment-7874462981)
uses depth four, 64 rollouts, and a second baseline budget estimated
from separate timing games. Compare the measured times to judge the
quality of the time match. The tests against direct play and between
samplers use fresh deals and the [paired sequential rule](ROLLOUTS.md#design-and-reproduction).

## Reproduction

Run from the repository root with the [native wheel](kahuna_rs/README.md#build)
in `WHEEL`, Python 3.12, PyTorch 2.12.1 and NumPy. Use fresh paths.
The training run used 8aae880 on one RTX 5070. The CPU driver used
8df46ef and the corresponding updated wheel. The two processes can
run on separate machines sharing the same relative paths. The driver
checks each digest before opening a checkpoint.

```bash
set -eo pipefail
export OMP_NUM_THREADS=4
mkdir -p lab/selfplay
for seed in 37 38 39; do
  for variant in expanded recent32; do
    extra=()
    if [[ $variant == recent32 ]]; then extra=(--recent); fi
    stem=lab/selfplay/$variant-s$seed
    uv run --no-project --python 3.12 --with torch==2.12.1 --with numpy \
      --with "$WHEEL" python -u -m lab.move_train --expanded "${extra[@]}" \
      --seed "$seed" --batch 1536 --iterations 3200 --snapshots 100 400 800 1600 2400 \
      --out "$stem.pt" | tee "$stem.jsonl"
    sha256sum "$stem"*.pt > "$stem.sha256"
  done
done
```

Start the CPU driver with the updated wheel. Omit the wait option when
all six manifests exist. Results under the output directory include
the validation matches, selection, belief data and model, calibration
timings and cumulative search matches.

```sh
export OMP_NUM_THREADS=1
uv run --with "$WHEEL" python -m lab.move_series --workers 6 \
    --out lab/selfplay/move-series --wait-hours 16
```

To reproduce the smaller Mako pilot, use the updated wheel on CPU.
The pilot evaluated the test split separately after the run selected
its checkpoint. The current command includes this evaluation.

```sh
dir=lab/selfplay/mako-belief-pilot
mkdir -p "$dir"
export OMP_NUM_THREADS=4
generate_games() {
    uv run --with "$WHEEL" python -m lab.move_games --device cpu --batch 128 \
        --games "$1" --seed "$2" --out "$dir/$3.jsonl"
}
generate_games 1024 555 train
generate_games 128 556 valid
generate_games 256 557 test
uv run --with "$WHEEL" python -m lab.move_belief "$dir/train.jsonl" \
    --valid "$dir/valid.jsonl" --test "$dir/test.jsonl" --device cpu \
    --batch 512 --epochs 5 --seed 37 --out "$dir/pilot.pt"
export OMP_NUM_THREADS=1
uv run --with "$WHEEL" python -c '
from concurrent.futures import ProcessPoolExecutor
from itertools import repeat
from lab.policy_matches import play_pair, summarize
base = "move-search:path=lab/nn/mako-v1.pt,budget=32,depth=2"
learned = base + ",belief=lab/selfplay/mako-belief-pilot/pilot.pt"
with ProcessPoolExecutor(7) as pool:
    for a, b in [(learned, "mako-v1"), (base, "mako-v1"), (learned, base)]:
        print(a, b, summarize(list(pool.map(play_pair, repeat(a), repeat(b), repeat(558), range(200)))))
'
```
