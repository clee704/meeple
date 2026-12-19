# Checking Gravel on Kuhn poker

The [Kahuna experiment](PLANNING.md) kept the policy and evaluator fixed.
Here we can check both the exact search and a learned continuation against
an independent exploitability calculation. We use the verified native
[Kuhn engine](../meeple/games/kuhn/RULES.md). The
[Gravel paper](https://openreview.net/forum?id=RIlBGF1FLf) used Liar's
Dice and poker endgames for controlled tests. Kuhn gives us a smaller
validation case with a known equilibrium and a single nonterminal history
at depth two. These numbers do not reproduce the paper's benchmark scores.

## Results

Exploitability is half the sum of both players' best-response gains in
the **unregularized** game, in chips per hand. Lower is better. Uniform
play has exploitability 11/24. The test suite also checks a strategy at
which both gains vanish and seat zero's value is −1/18.

At α = 0.03 and η = 0.1, the following searches use a uniform initial
policy and no training. The two-step version computes the optimal
regularized continuation analytically and re-solves there after averaging.

| Updates | Full tree | Two steps with analytic continuation |
|---:|---:|---:|
| 16 | 0.197776 | 0.181025 |
| 64 | 0.096436 | 0.100662 |
| 1,024 | 0.011214 | 0.011465 |
| 8,192 | 0.004981 | 0.004999 |
| 131,072 | 0.004138 | 0.004139 |

Step size mattered. At α = 0.01 and 8,192 updates the two-step solver
scored 0.044245 at η = 0.5 and 0.005070 at η = 0.05. At the smaller
step size and 131,072 updates the two depths reached 0.001503 and
0.001493 respectively. The [complete sweep](gravel-exact.jsonl)
includes the poor settings. An exact tree traversal still leaves
optimization error and a finite regularization penalty.

### Learned public-belief values

We trained **separate networks from scratch** for 16 and 64 updates per
search, with the same α = 0.03 and η = 0.1 as the table above. Each
entry below averages three training seeds (37, 38, 39). The resolved
control replaces the learned value at every cutoff with a fresh K-step
solution using that same policy network. It still has finite search error.

| Training epochs | 16 learned | 16 resolved | 64 learned | 64 resolved |
|---:|---:|---:|---:|---:|
| 0 | 0.222029 | 0.186220 | 0.228796 | 0.090686 |
| 100 | 0.084451 | 0.083854 | 0.028938 | 0.017161 |
| 500 | 0.047975 | 0.045187 | 0.004644 | 0.004459 |
| 1,000 | 0.020485 | 0.018687 | 0.004260 | 0.004563 |
| 2,000 | 0.006500 | 0.006338 | 0.004274 | 0.004201 |
| 4,000 | 0.004277 | 0.004234 | 0.004629 | 0.004134 |

At epoch 4,000 the learned scores ranged from 0.003754 to 0.004610 for
16 updates and 0.004516 to 0.004689 for 64. The longer searches improved
earlier in training. These runs do not establish a preference between
budgets. They use different training compute, and the final differences
are small relative to variation across seeds. [Per-seed curves](gravel-expert.jsonl)
include the errors in predicting the six continuation values at the
deployed belief. The first 1,000 epochs of the 16-update experiment were
also run separately and reproduced all recorded values.

## What the checks cover

* [Exact search](gravel_kuhn.py) traverses all six deals. At each
  information set it weights the other player's cards by chance and
  their reach. The acting player's own reach cancels. It calls the same
  Rust mirror update and KL backup as Kahuna, in the acting player's
  units. Both policies change synchronously. Sequence averaging weights
  an action by the player's own earlier reach before normalization.
* [Expert iteration](kuhn_expert.py) searches two actions from the
  initial deal. Check then bet is the only nonterminal cutoff. The public
  belief supplies both conditional distributions over possible opposing
  cards for every private rank. The value network returns seat zero's
  utility conditional on each possible hand of either player. The root
  and responder backups use their respective conditionings. Injecting
  exact conditional values reproduces direct world-by-world backups.
* We train on successors of the averaged search and a random intermediate
  iterate. The boundary has just one action remaining, so its K updates
  have a closed form that we test against explicit iteration. The two
  replay buffers each hold 256 examples. Each epoch performs four Adam
  updates with 32 examples from each buffer. The policy loss is soft
  cross-entropy and the value loss is mean squared error. The MLPs
  concatenate GELU activations and use width 64.
* We adapted §4 to this tiny game. We enumerate the tree, train values
  only at the queried boundary, keep the temperature fixed and use Adam
  throughout. This leaves open how well sampled reaches, deeper cutoffs
  and learned values work on Kahuna. The test also cannot validate
  Kahuna's historical card sampler.
* Evaluation enumerates all 64 pure replies per seat, with the same
  action in indistinguishable deals. OpenSpiel 1.6.15 independently
  checked all 168 exact evaluations and 108 learned or resolved evaluations.
  The largest absolute discrepancy was below 2.5 × 10⁻¹⁶. OpenSpiel is
  optional and only used for this cross-check.

## Reproduction

Build a [release wheel](kahuna_rs/README.md#build) at f62cde0 or later and
set `WHEEL` to its path. Run from the repository root. Remove `--oracle`
to omit the independent check. Some sweep points overlap and identical
rows are stored once.

```sh
solve_kuhn() {
    uv run --with "$WHEEL" python -m lab.gravel_kuhn --oracle "$@"
}
solve_kuhn --eta 0.5 --steps 0 2 128 1024 8192
for eta in 0.005 0.01 0.02 0.05 0.1 0.2
do
    solve_kuhn --eta "$eta" --steps 1024 8192
done
for eta in 0.01 0.02 0.03 0.05 0.08
do
    solve_kuhn --alpha 0.003 0.01 --eta "$eta" --steps 8192 32768 131072
done
solve_kuhn --alpha 0.03 --eta 0.1 --steps 0 2 16 64 128 1024 8192 131072
for k in 16 64
do
    uv run --with "$WHEEL" python -m lab.kuhn_expert --oracle --steps "$k" --epochs 4000
done
```
