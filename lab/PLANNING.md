# Paired rollouts for regularized search in Kahuna

**Recommendation.** Use `plan:method=paired,budget=840,eta=250` for the
next lab experiments. It samples hidden deals, tries the surviving moves
with the same rollout randomness on each deal, then drops the lower half
by perturbed score. It uses one shared policy and searches only at the
root. The ordinary tree remains competitive at the higher budget. No
live opponent, training pipeline or rated ladder entry changed.

The main result is efficiency. Against two tuned baselines, the simpler
method won at slightly lower average time. At **47% of their time** it
was within three percentage points of even in both matches. The 21 tests
cover 46,200 evaluation games. All comparisons below are between Kahuna
**search adaptations with fixed networks**. Training and generalization
outside this game remain open.

## Results

The score, interval and first timing in each row belong to the first
player listed, averaged over both seats. Timings are milliseconds per
call. Each pair is two games. The [design](#design-and-reproduction)
explains the simultaneous intervals, stopping rules and hardware.

### Main experiment

The candidate `race` uses a fixed random perturbation per move, coupled
rollouts and successive halving. It ranks challengers by their deficit
relative to its estimated uncertainty. The [main run](plan-main.jsonl)
used 840 evaluations and η = 250. The [larger run](plan-large.jsonl)
multiplied each side's work limit by five. Both ran on the server.

| Opponent | Pairs | Candidate score | Interval | ms per call |
|---|---:|---:|---:|---:|
| Ataraxos, original KL coefficients | 200 | 67.75% | 58.37–76.35% | 10.69 / 11.34 |
| Ataraxos, tuned η = 250 | 200 | 63.88% | 53.71–73.21% | 10.37 / 11.16 |
| Ataraxos, seven further actions | 200 | 62.88% | 52.63–72.30% | 10.54 / 11.08 |
| Gravel, two actions | 200 | 88.75% | 80.72–94.28% | 10.22 / 11.63 |
| Gravel, one action, history weights | 200 | 69.00% | 59.20–77.78% | 10.52 / 10.79 |
| Gravel, one action, learned weights | 400 | 57.94% | 50.49–65.08% | 10.44 / 11.14 |
| ISMCTS, policy v3, 960 iterations | 300 | 59.42% | 51.08–67.15% | 10.93 / 11.85 |
| 5× Ataraxos, tuned | 1,600 | 53.69% | 50.03–57.26% | 52.13 / 55.79 |
| 5× Gravel, two actions | 200 | 81.50% | 73.22–88.46% | 50.97 / 60.52 |
| 5× Gravel, one action, learned weights | 400 | 58.06% | 51.09–64.67% | 52.39 / 55.97 |
| 5× ISMCTS, policy v3, 4,800 iterations | 2,400 | 50.14% | 47.27–53.00% | 53.59 / 59.70 |

The larger Ataraxos comparison cleared 50% narrowly. The tree comparison
met the equivalence criterion (unrounded upper endpoint 52.996%).
The two-action Gravel result reflects severe sampling constraints. Only
eight outer deals and two inner deals fit the small budget. The stronger
one-action result motivates comparing against that cutoff too.

### Which changes matter?

Use the same policy, leaf model, η = 250 and α = 0.002 throughout.
`paired` drops the lower half by raw perturbed score. `halve` does that
with independent rollout streams. `coupled` shares streams but allocates
equally. All four use common hidden deals across actions.
The [allocation](plan-allocation.jsonl) matches ran on the server.
[Coupling](plan-coupling.jsonl), [ranking](plan-ranking.jsonl) and
[belief](plan-belief.jsonl) ran locally.

| First vs second | Pairs | Score | Interval | ms per call |
|---|---:|---:|---:|---:|
| Halving vs equal, independent streams | 300 | 58.33% | 50.15–65.99% | 10.88 / 11.51 |
| Halving vs equal, shared streams | 600 | 55.67% | 50.02–61.31% | 10.58 / 11.26 |
| Shared vs independent, equal work per action | 600 | 56.79% | 50.90–62.68% | 12.94 / 13.05 |
| Shared vs independent, halving | 500 | 57.00% | 50.72–63.16% | 12.14 / 12.20 |
| Standardized vs raw ranking | 2,400 | 49.97% | 47.18–52.76% | 11.15 / 11.12 |
| Learned vs uniform deal weights in race | 2,800 | 50.14% | 47.43–52.85% | 11.85 / 11.75 |

Both halving and coupling helped in direct matches. Some lower bounds
are close to even. These matches do not estimate an additive effect.
The two practical ties limit what we can credit to the extra ranking rule
or the learned weights. The latter tie applies to `race` at this budget.

### Simpler method on fresh deals

We dropped the standardized ranking, kept the learned weights and ran
a [repeat](plan-repeat.jsonl) and [half-cost test](plan-half.jsonl) locally.
Both opponents had 960 evaluations. The second Gravel update uses the
same estimated action values as the first.

| Paired evaluations | Opponent | Pairs | Score | Interval | ms per call |
|---:|---|---:|---:|---:|---:|
| 840 | Tuned Ataraxos | 200 | 60.50% | 52.17–68.55% | 12.35 / 13.34 |
| 840 | One-action Gravel, learned weights | 200 | 64.63% | 55.59–72.93% | 12.36 / 13.40 |
| 420 | Tuned Ataraxos | 4,000 | 50.91% | 48.85–52.97% | 6.30 / 13.50 |
| 420 | One-action Gravel, learned weights | 5,200 | 51.11% | 49.29–52.92% | 6.34 / 13.55 |

The half-cost results meet the prespecified ±3 point criterion. A smaller
gain or loss remains possible. The larger-budget rows above tested
`race`, so the simplified method's performance at 5× is still unknown.

## What each agent computes

All new planners use the same [policy v3](POLICY.md) for both players. Each policy
call sees that player's observation. A simulation resolves pending draws,
plays up to ten **additional** actions unless specified, and stops at the
next scoring change or terminal. At a cutoff it converts the full sampled
state's frozen NN4 logit to a signed value with tanh(logit/2). A terminal
returns the actual result in {−1, 0, 1}. All reported budgets count work
per non-forced decision. Tournament time per call includes forced moves.

Let p be the policy at the current information set, u uniform on legal
actions, and Q a vector of estimated signed returns to the mover. With
α = 0.002, β = 1/η and τ = α + β, the common update maximizes

    <π,Q> − α KL(π || u) − β KL(π || p).

Its solution has probabilities proportional to exp((Q + β log p)/τ).
The uniform term contributes a constant to all logits.

**Ataraxos.** [Sokota et al.](https://www.nature.com/articles/s41586-026-11036-y)
give the search in [§S3.7, equations 7–8](https://static-content.springer.com/esm/art%3A10.1038%2Fs41586-026-11036-y/MediaObjects/41586_2026_11036_MOESM1_ESM.pdf#page=17).
For B evaluations and m moves we take ceil(B/m) deals and try every move
once on each deal. The rollouts use independent randomness. Sample from
the updated policy. η = 50 matches the paper's KL coefficients. The
Stratego setup uses about 1,000 evaluations and depth 40 including the
candidate. We tuned rollout length for Kahuna. We also use a different
magnet and approximate the belief network by reweighting sampled hands.

**Gravel.** [Mohammadpour et al., §4](https://openreview.net/forum?id=RIlBGF1FLf)
solve a regularized game from a public belief state. Our two-action search
uses two synchronous updates. We estimate the action values conditional on
the requested information set. On a second action by the same player
without new information, the child reuses the weighted root deals. When
control passes, the responder draws independent histories from its own
view. The responder observes the public root move. It cannot condition
its optimization on the actual root hand. Its policy is then evaluated
against the outer deal.

At iteration one the new child policy depends only on the initial reaches.
The first root update backs up the initial child policy, the second backs
up that new child policy. Charge each acting child α KL to uniform in its
own units before converting back to the root perspective. The root's own
reach is one, so the sequence-form average there is the mean of the two
updated policies. A third full update would need the changed reaches. We
re-solve after actually playing one action. Here B counts **outer deals**,
and width counts inner deals per opponent reply. The one-action variants
hold Q fixed, average K updates (width = K) and use the same budget units
as Ataraxos. With learned weights and K = 1 this reduces to Ataraxos,
which we check in a regression test.

The full Gravel system trains policy and value networks on public beliefs
by expert iteration. We substitute the shared policy and rollout evaluator,
sample hidden histories, and infer historical reaches under the frozen
policy. This omits adaptation of the leaf value to changing public beliefs.
These approximations preclude claims about equilibrium convergence, safety
or the strength of either complete published system.

### Two ways to weight hidden deals

Start with the card-flow proposal in [determinize.rs](kahuna_rs/src/determinize.rs),
including its cap on large tables. It accounts for the multiplicity of
chance outcomes and uniform face-down discards and enforces legal card
flows. Both alternatives normalize their importance weights over the sample.

* For Gravel and its shallow cutoff, replay the sampled history. Multiply
  probabilities of the other player's moves under v3, dividing out the
  proposal probability of each hidden discard. The viewer's own action
  likelihoods cancel at a fixed private history. This can concentrate mass
  on very few samples and takes time proportional to the history length.
* For Ataraxos, the learned one-action cutoff and the candidate, train a
  scorer to distinguish the recorded opposing hand from seven proposal
  draws. Exponentiate its logit to estimate a density ratio up to a common
  factor. The 18–32–16–1 network scores distinct island cards and sums
  their scores. Training uses 20 decisions per game on seeds 480 and 482,
  with the validation split by game. On seeds 481 and 483, 400 games with
  32 proposals per position, the mean squared Euclidean error of estimated
  hand counts fell from 0.905819 to 0.887184. The paired change was
  −0.018635 ± 0.005476 (approximate 95% interval across games).
  Predicting hands and winning games are separate endpoints.

### The candidate

For each action i, draw a single standard Gumbel Gᵢ. Keep it fixed while
estimating the maximizer of

    Sᵢ = Qᵢ + β log pᵢ + τ Gᵢ.

With exact Q, the Gumbel-max identity gives exactly the mirror distribution.
This turns drawing one move into a best-arm problem. It permits spending
less on implausible winners. It does not make finite-budget elimination
an exact sampler.

1. Divide the remaining evaluations among the remaining halving rounds,
   then evenly among surviving actions. Round down with at least one draw
   per survivor. A tiny budget can be exceeded to satisfy that minimum.
2. For each new hidden deal, use the same random stream for every surviving
   move, with separate streams for chance and for each player's policy.
   Different moves can consume different numbers of variates. Each rollout
   retains its marginal distribution.
3. Update the self-normalized weighted means Q on all draws so far. Keep
   the current leader j. Rank challengers by increasing standardized gap

       (Sⱼ − Sᵢ) / max(10⁻¹², sqrt(Σₖ wₖ² ((Xᵢₖ − Xⱼₖ) − (Qᵢ − Qⱼ))²)).

   Xᵢₖ is that move's return on deal k. A common scaling of weights cancels
   in the ranking away from the numerical floor. This is a heuristic for
   retaining uncertain challengers. It has no confidence guarantee.
4. Keep ceil(m/2) actions including the leader and repeat until one remains.
   Diagnostic probabilities here are conditional on the sampled randomness
   and hence one-hot. Eliminated actions retain their last estimates.

**What could make this work?** For equally weighted paired returns,
Var(Xᵢ − Xⱼ) = Var(Xᵢ) + Var(Xⱼ) − 2 Cov(Xᵢ,Xⱼ). Noisy common outcomes
can cancel in a move comparison. Sharing random numbers can also hurt if
they induce negative covariance. We measure this directly on one randomly
chosen decision per game on seeds 481 and 483. We pick the two highest
prior actions before looking at Q, estimate their difference 32 times
with fresh seeds at B = 960, and compare the within-position variances.
Both versions share hidden deals across actions. Only the second also
shares rollout randomness.

Across 400 positions the mean within-position variance fell from
0.001900 to 0.001178, a **38.0%** reduction. The mean paired difference
was −0.000722 with an approximate 95% interval of −0.000856 to −0.000588
across games. This diagnostic concerns the top two prior moves under equal
allocation. It does not measure a policy's distance from optimal play.

### What the random perturbation guarantees

Here is a finite-budget check for this model. It also explains why a
variance reduction can matter even if the individual value estimates are
no better. Fix a root and let π be the mirror distribution for exact
expected rollout values under the chosen weighted proposal. Assume positive
prior mass on every action considered, ideal draws, a fixed rollout policy
and deterministic round sizes. Imagine generating all potential outcomes
even for moves eliminated early. If with probability at least 1 − δ every
pairwise Q difference at every round is within ε of its target, then

    TV(law(selected move), π)
        ≤ min(1, δ + 1 − Σᵢ πᵢ / [πᵢ + exp(ε/τ)(1 − πᵢ)]).

To see this, couple the exact and sampled choices using the same Gumbels.
If the exact winner leads by more than ε, it remains the empirical leader
at every round on the good event. Any elimination rule that retains the
leader then succeeds. For independent unit exponentials Eᵢ, minimizing
Tᵢ = Eᵢ / πᵢ implements the exact Gumbel choice. A lead exceeding ε for i
means Tⱼ > exp(ε/τ) Tᵢ for every j ≠ i. Integrating the exponential density
of Tᵢ against these survival probabilities gives the summand. A union bound
on failure and the coupling inequality give the result.

One sufficient choice of δ shows where pairing enters. Let W be a
nonnegative importance ratio scaled to E[W] = 1. For each pair let
D = Xᵢ − Xⱼ, Δ = E[WD] and Vᵢⱼ = Var(W(D − Δ)). Assume independent
deals with finite second moments and positive sample mass. On a prefix of
size n, if the mean weight is at least 1/2 and the mean of W(D − Δ) is at
most ε/2 in absolute value, the self-normalized error is at most ε.
Chebyshev's inequality and a union bound over prefix sizes nᵣ give

    δ ≤ min(1, 4 Σᵣ (1/nᵣ) [Var(W) + Σᵢ<ⱼ Vᵢⱼ / ε²]).

The mean-weight condition is common to all pairs. The prefix argument
avoids conditioning on which actions survived. For a fixed finite action
set, increasing every nᵣ and taking ε = min(nᵣ)^(−1/4) yields consistency.
This loose bound can be vacuous at the tested budgets. It covers ordinary
halving too. It says nothing about the quality of the policy, bias in the
belief or leaf models, or superiority of the standardized ranking.

## Relation to earlier work

[Gumbel planning](https://openreview.net/pdf?id=bERaNdoegnO) already uses
perturbations and sequential halving for policy improvement.
[Sequential halving in partially observable games](https://dke.maastrichtuniversity.nl/m.winands/documents/CGW2015_po-hybrid.pdf)
also predates this work. [Common random numbers in Monte Carlo tree search](https://proceedings.neurips.cc/paper/2011/file/d736bb10d83a904aefc1d6ce93dc54b8-Paper.pdf)
and [paired screening in simulation](https://users.iems.northwestern.edu/~nelsonb/Publications/KimNelsonKN.pdf)
are established ideas. The question here is narrower. When approximating
a regularized policy update over weighted hidden deals, how much do shared
rollout streams and adaptive allocation each buy, and does scaling
elimination gaps by paired uncertainty help?

The strongest evidence supports an efficiency result in Kahuna.
The ranking heuristic was the part most specific to
this proposal, and it tied the simpler alternative. The bound above
explains one possible mechanism and does not establish novelty. A paper
claiming a new state of the art would need considerably more evidence.

A useful next study would transfer the same two-by-two comparison of
allocation and coupling to another hidden-information game, include a
published implementation where available, and vary the policy checkpoint
and compute budget. Measure when the shared streams actually induce
positive covariance. A second priority is a belief-conditioned value
model trained with public-belief search targets. That would test how much
of the current Gravel deficit comes from the frozen leaf approximation.
A stronger evaluation would also measure exploitability on a small game
that admits an exact solution. Head-to-head scores alone cannot do that.

## Design and reproduction

[Development logs](plan-dev.jsonl) contain all 54 matchups tested over
11,000 games on seeds 501–503. Seed 501 used the v3 tree at 512 iterations.
Its lower cost makes that screen unsuitable for a time comparison. Our
first attempt sampled same-turn plans, evaluated each on common deals,
then marginalized a Gibbs tilt over the plans sharing the same first move.
The best `turn` variant scored only 42.5%. The simple `mean` control
scored 50%. We dropped this direction.

Seed 502 screened candidate and shallow settings against the original
Ataraxos coefficients. Seed 503 screened Ataraxos and the learned cutoff
against the chosen candidate. We allowed the baselines slightly more
work to offset the extra bookkeeping in the candidate. Times vary with the
state, distribution of actions and hardware. These are measured means
including forced decisions, with fixed counts and no hard deadline.

The [first protocol](https://github.com/clee704/meeple/issues/37#issuecomment-7863213871)
froze 17 head-to-head comparisons before playing new deals. After the
ranking result we [registered a separate follow-up](https://github.com/clee704/meeple/issues/37#issuecomment-7863613838)
on two new seeds. Reported intervals allow repeated looks within each
family, with 5% familywise error separately for 17 and four comparisons.
For each index, play two games, swapping seats with the same chance and
seat-specific streams. Count a draw as half. Use the pair average as one
observation. Check after 200 pairs and every 100 more, stopping when the
[betting interval](ROLLOUTS.md#design-and-reproduction) excludes 50% or
lies wholly inside 47–53%. The per-tail thresholds are 680 and 160.
The full series of looks is in the linked JSONL files. A score at a stopping
time can overstate the effect. The intervals matter more than the last digit.

Each of the seven new configurations used in the main experiment also won all 120 games against
each of random and greedy on seed 520 ([checks](plan-sanity.jsonl)).
These easy opponents do not distinguish the methods.

Use [the wheel build instructions](kahuna_rs/README.md#build), the checked-in
weights and Python 3.14. The server used Linux x86-64-v3 with 12 workers.
The local comparisons used macOS arm64 with eight. Use a new output path
for every run. For a quick match, substitute the local wheel path for
`$WHEEL` in these commands.

```sh
uv run --no-project --python 3.14 --with "$WHEEL" python -m lab.tournament \
    plan:method=paired,budget=840,eta=250 plan:method=ataraxos,budget=960,eta=250 \
    --games 20 --seed 523 --workers 4
mkdir -p lab/selfplay
for group in main large allocation coupling ranking belief sanity repeat half
do
    case "$group" in
        main|large|allocation) workers=12 ;;
        *) workers=8 ;;
    esac
    uv run --no-project --python 3.14 --with "$WHEEL" python -m lab.plan_study \
        "$group" --workers "$workers" --out "lab/selfplay/check-$group.jsonl"
done
```

[plan_study.py](plan_study.py) defines the exact agent strings.
To rerun the hand fit and noise check, regenerate the
[distillation logs](POLICY.md) for seeds 480–483. The fit used PyTorch
2.12.1, seed 37, four threads and 36 epochs.

```sh
uv run --with "$WHEEL" python -m lab.belief_train \
    lab/selfplay/distill-v1-s480.jsonl lab/selfplay/distill-v2-s482.jsonl \
    --out lab/selfplay/check-belief.bin
uv run --with "$WHEEL" python -m lab.belief_train \
    lab/selfplay/distill-v1-s481.jsonl lab/selfplay/distill-v2-s483.jsonl \
    --evaluate lab/selfplay/check-belief.bin
uv run --no-project --python 3.14 --with "$WHEEL" python -m lab.plan_variance \
    lab/selfplay/distill-v1-s481.jsonl lab/selfplay/distill-v2-s483.jsonl --workers 8
```
