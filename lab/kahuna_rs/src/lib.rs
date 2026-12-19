//! Python bindings. Searches replay and validate the full action history.
//! Batched self-play owns its games and validates each step in place.

// Loops over islands and bridges index several parallel arrays at once.
#![allow(clippy::needless_range_loop)]

mod ataraxos;
mod belief;
mod belief_flow;
mod determinize;
mod engine;
mod eval;
mod gravel;
mod nn;
mod policy;
mod posterior;
mod race;
mod research;
mod rng;
mod search;
mod selfplay;
mod turn;

use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
use pyo3::types::PyBytes;

use engine::{replay, State, NUM_ISLANDS};
use eval::NUM_FEATURES;
use nn::{encode, Net, NUM_INPUTS};
use policy::{Observation, Policy};
use search::{Leaf, Params, Rollout};

fn err(e: String) -> PyErr {
    PyValueError::new_err(e)
}

fn coefficients(coef: Option<Vec<f64>>) -> PyResult<[f64; NUM_FEATURES]> {
    match coef {
        None => Ok([0.0; NUM_FEATURES]),
        Some(v) => v.try_into().map_err(|v: Vec<f64>| {
            err(format!("coef needs {NUM_FEATURES} values, got {}", v.len()))
        }),
    }
}

fn net<const N: usize>(
    sizes: Option<Vec<usize>>,
    weights: Option<Vec<f32>>,
) -> PyResult<Option<nn::Mlp<N>>> {
    match (sizes, weights) {
        (None, None) => Ok(None),
        (Some(sizes), Some(weights)) => nn::Mlp::new(&sizes, &weights).map(Some).map_err(err),
        _ => Err(err("network sizes and weights go together".into())),
    }
}

fn ints<T: Copy + Into<i64>>(xs: &[T]) -> Vec<i64> {
    xs.iter().map(|&x| x.into()).collect()
}

/// ISMCTS with `ISMCTSAgent`'s parameters (without `trees`/`parallel`).
/// `coef`/`intercept` are `lab/value_weights.json`'s, required for
/// `leaf="fit"`. `mo=True` searches with one tree per player
/// (multiple-observer ISMCTS) instead of the root player's single tree.
/// `cheat=True` searches the true state (both hands) with unmasked keys, as
/// a diagnostic; it cannot be combined with `mo`. `mast_island=True` keys
/// MAST's face-up draws by the island in the slot. `nst=N` (0 off) adds
/// N-gram selection: rollouts average an action's MAST mean with that of
/// (previous player action, action) once the pair has N samples. `ov=F`
/// (0 off, needs `mo`) plays a share F of world blocks as opponent-view
/// worlds, which redraw the root player's hidden cards from the opponent's
/// view and train only the opponent's tree (#37); `ov=1` leaves the root
/// player's tree empty, so it suits tests only. `leaf="nn"` needs
/// `nn_sizes` (layer widths, input first) and `nn_weights` (each layer's
/// PyTorch weight, row-major, then its bias, as one flat list).
#[pyclass(frozen, name = "Searcher")]
struct PySearcher {
    params: Params,
}

#[pymethods]
impl PySearcher {
    #[new]
    #[pyo3(signature = (
        iterations=1000, seconds=None, c=1.0, rollout="trunc", rollout_plies=10,
        eval_scale=10.0, margin_weight=0.0, resample_every=16, mast_eps=0.5,
        leaf="heuristic", coef=None, intercept=0.0, mo=false, cheat=false,
        mast_island=false, nst=0, ov=0.0, nn_sizes=None, nn_weights=None,
        policy_sizes=None, policy_weights=None
    ))]
    #[allow(clippy::too_many_arguments)]
    fn new(
        iterations: u64,
        seconds: Option<f64>,
        c: f64,
        rollout: &str,
        rollout_plies: u32,
        eval_scale: f64,
        margin_weight: f64,
        resample_every: u64,
        mast_eps: f64,
        leaf: &str,
        coef: Option<Vec<f64>>,
        intercept: f64,
        mo: bool,
        cheat: bool,
        mast_island: bool,
        nst: u32,
        ov: f64,
        nn_sizes: Option<Vec<usize>>,
        nn_weights: Option<Vec<f32>>,
        policy_sizes: Option<Vec<usize>>,
        policy_weights: Option<Vec<f32>>,
    ) -> PyResult<Self> {
        let rollout = match rollout {
            "trunc" => Rollout::Trunc,
            "random" => Rollout::Random,
            "policy" => Rollout::Policy,
            "root_mean" => Rollout::RootMean,
            "root_visits" => Rollout::RootVisits,
            _ => return Err(err(format!("unknown rollout {rollout:?}"))),
        };
        let leaf = match leaf {
            "heuristic" => Leaf::Heuristic,
            "fit" => Leaf::Fit,
            "nn" => Leaf::Nn,
            _ => return Err(err(format!("unknown leaf {leaf:?}"))),
        };
        if leaf == Leaf::Fit && coef.is_none() {
            return Err(err("leaf=\"fit\" needs coef".into()));
        }
        let nn = net(nn_sizes, nn_weights)?;
        if leaf == Leaf::Nn && nn.is_none() {
            return Err(err("leaf=\"nn\" needs nn_sizes and nn_weights".into()));
        }
        if resample_every == 0 {
            return Err(err("resample_every must be at least 1".into()));
        }
        let coef = coefficients(coef)?;
        // With a fixed opponent, only root rollouts can use MAST. Other
        // modes can still consult it inside the tree even at zero plies.
        let use_mast = policy_sizes.is_none()
            || rollout == Rollout::Random
            || (rollout == Rollout::Trunc && rollout_plies > 0);
        let params = Params {
            iterations,
            seconds,
            c,
            rollout,
            rollout_plies,
            eval_scale,
            margin_weight,
            resample_every,
            mast_eps: if use_mast { mast_eps } else { 0.0 },
            leaf,
            coef,
            intercept,
            nn,
            mo,
            cheat,
            mast_island,
            nst: if use_mast { nst } else { 0 },
            ov,
            policy: net(policy_sizes, policy_weights)?,
        };
        params.validate().map_err(err)?;
        Ok(PySearcher { params })
    }

    /// Searches the decision after `history` and returns (action,
    /// iterations, [(action, visits, summed reward) per root child]).
    fn search(
        &self,
        py: Python<'_>,
        history: Vec<i64>,
        seed: u64,
    ) -> PyResult<(i64, u64, RootStats)> {
        let params = &self.params;
        let outcome = py.detach(move || -> Result<search::Outcome, String> {
            let (state, entries) = replay(&history)?;
            if state.is_terminal() || state.is_pending() {
                return Err("search needs a player to move".into());
            }
            search::Searcher::new(params, seed).search(&state, &entries)
        });
        let outcome = outcome.map_err(err)?;
        let root = outcome
            .root
            .iter()
            .map(|&(a, v, r)| (a as i64, v, r))
            .collect();
        Ok((outcome.action as i64, outcome.iterations, root))
    }
}

type RootStats = Vec<(i64, u32, f64)>;
type Head = (i64, Vec<i64>, i64, bool, Vec<i64>, i64);
type Zones = (
    Vec<i64>,
    Vec<i64>,
    Vec<i64>,
    Vec<i64>,
    Vec<i64>,
    Vec<i64>,
    Vec<i64>,
    Vec<i64>,
    Vec<i64>,
    Vec<i64>,
);
type Counters = (f64, f64, i64, bool, i64, i64, i64, bool, bool);
type Snapshot = (Head, Zones, Counters, (f64, f64, f64));

fn snapshot(s: &State, coef: &[f64; NUM_FEATURES], intercept: f64) -> Snapshot {
    let terminal = s.is_terminal();
    let legal = if terminal || s.is_pending() {
        Vec::new()
    } else {
        ints(s.legal_actions().as_slice())
    };
    let winner = if terminal { s.winner() as i64 } else { -2 };
    let head = (
        s.to_move as i64,
        ints(&s.pending[..s.pending_len as usize]),
        s.pending_reason as i64,
        terminal,
        legal,
        winner,
    );
    let counts = |c: &[u8; NUM_ISLANDS]| ints(c);
    let zones = (
        ints(&s.bridges),
        counts(&s.hands[0]),
        counts(&s.hands[1]),
        counts(&s.pile),
        ints(&s.face_up),
        counts(&s.discard),
        counts(&s.hidden_discards[0]),
        counts(&s.hidden_discards[1]),
        counts(&s.faceup_takes[0]),
        counts(&s.faceup_takes[1]),
    );
    let counters = (
        s.scores[0],
        s.scores[1],
        s.scoring_count as i64,
        s.previous_turn_was_skip,
        s.final_turns_remaining as i64,
        s.premature_winner as i64,
        s.final_round_winner as i64,
        s.played_card_this_turn,
        s.discarded_this_turn,
    );
    let values = (
        eval::evaluate(s, 0),
        eval::evaluate(s, 1),
        eval::logit(s, coef, intercept),
    );
    (head, zones, counters, values)
}

/// The state after every prefix of `history` (the initial state first), as
/// nested tuples; `lab/check_kahuna_rs.py` builds the same from Python.
#[pyfunction]
#[pyo3(signature = (history, coef=None, intercept=0.0))]
fn trace(history: Vec<i64>, coef: Option<Vec<f64>>, intercept: f64) -> PyResult<Vec<Snapshot>> {
    let coef = coefficients(coef)?;
    let mut s = State::new_initial();
    let mut out = Vec::with_capacity(history.len() + 1);
    out.push(snapshot(&s, &coef, intercept));
    for (i, &a) in history.iter().enumerate() {
        s.apply_checked(a)
            .map_err(|e| err(format!("history[{i}]: {e}")))?;
        out.push(snapshot(&s, &coef, intercept));
    }
    Ok(out)
}

type Encoded<'py> = (Bound<'py, PyBytes>, Vec<u8>, Vec<f64>, i64);

/// Every state of a logged game with a player to move (not terminal, no
/// chance pending), as (encodings: `NUM_INPUTS` little-endian f32 per state
/// in one bytes object, the player to move per state, the fitted logit that
/// player 0 wins per state, the final winner or -1 for a draw).
#[pyfunction]
#[pyo3(signature = (history, coef=None, intercept=0.0))]
fn encode_game<'py>(
    py: Python<'py>,
    history: Vec<i64>,
    coef: Option<Vec<f64>>,
    intercept: f64,
) -> PyResult<Encoded<'py>> {
    let coef = coefficients(coef)?;
    let (bytes, movers, logits, winner) = py
        .detach(move || -> Result<_, String> {
            let mut s = State::new_initial();
            let mut bytes = Vec::new();
            let mut movers = Vec::new();
            let mut logits = Vec::new();
            for (i, &a) in history.iter().enumerate() {
                s.apply_checked(a)
                    .map_err(|e| format!("history[{i}]: {e}"))?;
                if s.is_terminal() || s.is_pending() {
                    continue;
                }
                for v in encode(&s) {
                    bytes.extend_from_slice(&v.to_le_bytes());
                }
                movers.push(s.to_move);
                logits.push(eval::logit(&s, &coef, intercept));
            }
            if !s.is_terminal() {
                return Err("the game does not end".into());
            }
            Ok((bytes, movers, logits, s.winner() as i64))
        })
        .map_err(err)?;
    Ok((PyBytes::new(py, &bytes), movers, logits, winner))
}

fn decision(history: &[i64]) -> PyResult<(State, Vec<engine::Entry>)> {
    let (s, entries) = replay(history).map_err(err)?;
    if s.is_terminal() || s.is_pending() {
        return Err(err("policy needs a player to move".into()));
    }
    Ok((s, entries))
}

/// Legal actions in engine order and one feature row per action.
#[pyfunction]
fn policy_inputs(py: Python<'_>, history: Vec<i64>) -> PyResult<(Vec<u8>, Bound<'_, PyBytes>)> {
    let (s, _) = decision(&history)?;
    let features = Observation::new(&s).features();
    let legal = s.legal_actions().as_slice().to_vec();
    let mut bytes = Vec::with_capacity(legal.len() * policy::INPUTS * 4);
    for &a in &legal {
        for v in features.encode(a) {
            bytes.extend_from_slice(&v.to_le_bytes());
        }
    }
    Ok((legal, PyBytes::new(py, &bytes)))
}

/// Reply probabilities for the player about to move in this history.
#[pyfunction]
fn policy_probs(
    history: Vec<i64>,
    sizes: Vec<usize>,
    weights: Vec<f32>,
) -> PyResult<Vec<(u8, f32)>> {
    let (s, _) = decision(&history)?;
    let policy = Policy::new(&sizes, &weights).map_err(err)?;
    Ok(policy.probabilities(&Observation::new(&s), s.legal_actions().as_slice()))
}

/// The net's logit that the player to move wins after `history`.
#[pyfunction]
fn nn_logit(history: Vec<i64>, nn_sizes: Vec<usize>, nn_weights: Vec<f32>) -> PyResult<f32> {
    let net = Net::new(&nn_sizes, &nn_weights).map_err(err)?;
    let (s, _) = replay(&history).map_err(err)?;
    if s.is_terminal() || s.is_pending() {
        return Err(err("nn_logit needs a player to move".into()));
    }
    Ok(net.logit(&s))
}

/// One world sampled for `viewer`, as its full action history.
#[pyfunction]
fn resample(py: Python<'_>, history: Vec<i64>, viewer: usize, seed: u64) -> PyResult<Vec<i64>> {
    py.detach(move || {
        let (_, entries) = replay(&history)?;
        let flow = determinize::compile(&entries, viewer);
        let mut rng = rng::Rng::new(seed);
        let mut out = Vec::new();
        determinize::resample(&entries, &flow, viewer, &mut rng, &mut out)?;
        Ok(out)
    })
    .map_err(err)
}

/// The opponent's hand (per-island counts) in each of `count` worlds
/// sampled for `viewer`.
#[pyfunction]
fn resample_hands(
    py: Python<'_>,
    history: Vec<i64>,
    viewer: usize,
    seed: u64,
    count: usize,
) -> PyResult<Vec<Vec<i64>>> {
    py.detach(move || {
        let (_, entries) = replay(&history)?;
        let flow = determinize::compile(&entries, viewer);
        let mut rng = rng::Rng::new(seed);
        let mut scratch = Vec::new();
        let mut out = Vec::with_capacity(count);
        for _ in 0..count {
            let s = determinize::resample(&entries, &flow, viewer, &mut rng, &mut scratch)?;
            out.push(ints(&s.hands[1 - viewer]));
        }
        Ok(out)
    })
    .map_err(err)
}

#[pymodule]
fn kahuna_rs(m: &Bound<'_, PyModule>) -> PyResult<()> {
    belief::register(m)?;
    belief_flow::register(m)?;
    selfplay::register(m)?;
    m.add_class::<PySearcher>()?;
    m.add_class::<research::Planner>()?;
    m.add_function(wrap_pyfunction!(gravel::gravel_node, m)?)?;
    m.add_function(wrap_pyfunction!(trace, m)?)?;
    m.add_function(wrap_pyfunction!(resample, m)?)?;
    m.add_function(wrap_pyfunction!(resample_hands, m)?)?;
    m.add_function(wrap_pyfunction!(encode_game, m)?)?;
    m.add_function(wrap_pyfunction!(nn_logit, m)?)?;
    m.add_function(wrap_pyfunction!(policy_inputs, m)?)?;
    m.add_function(wrap_pyfunction!(policy_probs, m)?)?;
    m.add("POLICY_INPUTS", policy::INPUTS)?;
    m.add("NUM_INPUTS", NUM_INPUTS)?;
    // Whether `resample` draws from the exact posterior, for Python code
    // from before SAMPLER.
    m.add("EXACT_SAMPLER", true)?;
    // The sampler's revision, by which `lab.tournament` names this wheel's
    // seats, since wheel file names are reused across builds. 1 is the exact
    // posterior with tables capped at 1 << 20 states; earlier exact wheels,
    // with EXACT_SAMPLER alone or (before 4138cbb) neither, may cap them at
    // 4,096.
    m.add("SAMPLER", 1)?;
    Ok(())
}
