//! Depth-two, two-update Gravel search (§4). Compute only the requested
//! root information set. At update two the children still depend only on
//! the *initial* reach probabilities at the root. This lets us integrate
//! over possible private histories on demand instead of enumerating every
//! pair of hands. A third update would require new root reaches.

use crate::ataraxos::{rollout, sample, update, Decision};
use crate::engine::{replay, State};
use crate::policy::Observation;
use crate::posterior::{draw, Deal, Model};
use crate::research::Planner;
use crate::rng::Rng;

fn prior(p: &Planner, s: &State) -> Vec<f64> {
    p.policy
        .probabilities(&Observation::new(s), s.legal_actions().as_slice())
        .into_iter()
        .map(|(_, v)| f64::from(v))
        .collect()
}

fn after(state: &State, action: u8, rng: &mut Rng, mut record: Option<&mut Vec<i64>>) -> State {
    let mut s = state.clone();
    s.apply_player(action.into());
    if let Some(h) = &mut record {
        h.push(action.into());
    }
    while s.is_pending() {
        let card = s.pile_card(rng.below(s.pile_len as usize));
        s.apply_chance(card);
        if let Some(h) = &mut record {
            h.push(card as i64);
        }
    }
    s
}

// One payoff per child action, in that decision maker's units.
fn payoffs(p: &Planner, s: &State, rng: &mut Rng) -> Vec<f64> {
    s.legal_actions()
        .as_slice()
        .iter()
        .map(|&a| {
            let mut leaf = s.clone();
            leaf.apply_player(a.into());
            rollout(leaf, s.to_move, &p.policy, &p.net, p.plies, rng)
        })
        .collect()
}

fn backup(prob: &[f64], values: &[f64], alpha: f64) -> f64 {
    let n = prob.len() as f64;
    prob.iter()
        .zip(values)
        .filter(|(w, _)| **w > 0.0)
        .map(|(&w, &v)| w * (v - alpha * (n * w).ln()))
        .sum()
}

/// The exact small-game check supplies one row per possible deal at a
/// single information set, in the mover's units. A synchronous sweep
/// backs up the old policy but returns the updated one for the next sweep.
#[pyo3::pyfunction]
pub fn gravel_node(
    prior: Vec<f64>,
    deals: Vec<Vec<f64>>,
    weights: Vec<f64>,
    eta: f64,
    alpha: f64,
) -> pyo3::PyResult<(Vec<f64>, Vec<f64>)> {
    let mass: f64 = weights.iter().sum();
    if weights.len() != deals.len()
        || !mass.is_finite()
        || mass <= 0.0
        || weights.iter().any(|&w| w < 0.0)
        || deals.iter().any(|q| q.len() != prior.len())
        || prior.iter().any(|&p| !p.is_finite() || p < 0.0)
        || (prior.iter().sum::<f64>() - 1.0).abs() > 1e-10
    {
        return Err(crate::err("invalid prior or weighted payoff table".into()));
    }
    let mut q = vec![0.0; prior.len()];
    for (row, w) in deals.iter().zip(weights) {
        for (v, x) in q.iter_mut().zip(row) {
            *v += (w / mass) * x;
        }
    }
    let next = update(&prior, &q, eta, alpha).map_err(crate::err)?;
    let values = deals.iter().map(|row| backup(&prior, row, alpha)).collect();
    Ok((next, values))
}

fn average_payoffs(p: &Planner, deals: &[Deal], rng: &mut Rng) -> Vec<f64> {
    let mut q = vec![0.0; deals[0].state.legal_actions().len];
    for d in deals {
        for (v, x) in q.iter_mut().zip(payoffs(p, &d.state, rng)) {
            *v += d.weight * x;
        }
    }
    q
}

// Redraw the first player's private cards from the responder's view.
// The likelihood of the observed first action enters through log_ratio.
// Use a separate stream so the root's private branching cannot affect
// which replies the responder learns at a fixed information set.
fn reply(p: &Planner, history: &[i64], width: usize, seed: u64) -> Result<Vec<f64>, String> {
    let (s, entries) = replay(history)?;
    let mut rng = Rng::new(seed);
    let deals = draw(
        &entries,
        s.to_move,
        width,
        Model::History(&p.policy),
        &mut rng,
    )?;
    let q = average_payoffs(p, &deals, &mut rng);
    update(&prior(p, &s), &q, p.eta, p.alpha)
}

fn action_values(
    p: &Planner,
    worlds: &[Deal],
    a: u8,
    width: usize,
    seed: u64,
    rng: &mut Rng,
) -> Result<[f64; 2], String> {
    let first = &worlds[0].state;
    let mut probe = first.clone();
    probe.apply_player(a.into());
    if probe.is_terminal() {
        let v = rollout(probe, first.to_move, &p.policy, &p.net, 0, rng);
        return Ok([v, v]);
    }
    if !probe.is_pending() && probe.to_move == first.to_move {
        // The same player acts again with no new information.
        let children: Vec<_> = worlds
            .iter()
            .map(|d| Deal {
                state: after(&d.state, a, rng, None),
                weight: d.weight,
                history: Vec::new(),
            })
            .collect();
        let q = average_payoffs(p, &children, rng);
        let current = prior(p, &probe);
        let next = update(&current, &q, p.eta, p.alpha)?;
        return Ok([backup(&current, &q, p.alpha), backup(&next, &q, p.alpha)]);
    }
    let mut values = [0.0; 2];
    for (i, d) in worlds.iter().enumerate() {
        let mut history = d.history.clone();
        let child = after(&d.state, a, rng, Some(&mut history));
        if child.is_terminal() {
            let v = rollout(child, first.to_move, &p.policy, &p.net, 0, rng);
            for x in &mut values {
                *x += d.weight * v;
            }
            continue;
        }
        // The child optimizes on its own samples. Back up its distribution
        // against the actual root deal, including its KL cost, with opposite sign.
        debug_assert_ne!(first.to_move, child.to_move);
        let current = prior(p, &child);
        let next = reply(p, &history, width, seed.wrapping_add(i as u64))?;
        let q = payoffs(p, &child, rng);
        values[0] -= d.weight * backup(&current, &q, p.alpha);
        values[1] -= d.weight * backup(&next, &q, p.alpha);
    }
    Ok(values)
}

// At a one-action cutoff the continuation values are fixed across
// iterations. Estimate them once and solve the local regularized game.
pub fn shallow(
    p: &Planner,
    worlds: &[Deal],
    steps: usize,
    rng: &mut Rng,
) -> Result<Decision, String> {
    let s = &worlds[0].state;
    let legal = s.legal_actions();
    let actions = legal.as_slice();
    let mut current = prior(p, s);
    let mut average = vec![0.0; actions.len()];
    let q = average_payoffs(p, worlds, rng);
    for _ in 0..steps {
        current = update(&current, &q, p.eta, p.alpha)?;
        for (sum, &prob) in average.iter_mut().zip(&current) {
            *sum += prob / steps as f64;
        }
    }
    let action = actions[sample(&average, rng)];
    let rows = actions
        .iter()
        .zip(q)
        .zip(average)
        .map(|((&a, v), prob)| (a, v, prob))
        .collect();
    Ok(Decision { action, rows })
}

pub fn search(
    p: &Planner,
    worlds: &[Deal],
    width: usize,
    seed: u64,
    rng: &mut Rng,
) -> Result<Decision, String> {
    let s = &worlds[0].state;
    let legal = s.legal_actions();
    let actions = legal.as_slice();
    let mut q = Vec::with_capacity(actions.len());
    for &a in actions {
        q.push(action_values(p, worlds, a, width, seed, rng)?);
    }
    // Own reach is one at the queried root, so sequence averaging here
    // reduces to the arithmetic mean of the two updated policies.
    let (q0, q1): (Vec<_>, Vec<_>) = q.into_iter().map(|[x, y]| (x, y)).unzip();
    let first = update(&prior(p, s), &q0, p.eta, p.alpha)?;
    let second = update(&first, &q1, p.eta, p.alpha)?;
    let avg: Vec<_> = first
        .iter()
        .zip(second)
        .map(|(a, b)| 0.5 * (a + b))
        .collect();
    let action = actions[sample(&avg, rng)];
    let rows = actions
        .iter()
        .zip(q1)
        .zip(avg)
        .map(|((&a, v), prob)| (a, v, prob))
        .collect();
    Ok(Decision { action, rows })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn backup_charges_kl_only_to_the_player_who_moves() {
        assert_eq!(backup(&[0.5, 0.5], &[1.0, 0.0], 0.1), 0.5);
        let v = backup(&[1.0, 0.0], &[1.0, 0.0], 0.1);
        assert!((v - 1.0 + 0.1 * 2.0f64.ln()).abs() < 1e-12);
    }

    #[test]
    fn responder_cannot_learn_a_blind_draw() {
        use crate::{
            nn::{Net, NUM_INPUTS},
            policy::{Policy, INPUTS},
        };
        let policy = Policy::new(&[INPUTS, 1], &[0.01; INPUTS + 1]).unwrap();
        let net = Net::new(
            &[NUM_INPUTS, 1],
            &std::array::from_fn::<_, { NUM_INPUTS + 1 }, _>(|j| j as f32 / 400.0),
        )
        .unwrap();
        let p = Planner {
            policy,
            net,
            belief: None,
            plies: 1,
            eta: 50.0,
            alpha: 0.002,
        };
        let predict = |x| reply(&p, &[1, 4, 5, 0, 3, 7, 9, 10, 11, 135, x], 5, 34).unwrap();
        assert_eq!(predict(1), predict(8));
    }
}
