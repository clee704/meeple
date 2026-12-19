//! A mirror step over plans that end at the next draw or change of seat.
//! An action during this part of the turn reveals no new cards to its
//! player. A single sampled continuation can therefore be tried unchanged
//! in every hidden deal. Only the first action is played in the real game.

use crate::ataraxos::{rollout, sample, update, Decision};
use crate::engine::{Entry, State};
use crate::policy::{Observation, Replies};
use crate::posterior::{draw, Model};
use crate::research::Planner;
use crate::rng::Rng;

struct Plan {
    actions: Vec<u8>,
    copies: usize,
    value: f64,
}

fn continuing(s: &State, me: u8) -> bool {
    !s.is_terminal() && !s.is_pending() && s.to_move == me
}

fn plans(p: &Planner, state: &State, action: u8, width: usize, moves: &mut Replies) -> Vec<Plan> {
    let mut next = state.clone();
    next.apply_player(action.into());
    let count = if continuing(&next, state.to_move) {
        width
    } else {
        1
    };
    let mut out: Vec<Plan> = Vec::new();
    for _ in 0..count {
        let mut s = next.clone();
        let mut actions = vec![action];
        while continuing(&s, state.to_move) {
            let a = moves.sample(&p.policy, &s);
            s.apply_player(a.into());
            actions.push(a);
        }
        if let Some(plan) = out.iter_mut().find(|plan| plan.actions == actions) {
            plan.copies += 1;
        } else {
            out.push(Plan {
                actions,
                copies: 1,
                value: 0.0,
            });
        }
    }
    out
}

// Marginalize the Gibbs tilt over conditional policy samples. Count
// duplicates as prior mass without evaluating the same sequence twice.
fn marginal(group: &[Plan], tau: f64, tilt: bool) -> f64 {
    let n = group.iter().map(|x| x.copies).sum::<usize>() as f64;
    if !tilt {
        return group.iter().map(|x| x.copies as f64 * x.value).sum::<f64>() / n;
    }
    let best = group
        .iter()
        .map(|x| x.value)
        .fold(f64::NEG_INFINITY, f64::max);
    let sum: f64 = group
        .iter()
        .map(|x| x.copies as f64 * ((x.value - best) / tau).exp())
        .sum();
    best + tau * (sum / n).ln()
}

pub fn search(
    p: &Planner,
    state: &State,
    entries: &[Entry],
    budget: usize,
    width: usize,
    tilt: bool,
    rng: &mut Rng,
) -> Result<Decision, String> {
    let legal = state.legal_actions();
    let actions = legal.as_slice();
    let mut replies = Replies::new(rng.next_u64());
    let mut groups: Vec<_> = actions
        .iter()
        .map(|&a| plans(p, state, a, width, &mut replies))
        .collect();
    let n: usize = groups.iter().map(Vec::len).sum();
    let model = p.belief.as_ref().map_or(Model::Cards, Model::Hand);
    let worlds = draw(entries, state.to_move, budget.div_ceil(n), model, rng)?;
    for plan in groups.iter_mut().flatten() {
        for d in &worlds {
            let mut s = d.state.clone();
            for &a in &plan.actions {
                s.apply_player(a.into());
            }
            let left = p.plies.saturating_sub(plan.actions.len() as u32 - 1);
            plan.value += d.weight * rollout(s, state.to_move, &p.policy, &p.net, left, rng);
        }
    }
    let tau = p.alpha + 1.0 / p.eta;
    let q: Vec<_> = groups.iter().map(|g| marginal(g, tau, tilt)).collect();
    let prior: Vec<_> = p
        .policy
        .probabilities(&Observation::new(state), actions)
        .into_iter()
        .map(|(_, v)| f64::from(v))
        .collect();
    let prob = update(&prior, &q, p.eta, p.alpha)?;
    let action = actions[sample(&prob, rng)];
    let rows = actions
        .iter()
        .zip(q)
        .zip(prob)
        .map(|((&a, v), w)| (a, v, w))
        .collect();
    Ok(Decision { action, rows })
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn marginal_is_the_joint_plan_distribution_summed_by_first_action() {
        let group = [
            Plan {
                actions: vec![3, 5],
                copies: 2,
                value: 0.1,
            },
            Plan {
                actions: vec![3, 8],
                copies: 1,
                value: 0.7,
            },
        ];
        assert!((marginal(&group, 0.25, false) - 0.3).abs() < 1e-12);
        let z = (2.0 * 0.4_f64.exp() + 2.8_f64.exp()) / 3.0;
        let value = marginal(&group, 0.25, true);
        let result = update(&[0.7, 0.3], &[value, 0.0], 4.0, 0.0).unwrap();
        assert!((result[0] - 0.7 * z / (0.7 * z + 0.3)).abs() < 1e-12);
        assert!(marginal(&group, 0.0001, true).is_finite());
    }
}
