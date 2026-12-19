//! Ataraxos decision-time search on a weighted sample of hidden deals.
//! See Sokota et al. (2026), supplementary §S3.7, equations (7) and (8).

use crate::engine::State;
use crate::nn::Net;
use crate::policy::{Observation, Policy, Replies};
use crate::rng::Rng;

pub struct Decision {
    pub action: u8,
    /// Legal action, expected reward for the root seat, updated probability.
    pub rows: Vec<(u8, f64, f64)>,
}

/// One magnetic mirror descent step. A uniform magnet over Kahuna's legal
/// actions contributes the same logit offset everywhere. Beta = 1 / eta.
pub fn update(prior: &[f64], q: &[f64], eta: f64, alpha: f64) -> Result<Vec<f64>, String> {
    let scale = 1.0 + eta * alpha;
    if !scale.is_finite() || eta <= 0.0 || alpha < 0.0 {
        return Err("need a positive step and nonnegative magnet temperature".into());
    }
    if prior.len() != q.len() || prior.is_empty() {
        return Err("need one prior probability per action value".into());
    }
    if !q.iter().all(|v| v.is_finite()) {
        return Err("expected finite action values".into());
    }
    let mut p: Vec<_> = prior
        .iter()
        .zip(q)
        .map(|(w, v)| (w.ln() + eta * v) / scale)
        .collect();
    let max = p.iter().copied().fold(f64::NEG_INFINITY, f64::max);
    let mut total = 0.0;
    for x in &mut p {
        *x = (*x - max).exp();
        total += *x;
    }
    if !total.is_finite() {
        return Err("invalid policy or action values".into());
    }
    for x in &mut p {
        *x /= total;
    }
    Ok(p)
}

pub fn sample(probabilities: &[f64], rng: &mut Rng) -> usize {
    let mut u = rng.random();
    for (i, p) in probabilities.iter().enumerate() {
        u -= p;
        if u < 0.0 {
            return i;
        }
    }
    // The rounded probabilities can sum to slightly less than one.
    probabilities.iter().rposition(|&p| p > 0.0).unwrap()
}

/// Both seats follow the same policy for up to `plies` additional actions.
/// Resolve pending deals before evaluating, even on the last action.
pub fn rollout(mut s: State, me: u8, policy: &Policy, net: &Net, plies: u32, rng: &mut Rng) -> f64 {
    let mut streams = [Replies::new(rng.next_u64()), Replies::new(rng.next_u64())];
    let round = s.scoring_count;
    let mut left = plies;
    while !s.is_terminal() {
        if s.is_pending() {
            s.apply_chance(s.pile_card(rng.below(s.pile_len as usize)));
        } else if left == 0 || s.scoring_count != round {
            let v = (net.logit(&s) as f64 / 2.0).tanh();
            return if s.to_move == me { v } else { -v };
        } else {
            let action = streams[s.to_move as usize].sample(policy, &s);
            s.apply_player(action as u16);
            left -= 1;
        }
    }
    match s.winner() {
        -1 => 0.0,
        winner if winner == me as i8 => 1.0,
        _ => -1.0,
    }
}

/// Evaluate every candidate once per deal before updating the root policy.
pub fn search(
    worlds: &[(State, f64)],
    policy: &Policy,
    net: &Net,
    plies: u32,
    eta: f64,
    alpha: f64,
    rng: &mut Rng,
) -> Result<Decision, String> {
    let total: f64 = worlds.iter().map(|(_, w)| w).sum();
    if !total.is_finite() || total <= 0.0 || worlds.iter().any(|(_, w)| *w < 0.0) {
        return Err("need nonnegative deal weights of positive finite mass".into());
    }
    let root = &worlds[0].0;
    let view = Observation::new(root);
    if worlds
        .iter()
        .any(|(s, _)| s.is_pending() || s.is_terminal() || Observation::new(s) != view)
    {
        return Err("deals must share a root decision and observation".into());
    }
    let legal = root.legal_actions();
    let actions = legal.as_slice();
    let prior: Vec<_> = policy
        .probabilities(&view, actions)
        .into_iter()
        .map(|(_, p)| p as f64)
        .collect();
    let mut q = vec![0.0; actions.len()];
    for (s, weight) in worlds {
        if *weight == 0.0 {
            continue;
        }
        for (&a, value) in actions.iter().zip(&mut q) {
            let mut next = s.clone();
            next.apply_player(a as u16);
            *value += (weight / total) * rollout(next, root.to_move, policy, net, plies, rng);
        }
    }
    let p = update(&prior, &q, eta, alpha)?;
    let action = actions[sample(&p, rng)];
    let rows = actions
        .iter()
        .zip(q)
        .zip(p)
        .map(|((&a, v), p)| (a, v, p))
        .collect();
    Ok(Decision { action, rows })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::engine::{replay, DRAW_BLIND, NUM_BRIDGES, NUM_ISLANDS, SKIP};
    use crate::nn::NUM_INPUTS;
    use crate::policy::INPUTS;

    fn deal(card: i64) -> State {
        replay(&[1, 4, 5, card, 3, 7, 9, 10, 11]).unwrap().0
    }

    #[test]
    fn mirror_step_matches_closed_form_odds_and_samples_the_distribution() {
        // Prior odds of 4 times a value tilt of 9, raised to 1/2.
        let p = update(&[0.8, 0.2], &[3.0_f64.ln(), 0.0], 2.0, 0.5).unwrap();
        assert!((p[0] - 6.0 / 7.0).abs() < 1e-12);
        assert!((p[1] - 1.0 / 7.0).abs() < 1e-12);
        let mut rng = Rng::new(42);
        let second = (0..7000).filter(|_| sample(&p, &mut rng) == 1).count();
        assert!((850..1150).contains(&second));
        let peaked = update(&[0.5, 0.5], &[-1.0, 1.0], 1000.0, 0.0).unwrap();
        assert_eq!(peaked, [0.0, 1.0]);
    }

    #[test]
    fn reject_invalid_updates() {
        assert!(update(&[1.0], &[0.0], 0.0, 0.1).is_err());
        assert!(update(&[1.0], &[0.0], 1.0, -0.1).is_err());
        assert!(update(&[0.0], &[1.0], 1.0, 0.0).is_err());
        assert!(update(&[1.0], &[f64::NAN], 1.0, 0.0).is_err());
        assert!(update(&[1.0], &[], 1.0, 0.0).is_err());
    }

    #[test]
    fn every_candidate_uses_the_same_weighted_worlds() {
        let policy = Policy::new(&[INPUTS, 1], &[0.0; INPUTS + 1]).unwrap();
        let mut weights = [0.0; NUM_INPUTS + 1];
        // A single copy of island 0 in the mover's hand gives a logit of 2.
        weights[3 * NUM_BRIDGES + 2 * NUM_ISLANDS] = 4.0;
        let net = Net::new(&[NUM_INPUTS, 1], &weights).unwrap();
        let decide =
            |worlds: &[(State, f64)]| search(worlds, &policy, &net, 0, 2.0, 0.1, &mut Rng::new(81));
        let worlds = [(deal(0), 3.0), (deal(8), 1.0)];
        let result = decide(&worlds).unwrap();
        assert_eq!(result.action, decide(&worlds).unwrap().action);
        let legal = worlds[0].0.legal_actions();
        assert_eq!(result.rows.len(), legal.len);
        let mut total = 0.0;
        for (&a, &(action, value, probability)) in legal.as_slice().iter().zip(&result.rows) {
            assert_eq!(action, a);
            // A draw or skip passes the turn. The root hand has no island 0.
            let expected = if (DRAW_BLIND..=SKIP).contains(&(a as u16)) {
                -0.75 * 1.0_f64.tanh()
            } else {
                0.0
            };
            assert!((value - expected).abs() < 1e-12);
            total += probability;
        }
        assert!((total - 1.0).abs() < 1e-12);
        assert!(decide(&[(deal(0), 0.0)]).is_err());
        let other = replay(&[0, 4, 5, 1, 3, 7, 9, 10, 11]).unwrap().0;
        assert!(decide(&[(deal(0), 1.0), (other, 1.0)]).is_err());
    }

    #[test]
    fn rollouts_resolve_draws_and_use_terminal_outcomes() {
        let mut w = [0.0; INPUTS + 1];
        w[2] = 200.0; // Force the blind draw on both sides.
        let policy = Policy::new(&[INPUTS, 1], &w).unwrap();
        let mut b = [0.0; NUM_INPUTS + 1];
        b[NUM_INPUTS] = 2.0;
        let net = Net::new(&[NUM_INPUTS, 1], &b).unwrap();
        let value = |s, plies| rollout(s, 0, &policy, &net, plies, &mut Rng::new(43));
        assert_eq!(value(deal(0), 1), -1.0_f64.tanh());
        assert_eq!(value(deal(0), 2), 1.0_f64.tanh());
        let mut end = deal(0);
        end.premature_winner = 1;
        assert_eq!(value(end, 2), -1.0);
    }
}
