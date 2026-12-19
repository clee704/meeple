//! Sample histories from the public belief conditional on one player's
//! information. The viewer's own action probabilities cancel in this ratio.

use crate::belief::{self, Belief};
use crate::determinize::{compile, resample};
use crate::engine::{Entry, State, DISCARD_BASE};
use crate::policy::{Observation, Policy};
use crate::rng::Rng;

pub enum Model<'a> {
    Cards,
    Hand(&'a Belief),
    History(&'a Policy),
}

pub struct Deal {
    pub state: State,
    pub weight: f64,
    pub history: Vec<i64>,
}

// The proposal already samples hidden discards uniformly over physical
// cards. Other observed moves only constrain which cards could be held.
fn log_ratio(history: &[i64], viewer: usize, policy: &Policy) -> f64 {
    let mut s = State::new_initial();
    let mut value = 0.0;
    for &action in history {
        if s.is_pending() {
            s.apply_chance(action as usize);
            continue;
        }
        if s.to_move as usize != viewer {
            let legal = s.legal_actions();
            let moves = policy.probabilities(&Observation::new(&s), legal.as_slice());
            let probability = moves.iter().find(|p| p.0 == action as u8).unwrap().1;
            value += f64::from(probability).ln();
            if action >= i64::from(DISCARD_BASE) {
                let i = action as usize - DISCARD_BASE as usize;
                value -=
                    (f64::from(s.hands[1 - viewer][i]) / f64::from(s.hand_len[1 - viewer])).ln();
            }
        }
        s.apply_player(action as u16);
    }
    value
}

pub fn draw(
    entries: &[Entry],
    viewer: u8,
    count: usize,
    model: Model<'_>,
    rng: &mut Rng,
) -> Result<Vec<Deal>, String> {
    let viewer = viewer as usize;
    let flow = compile(entries, viewer);
    let mut deals = Vec::with_capacity(count);
    let mut max = f64::NEG_INFINITY;
    let mut history = Vec::with_capacity(entries.len());
    for _ in 0..count {
        let state = resample(entries, &flow, viewer, rng, &mut history)?;
        let weight = match model {
            Model::Cards => 0.0,
            Model::Hand(net) => f64::from(belief::logit(net, &state)),
            Model::History(policy) => log_ratio(&history, viewer, policy),
        };
        max = max.max(weight);
        deals.push(Deal {
            state,
            weight,
            history: if matches!(model, Model::History(_)) {
                std::mem::take(&mut history)
            } else {
                Vec::new()
            },
        });
    }
    let mut total = 0.0;
    for d in &mut deals {
        d.weight = (d.weight - max).exp();
        total += d.weight;
    }
    if !total.is_finite() || total <= 0.0 {
        return Err("posterior has no finite support".into());
    }
    for d in &mut deals {
        d.weight /= total;
    }
    Ok(deals)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::policy::INPUTS;

    #[test]
    fn ratio_accounts_for_card_multiplicity_and_cancels_own_play() {
        let policy = Policy::new(&[INPUTS, 1], &[0.0; INPUTS + 1]).unwrap();
        let h = [1, 1, 2, 4, 5, 0, 3, 7, 9, 135, 6, 135, 11, 135, 8, 135, 2];
        let mut one = h.to_vec();
        let mut two = h.to_vec();
        one.push(142);
        two.push(141);
        let expected = log_ratio(&h, 0, &policy);
        assert_eq!(log_ratio(&two, 0, &policy), expected);
        let diff = log_ratio(&one, 1, &policy) - log_ratio(&two, 1, &policy);
        assert!((diff - 2.0_f64.ln()).abs() < 1e-10);
    }
}
