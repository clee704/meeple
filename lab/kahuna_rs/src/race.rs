//! Estimate the winner of a single perturbed mirror step. The random
//! perturbations stay fixed across rounds. All surviving moves see the
//! same deals, so uncertainty can be estimated on payoff differences.

use crate::ataraxos::{rollout, Decision};
use crate::engine::{Entry, State};
use crate::policy::Observation;
use crate::posterior::{draw, Deal, Model};
use crate::research::Planner;
use crate::rng::Rng;

struct Arm {
    action: u8,
    offset: f64,
    outcomes: Vec<f64>,
    q: f64,
}

impl Arm {
    fn score(&self) -> f64 {
        self.q + self.offset
    }

    // Compare the gap in perturbed values with the variation in *paired*
    // rewards. This ranking statistic is not a confidence bound.
    fn deficit(&self, best: &Self, worlds: &[Deal]) -> f64 {
        let gap = best.score() - self.score();
        let spread: f64 = self
            .outcomes
            .iter()
            .zip(&best.outcomes)
            .zip(worlds)
            .map(|((&x, &y), d)| (d.weight * ((x - y) - (self.q - best.q))).powi(2))
            .sum();
        gap / spread.sqrt().max(1e-12)
    }
}

fn schedule(mut n: usize, mut budget: usize) -> Vec<usize> {
    let mut batches = Vec::new();
    while n > 1 {
        let rounds = n.next_power_of_two().ilog2() as usize;
        let count = (budget / rounds / n).max(1);
        batches.push(count);
        budget = budget.saturating_sub(count * n);
        n = n.div_ceil(2);
    }
    batches
}

pub fn search(
    p: &Planner,
    s: &State,
    entries: &[Entry],
    budget: usize,
    method: &str,
    rng: &mut Rng,
) -> Result<Decision, String> {
    let actions = s.legal_actions();
    if actions.len == 1 {
        let a = actions.items[0];
        return Ok(Decision {
            action: a,
            rows: vec![(a, 0.0, 1.0)],
        });
    }
    let batches = if method == "coupled" {
        vec![budget.div_ceil(actions.len)]
    } else {
        schedule(actions.len, budget)
    };
    let model = p.belief.as_ref().map_or(Model::Cards, Model::Hand);
    let deals = draw(entries, s.to_move, batches.iter().sum(), model, rng)?;
    let mut arms: Vec<Arm> = p
        .policy
        .probabilities(&Observation::new(s), actions.as_slice())
        .into_iter()
        .map(|(action, prior)| {
            let g = -(-rng.random().max(f64::MIN_POSITIVE).ln()).ln();
            let offset = f64::from(prior).ln() / p.eta + (p.alpha + 1.0 / p.eta) * g;
            Arm {
                action,
                offset,
                outcomes: Vec::new(),
                q: 0.0,
            }
        })
        .collect();
    let mut active: Vec<usize> = (0..arms.len()).collect();
    let mut seen = 0;
    for count in batches {
        for d in &deals[seen..seen + count] {
            let common = rng.next_u64();
            for &i in &active {
                let arm = &mut arms[i];
                let mut next = d.state.clone();
                next.apply_player(arm.action.into());
                let seed = if method == "halve" {
                    rng.next_u64()
                } else {
                    common
                };
                arm.outcomes.push(rollout(
                    next,
                    s.to_move,
                    &p.policy,
                    &p.net,
                    p.plies,
                    &mut Rng::new(seed),
                ));
            }
        }
        seen += count;
        let mass: f64 = deals[..seen].iter().map(|d| d.weight).sum();
        for &i in &active {
            arms[i].q = arms[i]
                .outcomes
                .iter()
                .zip(&deals)
                .map(|(x, d)| d.weight * x)
                .sum::<f64>()
                / mass;
        }
        active.sort_by(|&i, &j| arms[j].score().total_cmp(&arms[i].score()));
        if method == "race" && active.len() > 2 {
            let best = &arms[active[0]];
            let mut rank = vec![0.0; arms.len()];
            for &i in &active[1..] {
                rank[i] = arms[i].deficit(best, &deals);
            }
            active[1..].sort_by(|&i, &j| rank[i].total_cmp(&rank[j]));
        }
        active.truncate(active.len().div_ceil(2));
    }
    let action = arms[active[0]].action;
    // Conditional on the Gumbel draw and simulations, selection is deterministic.
    let rows = arms
        .iter()
        .map(|a| (a.action, a.q, f64::from(a.action == action)))
        .collect();
    Ok(Decision { action, rows })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn covariance_changes_which_challenger_survives() {
        let d = Deal {
            state: State::new_initial(),
            weight: 0.5,
            history: Vec::new(),
        };
        let worlds = [
            d,
            Deal {
                state: State::new_initial(),
                weight: 0.5,
                history: Vec::new(),
            },
        ];
        let make = |a, b| Arm {
            action: 0,
            offset: 0.0,
            outcomes: vec![a, b],
            q: (a + b) / 2.0,
        };
        let best = make(0.6, -0.4);
        let certain = make(0.55, -0.45);
        let uncertain = make(-0.55, 0.45);
        assert!(certain.score() > uncertain.score());
        assert!(certain.deficit(&best, &worlds) > uncertain.deficit(&best, &worlds));
    }

    #[test]
    fn distribute_budget_across_survivors() {
        assert_eq!(schedule(5, 120), vec![8, 13, 20]);
        assert_eq!(schedule(2, 24), vec![12]);
    }
}
