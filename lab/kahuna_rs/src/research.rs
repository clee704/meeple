//! Decision-time search experiments with a shared rollout and leaf model.

use crate::ataraxos;
use crate::belief::Belief;
use crate::engine::replay;
use crate::nn::Net;
use crate::policy::Policy;
use crate::posterior::{draw, Model};
use crate::rng::Rng;
use pyo3::prelude::*;

type Weights = (Vec<usize>, Vec<f32>);
type Output = (u8, Vec<(u8, f64, f64)>);

#[pyclass(frozen)]
pub struct Planner {
    pub policy: Policy,
    pub net: Net,
    pub belief: Option<Belief>,
    pub plies: u32,
    pub eta: f64,
    pub alpha: f64,
}

#[pymethods]
impl Planner {
    #[new]
    #[pyo3(signature=(policy, value, plies, eta, alpha, belief=None))]
    fn new(
        policy: Weights,
        value: Weights,
        plies: u32,
        eta: f64,
        alpha: f64,
        belief: Option<Weights>,
    ) -> PyResult<Self> {
        ataraxos::update(&[1.0], &[0.0], eta, alpha).map_err(crate::err)?;
        Ok(Self {
            policy: Policy::new(&policy.0, &policy.1).map_err(crate::err)?,
            net: Net::new(&value.0, &value.1).map_err(crate::err)?,
            belief: belief
                .map(|(s, w)| Belief::new(&s, &w))
                .transpose()
                .map_err(crate::err)?,
            plies,
            eta,
            alpha,
        })
    }

    /// Return the sampled action and (legal move, value, probability) rows.
    fn search(
        &self,
        py: Python<'_>,
        history: Vec<i64>,
        seed: u64,
        method: &str,
        budget: usize,
        width: usize,
    ) -> PyResult<Output> {
        py.detach(move || {
            let (s, entries) = replay(&history)?;
            if s.is_terminal() || s.is_pending() || budget == 0 || width == 0 {
                return Err("need a player decision and positive budget and width".into());
            }
            let mut rng = Rng::new(seed);
            if matches!(method, "race" | "paired" | "halve" | "coupled") {
                let d = crate::race::search(self, &s, &entries, budget, method, &mut rng)?;
                return Ok((d.action, d.rows));
            }
            if method == "turn" || method == "mean" {
                let d = crate::turn::search(
                    self,
                    &s,
                    &entries,
                    budget,
                    width,
                    method == "turn",
                    &mut rng,
                )?;
                return Ok((d.action, d.rows));
            }
            if method == "shallow" {
                let count = budget.div_ceil(s.legal_actions().len);
                let deals = draw(
                    &entries,
                    s.to_move,
                    count,
                    Model::History(&self.policy),
                    &mut rng,
                )?;
                let d = crate::gravel::shallow(self, &deals, width, &mut rng)?;
                return Ok((d.action, d.rows));
            }
            if method == "gravel" {
                let deals = draw(
                    &entries,
                    s.to_move,
                    budget,
                    Model::History(&self.policy),
                    &mut rng,
                )?;
                let result = crate::gravel::search(self, &deals, width, seed ^ 0x627365, &mut rng)?;
                return Ok((result.action, result.rows));
            }
            let count = budget.div_ceil(s.legal_actions().len);
            let model = self.belief.as_ref().map_or(Model::Cards, Model::Hand);
            let deals = draw(&entries, s.to_move, count, model, &mut rng)?;
            let decision = match method {
                "ataraxos" => {
                    let worlds: Vec<_> = deals.into_iter().map(|d| (d.state, d.weight)).collect();
                    ataraxos::search(
                        &worlds,
                        &self.policy,
                        &self.net,
                        self.plies,
                        self.eta,
                        self.alpha,
                        &mut rng,
                    )?
                }
                _ => return Err(format!("unknown planner {method}")),
            };
            Ok((decision.action, decision.rows))
        })
        .map_err(crate::err)
    }
}
