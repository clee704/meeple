//! Autoregressive choices for the opponent's hand and private discards.
//! The forward filter supplies the prior and rules out impossible prefixes.

use crate::determinize::{compile, resample, Flow};
use crate::engine::{replay, Entry, State, NONE, NUM_ISLANDS};
use crate::rng::Rng;
use crate::selfplay::{write_row, History, ROW};
use pyo3::prelude::*;
use pyo3::types::PyBytes;
use std::sync::OnceLock;

const CLASSES: usize = 6;
type Labels = [u8; NUM_ISLANDS];
type Prior = [f32; CLASSES];

// (hand, discarded) in order (0,0), (1,0), (2,0), (0,1), (1,1), (0,2).
fn label(hand: u8, discarded: u8) -> u8 {
    hand + [0, 3, 5][discarded as usize]
}

struct Support(Vec<(Labels, usize, f64)>);

impl Support {
    fn new(flow: &Flow) -> Self {
        let mut states: Vec<_> = flow
            .states()
            .enumerate()
            .map(|(index, (hand, discarded, weight))| {
                let labels = std::array::from_fn(|i| label(hand[i] as u8, discarded[i] as u8));
                (labels, index, weight)
            })
            .collect();
        states.sort_unstable_by_key(|s| s.0);
        Self(states)
    }

    fn matching(&self, prefix: &[u8]) -> &[(Labels, usize, f64)] {
        let n = prefix.len();
        let start = self.0.partition_point(|s| &s.0[..n] < prefix);
        let end = self.0.partition_point(|s| &s.0[..n] <= prefix);
        &self.0[start..end]
    }

    fn log_prior(&self, prefix: &[u8]) -> Result<Prior, String> {
        if prefix.len() >= NUM_ISLANDS {
            return Err("need a partial assignment".into());
        }
        let mut mass = [0.0; CLASSES];
        for &(labels, _, weight) in self.matching(prefix) {
            mass[labels[prefix.len()] as usize] += weight;
        }
        let total: f64 = mass.iter().sum();
        if total == 0.0 {
            return Err("impossible assignment".into());
        }
        Ok(mass.map(|m| (m / total).ln() as f32))
    }
}

#[pyclass]
struct BeliefFlow {
    entries: Vec<Entry>,
    viewer: usize,
    flow: Flow,
    support: OnceLock<Support>,
}

#[pymethods]
impl BeliefFlow {
    #[new]
    fn new(history: Vec<i64>) -> PyResult<Self> {
        let (state, entries) = crate::decision(&history)?;
        let viewer = state.to_move as usize;
        let flow = compile(&entries, viewer);
        Ok(Self {
            entries,
            viewer,
            flow,
            support: OnceLock::new(),
        })
    }

    fn baseline(&self, count: usize, seed: u64) -> PyResult<Vec<Vec<i64>>> {
        let mut rng = Rng::new(seed);
        (0..count)
            .map(|_| {
                let mut history = Vec::new();
                resample(
                    &self.entries,
                    &self.flow,
                    self.viewer,
                    &mut rng,
                    &mut history,
                )
                .map_err(crate::err)?;
                Ok(history)
            })
            .collect()
    }

    fn log_priors(&self, prefixes: Vec<Vec<u8>>) -> PyResult<Vec<Prior>> {
        let support = self.support.get_or_init(|| Support::new(&self.flow));
        prefixes
            .iter()
            .map(|p| support.log_prior(p).map_err(crate::err))
            .collect()
    }

    fn sample(&self, assignments: Vec<Labels>, seed: u64) -> PyResult<Vec<Vec<i64>>> {
        let support = self.support.get_or_init(|| Support::new(&self.flow));
        let mut rng = Rng::new(seed);
        assignments
            .iter()
            .map(|labels| {
                let &(_, index, _) = support
                    .matching(labels)
                    .first()
                    .ok_or_else(|| crate::err("impossible assignment".into()))?;
                self.flow
                    .history_for(index, &self.entries, self.viewer, &mut rng)
                    .map_err(crate::err)
            })
            .collect()
    }
}

/// One row per decision. The true labels and teacher-forced log priors precede
/// the mover's observation, whose history is padded to the game length.
#[pyfunction]
fn belief_examples<'py>(py: Python<'py>, history: Vec<i64>) -> PyResult<Bound<'py, PyBytes>> {
    let (end, entries) = replay(&history).map_err(crate::err)?;
    if !end.is_terminal() {
        return Err(crate::err("need a complete game".into()));
    }
    let decisions = entries.iter().filter(|e| e.actor != NONE).count();
    let stride = 4 * (NUM_ISLANDS * (1 + CLASSES) + ROW + entries.len());
    let mut bytes = vec![0; decisions * stride];
    py.detach(|| -> Result<(), String> {
        let mut rows = bytes.chunks_exact_mut(stride);
        let mut log = History::default();
        let mut state = State::new_initial();
        for (t, entry) in entries.iter().enumerate() {
            if entry.actor == NONE {
                log.chance(entry.dest, entry.action, entry.reshuffle);
            } else {
                let viewer = entry.actor as usize;
                let other = 1 - viewer;
                let labels: Labels = std::array::from_fn(|i| {
                    label(state.hands[other][i], state.hidden_discards[other][i])
                });
                let support = Support::new(&compile(&entries[..t], viewer));
                let row = rows.next().unwrap();
                let (targets, observation) = row.split_at_mut(4 * NUM_ISLANDS * (1 + CLASSES));
                let mut fields = targets.chunks_exact_mut(4);
                for y in labels {
                    fields
                        .next()
                        .unwrap()
                        .copy_from_slice(&f32::from(y).to_le_bytes());
                }
                for i in 0..NUM_ISLANDS {
                    let prior = support.log_prior(&labels[..i])?;
                    if !prior[labels[i] as usize].is_finite() {
                        return Err(format!("card-flow filter lost true state at action {t}"));
                    }
                    for logp in prior {
                        fields.next().unwrap().copy_from_slice(&logp.to_le_bytes());
                    }
                }
                write_row(observation, &state, log.events(false), false);
                log.player(entry.actor as u8, entry.action);
            }
            state.apply_checked(history[t])?;
        }
        Ok(())
    })
    .map_err(crate::err)?;
    Ok(PyBytes::new(py, &bytes))
}

pub fn register(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_class::<BeliefFlow>()?;
    m.add_function(wrap_pyfunction!(belief_examples, m)?)
}
