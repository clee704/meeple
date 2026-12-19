//! Contrastively score an opponent hand against draws from the card-flow sampler.

use crate::determinize::{compile, resample};
use crate::engine::{replay, State, BRIDGES, HAND_LIMIT, MAJORITY, NONE, NUM_ISLANDS};
use crate::nn::Mlp;
use crate::rng::Rng;
use pyo3::prelude::*;
use pyo3::types::PyBytes;

pub const INPUTS: usize = 18;
pub type Belief = Mlp<INPUTS>;
type Rows = [[f32; INPUTS]; HAND_LIMIT as usize];

/// One row per distinct hypothesized island card, with multiplicity in column 0.
/// All other evidence must be available to the player making the decision.
fn encode(s: &State) -> Rows {
    let me = s.to_move as usize;
    let them = 1 - me;
    let hand = &s.hands[them];
    let mut rows = Rows::default();
    let mut indices = [None; NUM_ISLANDS];
    let mut next = 0;
    for (i, &n) in hand.iter().enumerate() {
        if n == 0 {
            continue;
        }
        indices[i] = Some(next);
        let x = &mut rows[next];
        next += 1;
        x[0] = n as f32;
        x[1] = s.hands[me][i] as f32;
        x[2] = s.faceup_takes[them][i] as f32;
        x[3] = s.face_up.iter().filter(|&&c| c == i as i8).count() as f32;
        x[4] = (s.discard[i] + s.hidden_discards[me][i]) as f32;
        x[5] = s.hand_len[them] as f32;
        x[6] = s.pile_len as f32 / 8.0;
        x[7] = s.scoring_count as f32;
        x[8] = MAJORITY[i] as f32;
        x[9] = s.island_count[them][i] as f32;
        x[10] = s.island_count[me][i] as f32;
    }
    for (&owner, &(a, b)) in s.bridges.iter().zip(&BRIDGES) {
        for (i, j) in [(a, b), (b, a)] {
            let Some(index) = indices[i] else { continue };
            let x = &mut rows[index];
            if owner == NONE {
                x[11] += 1.0;
                x[12] += hand[j] as f32;
                x[13] += (s.island_count[them][j] + 1 == MAJORITY[j]) as u8 as f32;
                x[14] += (s.island_count[me][j] + 1 == MAJORITY[j]) as u8 as f32;
                x[15] += s.hands[me][j] as f32;
            } else if owner == me as i8 {
                x[16] += hand[j] as f32;
                x[17] += (s.island_count[me][j] == MAJORITY[j]) as u8 as f32;
            }
        }
    }
    rows
}

/// Estimate log p(hand | observation) / q(hand | observation), up to
/// a constant shared by all worlds at this decision. Here q is the sampler.
pub fn logit(net: &Belief, world: &State) -> f32 {
    encode(world)
        .iter()
        .take_while(|x| x[0] > 0.0)
        .map(|x| net.forward(x))
        .sum()
}

type Batch<'py> = (Bound<'py, PyBytes>, Bound<'py, PyBytes>);

/// Offline training only. Row group 0 comes from the actual replay. Other
/// groups are sampled independently and may include the actual hand again.
#[pyfunction]
fn belief_inputs(
    py: Python<'_>,
    history: Vec<i64>,
    seed: u64,
    negatives: usize,
) -> PyResult<Batch<'_>> {
    let (s, entries) = replay(&history).map_err(crate::err)?;
    if s.is_terminal() || s.is_pending() {
        return Err(crate::err("belief needs a player to move".into()));
    }
    let me = s.to_move as usize;
    let mut bytes = Vec::new();
    let mut hands = Vec::new();
    let mut add = |world: &State| {
        hands.extend_from_slice(&world.hands[1 - me]);
        for v in encode(world).into_iter().flatten() {
            bytes.extend_from_slice(&v.to_le_bytes());
        }
    };
    add(&s);
    let flow = compile(&entries, me);
    let mut rng = Rng::new(seed);
    let mut scratch = Vec::new();
    for _ in 0..negatives {
        let world = resample(&entries, &flow, me, &mut rng, &mut scratch).map_err(crate::err)?;
        add(&world);
    }
    Ok((PyBytes::new(py, &bytes), PyBytes::new(py, &hands)))
}

#[pyfunction]
fn belief_logit(history: Vec<i64>, sizes: Vec<usize>, weights: Vec<f32>) -> PyResult<f32> {
    let net = Belief::new(&sizes, &weights).map_err(crate::err)?;
    let (state, _) = crate::decision(&history)?;
    Ok(logit(&net, &state))
}

pub fn register(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_function(wrap_pyfunction!(belief_inputs, m)?)?;
    m.add_function(wrap_pyfunction!(belief_logit, m)?)?;
    m.add("BELIEF_INPUTS", INPUTS)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn private_discards_and_the_hidden_pile_do_not_enter_the_features() {
        let (left, _) = replay(&[
            1, 4, 5, 0, 3, 7, 2, 9, 10, 135, 6, 135, 11, 135, 8, 135, 2, 141, 135, 6,
        ])
        .unwrap();
        let (right, _) = replay(&[
            0, 4, 5, 0, 3, 7, 2, 9, 10, 135, 6, 135, 11, 135, 8, 135, 2, 140, 135, 6,
        ])
        .unwrap();
        assert_eq!(left.to_move, 1);
        assert_ne!(left.hidden_discards[0], right.hidden_discards[0]);
        assert_ne!(left.pile, right.pile);
        assert_eq!(left.hands, right.hands);
        assert_eq!(encode(&left), encode(&right));
    }
}
