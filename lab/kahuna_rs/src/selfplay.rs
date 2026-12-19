//! Parallel games for on-policy data collection. One network call covers
//! one player action per game, including forced plays. Chance stays here.

use crate::engine::{State, BRIDGES, NONE, NUM_ACTIONS, NUM_ISLANDS};
use crate::policy::Observation;
use crate::rng::Rng;
use pyo3::prelude::*;
use pyo3::types::PyBytes;

const TOKENS: usize = NUM_ISLANDS + 1;
const WIDTH: usize = 14 + NUM_ISLANDS + 3;
const ROW: usize = 1 + NUM_ACTIONS + TOKENS * WIDTH;

// The first token summarizes the turn. Each island gets its own features,
// the public bridge adjacency row and one flag per face-up slot.
fn encode(s: &State) -> [f32; ROW] {
    let mut x = [0.0; ROW];
    x[0] = s.to_move.into();
    for &a in s.legal_actions().as_slice() {
        x[1 + a as usize] = 1.0;
    }
    let f = Observation::new(s).features();
    let tokens = &mut x[1 + NUM_ACTIONS..];
    tokens[..10].copy_from_slice(&f.common);
    let island = |i: usize| (i + 1) * WIDTH;
    for (i, features) in f.islands.iter().enumerate() {
        tokens[island(i)..island(i) + 14].copy_from_slice(features);
    }
    for (&owner, &(a, b)) in s.bridges.iter().zip(&BRIDGES) {
        let value = if owner == NONE {
            0.0
        } else if owner == s.to_move as i8 {
            1.0
        } else {
            -1.0
        };
        tokens[island(a) + 14 + b] = value;
        tokens[island(b) + 14 + a] = value;
    }
    for (slot, &card) in s.face_up.iter().enumerate() {
        if card != NONE {
            tokens[island(card as usize) + 14 + NUM_ISLANDS + slot] = 1.0;
        }
    }
    x
}

/// Reuse the self-play observation at an external tournament decision.
#[pyfunction]
fn move_input<'py>(py: Python<'py>, history: Vec<i64>) -> PyResult<Bound<'py, PyBytes>> {
    let state = crate::decision(&history)?;
    let row: Vec<_> = encode(&state)
        .into_iter()
        .flat_map(f32::to_le_bytes)
        .collect();
    Ok(PyBytes::new(py, &row))
}

fn deal(s: &mut State, rng: &mut Rng) {
    while s.is_pending() {
        s.apply_chance(s.pile_card(rng.below(s.pile_len as usize)));
    }
}

#[pyclass]
struct SelfPlay {
    games: Vec<(State, Rng)>,
}

#[pymethods]
impl SelfPlay {
    #[new]
    fn new(count: usize, seed: u64) -> PyResult<Self> {
        if count == 0 {
            return Err(crate::err("empty batch".into()));
        }
        let mut seeds = Rng::new(seed);
        let games = (0..count)
            .map(|_| {
                let mut s = State::new_initial();
                let mut rng = Rng::new(seeds.next_u64());
                deal(&mut s, &mut rng);
                (s, rng)
            })
            .collect();
        Ok(Self { games })
    }

    /// Each little-endian f32 row contains the acting seat, legal mask and tokens.
    fn observe<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyBytes>> {
        PyBytes::new_with(py, self.games.len() * ROW * 4, |out| {
            for (chunk, (s, _)) in out.chunks_exact_mut(ROW * 4).zip(&self.games) {
                for (dst, v) in chunk.chunks_exact_mut(4).zip(encode(s)) {
                    dst.copy_from_slice(&v.to_le_bytes());
                }
            }
            Ok(())
        })
    }

    /// Return -2 for ongoing games, -1 for a draw, or the winning seat.
    /// Each finished game resets before the next observation.
    fn step(&mut self, actions: Vec<u8>) -> PyResult<Vec<i8>> {
        if actions.len() != self.games.len()
            || self
                .games
                .iter()
                .zip(&actions)
                .any(|((s, _), a)| !s.legal_actions().as_slice().contains(a))
        {
            return Err(crate::err("need one legal move per game".into()));
        }
        Ok(self
            .games
            .iter_mut()
            .zip(actions)
            .map(|((s, rng), a)| {
                s.apply_player(a.into());
                deal(s, rng);
                if !s.is_terminal() {
                    return -2;
                }
                let winner = s.winner();
                *s = State::new_initial();
                deal(s, rng);
                winner
            })
            .collect())
    }
}

pub fn register(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_class::<SelfPlay>()?;
    m.add_function(wrap_pyfunction!(move_input, m)?)?;
    m.add("MOVE_SHAPE", (TOKENS, WIDTH, NUM_ACTIONS))?;
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::engine::replay;

    #[test]
    fn tokens_hide_the_other_hand_but_distinguish_public_slots() {
        let view = |other, a, b| encode(&replay(&[1, 4, 5, other, 3, 7, a, b, 11]).unwrap().0);
        assert_eq!(view(0, 9, 10), view(8, 9, 10));
        assert_ne!(view(0, 9, 10), view(0, 10, 9));
    }
}
