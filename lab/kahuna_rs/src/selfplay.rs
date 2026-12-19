//! Parallel games for on-policy data collection. One network call covers
//! one player action per game, including forced plays. Chance stays here.

use crate::engine::{
    Reason, State, BRIDGES, DEST_FACEUP0, DISCARD_BASE, FACEUP_BASE, NONE, NUM_ACTIONS,
    NUM_ISLANDS, SKIP,
};
use crate::policy::Observation;
use crate::rng::Rng;
use pyo3::prelude::*;
use pyo3::types::PyBytes;

const TOKENS: usize = NUM_ISLANDS + 1;
const WIDTH: usize = 14 + NUM_ISLANDS + 3;
const EXPANDED_WIDTH: usize = WIDTH + 2;
pub(crate) const ROW: usize = 1 + NUM_ACTIONS + TOKENS * WIDTH;
const EXPANDED_ROW: usize = 1 + NUM_ACTIONS + TOKENS * EXPANDED_WIDTH;
const RECENT: usize = 32;

// Zero pads short rows. Each seat has its own action IDs, with a separate
// range for the slot and island of a face-up take. Chance IDs follow.
const MOVES: usize = NUM_ACTIONS + 3 * NUM_ISLANDS;
const HAND: usize = 1 + 2 * MOVES;
const UNKNOWN: usize = HAND + NUM_ISLANDS;
const REVEAL: usize = UNKNOWN + 1;
const HISTORY_VOCAB: usize = REVEAL + 2 * 3 * NUM_ISLANDS;

#[derive(Default)]
pub(crate) struct History {
    // The next take names only a slot, so remember its last public deal.
    face_up: [u8; 3],
    events: Vec<[u16; 2]>,
}

impl History {
    // Count player actions, keeping each action's chance outcomes with it.
    // The initial deal precedes the first action, even in a short game.
    pub(crate) fn events(&self, recent: bool) -> &[[u16; 2]] {
        if !recent {
            return &self.events;
        }
        let mut first = self.events.len();
        let mut count = 0;
        for (i, event) in self.events.iter().enumerate().rev() {
            if (event[0] as usize) < HAND {
                first = i;
                count += 1;
                if count == RECENT {
                    break;
                }
            }
        }
        &self.events[first..]
    }

    pub(crate) fn chance(&mut self, dest: u8, card: u8, reshuffle: bool) {
        let tokens = if dest < DEST_FACEUP0 {
            let mut tokens = [UNKNOWN as u16; 2];
            tokens[dest as usize] = (HAND + card as usize) as u16;
            tokens
        } else {
            let slot = (dest - DEST_FACEUP0) as usize;
            self.face_up[slot] = card;
            let group = slot + 3 * usize::from(reshuffle);
            [(REVEAL + group * NUM_ISLANDS + card as usize) as u16; 2]
        };
        self.events.push(tokens);
    }

    pub(crate) fn player(&mut self, actor: u8, action: u8) {
        let id = if (FACEUP_BASE..SKIP).contains(&(action as u16)) {
            let slot = action as usize - FACEUP_BASE as usize;
            NUM_ACTIONS + slot * NUM_ISLANDS + self.face_up[slot] as usize
        } else {
            action as usize
        };
        let visible = if action as u16 >= DISCARD_BASE {
            DISCARD_BASE as usize
        } else {
            id
        };
        let mut tokens = [(1 + MOVES + visible) as u16; 2];
        tokens[actor as usize] = (1 + id) as u16;
        self.events.push(tokens);
    }
}

// The first token summarizes the turn. Each island gets its own features,
// the public bridge adjacency row and one flag per face-up slot.
fn encode(s: &State, expanded: bool) -> [f32; EXPANDED_ROW] {
    let mut x = [0.0; EXPANDED_ROW];
    let width = if expanded { EXPANDED_WIDTH } else { WIDTH };
    x[0] = s.to_move.into();
    for &a in s.legal_actions().as_slice() {
        x[1 + a as usize] = 1.0;
    }
    let f = Observation::new(s).features();
    let tokens = &mut x[1 + NUM_ACTIONS..];
    tokens[..10].copy_from_slice(&f.common);
    let me = s.to_move as usize;
    if expanded {
        tokens[10] = s.scores[me] as f32;
        tokens[11] = s.scores[1 - me] as f32;
    }
    let island = |i: usize| (i + 1) * width;
    for (i, features) in f.islands.iter().enumerate() {
        let row = &mut tokens[island(i)..island(i) + width];
        row[..14].copy_from_slice(features);
        if expanded {
            row[7] = s.discard[i].into();
            row[WIDTH] = s.faceup_takes[me][i].into();
            row[WIDTH + 1] = s.hidden_discards[me][i].into();
        }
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

fn row_len(expanded: bool, recent: bool, events: usize) -> usize {
    let base = if expanded { EXPANDED_ROW } else { ROW };
    // A masked padding token keeps the attention axis nonempty at the opening.
    base + events.max(usize::from(recent))
}

pub(crate) fn write_row(out: &mut [u8], state: &State, events: &[[u16; 2]], expanded: bool) {
    let (features, history) = out.split_at_mut(row_len(expanded, false, 0) * 4);
    for (dst, v) in features.chunks_exact_mut(4).zip(encode(state, expanded)) {
        dst.copy_from_slice(&v.to_le_bytes());
    }
    // PyBytes::new_with zeroes any remaining bytes for right padding.
    for (dst, ids) in history.chunks_exact_mut(4).zip(events.iter().rev()) {
        dst.copy_from_slice(&f32::from(ids[state.to_move as usize]).to_le_bytes());
    }
}

fn replay_input(history: &[i64], include_history: bool) -> PyResult<(State, History)> {
    let (state, entries) = crate::decision(history)?;
    let mut log = History::default();
    if include_history {
        log.events.reserve(entries.len());
        for e in entries {
            if e.actor == NONE {
                log.chance(e.dest, e.action, e.reshuffle);
            } else {
                log.player(e.actor as u8, e.action);
            }
        }
    }
    Ok((state, log))
}

/// Reuse the self-play observation at an external tournament decision.
#[pyfunction]
#[pyo3(signature = (history, include_history=false, expanded=false, recent=false))]
fn move_input<'py>(
    py: Python<'py>,
    history: Vec<i64>,
    include_history: bool,
    expanded: bool,
    recent: bool,
) -> PyResult<Bound<'py, PyBytes>> {
    let (state, log) = replay_input(&history, include_history || recent)?;
    let events = log.events(recent);
    PyBytes::new_with(py, row_len(expanded, recent, events.len()) * 4, |out| {
        write_row(out, &state, events, expanded);
        Ok(())
    })
}

struct Game {
    state: State,
    rng: Rng,
    history: Option<History>,
    record: Option<Vec<i64>>,
}

impl Game {
    fn events(&self, recent: bool) -> &[[u16; 2]] {
        self.history.as_ref().map_or(&[], |h| h.events(recent))
    }

    fn deal(&mut self) {
        let s = &mut self.state;
        while s.is_pending() {
            let card = s.pile_card(self.rng.below(s.pile_len as usize));
            if let Some(h) = &mut self.history {
                h.chance(
                    s.pending[0],
                    card as u8,
                    s.pending_reason == Reason::Reshuffle,
                );
            }
            if let Some(record) = &mut self.record {
                record.push(card as i64);
            }
            s.apply_chance(card);
        }
    }
}

#[pyclass]
struct SelfPlay {
    games: Vec<Game>,
    expanded: bool,
    recent: bool,
    completed: Vec<Vec<i64>>,
}

#[pymethods]
impl SelfPlay {
    #[new]
    #[pyo3(signature = (count, seed, include_history=false, expanded=false, recent=false, record=false))]
    fn new(
        count: usize,
        seed: u64,
        include_history: bool,
        expanded: bool,
        recent: bool,
        record: bool,
    ) -> PyResult<Self> {
        if count == 0 {
            return Err(crate::err("empty batch".into()));
        }
        let mut seeds = Rng::new(seed);
        let games = (0..count)
            .map(|_| {
                let mut game = Game {
                    state: State::new_initial(),
                    rng: Rng::new(seeds.next_u64()),
                    history: (include_history || recent).then(History::default),
                    record: record.then(Vec::new),
                };
                game.deal();
                game
            })
            .collect();
        Ok(Self {
            games,
            expanded,
            recent,
            completed: Vec::new(),
        })
    }

    /// Drain finished logs for training a separate belief model.
    fn completed(&mut self) -> Vec<Vec<i64>> {
        std::mem::take(&mut self.completed)
    }

    /// Each little-endian f32 row contains the acting seat, legal mask and tokens.
    /// Optional event IDs follow newest first, zero-padded to the longest game.
    fn observe<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyBytes>> {
        let longest = self
            .games
            .iter()
            .map(|g| g.events(self.recent).len())
            .max()
            .unwrap();
        let stride = row_len(self.expanded, self.recent, longest) * 4;
        PyBytes::new_with(py, self.games.len() * stride, |out| {
            for (chunk, game) in out.chunks_exact_mut(stride).zip(&self.games) {
                write_row(chunk, &game.state, game.events(self.recent), self.expanded);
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
                .any(|(g, a)| !g.state.legal_actions().as_slice().contains(a))
        {
            return Err(crate::err("need one legal move per game".into()));
        }
        Ok(self
            .games
            .iter_mut()
            .zip(actions)
            .map(|(g, a)| {
                if let Some(h) = &mut g.history {
                    h.player(g.state.to_move, a);
                }
                if let Some(record) = &mut g.record {
                    record.push(a.into());
                }
                g.state.apply_player(a.into());
                g.deal();
                if !g.state.is_terminal() {
                    return -2;
                }
                let winner = g.state.winner();
                if let Some(record) = &mut g.record {
                    self.completed.push(std::mem::take(record));
                }
                g.state = State::new_initial();
                if let Some(h) = &mut g.history {
                    h.events.clear();
                }
                g.deal();
                winner
            })
            .collect())
    }
}

pub fn register(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_class::<SelfPlay>()?;
    m.add_function(wrap_pyfunction!(move_input, m)?)?;
    m.add("MOVE_SHAPE", (TOKENS, WIDTH, NUM_ACTIONS))?;
    m.add("EXPANDED_MOVE_SHAPE", (TOKENS, EXPANDED_WIDTH, NUM_ACTIONS))?;
    m.add("HISTORY_VOCAB", HISTORY_VOCAB)?;
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::engine::{replay, DRAW_BLIND};

    #[test]
    fn tokens_hide_the_other_hand_but_distinguish_public_slots() {
        let view =
            |other, a, b| encode(&replay(&[1, 4, 5, other, 3, 7, a, b, 11]).unwrap().0, false);
        assert_eq!(view(0, 9, 10), view(8, 9, 10));
        assert_ne!(view(0, 9, 10), view(0, 10, 9));
    }

    #[test]
    fn only_the_owner_sees_deals_blind_draws_and_discards() {
        let views = |initial, blind, discard| {
            let actions = [
                0, 1, 2, initial, 4, 5, 6, 7, 8, 135, 9, 135, blind, 135, 10, 135, 11, 140, 135, 0,
                discard, 135, 1,
            ];
            let (_, log) = replay_input(&actions, true).unwrap();
            [0, 1].map(|seat| log.events.iter().map(|e| e[seat]).collect::<Vec<_>>())
        };
        let original = views(3, 2, 144);
        for changed in [views(9, 2, 144), views(3, 10, 144), views(3, 2, 145)] {
            assert_eq!(original[0], changed[0]);
            assert_ne!(original[1], changed[1]);
        }
    }

    fn ids(bytes: &[u8]) -> Vec<usize> {
        bytes[ROW * 4..]
            .chunks_exact(4)
            .map(|v| f32::from_le_bytes(v.try_into().unwrap()) as usize)
            .collect()
    }

    #[test]
    fn takes_keep_the_public_card_and_slot_before_the_refill() {
        let (state, log) = replay_input(&[0, 1, 2, 3, 4, 5, 6, 7, 8, 137, 9], true).unwrap();
        let mut bytes = vec![0; (ROW + log.events.len()) * 4];
        write_row(&mut bytes, &state, &log.events, false);
        assert_eq!(
            ids(&bytes),
            [
                REVEAL + NUM_ISLANDS + 9,
                1 + MOVES + NUM_ACTIONS + NUM_ISLANDS + 7,
                REVEAL + 2 * NUM_ISLANDS + 8,
                REVEAL + NUM_ISLANDS + 7,
                REVEAL + 6,
                HAND + 5,
                HAND + 4,
                HAND + 3,
                UNKNOWN,
                UNKNOWN,
                UNKNOWN,
            ]
        );
    }

    #[test]
    fn only_shorter_histories_get_padding_on_the_right() {
        Python::initialize();
        Python::attach(|py| {
            let mut games = SelfPlay::new(2, 37, true, false, false, false).unwrap();
            games.step(vec![SKIP as u8, DRAW_BLIND as u8]).unwrap();
            let batch = games.observe(py).unwrap();
            let (skip, draw) = batch.as_bytes().split_at((ROW + 11) * 4);
            let (skip, draw) = (ids(skip), ids(draw));
            assert_eq!(skip[0], 1 + MOVES + SKIP as usize);
            assert_eq!(skip[10], 0);
            assert_eq!(draw[0], UNKNOWN);
            assert_eq!(draw[1], 1 + MOVES + DRAW_BLIND as usize);
            assert_eq!(draw.len(), 11);
            assert!(skip[..10]
                .iter()
                .chain(&draw)
                .all(|&id| (1..HISTORY_VOCAB).contains(&id)));
        });
    }

    #[test]
    fn self_play_matches_replay_through_a_reset() {
        Python::initialize();
        Python::attach(|py| {
            let mut batch = SelfPlay::new(1, 37, true, false, false, false).unwrap();
            let mut plain = SelfPlay::new(1, 37, false, false, false, false).unwrap();
            let mut rng = Rng::new(Rng::new(37).next_u64());
            let mut state = State::new_initial();
            let mut actions = Vec::new();
            let mut reset = false;
            for _ in 0..500 {
                while state.is_pending() {
                    let card = state.pile_card(rng.below(state.pile_len as usize));
                    actions.push(card as i64);
                    state.apply_chance(card);
                }
                let live = batch.observe(py).unwrap();
                let replayed = move_input(py, actions.clone(), true, false, false).unwrap();
                assert_eq!(live.as_bytes().len(), (ROW + actions.len()) * 4);
                assert_eq!(live.as_bytes(), replayed.as_bytes());
                assert_eq!(
                    &live.as_bytes()[..ROW * 4],
                    plain.observe(py).unwrap().as_bytes()
                );
                if reset {
                    return;
                }
                let action = state.legal_actions().as_slice()[0];
                actions.push(action as i64);
                state.apply_player(action as u16);
                let result = batch.step(vec![action]).unwrap();
                assert_eq!(result, plain.step(vec![action]).unwrap());
                if result[0] != -2 {
                    assert!(state.is_terminal());
                    actions.clear();
                    state = State::new_initial();
                    reset = true;
                }
            }
            panic!("game did not finish");
        });
    }
}
