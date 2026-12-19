//! Score each legal reply with the same small network. Training, prediction
//! and simulated play all use this projection of the acting seat's history.

use crate::engine::{
    State, BRIDGES, DISCARD_BASE, DRAW_BLIND, FACEUP_BASE, MAJORITY, NONE, NUM_BRIDGES,
    NUM_ISLANDS, PLACE_B_BASE, REMOVE_AA_BASE, REMOVE_AB_BASE, REMOVE_BB_BASE, SKIP,
};
use crate::nn::Mlp;

const KINDS: usize = 6;
const FIRST: usize = KINDS + 10;
const SECOND: usize = FIRST + 14;
pub const INPUTS: usize = SECOND + 14;
pub type Policy = Mlp<INPUTS>;

/// The policy remembers face-up takes since the last shuffle. Histories
/// with the same summary share probabilities, including across sampled deals.
#[derive(PartialEq, Eq, Hash)]
pub struct Observation {
    me: usize,
    hand: [u8; NUM_ISLANDS],
    hand_len: [u8; 2],
    row: [i8; 3],
    takes: [u8; NUM_ISLANDS],
    spent: [u8; NUM_ISLANDS],
    bridges: [i8; NUM_BRIDGES],
    counts: [[u8; NUM_ISLANDS]; 2],
    pile_len: u8,
    round: u8,
    lead: i8,
    remaining: i8,
    played: bool,
    discarding: bool,
    previous_skip: bool,
}

impl Observation {
    pub fn new(s: &State) -> Self {
        let me = s.to_move as usize;
        Self {
            me,
            hand: s.hands[me],
            hand_len: s.hand_len,
            row: s.face_up,
            takes: s.faceup_takes[1 - me],
            spent: std::array::from_fn(|i| s.discard[i] + s.hidden_discards[me][i]),
            bridges: s.bridges,
            counts: s.island_count,
            pile_len: s.pile_len,
            round: s.scoring_count,
            lead: (s.scores[me] - s.scores[1 - me]) as i8,
            remaining: s.final_turns_remaining,
            played: s.played_card_this_turn,
            discarding: s.discarded_this_turn,
            previous_skip: s.previous_turn_was_skip,
        }
    }

    /// A card's usefulness depends on both ends of its available bridges.
    /// Compute the neighborhood once for all the legal actions.
    pub fn features(&self) -> Features {
        let us = self.me;
        let them = 1 - us;
        let mut islands = [[0.0; 14]; NUM_ISLANDS];
        for (i, x) in islands.iter_mut().enumerate() {
            let mine = self.counts[us][i];
            let theirs = self.counts[them][i];
            x[0] = MAJORITY[i] as f32;
            x[1] = mine as f32;
            x[2] = theirs as f32;
            x[3] = (mine + 1 == MAJORITY[i]) as u8 as f32;
            x[4] = (theirs + 1 == MAJORITY[i]) as u8 as f32;
            x[5] = self.hand[i] as f32;
            x[6] = self.takes[i] as f32;
            x[7] = self.spent[i] as f32;
        }
        for &card in &self.row {
            if card != NONE {
                islands[card as usize][8] += 1.0;
            }
        }
        for (&owner, &(a, b)) in self.bridges.iter().zip(&BRIDGES) {
            for (i, j) in [(a, b), (b, a)] {
                if owner == NONE {
                    islands[i][9] += 1.0;
                    islands[i][10] += islands[j][3];
                    islands[i][11] += islands[j][4];
                    islands[i][12] += self.hand[j] as f32;
                } else if owner == them as i8 {
                    islands[i][13] += self.hand[j] as f32;
                }
            }
        }
        let common = [
            self.hand_len[us] as f32,
            self.hand_len[them] as f32,
            self.pile_len as f32 / 8.0,
            self.row.iter().filter(|&&c| c != NONE).count() as f32,
            self.round as f32,
            self.lead as f32,
            self.remaining as f32,
            self.played as u8 as f32,
            self.discarding as u8 as f32,
            self.previous_skip as u8 as f32,
        ];
        Features {
            common,
            islands,
            row: self.row,
        }
    }
}

pub struct Features {
    pub(crate) common: [f32; 10],
    pub(crate) islands: [[f32; 14]; NUM_ISLANDS],
    row: [i8; 3],
}

impl Features {
    pub fn encode(&self, action: u8) -> [f32; INPUTS] {
        let (kind, first, second) = self.parts(action);
        let mut x = [0.0; INPUTS];
        x[kind] = 1.0;
        x[KINDS..FIRST].copy_from_slice(&self.common);
        if let Some(i) = first {
            x[FIRST..SECOND].copy_from_slice(&self.islands[i]);
        }
        if let Some(j) = second {
            x[SECOND..].copy_from_slice(&self.islands[j]);
        }
        x
    }

    fn parts(&self, action: u8) -> (usize, Option<usize>, Option<usize>) {
        let a = action as u16;
        if a < DRAW_BLIND {
            let (mut i, mut j) = BRIDGES[action as usize % NUM_BRIDGES];
            // The spent card comes first for placements and same-card removals.
            if (PLACE_B_BASE..REMOVE_AA_BASE).contains(&a)
                || (REMOVE_BB_BASE..REMOVE_AB_BASE).contains(&a)
            {
                std::mem::swap(&mut i, &mut j);
            }
            (usize::from(a >= REMOVE_AA_BASE), Some(i), Some(j))
        } else if a == DRAW_BLIND {
            (2, None, None)
        } else if a < SKIP {
            let card = self.row[(a - FACEUP_BASE) as usize];
            (3, Some(card as usize), None)
        } else if a == SKIP {
            (4, None, None)
        } else {
            (5, Some((a - DISCARD_BASE) as usize), None)
        }
    }
}

impl Policy {
    pub fn probabilities(&self, view: &Observation, legal: &[u8]) -> Vec<(u8, f32)> {
        let mut moves = Vec::with_capacity(legal.len());
        self.fill(view, legal, &mut moves);
        moves
    }

    fn fill(&self, view: &Observation, legal: &[u8], moves: &mut Vec<(u8, f32)>) {
        let features = view.features();
        let small = self.small();
        let mut previous = None;
        let mut prefix = [0.0; 32];
        moves.clear();
        moves.extend(legal.iter().map(|&a| {
            let Some(net) = &small else {
                return (a, self.forward(&features.encode(a)));
            };
            let (kind, first, second) = features.parts(a);
            // Moves of one kind share the first 16 inputs. Accumulate
            // them once in input order to preserve f32 rounding.
            if previous != Some(kind) {
                prefix = net.bias();
                net.add(&mut prefix, kind, &[1.0]);
                net.add(&mut prefix, KINDS, &features.common);
                previous = Some(kind);
            }
            let mut h = prefix;
            if let Some(i) = first {
                net.add(&mut h, FIRST, &features.islands[i]);
            }
            if let Some(j) = second {
                net.add(&mut h, SECOND, &features.islands[j]);
            }
            (a, net.finish(h))
        }));
        let best = moves.iter().map(|m| m.1).fold(f32::NEG_INFINITY, f32::max);
        let mut total = 0.0;
        for (_, p) in moves.iter_mut() {
            *p = (*p - best).exp();
            total += *p;
        }
        for (_, p) in moves {
            *p /= total;
        }
    }
}

/// Cache distributions in the tree, where observations recur. Rollouts
/// reuse one buffer so they neither fill the cache nor pay for lookups.
pub struct Replies {
    rng: crate::rng::Rng,
    cache: std::collections::HashMap<Observation, Vec<(u8, f32)>>,
    scratch: Vec<(u8, f32)>,
}

impl Replies {
    pub fn new(seed: u64) -> Self {
        Self {
            rng: crate::rng::Rng::new(seed ^ 0x6b6168756e61),
            cache: std::collections::HashMap::new(),
            scratch: Vec::new(),
        }
    }

    pub fn sample(&mut self, policy: &Policy, s: &State) -> u8 {
        let legal = s.legal_actions();
        if legal.len == 1 {
            return legal.items[0];
        }
        policy.fill(&Observation::new(s), legal.as_slice(), &mut self.scratch);
        Self::draw(&mut self.rng, &self.scratch)
    }

    pub fn sample_in_tree(&mut self, policy: &Policy, s: &State) -> u8 {
        let view = Observation::new(s);
        if let Some(moves) = self.cache.get(&view) {
            return Self::draw(&mut self.rng, moves);
        }
        if self.cache.len() >= 4096 {
            return self.sample(policy, s);
        }
        let legal = s.legal_actions();
        if legal.len == 1 {
            return legal.items[0];
        }
        let moves = policy.probabilities(&view, legal.as_slice());
        let action = Self::draw(&mut self.rng, &moves);
        self.cache.insert(view, moves);
        action
    }

    fn draw(rng: &mut crate::rng::Rng, moves: &[(u8, f32)]) -> u8 {
        let mut threshold = rng.random();
        for &(a, p) in moves {
            threshold -= p as f64;
            if threshold < 0.0 {
                return a;
            }
        }
        moves.last().unwrap().0
    }
}
