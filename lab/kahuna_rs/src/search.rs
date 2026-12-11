//! Port of `lab/ismcts.py`'s single-tree SO-ISMCTS with MAST (`trees` and
//! `parallel` are left out). Edge keys are `_LogNode.observed(me)` encoded
//! as integers: player keys are `actor * 256 + action`, with an opponent's
//! face-down discard masked to `actor * 256 + 255`; chance keys are
//! `CHANCE_KEY + destination * 16 + island`, with the opponent's blind
//! draw masked to island 15. Destinations 0..4 are hand0, hand1 and
//! faceup0..2; 5..7 are faceup0..2 dealt by a reshuffle.

use std::time::{Duration, Instant};

use crate::determinize::{compile, resample};
use crate::engine::{Entry, Reason, State, DISCARD_BASE, NUM_ACTIONS};
use crate::eval::{evaluate, logit, NUM_FEATURES};
use crate::rng::Rng;

const CHANCE: i8 = -1;
const MASKED_DISCARD: u16 = 255;
const CHANCE_KEY: u16 = 512;
const MASKED_CARD: u16 = 15;

#[derive(Clone, Copy, PartialEq, Eq)]
pub enum Leaf {
    Heuristic,
    Fit,
}

#[derive(Clone)]
pub struct Params {
    pub iterations: u64,
    pub seconds: Option<f64>,
    pub c: f64,
    pub random_rollout: bool,
    pub rollout_plies: u32,
    pub eval_scale: f64,
    pub margin_weight: f64,
    pub resample_every: u64,
    pub mast_eps: f64,
    pub leaf: Leaf,
    pub coef: [f64; NUM_FEATURES],
    pub intercept: f64,
}

struct Node {
    children: Vec<(u16, u32)>,
    visits: u32,
    reward: f64,
    avail: u32,
    mover: i8,
}

impl Node {
    fn new(mover: i8) -> Node {
        Node {
            children: Vec::new(),
            visits: 0,
            reward: 0.0,
            avail: 0,
            mover,
        }
    }
}

#[inline]
fn player_key(actor: u8, action: u8, viewer: u8) -> u16 {
    if action as u16 >= DISCARD_BASE && actor != viewer {
        actor as u16 * 256 + MASKED_DISCARD
    } else {
        actor as u16 * 256 + action as u16
    }
}

/// Samples a chance outcome uniformly over the pile's cards and returns the
/// observed key of the new log entry.
#[inline]
fn sample_chance(s: &mut State, rng: &mut Rng, me: u8) -> u16 {
    let island = s.pile_card(rng.below(s.pile_len as usize));
    let dest = s.pending[0] as u16;
    let reshuffle = s.pending_reason == Reason::Reshuffle;
    s.apply_chance(island);
    if reshuffle {
        // Reshuffles deal only to the face-up row.
        CHANCE_KEY + (dest + 3) * 16 + island as u16
    } else if dest < 2 && dest != me as u16 {
        CHANCE_KEY + dest * 16 + MASKED_CARD
    } else {
        CHANCE_KEY + dest * 16 + island as u16
    }
}

pub struct Searcher<'a> {
    p: &'a Params,
    rng: Rng,
    nodes: Vec<Node>,
    mast: Vec<(f64, u32)>,
    path: Vec<u32>,
    played: Vec<u16>,
    me: u8,
}

pub struct Outcome {
    pub action: u8,
    pub iterations: u64,
    /// (action, visits, summed reward) per legal action with a root child.
    pub root: Vec<(u8, u32, f64)>,
}

impl<'a> Searcher<'a> {
    pub fn new(p: &'a Params, seed: u64) -> Self {
        Searcher {
            p,
            rng: Rng::new(seed),
            nodes: Vec::new(),
            mast: vec![(0.0, 0); 2 * NUM_ACTIONS],
            path: Vec::new(),
            played: Vec::new(),
            me: 0,
        }
    }

    fn terminal_reward(&self, s: &State) -> f64 {
        let w = s.winner();
        let mut r0 = if w < 0 {
            0.0
        } else if w == 0 {
            1.0
        } else {
            -1.0
        };
        if self.p.margin_weight != 0.0 && s.premature_winner < 0 {
            r0 += self.p.margin_weight * ((s.scores[0] - s.scores[1]) / 3.0).tanh();
        }
        r0
    }

    #[inline]
    fn pick(&mut self, s: &State) -> u8 {
        let legal = s.legal_actions();
        let legal = legal.as_slice();
        let a = if self.p.mast_eps <= 0.0 || self.rng.random() < self.p.mast_eps {
            legal[self.rng.below(legal.len())]
        } else {
            let base = s.to_move as usize * NUM_ACTIONS;
            let mut best = [0u8; NUM_ACTIONS];
            let mut n = 0;
            let mut best_v = f64::NEG_INFINITY;
            for &b in legal {
                let (sum, count) = self.mast[base + b as usize];
                let v = if count > 0 { sum / count as f64 } else { 1.0 };
                if v > best_v {
                    best[0] = b;
                    n = 1;
                    best_v = v;
                } else if v == best_v {
                    best[n] = b;
                    n += 1;
                }
            }
            best[self.rng.below(n)]
        };
        self.played
            .push(s.to_move as u16 * NUM_ACTIONS as u16 + a as u16);
        a
    }

    /// Player 0's reward from a rollout starting at `s`.
    fn rollout(&mut self, mut s: State) -> f64 {
        let me = self.me;
        if self.p.random_rollout {
            while !s.is_terminal() {
                if s.is_pending() {
                    sample_chance(&mut s, &mut self.rng, me);
                } else {
                    let a = self.pick(&s);
                    s.apply_player(a as u16);
                }
            }
            return self.terminal_reward(&s);
        }
        let start_scoring = s.scoring_count;
        let mut plies = 0;
        while !s.is_terminal() {
            if s.is_pending() {
                sample_chance(&mut s, &mut self.rng, me);
                continue;
            }
            if plies >= self.p.rollout_plies || s.scoring_count != start_scoring {
                break;
            }
            let a = self.pick(&s);
            s.apply_player(a as u16);
            plies += 1;
        }
        if s.is_terminal() {
            return self.terminal_reward(&s);
        }
        match self.p.leaf {
            Leaf::Fit => (logit(&s, &self.p.coef, self.p.intercept) / 2.0).tanh(),
            Leaf::Heuristic => (evaluate(&s, 0) / self.p.eval_scale).tanh(),
        }
    }

    #[inline]
    fn child(&self, node: u32, key: u16) -> Option<u32> {
        self.nodes[node as usize]
            .children
            .iter()
            .find(|&&(k, _)| k == key)
            .map(|&(_, i)| i)
    }

    fn add_child(&mut self, node: u32, key: u16, mover: i8) -> u32 {
        let index = self.nodes.len() as u32;
        self.nodes.push(Node::new(mover));
        self.nodes[node as usize].children.push((key, index));
        index
    }

    fn iterate(&mut self, world: &State) {
        let me = self.me;
        let mut s = world.clone();
        let mut node = 0u32;
        self.path.clear();
        self.played.clear();
        let mut expanded = false;
        // Keys in first-seen order over the legal actions; the masked
        // discard key gathers all of the opponent's discards.
        let mut keys = [0u16; NUM_ACTIONS];
        let mut key_action = [0u8; NUM_ACTIONS];
        let mut children = [0u32; NUM_ACTIONS];
        let mut untried = [0usize; NUM_ACTIONS];
        let mut discards = [0u8; NUM_ACTIONS];
        while !s.is_terminal() && !expanded {
            if s.is_pending() {
                let key = sample_chance(&mut s, &mut self.rng, me);
                let child = match self.child(node, key) {
                    Some(child) => child,
                    None => {
                        expanded = true;
                        self.add_child(node, key, CHANCE)
                    }
                };
                self.path.push(child);
                node = child;
                continue;
            }
            let mover = s.to_move;
            let legal = s.legal_actions();
            let mut nkeys = 0;
            let mut ndiscards = 0;
            let mut masked_slot = usize::MAX;
            for &a in legal.as_slice() {
                let key = player_key(mover, a, me);
                if key & 255 == MASKED_DISCARD {
                    if masked_slot == usize::MAX {
                        masked_slot = nkeys;
                        keys[nkeys] = key;
                        nkeys += 1;
                    }
                    discards[ndiscards] = a;
                    ndiscards += 1;
                } else {
                    keys[nkeys] = key;
                    key_action[nkeys] = a;
                    nkeys += 1;
                }
            }
            let mut nuntried = 0;
            for k in 0..nkeys {
                match self.child(node, keys[k]) {
                    Some(child) => {
                        children[k] = child;
                        self.nodes[child as usize].avail += 1;
                    }
                    None => {
                        untried[nuntried] = k;
                        nuntried += 1;
                    }
                }
            }
            let slot;
            let child;
            if nuntried > 0 {
                slot = untried[self.rng.below(nuntried)];
                child = self.add_child(node, keys[slot], mover as i8);
                self.nodes[child as usize].avail = 1;
                expanded = true;
            } else {
                let mut best = f64::NEG_INFINITY;
                let mut best_slot = 0;
                let c = self.p.c;
                for k in 0..nkeys {
                    let ch = &self.nodes[children[k] as usize];
                    let visits = ch.visits as f64;
                    let u = ch.reward / visits + c * ((ch.avail as f64).ln() / visits).sqrt();
                    if u > best {
                        best = u;
                        best_slot = k;
                    }
                }
                slot = best_slot;
                child = children[slot];
            }
            let action = if slot == masked_slot {
                discards[self.rng.below(ndiscards)]
            } else {
                key_action[slot]
            };
            self.played
                .push(mover as u16 * NUM_ACTIONS as u16 + action as u16);
            s.apply_player(action as u16);
            self.path.push(child);
            node = child;
        }
        let r0 = if s.is_terminal() {
            self.terminal_reward(&s)
        } else {
            self.rollout(s)
        };
        let reward = [r0, -r0];
        for &n in &self.path {
            let n = &mut self.nodes[n as usize];
            n.visits += 1;
            if n.mover != CHANCE {
                n.reward += reward[n.mover as usize];
            }
        }
        if self.p.mast_eps > 0.0 {
            for &k in &self.played {
                let stat = &mut self.mast[k as usize];
                stat.0 += reward[k as usize / NUM_ACTIONS];
                stat.1 += 1;
            }
        }
    }

    /// Searches the decision at the end of `history` (a player, not chance,
    /// to move) and returns the most-visited legal action, ties at random.
    pub fn search(&mut self, state: &State, entries: &[Entry]) -> Result<Outcome, String> {
        let me = state.to_move;
        self.me = me;
        let legal = state.legal_actions();
        let legal = legal.as_slice().to_vec();
        if legal.len() == 1 {
            return Ok(Outcome {
                action: legal[0],
                iterations: 0,
                root: Vec::new(),
            });
        }
        self.nodes.clear();
        self.nodes.push(Node::new(CHANCE));
        self.mast.iter_mut().for_each(|m| *m = (0.0, 0));
        let deadline = self
            .p
            .seconds
            .map(|s| Instant::now() + Duration::from_secs_f64(s));
        let flow = compile(entries, me as usize);
        let mut scratch = Vec::with_capacity(entries.len());
        let mut world = state.clone();
        let mut i = 0u64;
        while i < self.p.iterations {
            if i.is_multiple_of(self.p.resample_every) {
                world = resample(entries, &flow, me as usize, &mut self.rng, &mut scratch)?;
            }
            self.iterate(&world);
            i += 1;
            if let Some(deadline) = deadline {
                if Instant::now() >= deadline {
                    break;
                }
            }
        }
        let mut best = Vec::new();
        let mut best_visits: i64 = -1;
        let mut root = Vec::new();
        for &a in &legal {
            let v = match self.child(0, player_key(me, a, me)) {
                Some(child) => {
                    let ch = &self.nodes[child as usize];
                    root.push((a, ch.visits, ch.reward));
                    ch.visits as i64
                }
                None => 0,
            };
            if v > best_visits {
                best.clear();
                best.push(a);
                best_visits = v;
            } else if v == best_visits {
                best.push(a);
            }
        }
        let action = best[self.rng.below(best.len())];
        Ok(Outcome {
            action,
            iterations: i,
            root,
        })
    }
}
