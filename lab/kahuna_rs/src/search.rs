//! Single-tree SO-ISMCTS with MAST, ported from the Python `lab/ismcts.py`
//! (removed in 41d28b0) without its `trees` and `parallel`. Edge keys are `_LogNode.observed(me)` encoded
//! as integers: player keys are `actor * 256 + action`, with an opponent's
//! face-down discard masked to `actor * 256 + 255`; chance keys are
//! `CHANCE_KEY + destination * 16 + island`, with the opponent's blind
//! draw masked to island 15. Destinations 0..4 are hand0, hand1 and
//! faceup0..2; 5..7 are faceup0..2 dealt by a reshuffle.
//!
//! With `Params::mo` the search is multiple-observer ISMCTS (Cowling,
//! Powley and Whitehouse 2012): one tree per player, each keyed by that
//! player's observations, walked in lockstep over one determinized world.
//! The player to move selects in its own tree; the other tree follows.
//!
//! With `Params::cheat` (a diagnostic) every iteration starts from the true
//! state, both hands included, and the single tree is keyed by an
//! omniscient viewer, so no key is masked.

use std::time::{Duration, Instant};

use crate::determinize::{compile, resample};
use crate::engine::{Entry, Reason, State, DISCARD_BASE, FACEUP_BASE, NUM_ACTIONS, NUM_ISLANDS};
use crate::eval::{evaluate, logit, NUM_FEATURES};
use crate::nn::Net;
use crate::rng::Rng;

const CHANCE: i8 = -1;
const MASKED_DISCARD: u16 = 255;
const CHANCE_KEY: u16 = 512;
const MASKED_CARD: u16 = 15;
/// The viewer that sees everything: its keys are never masked.
const OMNISCIENT: u8 = 2;

#[derive(Clone, Copy, PartialEq, Eq)]
pub enum Leaf {
    Heuristic,
    Fit,
    Nn,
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
    /// The learned leaf, required for `Leaf::Nn`.
    pub nn: Option<Net>,
    /// Multiple-observer search: one tree per player instead of one tree
    /// keyed by the root player's observations.
    pub mo: bool,
    /// Search the true state with unmasked keys instead of sampled worlds.
    /// Not combined with `mo`.
    pub cheat: bool,
    /// Key MAST's face-up draws by the island in the slot instead of the slot.
    pub mast_island: bool,
    /// N-gram selection: in rollouts, average an action's MAST mean with the
    /// mean of (previous player action, action) once that pair has at least
    /// `nst` samples. 0 turns it off.
    pub nst: u32,
}

/// MAST keys per player: one per action, then one per island for face-up
/// draws under `mast_island`.
const MAST_STRIDE: usize = NUM_ACTIONS + NUM_ISLANDS;
const MAST_KEYS: usize = 2 * MAST_STRIDE;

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
    if action as u16 >= DISCARD_BASE && actor != viewer && viewer != OMNISCIENT {
        actor as u16 * 256 + MASKED_DISCARD
    } else {
        actor as u16 * 256 + action as u16
    }
}

/// Samples a chance outcome uniformly over the pile's cards and returns the
/// observed key of the new log entry for viewers 0, 1 and `OMNISCIENT`.
#[inline]
fn sample_chance(s: &mut State, rng: &mut Rng) -> [u16; 3] {
    let island = s.pile_card(rng.below(s.pile_len as usize));
    let dest = s.pending[0] as u16;
    let reshuffle = s.pending_reason == Reason::Reshuffle;
    s.apply_chance(island);
    if reshuffle {
        // Reshuffles deal only to the face-up row.
        let key = CHANCE_KEY + (dest + 3) * 16 + island as u16;
        [key; 3]
    } else if dest < 2 {
        // A blind draw: only the drawing player sees the island.
        let mut keys = [CHANCE_KEY + dest * 16 + MASKED_CARD; 3];
        keys[dest as usize] = CHANCE_KEY + dest * 16 + island as u16;
        keys[OMNISCIENT as usize] = keys[dest as usize];
        keys
    } else {
        let key = CHANCE_KEY + dest * 16 + island as u16;
        [key; 3]
    }
}

pub struct Searcher<'a> {
    p: &'a Params,
    rng: Rng,
    /// One tree per viewer. The single-tree search uses only `trees[me]`.
    trees: [Vec<Node>; 2],
    mast: Vec<(f64, u32)>,
    /// (sum, count) per (previous MAST key, MAST key), `MAST_KEYS` squared
    /// when `nst` is on, else empty.
    pairs: Vec<(f64, u32)>,
    paths: [Vec<u32>; 2],
    played: Vec<u16>,
    /// Indices into `pairs` seen in this iteration's rollout.
    played_pairs: Vec<u32>,
    /// The previous player action's MAST key in this rollout.
    prev: Option<u16>,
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
            trees: [Vec::new(), Vec::new()],
            mast: vec![(0.0, 0); MAST_KEYS],
            pairs: if p.nst > 0 {
                vec![(0.0, 0); MAST_KEYS * MAST_KEYS]
            } else {
                Vec::new()
            },
            paths: [Vec::new(), Vec::new()],
            played: Vec::new(),
            played_pairs: Vec::new(),
            prev: None,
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

    /// The MAST key of `action` by the player to move in `s`.
    #[inline]
    fn mast_key(&self, s: &State, action: u8) -> u16 {
        let mut k = action as u16;
        if self.p.mast_island && (FACEUP_BASE..FACEUP_BASE + 3).contains(&k) {
            let island = s.face_up[(k - FACEUP_BASE) as usize];
            if island >= 0 {
                k = NUM_ACTIONS as u16 + island as u16;
            }
        }
        s.to_move as u16 * MAST_STRIDE as u16 + k
    }

    #[inline]
    fn pick(&mut self, s: &State) -> u8 {
        let legal = s.legal_actions();
        let legal = legal.as_slice();
        let a = if self.p.mast_eps <= 0.0 || self.rng.random() < self.p.mast_eps {
            legal[self.rng.below(legal.len())]
        } else {
            let mut best = [0u8; NUM_ACTIONS];
            let mut n = 0;
            let mut best_v = f64::NEG_INFINITY;
            let nst = self.p.nst;
            for &b in legal {
                let k = self.mast_key(s, b) as usize;
                let (sum, count) = self.mast[k];
                let mut v = if count > 0 { sum / count as f64 } else { 1.0 };
                if nst > 0 {
                    if let Some(prev) = self.prev {
                        let (psum, pcount) = self.pairs[prev as usize * MAST_KEYS + k];
                        if pcount >= nst {
                            v = (v + psum / pcount as f64) / 2.0;
                        }
                    }
                }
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
        let k = self.mast_key(s, a);
        self.played.push(k);
        if self.p.nst > 0 {
            if let Some(prev) = self.prev {
                self.played_pairs
                    .push(prev as u32 * MAST_KEYS as u32 + k as u32);
            }
            self.prev = Some(k);
        }
        a
    }

    /// Player 0's reward from a rollout starting at `s`.
    fn rollout(&mut self, mut s: State) -> f64 {
        self.prev = None;
        if self.p.random_rollout {
            while !s.is_terminal() {
                if s.is_pending() {
                    sample_chance(&mut s, &mut self.rng);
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
                sample_chance(&mut s, &mut self.rng);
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
            Leaf::Nn => {
                let net = self.p.nn.as_ref().expect("leaf=nn needs a net");
                // 2p - 1 for the player to move, turned to player 0's view.
                let v = (net.logit(&s) as f64 / 2.0).tanh();
                if s.to_move == 0 {
                    v
                } else {
                    -v
                }
            }
        }
    }

    #[inline]
    fn child(&self, tree: usize, node: u32, key: u16) -> Option<u32> {
        self.trees[tree][node as usize]
            .children
            .iter()
            .find(|&&(k, _)| k == key)
            .map(|&(_, i)| i)
    }

    fn add_child(&mut self, tree: usize, node: u32, key: u16, mover: i8) -> u32 {
        let nodes = &mut self.trees[tree];
        let index = nodes.len() as u32;
        nodes.push(Node::new(mover));
        nodes[node as usize].children.push((key, index));
        index
    }

    /// Follows the child of `node` under `key` in `tree`, creating it if
    /// missing; returns the child and whether it was created.
    fn follow(&mut self, tree: usize, node: u32, key: u16, mover: i8) -> (u32, bool) {
        match self.child(tree, node, key) {
            Some(child) => (child, false),
            None => (self.add_child(tree, node, key, mover), true),
        }
    }

    /// Selects the mover's action at `node` of `tree`, keyed by the
    /// observations of `viewer` (the tree's owner): expands an untried key
    /// at random, else picks by UCB over the available children. Returns
    /// the action, the child and whether it was created.
    fn select(&mut self, tree: usize, node: u32, s: &State, viewer: u8) -> (u8, u32, bool) {
        let mover = s.to_move;
        let legal = s.legal_actions();
        // Keys in first-seen order over the legal actions; the masked
        // discard key gathers all of the opponent's discards.
        let mut keys = [0u16; NUM_ACTIONS];
        let mut key_action = [0u8; NUM_ACTIONS];
        let mut children = [0u32; NUM_ACTIONS];
        let mut untried = [0usize; NUM_ACTIONS];
        let mut discards = [0u8; NUM_ACTIONS];
        let mut nkeys = 0;
        let mut ndiscards = 0;
        let mut masked_slot = usize::MAX;
        for &a in legal.as_slice() {
            let key = player_key(mover, a, viewer);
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
            match self.child(tree, node, keys[k]) {
                Some(child) => {
                    children[k] = child;
                    self.trees[tree][child as usize].avail += 1;
                }
                None => {
                    untried[nuntried] = k;
                    nuntried += 1;
                }
            }
        }
        let slot;
        let child;
        let expanded;
        if nuntried > 0 {
            slot = untried[self.rng.below(nuntried)];
            child = self.add_child(tree, node, keys[slot], mover as i8);
            self.trees[tree][child as usize].avail = 1;
            expanded = true;
        } else {
            let mut best = f64::NEG_INFINITY;
            let mut best_slot = 0;
            let c = self.p.c;
            let nodes = &self.trees[tree];
            for k in 0..nkeys {
                let ch = &nodes[children[k] as usize];
                let visits = ch.visits as f64;
                let u = ch.reward / visits + c * ((ch.avail as f64).ln() / visits).sqrt();
                if u > best {
                    best = u;
                    best_slot = k;
                }
            }
            slot = best_slot;
            child = children[slot];
            expanded = false;
        }
        let action = if slot == masked_slot {
            discards[self.rng.below(ndiscards)]
        } else {
            key_action[slot]
        };
        (action, child, expanded)
    }

    fn iterate(&mut self, world: &State) {
        let me = self.me as usize;
        let mo = self.p.mo;
        // The viewer whose observations key the single tree.
        let view = if self.p.cheat { OMNISCIENT } else { self.me } as usize;
        let mut s = world.clone();
        let mut node = [0u32; 2];
        self.paths[0].clear();
        self.paths[1].clear();
        self.played.clear();
        self.played_pairs.clear();
        let mut expanded = false;
        while !s.is_terminal() && !expanded {
            if s.is_pending() {
                let keys = sample_chance(&mut s, &mut self.rng);
                for t in 0..2 {
                    if mo || t == me {
                        let v = if mo { t } else { view };
                        let (child, new) = self.follow(t, node[t], keys[v], CHANCE);
                        expanded |= new;
                        self.paths[t].push(child);
                        node[t] = child;
                    }
                }
                continue;
            }
            let mover = s.to_move;
            // The single tree is keyed by the root player's observations;
            // with `mo` the mover selects in its own tree.
            let t = if mo { mover as usize } else { me };
            let v = if mo { t } else { view };
            let (action, child, new) = self.select(t, node[t], &s, v as u8);
            expanded |= new;
            self.paths[t].push(child);
            node[t] = child;
            if mo {
                let o = 1 - t;
                let key = player_key(mover, action, o as u8);
                let (child, new) = self.follow(o, node[o], key, mover as i8);
                expanded |= new;
                self.paths[o].push(child);
                node[o] = child;
            }
            let k = self.mast_key(&s, action);
            self.played.push(k);
            s.apply_player(action as u16);
        }
        self.finish(s);
    }

    /// Plays out `s` from the end of the tree phase and backs the result up
    /// along both paths and into the MAST statistics.
    fn finish(&mut self, s: State) {
        let r0 = if s.is_terminal() {
            self.terminal_reward(&s)
        } else {
            self.rollout(s)
        };
        let reward = [r0, -r0];
        for t in 0..2 {
            let nodes = &mut self.trees[t];
            for &n in &self.paths[t] {
                let n = &mut nodes[n as usize];
                n.visits += 1;
                if n.mover != CHANCE {
                    n.reward += reward[n.mover as usize];
                }
            }
        }
        if self.p.mast_eps > 0.0 {
            for &k in &self.played {
                let stat = &mut self.mast[k as usize];
                stat.0 += reward[k as usize / MAST_STRIDE];
                stat.1 += 1;
            }
            for &k in &self.played_pairs {
                let stat = &mut self.pairs[k as usize];
                stat.0 += reward[k as usize % MAST_KEYS / MAST_STRIDE];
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
        for tree in &mut self.trees {
            tree.clear();
            tree.push(Node::new(CHANCE));
        }
        self.mast.iter_mut().for_each(|m| *m = (0.0, 0));
        self.pairs.iter_mut().for_each(|m| *m = (0.0, 0));
        let deadline = self
            .p
            .seconds
            .map(|s| Instant::now() + Duration::from_secs_f64(s));
        if self.p.mo && self.p.cheat {
            return Err("mo and cheat cannot be combined".into());
        }
        // With `cheat` every iteration starts from the true state.
        let flow = (!self.p.cheat).then(|| compile(entries, me as usize));
        let mut scratch = Vec::with_capacity(entries.len());
        let mut world = state.clone();
        let mut i = 0u64;
        while i < self.p.iterations {
            if let Some(flow) = &flow {
                if i.is_multiple_of(self.p.resample_every) {
                    world = resample(entries, flow, me as usize, &mut self.rng, &mut scratch)?;
                }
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
            let v = match self.child(me as usize, 0, player_key(me, a, me)) {
                Some(child) => {
                    let ch = &self.trees[me as usize][child as usize];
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

#[cfg(test)]
mod tests {
    use super::*;
    use crate::engine::replay;

    /// A history of random play ending at a player decision with a choice.
    fn random_history(seed: u64, plies: usize) -> Vec<i64> {
        let mut rng = Rng::new(seed);
        let mut s = State::new_initial();
        let mut history = Vec::new();
        loop {
            if s.is_terminal() {
                return random_history(seed + 1, plies);
            }
            if s.is_pending() {
                let island = s.pile_card(rng.below(s.pile_len as usize));
                history.push(island as i64);
                s.apply_chance(island);
                continue;
            }
            let legal = s.legal_actions();
            let legal = legal.as_slice();
            if history.len() >= plies && legal.len() > 1 {
                return history;
            }
            let a = legal[rng.below(legal.len())];
            history.push(a as i64);
            s.apply_player(a as u16);
        }
    }

    fn params(mo: bool, cheat: bool) -> Params {
        Params {
            iterations: 3000,
            seconds: None,
            c: 1.0,
            random_rollout: false,
            rollout_plies: 10,
            eval_scale: 10.0,
            margin_weight: 0.0,
            resample_every: 16,
            mast_eps: 0.5,
            leaf: Leaf::Heuristic,
            coef: [0.0; NUM_FEATURES],
            intercept: 0.0,
            nn: None,
            mo,
            cheat,
            mast_island: false,
            nst: 0,
        }
    }

    /// A decision state where a face-up draw is legal.
    fn faceup_state() -> State {
        for seed in 0..200 {
            let (s, _) = replay(&random_history(seed, 4 + seed as usize % 30)).unwrap();
            let legal = s.legal_actions();
            if legal
                .as_slice()
                .iter()
                .any(|&a| (FACEUP_BASE..FACEUP_BASE + 3).contains(&(a as u16)))
            {
                return s;
            }
        }
        panic!("no face-up draw found");
    }

    /// `mast_island` keys a face-up draw by the island in its slot, per
    /// player; other actions, and every action without it, keep their keys.
    #[test]
    fn mast_island_keys_faceup_draws_by_island() {
        let s = faceup_state();
        let me = s.to_move as u16 * MAST_STRIDE as u16;
        let p = params(false, false);
        let plain = Searcher::new(&p, 0);
        let mut q = p.clone();
        q.mast_island = true;
        let island = Searcher::new(&q, 0);
        let mut checked = 0;
        for &a in s.legal_actions().as_slice() {
            assert_eq!(plain.mast_key(&s, a), me + a as u16);
            let slot = (a as u16).wrapping_sub(FACEUP_BASE);
            if slot < 3 {
                let card = s.face_up[slot as usize];
                assert!(card >= 0);
                assert_eq!(
                    island.mast_key(&s, a),
                    me + NUM_ACTIONS as u16 + card as u16
                );
                checked += 1;
            } else {
                assert_eq!(island.mast_key(&s, a), me + a as u16);
            }
        }
        assert!(checked > 0);
    }

    /// The pair mean joins the unigram mean only once the pair has `nst`
    /// samples.
    #[test]
    fn nst_uses_pairs_at_threshold() {
        let (s, _) = replay(&random_history(3, 20)).unwrap();
        let legal = s.legal_actions();
        let legal = legal.as_slice();
        let (a, b) = (legal[0], legal[1]);
        let mut p = params(false, false);
        p.nst = 3;
        // Never the epsilon-random branch.
        p.mast_eps = f64::MIN_POSITIVE;
        let mut searcher = Searcher::new(&p, 0);
        for &x in legal {
            let k = searcher.mast_key(&s, x) as usize;
            searcher.mast[k] = (-1.0, 1);
        }
        let ka = searcher.mast_key(&s, a) as usize;
        let kb = searcher.mast_key(&s, b) as usize;
        searcher.mast[ka] = (5.0, 10); // 0.5
        searcher.mast[kb] = (4.0, 10); // 0.4, or 0.7 with a pair mean of 1
        let prev = 7u16;
        searcher.pairs[prev as usize * MAST_KEYS + kb] = (2.0, 2);
        searcher.prev = Some(prev);
        assert_eq!(searcher.pick(&s), a);
        searcher.pairs[prev as usize * MAST_KEYS + kb] = (3.0, 3);
        searcher.prev = Some(prev);
        assert_eq!(searcher.pick(&s), b);
        // pick records the pair and moves `prev` on.
        assert_eq!(
            searcher.played_pairs,
            [
                prev as u32 * MAST_KEYS as u32 + ka as u32,
                prev as u32 * MAST_KEYS as u32 + kb as u32
            ]
        );
        assert_eq!(searcher.prev, Some(kb as u16));
        // Without a previous action only unigrams count.
        searcher.prev = None;
        assert_eq!(searcher.pick(&s), a);
    }

    /// Each tree holds only its owner's observations: the other player's
    /// blind draws and face-down discards are masked, the owner's are not.
    #[test]
    fn mo_trees_are_keyed_by_their_owner() {
        let p = params(true, false);
        let mut seen = [[0u32; 2]; 2];
        for seed in 0..8 {
            let (state, entries) = replay(&random_history(seed, 10 + 6 * seed as usize)).unwrap();
            let mut searcher = Searcher::new(&p, seed);
            let out = searcher.search(&state, &entries).unwrap();
            let me = state.to_move;
            assert!(state.legal_actions().as_slice().contains(&out.action));
            let visits: u64 = out.root.iter().map(|r| r.1 as u64).sum();
            assert_eq!(visits, p.iterations);
            for (v, tree) in searcher.trees.iter().enumerate() {
                assert!(tree.len() > 1);
                for node in tree {
                    for &(key, _) in &node.children {
                        if key >= CHANCE_KEY {
                            let dest = ((key - CHANCE_KEY) / 16) as usize;
                            let island = key % 16;
                            if dest < 2 {
                                assert_eq!(island == MASKED_CARD, dest != v, "tree {v} key {key}");
                                seen[v][(dest == me as usize) as usize] += 1;
                            }
                        } else {
                            let actor = (key / 256) as usize;
                            let action = key % 256;
                            if actor != v {
                                assert!(action < DISCARD_BASE || action == MASKED_DISCARD);
                            } else {
                                assert_ne!(action, MASKED_DISCARD);
                            }
                        }
                    }
                }
            }
        }
        // Both trees saw draws by both players, so the checks above bite.
        assert!(seen.iter().flatten().all(|&n| n > 0), "{seen:?}");
    }

    /// Without `mo` only the root player's tree is used.
    #[test]
    fn single_tree_leaves_the_other_tree_empty() {
        let p = params(false, false);
        let (state, entries) = replay(&random_history(3, 20)).unwrap();
        let mut searcher = Searcher::new(&p, 3);
        searcher.search(&state, &entries).unwrap();
        let me = state.to_move as usize;
        assert!(searcher.trees[me].len() > 1);
        assert_eq!(searcher.trees[1 - me].len(), 1);
    }

    /// With `cheat` the single tree is unmasked: it holds the real island
    /// of the opponent's blind draws and no masked discard.
    #[test]
    fn cheat_tree_is_unmasked() {
        let p = params(false, true);
        let mut opponent_draws = 0;
        for seed in 0..8 {
            let (state, entries) = replay(&random_history(seed, 10 + 6 * seed as usize)).unwrap();
            let mut searcher = Searcher::new(&p, seed);
            let out = searcher.search(&state, &entries).unwrap();
            let me = state.to_move as usize;
            assert!(state.legal_actions().as_slice().contains(&out.action));
            let visits: u64 = out.root.iter().map(|r| r.1 as u64).sum();
            assert_eq!(visits, p.iterations);
            assert_eq!(searcher.trees[1 - me].len(), 1);
            for node in &searcher.trees[me] {
                for &(key, _) in &node.children {
                    if key >= CHANCE_KEY {
                        let dest = ((key - CHANCE_KEY) / 16) as usize;
                        assert_ne!(key % 16, MASKED_CARD, "key {key}");
                        opponent_draws += (dest == 1 - me) as u32;
                    } else {
                        assert_ne!(key % 256, MASKED_DISCARD, "key {key}");
                    }
                }
            }
        }
        assert!(opponent_draws > 0);
    }

    #[test]
    fn cheat_and_mo_are_exclusive() {
        let p = params(true, true);
        let (state, entries) = replay(&random_history(3, 20)).unwrap();
        assert!(Searcher::new(&p, 3).search(&state, &entries).is_err());
    }
}
