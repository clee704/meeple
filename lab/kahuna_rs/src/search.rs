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
//! With `Params::ov` > 0 (on top of `mo`, #37) the opponent's tree stops
//! learning from worlds that hold the root player's real hand. A share `ov`
//! of world blocks are opponent-view worlds: a world sampled from the root
//! player's view as usual, whose cards hidden from the opponent (the root
//! player's hand and face-down discards, and so the pile) are then redrawn
//! from the opponent's view of that world's history. Iterations over these
//! grow only the opponent's tree, with the root player moving by the
//! rollout policy; the other iterations grow only the root player's tree,
//! with the opponent's moves read from its tree without changing it
//! (`Searcher::tree_choice`). Each kind keeps its own MAST and N-gram
//! statistics. Block `b` (iterations `b * resample_every` onward) is
//! opponent-view when `floor((b + 1) * ov) > floor(b * ov)`, which spreads
//! exactly `floor(n * ov)` of the first `n` blocks evenly and draws no
//! randomness. `ov = 0` runs the original iteration unchanged.
//!
//! With `Params::policy`, the root tree follows the sampled opponent moves
//! in the same world. Only the fixed policy chooses those moves, both in
//! the tree and in rollouts. The root selects by UCB in the tree and can
//! also use the policy during rollouts. Root-only search starts that
//! rollout immediately after the candidate action, even on repeat visits.
//!
//! With `Params::cheat` (a diagnostic) every iteration starts from the true
//! state, both hands included, and the single tree is keyed by an
//! omniscient viewer, so no key is masked.

use std::collections::HashMap;
use std::time::{Duration, Instant};

use crate::determinize::{compile, resample, Flow};
use crate::engine::{
    replay, Entry, Reason, State, DISCARD_BASE, FACEUP_BASE, NUM_ACTIONS, NUM_ISLANDS,
};
use crate::eval::{evaluate, logit, NUM_FEATURES};
use crate::nn::Net;
use crate::policy::{Policy, Replies};
use crate::rng::Rng;

const CHANCE: i8 = -1;
const MASKED_DISCARD: u16 = 255;
const CHANCE_KEY: u16 = 512;
const MASKED_CARD: u16 = 15;
/// The viewer that sees everything: its keys are never masked.
const OMNISCIENT: u8 = 2;
/// The flow memory past which `Searcher::opponent_view_world` stops
/// caching, bounding the cache of each searcher. On a discard-heavy
/// history a flow takes about 51 MiB and a search samples about six
/// distinct histories, so the cap holds all of them; recompiling evicted
/// flows instead costs far more time and, through allocator churn, a
/// higher peak than keeping them.
const OV_CACHE_BYTES: usize = 512 << 20;

#[derive(Clone, Copy, PartialEq, Eq)]
pub enum Leaf {
    Heuristic,
    Fit,
    Nn,
}

#[derive(Clone, Copy, PartialEq, Eq)]
pub enum Rollout {
    Random,
    Trunc,
    Policy,
    RootMean,
    RootVisits,
}

impl Rollout {
    fn root_only(self) -> bool {
        matches!(self, Self::RootMean | Self::RootVisits)
    }

    fn uses_policy(self) -> bool {
        self == Self::Policy || self.root_only()
    }
}

#[derive(Clone)]
pub struct Params {
    pub iterations: u64,
    pub seconds: Option<f64>,
    pub c: f64,
    pub rollout: Rollout,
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
    /// Share of world blocks that are opponent-view worlds (needs `mo`).
    pub ov: f64,
    /// Fixed legal-move distribution for the non-root player.
    pub policy: Option<Policy>,
}

impl Params {
    /// Rejects combinations the search does not support.
    pub fn validate(&self) -> Result<(), String> {
        if self.rollout.uses_policy() && self.policy.is_none() {
            return Err("a two-sided rollout needs an opponent policy".into());
        }
        if self.policy.is_some() && (self.mo || self.cheat || self.ov != 0.0) {
            return Err("policy cannot be combined with mo, ov or cheat".into());
        }
        if self.mo && self.cheat {
            return Err("mo and cheat cannot be combined".into());
        }
        if !(0.0..=1.0).contains(&self.ov) {
            return Err(format!("ov must be in [0, 1], got {}", self.ov));
        }
        if self.ov > 0.0 && !self.mo {
            return Err("ov needs mo".into());
        }
        Ok(())
    }

    /// Whether world block `block` is an opponent-view block.
    fn opponent_view(&self, block: u64) -> bool {
        ((block + 1) as f64 * self.ov).floor() > (block as f64 * self.ov).floor()
    }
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
    replies: Replies,
    own_rollouts: Replies,
    /// One tree per viewer. The single-tree search uses only `trees[me]`.
    trees: [Vec<Node>; 2],
    mast: Vec<(f64, u32)>,
    /// (sum, count) per (previous MAST key, MAST key), `MAST_KEYS` squared
    /// when `nst` is on, else empty.
    pairs: Vec<(f64, u32)>,
    /// The MAST and N-gram statistics of the iteration kind not running,
    /// swapped with `mast` and `pairs` when the kind changes; empty unless
    /// `ov` > 0.
    idle_mast: Vec<(f64, u32)>,
    idle_pairs: Vec<(f64, u32)>,
    paths: [Vec<u32>; 2],
    played: Vec<u16>,
    /// Indices into `pairs` seen in this iteration's rollout.
    played_pairs: Vec<u32>,
    /// The previous player action's MAST key in this rollout.
    prev: Option<u16>,
    me: u8,
    /// Per search, the opponent's replayed log and compiled flow by
    /// sampled history, and the flows' total heap size.
    ov_flows: HashMap<Vec<i64>, (Vec<Entry>, Flow)>,
    ov_flow_bytes: usize,
    /// `OV_CACHE_BYTES`, lowered by tests.
    ov_cache_limit: usize,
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
            replies: Replies::new(seed),
            // Keep the opponent's sequence of samples independent of root draws.
            own_rollouts: Replies::new(!seed),
            trees: [Vec::new(), Vec::new()],
            mast: vec![(0.0, 0); MAST_KEYS],
            pairs: if p.nst > 0 {
                vec![(0.0, 0); MAST_KEYS * MAST_KEYS]
            } else {
                Vec::new()
            },
            idle_mast: Vec::new(),
            idle_pairs: Vec::new(),
            paths: [Vec::new(), Vec::new()],
            played: Vec::new(),
            played_pairs: Vec::new(),
            prev: None,
            me: 0,
            ov_flows: HashMap::new(),
            ov_flow_bytes: 0,
            ov_cache_limit: OV_CACHE_BYTES,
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
        if let Some(policy) = &self.p.policy {
            if s.to_move != self.me {
                // Break the root player's run of consecutive MAST moves.
                self.prev = None;
                return self.replies.sample(policy, s);
            }
            if self.p.rollout.uses_policy() {
                return self.own_rollouts.sample(policy, s);
            }
        }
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
        if self.p.rollout == Rollout::Random {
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

    /// The opponent's move at `node` of its own tree `tree`, read without
    /// changing the tree: sampled in proportion to the children's visits
    /// (the opponent's own selection frequencies) when every legal action
    /// has a child. An untried legal action would be the opponent's next
    /// expansion, which this tree has not evaluated, so then the rollout
    /// policy chooses instead. Records the MAST key like a tree move, and
    /// like one ends the run of rollout-policy moves that forms N-gram
    /// pairs.
    fn tree_choice(&mut self, tree: usize, node: u32, s: &State) -> u8 {
        let legal = s.legal_actions();
        let legal = legal.as_slice();
        let mut visits = [0u32; NUM_ACTIONS];
        for (i, &a) in legal.iter().enumerate() {
            match self.child(tree, node, player_key(s.to_move, a, tree as u8)) {
                // Every node is on the path that created it, so visits >= 1.
                Some(child) => visits[i] = self.trees[tree][child as usize].visits,
                None => return self.pick(s),
            }
        }
        let total: u64 = visits[..legal.len()].iter().map(|&v| v as u64).sum();
        let mut threshold = self.rng.below(total as usize) as u64;
        let mut i = 0;
        while threshold >= visits[i] as u64 {
            threshold -= visits[i] as u64;
            i += 1;
        }
        let a = legal[i];
        let k = self.mast_key(s, a);
        self.played.push(k);
        self.prev = None;
        a
    }

    /// One iteration in which only `learner`'s tree grows. With a fixed
    /// opponent policy there is no other tree and the policy samples each reply.
    /// Under `ov` > 0, the learner selects in it and it follows chance and the other
    /// player's moves. With the root player learning, the opponent's moves
    /// come from its tree read-only (`tree_choice`) until the walk leaves
    /// it, then from the rollout policy. With the opponent learning (an
    /// opponent-view world), the root player's moves come from the rollout
    /// policy, since its hand there is not its real one.
    fn iterate_split(&mut self, world: &State, learner: usize) {
        let other = 1 - learner;
        let mut s = world.clone();
        let mut node = 0u32;
        // The other tree's node while the read-only walk stays on it.
        let mut other_node =
            (self.p.policy.is_none() && learner == self.me as usize).then_some(0u32);
        self.paths[0].clear();
        self.paths[1].clear();
        self.played.clear();
        self.played_pairs.clear();
        // Only consecutive rollout-policy moves form N-gram pairs.
        self.prev = None;
        let mut expanded = false;
        while !s.is_terminal() && !expanded {
            if s.is_pending() {
                let keys = sample_chance(&mut s, &mut self.rng);
                let (child, new) = self.follow(learner, node, keys[learner], CHANCE);
                expanded = new;
                self.paths[learner].push(child);
                node = child;
                other_node = other_node.and_then(|n| self.child(other, n, keys[other]));
                continue;
            }
            let mover = s.to_move;
            let action = if mover as usize == learner {
                let (action, child, new) = self.select(learner, node, &s, mover);
                // Root-only search reuses the candidate's UCB statistics
                // but never adds a second decision or chance node.
                expanded = new || self.p.rollout.root_only();
                self.paths[learner].push(child);
                node = child;
                let k = self.mast_key(&s, action);
                self.played.push(k);
                self.prev = None;
                action
            } else {
                let action = match (&self.p.policy, other_node) {
                    (Some(policy), _) => self.replies.sample_in_tree(policy, &s),
                    (None, Some(n)) => self.tree_choice(other, n, &s),
                    (None, None) => self.pick(&s),
                };
                let key = player_key(mover, action, learner as u8);
                let (child, new) = self.follow(learner, node, key, mover as i8);
                expanded = new;
                self.paths[learner].push(child);
                node = child;
                action
            };
            let key = player_key(mover, action, other as u8);
            other_node = other_node.and_then(|n| self.child(other, n, key));
            s.apply_player(action as u16);
        }
        self.finish(s);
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

    /// The world `history` (a world sampled from the root player's view)
    /// with every card hidden from the opponent redrawn from the
    /// opponent's posterior given that world's log, so the opponent's
    /// cards keep their sampled values. A search samples few distinct
    /// histories, so their compiled flows are cached (`compile` uses no
    /// randomness, so the cache changes no result) until they pass
    /// `OV_CACHE_BYTES`; later histories are compiled each time.
    fn opponent_view_world(&mut self, history: &[i64]) -> Result<State, String> {
        let opponent = 1 - self.me as usize;
        let mut scratch = Vec::with_capacity(history.len());
        if !self.ov_flows.contains_key(history) {
            let (_, entries) = replay(history)?;
            let flow = compile(&entries, opponent);
            if self.ov_flow_bytes >= self.ov_cache_limit {
                return resample(&entries, &flow, opponent, &mut self.rng, &mut scratch);
            }
            self.ov_flow_bytes += flow.heap_bytes();
            self.ov_flows.insert(history.to_vec(), (entries, flow));
        }
        let (entries, flow) = &self.ov_flows[history];
        resample(entries, flow, opponent, &mut self.rng, &mut scratch)
    }

    /// A world sampled from the root player's view of `entries`, whose
    /// history is left in `scratch`, or with `opponent_view` that world
    /// redrawn from the opponent's view.
    fn sample_world(
        &mut self,
        entries: &[Entry],
        flow: &Flow,
        scratch: &mut Vec<i64>,
        opponent_view: bool,
    ) -> Result<State, String> {
        let world = resample(entries, flow, self.me as usize, &mut self.rng, scratch)?;
        if opponent_view {
            self.opponent_view_world(scratch)
        } else {
            Ok(world)
        }
    }

    /// Searches the decision at the end of `history` (a player, not chance,
    /// to move). Return the most visited action, or the highest mean reward
    /// for RootMean. Break ties at random.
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
        self.p.validate()?;
        let split = self.p.ov > 0.0;
        if split && self.idle_mast.is_empty() {
            self.idle_mast = self.mast.clone();
            self.idle_pairs = self.pairs.clone();
        }
        self.idle_mast.iter_mut().for_each(|m| *m = (0.0, 0));
        self.idle_pairs.iter_mut().for_each(|m| *m = (0.0, 0));
        self.ov_flows.clear();
        self.ov_flow_bytes = 0;
        // With `cheat` every iteration starts from the true state.
        let flow = (!self.p.cheat).then(|| compile(entries, me as usize));
        let mut scratch = Vec::with_capacity(entries.len());
        let mut world = state.clone();
        // Whether the current block is opponent-view, and whether `mast`
        // and `pairs` hold the opponent-view statistics.
        let mut opponent_view = false;
        let mut swapped = false;
        let mut i = 0u64;
        while i < self.p.iterations {
            if let Some(flow) = &flow {
                if i.is_multiple_of(self.p.resample_every) {
                    opponent_view = split && self.p.opponent_view(i / self.p.resample_every);
                    world = self.sample_world(entries, flow, &mut scratch, opponent_view)?;
                    if opponent_view != swapped {
                        std::mem::swap(&mut self.mast, &mut self.idle_mast);
                        std::mem::swap(&mut self.pairs, &mut self.idle_pairs);
                        swapped = opponent_view;
                    }
                }
            }
            if !split && self.p.policy.is_none() {
                self.iterate(&world);
            } else if opponent_view {
                self.iterate_split(&world, 1 - me as usize);
            } else {
                self.iterate_split(&world, me as usize);
            }
            i += 1;
            if let Some(deadline) = deadline {
                if Instant::now() >= deadline {
                    break;
                }
            }
        }
        let mut best = Vec::new();
        let mut best_score = f64::NEG_INFINITY;
        let mut root = Vec::new();
        for &a in &legal {
            let v = match self.child(me as usize, 0, player_key(me, a, me)) {
                Some(child) => {
                    let ch = &self.trees[me as usize][child as usize];
                    root.push((a, ch.visits, ch.reward));
                    if self.p.rollout == Rollout::RootMean {
                        ch.reward / ch.visits as f64
                    } else {
                        ch.visits as f64
                    }
                }
                None => f64::NEG_INFINITY,
            };
            if v > best_score {
                best.clear();
                best.push(a);
                best_score = v;
            } else if v == best_score {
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
    use crate::engine::{replay, DRAW_BLIND};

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
            rollout: Rollout::Trunc,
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
            ov: 0.0,
            policy: None,
        }
    }

    #[test]
    fn policy_drives_tree_and_rollout_replies() {
        // Make the policy always draw blind when the draw is legal.
        let mut p = params(false, false);
        let n = crate::policy::INPUTS;
        let mut weights = vec![0.0; n + 1];
        weights[2] = 200.0;
        p.policy = Some(Policy::new(&[n, 1], &weights).unwrap());
        p.nst = 4;
        let (s, entries) = replay(&[1, 4, 5, 0, 3, 7, 9, 10, 11]).unwrap();
        let mut search = Searcher::new(&p, 42);
        search.search(&s, &entries).unwrap();

        // After the root skips, the opponent has a choice and its only
        // explored action must be the blind draw. Its MAST stays empty.
        let skip = search
            .child(0, 0, player_key(0, crate::engine::SKIP as u8, 0))
            .unwrap();
        let replies = &search.trees[0][skip as usize].children;
        assert_eq!(replies.len(), 1);
        assert_eq!(replies[0].0, player_key(1, DRAW_BLIND as u8, 0));
        assert!(search.mast[MAST_STRIDE..].iter().all(|&(_, n)| n == 0));
        assert!(search.pairs[MAST_STRIDE * MAST_KEYS..]
            .iter()
            .all(|&(_, n)| n == 0));
    }

    #[test]
    fn two_sided_rollouts_sample_each_seat_but_the_root_still_explores() {
        let mut p = params(false, false);
        let n = crate::policy::INPUTS;
        let mut weights = vec![0.0; n + 1];
        weights[2] = 200.0; // force blind draws
        p.rollout_plies = 2;
        p.iterations = 100;
        let (s, entries) = replay(&[1, 4, 5, 0, 3, 7, 9, 10, 11]).unwrap();
        for mode in [Rollout::Policy, Rollout::RootMean, Rollout::RootVisits] {
            p.rollout = mode;
            p.policy = None;
            assert!(p.validate().is_err());
            p.policy = Some(Policy::new(&[n, 1], &weights).unwrap());
            let mut search = Searcher::new(&p, 42);
            // A blind draw on each side leaves the heuristic unchanged.
            for _ in 0..20 {
                assert_eq!(search.rollout(s.clone()), 0.0);
                assert!(search.played.is_empty());
            }
            let result = search.search(&s, &entries).unwrap();
            assert_eq!(result.root.len(), s.legal_actions().len);
            assert_eq!(result.root.iter().map(|r| r.1).sum::<u32>(), 100);
            let depth_one = search.trees[0].len() == result.root.len() + 1;
            assert_eq!(depth_one, mode != Rollout::Policy);
        }
    }

    #[test]
    fn zero_plies_resolves_chance_without_a_player_move() {
        let mut p = params(false, false);
        p.rollout_plies = 0;
        let (mut s, _) = replay(&[1, 4, 5, 0, 3, 7, 9, 10, 11, 135]).unwrap();
        let mut search = Searcher::new(&p, 7);
        let value = search.rollout(s.clone());
        s.apply_chance(2);
        assert_eq!(value, (evaluate(&s, 0) / p.eval_scale).tanh());
        assert!(search.played.is_empty());
    }

    #[test]
    fn cached_replies_ignore_root_statistics_and_draw_again() {
        let mut p = params(false, false);
        let n = crate::policy::INPUTS;
        p.policy = Some(Policy::new(&[n, 1], &vec![0.0; n + 1]).unwrap());
        p.mast_eps = 0.0;
        let mut a = Searcher::new(&p, 321);
        let mut b = Searcher::new(&p, 321);
        let (s, _) = replay(&[1, 4, 5, 0, 3, 7, 9, 10, 11, 139]).unwrap();
        let legal = s.legal_actions();
        let mut seen = [false; NUM_ACTIONS];
        for _ in 0..200 {
            a.rng.random();
            a.prev = Some(3);
            a.mast[MAST_STRIDE + DRAW_BLIND as usize] = (100.0, 1);
            let action = a.pick(&s);
            assert_eq!(
                action,
                b.replies.sample_in_tree(p.policy.as_ref().unwrap(), &s)
            );
            assert_eq!(a.prev, None);
            seen[action as usize] = true;
        }
        assert!(legal.as_slice().iter().all(|&i| seen[i as usize]));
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
    fn ov_needs_mo_and_a_share() {
        let (state, entries) = replay(&random_history(3, 20)).unwrap();
        for (mo, cheat, ov) in [
            (false, false, 0.5),
            (false, true, 0.5),
            (true, false, -0.1),
            (true, false, 1.5),
            (true, false, f64::NAN),
        ] {
            let mut p = params(mo, cheat);
            p.ov = ov;
            assert!(p.validate().is_err(), "mo={mo} cheat={cheat} ov={ov}");
            assert!(Searcher::new(&p, 3).search(&state, &entries).is_err());
        }
        let mut p = params(true, false);
        p.ov = 1.0;
        assert!(p.validate().is_ok());
    }

    /// Visits and summed rewards per node: what a tree has learned.
    fn snapshot(tree: &[Node]) -> Vec<(u32, u64)> {
        tree.iter()
            .map(|n| (n.visits, n.reward.to_bits()))
            .collect()
    }

    /// The first `n` blocks hold exactly floor(n * ov) opponent-view
    /// blocks. Each kind of iteration grows only its learner's tree and
    /// keeps its own MAST statistics.
    #[test]
    fn ov_iterations_grow_one_tree_each() {
        let (state, entries) = replay(&random_history(5, 24)).unwrap();
        let me = state.to_move as usize;
        let mut p = params(true, false);
        for ov in [0.3, 0.5] {
            p.ov = ov;
            let blocks = (0..200).filter(|&b| p.opponent_view(b)).count();
            assert_eq!(blocks, (200.0 * ov).floor() as usize);
        }
        let root_visits = |s: &Searcher, t: usize| -> u64 {
            let tree = &s.trees[t];
            tree[0]
                .children
                .iter()
                .map(|&(_, c)| tree[c as usize].visits as u64)
                .sum()
        };
        let mut searcher = Searcher::new(&p, 5);
        searcher.search(&state, &entries).unwrap();
        let normal = (0..p.iterations)
            .filter(|i| !p.opponent_view(i / p.resample_every))
            .count() as u64;
        assert_eq!(root_visits(&searcher, me), normal);
        assert_eq!(root_visits(&searcher, 1 - me), p.iterations - normal);
        // More iterations of one kind leave the other tree as it was.
        let flow = compile(&entries, me);
        let mut history = Vec::new();
        let mut rng = Rng::new(9);
        for learner in [me, 1 - me] {
            let before = snapshot(&searcher.trees[1 - learner]);
            for _ in 0..50 {
                let mut world = resample(&entries, &flow, me, &mut rng, &mut history).unwrap();
                if learner != me {
                    world = searcher.opponent_view_world(&history).unwrap();
                }
                searcher.iterate_split(&world, learner);
            }
            assert_eq!(snapshot(&searcher.trees[1 - learner]), before);
        }
        // Both kinds collected MAST statistics, in separate sets; with
        // ov = 1 the root player's set stays empty.
        let samples = |m: &[(f64, u32)]| m.iter().map(|x| x.1 as u64).sum::<u64>();
        searcher.search(&state, &entries).unwrap();
        assert!(samples(&searcher.mast) > 0 && samples(&searcher.idle_mast) > 0);
        p.ov = 1.0;
        let mut searcher = Searcher::new(&p, 5);
        searcher.search(&state, &entries).unwrap();
        assert_eq!(root_visits(&searcher, me), 0);
        assert!(samples(&searcher.mast) > 0);
        assert_eq!(samples(&searcher.idle_mast), 0);
    }

    /// A position after the opponent (player 0) spent its dealt cards
    /// openly and took two face-up cards, so the root player knows its hand
    /// exactly; the root player's hand is `deal` then `draw`, all blind.
    fn known_opponent_hand(deal: [i64; 3], draw: i64) -> (State, Vec<Entry>) {
        let mut history = vec![0, 1, 2];
        history.extend(deal);
        history.extend([9, 10, 11]);
        let faceup = FACEUP_BASE as i64;
        // Bridges (0, 1), (1, 2) and (2, 5) on cards 0, 1 and 2, then take 9.
        history.extend([0, 3, 7, faceup, 10]);
        history.extend([DRAW_BLIND as i64, draw]);
        history.extend([faceup + 1, 11]);
        let (state, entries) = replay(&history).unwrap();
        assert_eq!(state.to_move, 1);
        (state, entries)
    }

    /// The opponent's tree must not depend on which of two hands the root
    /// player holds when the opponent cannot tell them apart. Here the root
    /// player's posterior over the opponent's cards is also the same for
    /// both hands, and its sampler draws the same randomness, so with
    /// `ov = 1` (no iteration whose randomness depends on the real hand)
    /// the opponent's trees match exactly for the same seed. Without `ov`
    /// they differ.
    #[test]
    fn opponent_tree_ignores_the_hidden_hand() {
        let a = known_opponent_hand([3, 4, 5], 3);
        let b = known_opponent_hand([6, 7, 8], 6);
        let mut p = params(true, false);
        p.iterations = 2000;
        let tree = |p: &Params, (state, entries): &(State, Vec<Entry>)| {
            let mut searcher = Searcher::new(p, 11);
            searcher.search(state, entries).unwrap();
            let tree = &searcher.trees[0];
            let nodes: Vec<_> = tree.iter().map(|n| (n.children.clone(), n.avail)).collect();
            (snapshot(tree), nodes)
        };
        assert_ne!(tree(&p, &a), tree(&p, &b));
        p.ov = 1.0;
        let (ta, tb) = (tree(&p, &a), tree(&p, &b));
        // The opponent's replies to the root player's first moves are in.
        assert!(ta.0.len() > 500, "{}", ta.0.len());
        assert_eq!(ta, tb);
    }

    #[test]
    fn cheat_and_mo_are_exclusive() {
        let p = params(true, true);
        let (state, entries) = replay(&random_history(3, 20)).unwrap();
        assert!(Searcher::new(&p, 3).search(&state, &entries).is_err());
    }

    /// A searcher whose tree 1 holds a root with a child of `visits[i]`
    /// visits for the `i`-th legal action at `s`, or none for 0.
    fn tree_with_children<'a>(p: &'a Params, s: &State, visits: &[u32]) -> Searcher<'a> {
        let mut searcher = Searcher::new(p, 5);
        searcher.trees[1].push(Node::new(CHANCE));
        let legal = s.legal_actions();
        for (&a, &v) in legal.as_slice().iter().zip(visits) {
            if v > 0 {
                let key = player_key(s.to_move, a, 1);
                let child = searcher.add_child(1, 0, key, s.to_move as i8);
                searcher.trees[1][child as usize].visits = v;
            }
        }
        searcher
    }

    /// How often `tree_choice` picks each legal action at `s` in `n` calls.
    fn choice_counts(searcher: &mut Searcher, s: &State, n: usize) -> Vec<usize> {
        let legal = s.legal_actions();
        let legal = legal.as_slice();
        let mut counts = vec![0; legal.len()];
        for _ in 0..n {
            let a = searcher.tree_choice(1, 0, s);
            counts[legal.iter().position(|&b| b == a).unwrap()] += 1;
        }
        counts
    }

    #[test]
    fn tree_choice_follows_visits_until_a_child_is_missing() {
        let (s, _) = replay(&[0, 1, 2, 3, 4, 5, 6, 7, 8]).unwrap();
        let n_legal = s.legal_actions().as_slice().len();
        assert!(n_legal >= 4);
        let mut p = params(true, false);
        p.mast_eps = 0.0;
        let n = 20000;
        // Every action has a child: picks follow the visits 1, 2, 3, ...
        let visits: Vec<u32> = (1..=n_legal as u32).collect();
        let total: u32 = visits.iter().sum();
        let mut searcher = tree_with_children(&p, &s, &visits);
        let counts = choice_counts(&mut searcher, &s, n);
        for (&c, &v) in counts.iter().zip(&visits) {
            let expected = n as f64 * v as f64 / total as f64;
            assert!(
                (c as f64 - expected).abs() < 5.0 * expected.sqrt() + 1.0,
                "{counts:?}"
            );
        }
        // One action lacks a child: the rollout policy (uniform with
        // `mast_eps = 0`) chooses, ignoring the other children's visits.
        let mut visits = vec![1; n_legal];
        visits[0] = 1000;
        visits[1] = 0;
        let mut searcher = tree_with_children(&p, &s, &visits);
        let counts = choice_counts(&mut searcher, &s, n);
        let expected = n as f64 / n_legal as f64;
        for &c in &counts {
            assert!(
                (c as f64 - expected).abs() < 5.0 * expected.sqrt(),
                "{counts:?}"
            );
        }
    }

    /// N-gram pairs join only consecutive rollout-policy moves, so a move
    /// read from the opponent's tree ends the run: a fallback, a tree move
    /// and another fallback record no pair.
    #[test]
    fn tree_moves_break_ngram_pairs() {
        let (s, _) = replay(&[0, 1, 2, 3, 4, 5, 6, 7, 8]).unwrap();
        let n_legal = s.legal_actions().as_slice().len();
        let mut p = params(true, false);
        p.nst = 1;
        let mut full = tree_with_children(&p, &s, &vec![1; n_legal]);
        let mut partial = vec![1; n_legal];
        partial[0] = 0;
        let mut partial = tree_with_children(&p, &s, &partial);
        full.trees[0] = std::mem::take(&mut partial.trees[1]);
        // Tree 0 lacks a child, so tree_choice falls back there.
        full.tree_choice(0, 0, &s);
        full.tree_choice(0, 0, &s);
        assert_eq!(full.played_pairs.len(), 1);
        full.tree_choice(1, 0, &s);
        full.tree_choice(0, 0, &s);
        assert_eq!(full.played.len(), 4);
        assert_eq!(full.played_pairs.len(), 1);
    }

    /// A legal position with both players' face-down discards, the root
    /// player's (player 0's) on both sides of a reshuffle, and player 0 to
    /// move.
    const RESHUFFLED: [i64; 60] = [
        11, 0, 5, 7, 7, 10, 1, 8, 3, 33, 135, 2, 136, 1, 135, 9, 36, 135, 9, 137, 6, 25, 135, 4,
        49, 41, 135, 10, 135, 5, 0, 117, 135, 3, 141, 144, 136, 6, 135, 11, 38, 135, 0, 135, 4,
        135, 8, 135, 2, 140, 137, 142, 136, 141, 138, 9, 2, 1, 143, 144,
    ];

    /// The cards of `s` that player `viewer` cannot see.
    fn hidden_from(s: &State, viewer: usize) -> ([u8; NUM_ISLANDS], [u8; NUM_ISLANDS]) {
        (s.hands[1 - viewer], s.hidden_discards[1 - viewer])
    }

    /// An opponent-view world keeps the opponent's cards from the root
    /// player's sampled world (not the real ones) and redraws the root
    /// player's hidden cards, consistently with what the opponent saw.
    #[test]
    fn opponent_view_world_redraws_the_root_players_cards() {
        let (real, entries) = replay(&RESHUFFLED).unwrap();
        assert_eq!(real.to_move, 0);
        let discards0 = |range: &[Entry]| {
            range
                .iter()
                .filter(|e| e.actor == 0 && e.action as u16 >= DISCARD_BASE)
                .count()
        };
        let reshuffle = entries.iter().position(|e| e.reshuffle).unwrap();
        assert!(discards0(&entries[..reshuffle]) > 0 && discards0(&entries[reshuffle..]) > 0);
        let p = params(true, false);
        let mut searcher = Searcher::new(&p, 21);
        searcher.me = 0;
        let flow = compile(&entries, 0);
        let mut scratch = Vec::new();
        let (mut opponent_differs, mut root_differs) = (0, 0);
        let mut root_draws = std::collections::HashSet::new();
        for _ in 0..300 {
            let w = searcher
                .sample_world(&entries, &flow, &mut scratch, true)
                .unwrap();
            let (sampled, _) = replay(&scratch).unwrap();
            // The opponent's own cards are the sampled world's.
            assert_eq!(hidden_from(&w, 0), hidden_from(&sampled, 0));
            opponent_differs += (hidden_from(&sampled, 0) != hidden_from(&real, 0)) as u32;
            root_differs += (hidden_from(&w, 1) != hidden_from(&real, 1)) as u32;
            root_draws.insert(hidden_from(&w, 1));
            // Everything the opponent sees matches, and every card is
            // somewhere.
            assert_eq!(w.bridges, real.bridges);
            assert_eq!(w.face_up, real.face_up);
            assert_eq!(w.discard, real.discard);
            assert_eq!(w.hand_len, real.hand_len);
            assert_eq!(w.pile_len, real.pile_len);
            assert_eq!(w.scores, real.scores);
            assert_eq!(w.to_move, real.to_move);
            assert_eq!(w.faceup_takes, real.faceup_takes);
            for i in 0..NUM_ISLANDS {
                let face_up = w.face_up.iter().filter(|&&c| c == i as i8).count();
                let total = w.hands[0][i] as usize
                    + w.hands[1][i] as usize
                    + w.pile[i] as usize
                    + w.discard[i] as usize
                    + w.hidden_discards[0][i] as usize
                    + w.hidden_discards[1][i] as usize
                    + face_up;
                assert_eq!(total, 2, "island {i}");
            }
            let hidden0: u8 = w.hidden_discards[0].iter().sum();
            assert_eq!(hidden0, real.hidden_discards[0].iter().sum::<u8>());
        }
        // Otherwise the checks above could not tell the sampled opponent
        // cards from the real ones.
        assert!(opponent_differs > 0);
        assert!(root_differs > 0);
        assert!(root_draws.len() > 1);
    }

    /// The flow cache changes no result for a seed.
    #[test]
    fn ov_cache_keeps_results() {
        let mut p = params(true, false);
        p.ov = 0.5;
        p.nst = 2;
        p.iterations = 2000;
        // About a third of the sampled histories here are distinct, and
        // they differ in the opponent's cards.
        let (state, entries) = replay(&random_history(0, 24)).unwrap();
        let run = |limit: usize| {
            let mut searcher = Searcher::new(&p, 13);
            searcher.ov_cache_limit = limit;
            let outcome = searcher.search(&state, &entries).unwrap();
            let cached = searcher.ov_flows.len();
            let trees = [snapshot(&searcher.trees[0]), snapshot(&searcher.trees[1])];
            ((outcome.action, outcome.root), trees, cached)
        };
        let (cached, uncached) = (run(OV_CACHE_BYTES), run(0));
        assert!(cached.2 > 0 && uncached.2 == 0);
        // 62 opponent-view blocks, so some hit the cache.
        assert!(cached.2 < 62, "{} distinct histories", cached.2);
        assert_eq!((cached.0, cached.1), (uncached.0, uncached.1));
    }
}
