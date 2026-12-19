//! Sample a world from the posterior over those consistent with everything
//! `viewer` observed.
//!
//! The generative model: every chance draw takes a uniformly random card
//! from the pile, every opponent face-down discard a uniformly random card
//! from the opponent's hand, and every other opponent action is taken as
//! given, so an open play only requires its cards to be in hand. A world's
//! weight is the product, over every draw (seen or hidden), of the pile's
//! count of the drawn island, times the product, over hidden discards, of
//! the hand's count of the discarded island.
//!
//! The viewer always knows the multiset U of cards outside its visible zones
//! (pile + opponent hand + opponent face-down discards since the last
//! reshuffle), so the hidden state is (opponent hand H, those discards X),
//! with pile = U - H - X; `Key` packs it into one integer.
//!
//! 1. `compile` flattens the log into the viewer's card flow and filters
//!    forward once (`Flow::new`): it keeps every reachable state's prefix
//!    weight, normalized after each weighted op, and the table before each
//!    decision op. Callers compile once per search root. After each decision
//!    op a table of more than `CAP` states is thinned (`thin`), so sampling
//!    is exact only while every table fits; see `CAP`.
//! 2. `Flow::sample` samples backward: a final state in proportion to its
//!    weight, then op by op the predecessor in proportion to its forward
//!    weight times the transition weight, which reads off each hidden
//!    identity.
//! 3. `apply` replays the log through the engine with every hidden identity
//!    forced, so the engine's legality checks backstop the construction.

use std::collections::HashMap;
use std::hash::{BuildHasherDefault, Hasher};

use crate::engine::{
    Entry, State, BRIDGES, DISCARD_BASE, DRAW_BLIND, FACEUP_BASE, NUM_ISLANDS, PLACE_B_BASE,
    REMOVE_AA_BASE, REMOVE_AB_BASE, REMOVE_BB_BASE, SKIP,
};
use crate::rng::Rng;

type Counts = [i32; NUM_ISLANDS];

#[derive(Clone, Copy)]
enum Op {
    /// Observed deal or draw: pile -> a visible zone.
    DrawSeen(u8),
    /// Decision: pile -> opponent hand.
    DrawHidden,
    /// Witnessed face-up take -> opponent hand.
    Gain(u8),
    /// Opponent's open play: hand -> discards.
    Spend([u8; 2], u8),
    /// Viewer's open play or face-down discard -> discards.
    Shed([u8; 2], u8),
    /// Decision: opponent hand -> hidden discards (the log entry's index).
    DiscardHidden(usize),
    /// All discards become the new pile (the pile is empty here).
    Reshuffle,
}

/// A hidden state (H, X): two bits per island, H in the low `X_SHIFT` bits
/// and X above. A real deck holds two copies of each island.
type Key = u64;
const X_SHIFT: usize = 2 * NUM_ISLANDS;
const HAND_MASK: Key = (1 << X_SHIFT) - 1;

fn count(key: Key, zone: usize, island: usize) -> i32 {
    ((key >> (zone + 2 * island)) & 3) as i32
}

fn unit(zone: usize, island: usize) -> Key {
    1 << (zone + 2 * island)
}

/// Multiplicative hashing; std's default hasher is seeded per process, and
/// a fixed iteration order keeps a seed's samples reproducible.
#[derive(Default)]
struct KeyHasher(u64);

impl Hasher for KeyHasher {
    fn finish(&self) -> u64 {
        self.0
    }
    fn write(&mut self, _: &[u8]) {
        unreachable!("only u64 keys are hashed")
    }
    fn write_u64(&mut self, x: u64) {
        let p = x as u128 * 0x9E37_79B9_7F4A_7C15;
        self.0 = p as u64 ^ (p >> 64) as u64;
    }
}

type Table = HashMap<Key, f64, BuildHasherDefault<KeyHasher>>;

fn add(table: &mut Table, key: Key, weight: f64) {
    *table.entry(key).or_insert(0.0) += weight;
}

/// The most states a forward table keeps after a decision op, bounding the
/// time and memory of a discard-heavy history. Sampling is exact while
/// every table fits. Beyond the cap the pass is a deterministic particle
/// approximation, and `Flow::new` redoes it exactly when later evidence
/// rules out every kept state. In a release build, a history whose largest
/// table holds 884,238 states filters exactly in about 0.09 s and 88 MiB
/// peak RSS; one reaching 1,122,576 states thins once and takes about
/// 0.22 s and 156 MiB (190 MiB exact).
const CAP: usize = 1 << 20;

/// Deterministic systematic resampling down to at most `cap` states: with
/// step = total / cap, the points (k + 1/2) * step, k < cap, fall on the
/// states' cumulative weights in key order, and each state hit keeps
/// hits * step. The total stays the same and each kept weight is within one
/// step of the original. A table within the cap is returned as is.
fn thin(table: Table, cap: usize) -> Table {
    if table.len() <= cap {
        return table;
    }
    let mut entries: Vec<(Key, f64)> = table.into_iter().collect();
    entries.sort_unstable_by_key(|&(key, _)| key);
    let total: f64 = entries.iter().map(|&(_, weight)| weight).sum();
    let step = total / cap as f64;
    let mut kept = Table::with_capacity_and_hasher(cap, Default::default());
    let (mut cumulative, mut point) = (0.0, 0);
    for (key, weight) in entries {
        cumulative += weight;
        let first = point;
        while point < cap && (point as f64 + 0.5) * step < cumulative {
            point += 1;
        }
        if point > first {
            kept.insert(key, (point - first) as f64 * step);
        }
    }
    kept
}

/// The viewer's card flow, filtered forward.
pub struct Flow {
    ops: Vec<Op>,
    /// U before each op.
    unknown: Vec<Counts>,
    /// The forward table before each decision op, in op order.
    before: Vec<Table>,
    /// The final states, sorted by key, and their cumulative weights.
    finals: Vec<Key>,
    cumulative: Vec<f64>,
}

fn spent_cards(action: u8) -> ([u8; 2], u8) {
    let action = action as u16;
    let (a, b) = BRIDGES[action as usize % BRIDGES.len()];
    let (a, b) = (a as u8, b as u8);
    if action < PLACE_B_BASE {
        ([a, 0], 1)
    } else if action < REMOVE_AA_BASE {
        ([b, 0], 1)
    } else if action < REMOVE_BB_BASE {
        ([a, a], 2)
    } else if action < REMOVE_AB_BASE {
        ([b, b], 2)
    } else {
        ([a, b], 2)
    }
}

/// The viewer's card flow of the log, filtered forward; it depends only on
/// (log, viewer), so callers compile once and resample many times.
pub fn compile(entries: &[Entry], viewer: usize) -> Flow {
    let mut face_up = [-1i8; 3];
    let mut ops = Vec::with_capacity(entries.len());
    let mut previous_was_reshuffle = false;

    for (index, entry) in entries.iter().enumerate() {
        if entry.actor < 0 {
            let card = entry.action;
            if entry.reshuffle {
                if !previous_was_reshuffle {
                    ops.push(Op::Reshuffle);
                }
                previous_was_reshuffle = true;
            } else {
                previous_was_reshuffle = false;
            }
            if !entry.reshuffle && entry.dest as usize == 1 - viewer {
                ops.push(Op::DrawHidden);
            } else {
                if entry.dest >= 2 {
                    face_up[(entry.dest - 2) as usize] = card as i8;
                }
                ops.push(Op::DrawSeen(card));
            }
            continue;
        }
        previous_was_reshuffle = false;
        let action = entry.action as u16;
        let mine = entry.actor as usize == viewer;
        if (FACEUP_BASE..SKIP).contains(&action) {
            let slot = (action - FACEUP_BASE) as usize;
            if !mine {
                ops.push(Op::Gain(face_up[slot] as u8));
            }
            face_up[slot] = -1;
        } else if action == DRAW_BLIND || action == SKIP {
            continue;
        } else if action >= DISCARD_BASE {
            if mine {
                ops.push(Op::Shed([(action - DISCARD_BASE) as u8, 0], 1));
            } else {
                ops.push(Op::DiscardHidden(index));
            }
        } else {
            let (cards, n) = spent_cards(entry.action);
            ops.push(if mine {
                Op::Shed(cards, n)
            } else {
                Op::Spend(cards, n)
            });
        }
    }
    Flow::new(ops, [2; NUM_ISLANDS], CAP)
}

/// The hidden draw identities in op order and the hidden discard identities
/// by log index, in log order.
type Choices = (Vec<u8>, Vec<(usize, u8)>);

impl Flow {
    /// The approximate heap memory the flow holds, in bytes.
    pub fn heap_bytes(&self) -> usize {
        use std::mem::size_of;
        // A hash table slot holds the entry and one control byte, and at
        // most 7/8 of the slots are usable.
        let slot = size_of::<(Key, f64)>() + 1;
        self.ops.capacity() * size_of::<Op>()
            + self.unknown.capacity() * size_of::<Counts>()
            + self
                .before
                .iter()
                .map(|t| t.capacity() * 8 / 7 * slot)
                .sum::<usize>()
            + self.finals.capacity() * size_of::<Key>()
            + self.cumulative.capacity() * size_of::<f64>()
    }

    /// Forward filtering from the initial pile `deck`, thinning to `cap`
    /// states; redone exactly if thinning ruled out every final state.
    fn new(ops: Vec<Op>, deck: Counts, cap: usize) -> Flow {
        let flow = Flow::filter(ops.clone(), deck, Some(cap));
        if flow.finals.is_empty() {
            Flow::filter(ops, deck, None)
        } else {
            flow
        }
    }

    /// Forward filtering from the initial pile `deck`, thinning to `cap`
    /// states if given.
    fn filter(ops: Vec<Op>, deck: Counts, cap: Option<usize>) -> Flow {
        let mut unknown = deck;
        let mut open_discards = [0; NUM_ISLANDS]; // since the last reshuffle
        let mut table = Table::default();
        table.insert(0, 1.0);
        let mut unknown_before = Vec::with_capacity(ops.len());
        let mut before = Vec::new();
        for &op in &ops {
            unknown_before.push(unknown);
            let mut next = Table::with_capacity_and_hasher(table.len(), Default::default());
            match op {
                Op::DrawSeen(island) => {
                    let i = island as usize;
                    for (&key, &weight) in &table {
                        let pile = unknown[i] - count(key, 0, i) - count(key, X_SHIFT, i);
                        if pile > 0 {
                            next.insert(key, weight * pile as f64);
                        }
                    }
                    unknown[i] -= 1;
                }
                Op::Gain(island) => {
                    let i = island as usize;
                    for (&key, &weight) in &table {
                        debug_assert!(count(key, 0, i) < 3);
                        next.insert(key + unit(0, i), weight);
                    }
                    unknown[i] += 1;
                }
                Op::Spend(cards, n) => {
                    let cards = &cards[..n as usize];
                    'states: for (&key, &weight) in &table {
                        let mut key = key;
                        for &card in cards {
                            if count(key, 0, card as usize) == 0 {
                                continue 'states;
                            }
                            key -= unit(0, card as usize);
                        }
                        next.insert(key, weight);
                    }
                    for &card in cards {
                        unknown[card as usize] -= 1;
                        open_discards[card as usize] += 1;
                    }
                }
                Op::Shed(cards, n) => {
                    next = std::mem::take(&mut table);
                    for &card in &cards[..n as usize] {
                        open_discards[card as usize] += 1;
                    }
                }
                Op::Reshuffle => {
                    // The pile is empty, so X = U - H and each hand maps to
                    // one state.
                    for (&key, &weight) in &table {
                        next.insert(key & HAND_MASK, weight);
                    }
                    for i in 0..NUM_ISLANDS {
                        unknown[i] += open_discards[i];
                        open_discards[i] = 0;
                    }
                }
                Op::DrawHidden => {
                    for (&key, &weight) in &table {
                        for i in 0..NUM_ISLANDS {
                            let pile = unknown[i] - count(key, 0, i) - count(key, X_SHIFT, i);
                            if pile > 0 {
                                debug_assert!(count(key, 0, i) < 3);
                                add(&mut next, key + unit(0, i), weight * pile as f64);
                            }
                        }
                    }
                }
                Op::DiscardHidden(_) => {
                    for (&key, &weight) in &table {
                        for i in 0..NUM_ISLANDS {
                            let held = count(key, 0, i);
                            if held > 0 {
                                debug_assert!(count(key, X_SHIFT, i) < 3);
                                let moved = key - unit(0, i) + unit(X_SHIFT, i);
                                add(&mut next, moved, weight * held as f64);
                            }
                        }
                    }
                }
            }
            if matches!(op, Op::DrawSeen(_) | Op::DrawHidden | Op::DiscardHidden(_)) {
                let total: f64 = next.values().sum();
                for weight in next.values_mut() {
                    *weight /= total;
                }
            }
            if matches!(op, Op::DrawHidden | Op::DiscardHidden(_)) {
                before.push(table);
                if let Some(cap) = cap {
                    next = thin(next, cap);
                }
            }
            table = next;
        }
        let mut finals: Vec<(Key, f64)> = table.into_iter().collect();
        finals.sort_unstable_by_key(|&(key, _)| key);
        let cumulative = finals
            .iter()
            .scan(0.0, |sum, &(_, weight)| {
                *sum += weight;
                Some(*sum)
            })
            .collect();
        Flow {
            ops,
            unknown: unknown_before,
            before,
            finals: finals.into_iter().map(|(key, _)| key).collect(),
            cumulative,
        }
    }

    /// The state before the non-decision op at `position`, given `key` after.
    fn undo(&self, position: usize, key: Key) -> Key {
        match self.ops[position] {
            Op::Gain(island) => key - unit(0, island as usize),
            Op::Spend(cards, n) => cards[..n as usize]
                .iter()
                .fold(key, |key, &card| key + unit(0, card as usize)),
            Op::Reshuffle => {
                let unknown = &self.unknown[position];
                (0..NUM_ISLANDS).fold(key & HAND_MASK, |k, i| {
                    k + (((unknown[i] - count(key, 0, i)) as Key) << (X_SHIFT + 2 * i))
                })
            }
            _ => key,
        }
    }

    /// For the decision op at `position` (the `decision`-th one), each
    /// island's predecessor of `key` and weight, proportional to the
    /// posterior; a weight of 0 marks an impossible island.
    fn options(&self, position: usize, decision: usize, key: Key) -> [(Key, f64); NUM_ISLANDS] {
        let draw = matches!(self.ops[position], Op::DrawHidden);
        let (unknown, table) = (&self.unknown[position], &self.before[decision]);
        let mut options = [(0, 0.0); NUM_ISLANDS];
        for (i, option) in options.iter_mut().enumerate() {
            let (previous, transition) = if draw {
                if count(key, 0, i) == 0 {
                    continue;
                }
                let previous = key - unit(0, i);
                let pile = unknown[i] - count(previous, 0, i) - count(previous, X_SHIFT, i);
                (previous, pile)
            } else {
                if count(key, X_SHIFT, i) == 0 {
                    continue;
                }
                let previous = key + unit(0, i) - unit(X_SHIFT, i);
                (previous, count(previous, 0, i))
            };
            if let Some(&weight) = table.get(&previous) {
                *option = (previous, weight * transition.max(0) as f64);
            }
        }
        options
    }

    /// Backward sampling; None if no world is consistent with the log.
    fn sample(&self, rng: &mut Rng) -> Option<Choices> {
        let total = *self.cumulative.last()?;
        let threshold = rng.random() * total;
        let index = self.cumulative.partition_point(|&sum| sum <= threshold);
        self.backward(index.min(self.finals.len() - 1), rng)
    }

    /// Opponent hand, private discards and mass for each reachable final state.
    pub(crate) fn states(&self) -> impl Iterator<Item = (Counts, Counts, f64)> + '_ {
        let mut previous = 0.0;
        self.finals
            .iter()
            .zip(&self.cumulative)
            .map(move |(&key, &sum)| {
                let weight = sum - previous;
                previous = sum;
                let zone = |shift| std::array::from_fn(|i| count(key, shift, i));
                (zone(0), zone(X_SHIFT), weight)
            })
    }

    /// Reconstruct the hidden events given a final state selected by the belief net.
    pub(crate) fn history_for(
        &self,
        index: usize,
        entries: &[Entry],
        viewer: usize,
        rng: &mut Rng,
    ) -> Result<Vec<i64>, String> {
        let choices = self
            .backward(index, rng)
            .ok_or("inconsistent final state")?;
        let mut history = Vec::new();
        apply(entries, viewer, &choices, &mut history)
            .ok_or("the engine rejected a sampled world")?;
        Ok(history)
    }

    fn backward(&self, index: usize, rng: &mut Rng) -> Option<Choices> {
        let mut key = *self.finals.get(index)?;
        let mut decision = self.before.len();
        let (mut draws, mut discards) = (Vec::new(), Vec::new());
        for position in (0..self.ops.len()).rev() {
            match self.ops[position] {
                Op::DrawHidden | Op::DiscardHidden(_) => {
                    decision -= 1;
                    let options = self.options(position, decision, key);
                    let island = pick(&options.map(|(_, w)| w), rng)?;
                    key = options[island].0;
                    match self.ops[position] {
                        Op::DiscardHidden(index) => discards.push((index, island as u8)),
                        _ => draws.push(island as u8),
                    }
                }
                _ => key = self.undo(position, key),
            }
        }
        draws.reverse();
        discards.reverse();
        Some((draws, discards))
    }
}

/// An index drawn in proportion to `weights`, never one of weight 0.
fn pick(weights: &[f64], rng: &mut Rng) -> Option<usize> {
    let mut threshold = rng.random() * weights.iter().sum::<f64>();
    let mut last = None;
    for (i, &weight) in weights.iter().enumerate() {
        if weight > 0.0 {
            last = Some(i);
            threshold -= weight;
            if threshold < 0.0 {
                break;
            }
        }
    }
    last
}

/// Replays the log with every hidden identity forced; None if the engine
/// rejects an action. Fills `history` with the sampled actions.
fn apply(
    entries: &[Entry],
    viewer: usize,
    choices: &Choices,
    history: &mut Vec<i64>,
) -> Option<State> {
    let (draws, discards) = choices;
    let mut s = State::new_initial();
    let mut next_draw = 0;
    let mut next_discard = 0;
    history.clear();
    for (index, entry) in entries.iter().enumerate() {
        let action = if entry.actor < 0 {
            if !entry.reshuffle && entry.dest as usize == 1 - viewer {
                next_draw += 1;
                *draws.get(next_draw - 1)? as i64
            } else {
                entry.action as i64
            }
        } else if next_discard < discards.len() && discards[next_discard].0 == index {
            next_discard += 1;
            (DISCARD_BASE + discards[next_discard - 1].1 as u16) as i64
        } else {
            entry.action as i64
        };
        s.apply_checked(action).ok()?;
        history.push(action);
    }
    Some(s)
}

/// `resample_from_infostate`: a world drawn from the posterior over those
/// consistent with `viewer`'s observations of the logged game. `flow` is
/// `compile(entries, viewer)`.
pub fn resample(
    entries: &[Entry],
    flow: &Flow,
    viewer: usize,
    rng: &mut Rng,
    history: &mut Vec<i64>,
) -> Result<State, String> {
    let choices = flow
        .sample(rng)
        .ok_or("no world is consistent with the log")?;
    apply(entries, viewer, &choices, history)
        .ok_or_else(|| "the engine rejected a sampled world".into())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::engine::replay;

    type Posterior = HashMap<Vec<u8>, f64>;

    /// The exact posterior over hidden identities (one island per decision
    /// op, in op order) by direct simulation of the generative model on
    /// concrete zones, normalized.
    fn brute_force(ops: &[Op], deck: Counts) -> Posterior {
        fn run(
            ops: &[Op],
            pile: Counts,
            hand: Counts,
            discards: Counts,
            weight: f64,
            choices: &mut Vec<u8>,
            out: &mut Posterior,
        ) {
            let Some((&op, rest)) = ops.split_first() else {
                *out.entry(choices.clone()).or_insert(0.0) += weight;
                return;
            };
            let (mut p, mut h, mut d) = (pile, hand, discards);
            match op {
                Op::DrawSeen(island) => {
                    let i = island as usize;
                    if pile[i] > 0 {
                        p[i] -= 1;
                        run(rest, p, h, d, weight * pile[i] as f64, choices, out);
                    }
                }
                Op::DrawHidden | Op::DiscardHidden(_) => {
                    let draw = matches!(op, Op::DrawHidden);
                    let from = if draw { pile } else { hand };
                    for i in 0..NUM_ISLANDS {
                        if from[i] == 0 {
                            continue;
                        }
                        let (mut p, mut h, mut d) = (pile, hand, discards);
                        if draw {
                            p[i] -= 1;
                            h[i] += 1;
                        } else {
                            h[i] -= 1;
                            d[i] += 1;
                        }
                        choices.push(i as u8);
                        run(rest, p, h, d, weight * from[i] as f64, choices, out);
                        choices.pop();
                    }
                }
                Op::Gain(island) => {
                    h[island as usize] += 1;
                    run(rest, p, h, d, weight, choices, out);
                }
                Op::Spend(cards, n) | Op::Shed(cards, n) => {
                    for &card in &cards[..n as usize] {
                        if matches!(op, Op::Spend(..)) {
                            if h[card as usize] == 0 {
                                return;
                            }
                            h[card as usize] -= 1;
                        }
                        d[card as usize] += 1;
                    }
                    run(rest, p, h, d, weight, choices, out);
                }
                Op::Reshuffle => {
                    if pile.iter().all(|&c| c == 0) {
                        run(rest, discards, h, [0; NUM_ISLANDS], weight, choices, out);
                    }
                }
            }
        }
        let mut out = Posterior::new();
        let none = [0; NUM_ISLANDS];
        run(ops, deck, none, none, 1.0, &mut Vec::new(), &mut out);
        let total: f64 = out.values().sum();
        out.values_mut().for_each(|w| *w /= total);
        out
    }

    /// The exact probability `Flow::sample` gives each assignment of hidden
    /// identities, by walking every backward path.
    fn posterior(flow: &Flow) -> Posterior {
        fn walk(
            flow: &Flow,
            position: usize,
            decision: usize,
            key: Key,
            probability: f64,
            suffix: &mut Vec<u8>,
            out: &mut Posterior,
        ) {
            if position == 0 {
                let choices: Vec<u8> = suffix.iter().rev().copied().collect();
                *out.entry(choices).or_insert(0.0) += probability;
                return;
            }
            let position = position - 1;
            if !matches!(flow.ops[position], Op::DrawHidden | Op::DiscardHidden(_)) {
                let key = flow.undo(position, key);
                return walk(flow, position, decision, key, probability, suffix, out);
            }
            let options = flow.options(position, decision - 1, key);
            let total: f64 = options.iter().map(|&(_, w)| w).sum();
            for (island, &(previous, weight)) in options.iter().enumerate() {
                if weight > 0.0 {
                    suffix.push(island as u8);
                    let p = probability * weight / total;
                    walk(flow, position, decision - 1, previous, p, suffix, out);
                    suffix.pop();
                }
            }
        }
        let mut out = Posterior::new();
        let total = flow.cumulative.last().unwrap();
        let mut previous = 0.0;
        for (&key, &sum) in flow.finals.iter().zip(&flow.cumulative) {
            let (n, d) = (flow.ops.len(), flow.before.len());
            walk(
                flow,
                n,
                d,
                key,
                (sum - previous) / total,
                &mut Vec::new(),
                &mut out,
            );
            previous = sum;
        }
        out
    }

    fn assert_close(actual: &Posterior, expected: &Posterior) {
        assert_eq!(actual.len(), expected.len());
        for (choices, &p) in expected {
            let q = actual.get(choices).copied().unwrap_or(f64::NAN);
            assert!((p - q).abs() < 1e-12, "{choices:?}: {q} != {p}");
        }
    }

    fn deck(counts: &[(usize, i32)]) -> Counts {
        let mut deck = [0; NUM_ISLANDS];
        for &(island, n) in counts {
            deck[island] = n;
        }
        deck
    }

    const ALOA: u8 = 0;
    const BARI: u8 = 1;
    const COCO: u8 = 2;

    /// Small-deck flows checked against brute force. Mixed: six cards, two per
    /// island, with hidden draws on both sides of a reshuffle, hidden
    /// discards (one possibly of a pair, one returning into the new pile),
    /// open plays of one and two cards, a witnessed take and the viewer's
    /// own play. Two discards: which came last is itself hidden, and a pair
    /// in hand doubles one order's weight.
    #[test]
    fn sampler_matches_the_exact_posterior_on_a_small_deck() {
        use Op::*;
        let mixed = vec![
            DrawHidden,
            DrawHidden,
            DrawHidden,
            DrawSeen(COCO),
            Gain(COCO),
            DrawSeen(BARI),
            Spend([BARI, 0], 1),
            DiscardHidden(7),
            Shed([BARI, 0], 1),
            DrawSeen(ALOA),
            Reshuffle,
            DrawSeen(BARI),
            DrawHidden,
            Spend([COCO, ALOA], 2),
            DiscardHidden(14),
        ];
        let two_discards = vec![
            DrawHidden,
            DrawHidden,
            DrawHidden,
            DiscardHidden(3),
            DiscardHidden(4),
        ];
        let cases = [
            (mixed, deck(&[(0, 2), (1, 2), (2, 2)])),
            (two_discards, deck(&[(0, 3), (1, 1)])),
        ];
        for (ops, deck) in cases {
            let expected = brute_force(&ops, deck);
            assert!(expected.len() > 1);
            assert_close(&posterior(&Flow::new(ops, deck, CAP)), &expected);
        }
    }

    /// With a cap of 1 the opponent's hand thins to the likelier BARI (3/4
    /// against ALOA's 1/4), which three seen BARIs then rule out; the exact
    /// redo leaves ALOA.
    #[test]
    fn thinning_that_rules_out_every_world_is_redone_exactly() {
        let ops = vec![
            Op::DrawHidden,
            Op::DrawSeen(BARI),
            Op::DrawSeen(BARI),
            Op::DrawSeen(BARI),
        ];
        let deck = deck(&[(0, 1), (1, 3)]);
        assert!(Flow::filter(ops.clone(), deck, Some(1)).finals.is_empty());
        let expected = Posterior::from([(vec![ALOA], 1.0)]);
        assert_close(&posterior(&Flow::new(ops, deck, 1)), &expected);
    }

    /// Issue #32: with six distinct islands visible to seat 1 after the
    /// deal, seat 0's first card is a given visible island with probability
    /// 1/18 (one copy left to be seen, against two of an unseen island).
    #[test]
    fn seen_draws_weigh_the_opponents_deal() {
        let (_, entries) = replay(&[0, 1, 2, 3, 4, 5, 6, 7, 8]).unwrap();
        let posterior = posterior(&compile(&entries, 1));
        for island in [3, 6] {
            let marginal: f64 = posterior
                .iter()
                .filter(|(choices, _)| choices[0] == island)
                .map(|(_, &p)| p)
                .sum();
            assert!(
                (marginal - 1.0 / 18.0).abs() < 1e-12,
                "{island}: {marginal}"
            );
        }
    }

    /// A replay whose exact tables reach 884,238 states, for viewer 1.
    const LARGE: [i64; 42] = [
        3, 4, 4, 6, 7, 8, 9, 10, 11, 135, 5, 139, 135, 5, 139, 143, 144, 144, 145, 145, 135, 7,
        139, 135, 8, 139, 135, 9, 139, 135, 10, 139, 135, 11, 139, 29, 41, 42, 36, 48, 135, 6,
    ];

    fn largest_table(flow: &Flow) -> usize {
        flow.before
            .iter()
            .map(|table| table.len())
            .chain([flow.finals.len()])
            .max()
            .unwrap()
    }

    /// The exact final hand marginal of island index 6 here is 1/13. A pass
    /// thinned to 4096 states comes out empty and is redone exactly. The cap
    /// keeps the first pass exact, so `Flow::new` needs no redo: the capped
    /// pass matches the uncapped one.
    #[test]
    fn the_cap_keeps_a_large_history_exact() {
        let (_, entries) = replay(&LARGE).unwrap();
        let ops = compile(&entries, 1).ops;
        let flow = Flow::filter(ops.clone(), [2; NUM_ISLANDS], Some(CAP));
        let exact = Flow::filter(ops, [2; NUM_ISLANDS], None);
        assert_eq!(flow.finals, exact.finals);
        assert_eq!(flow.cumulative, exact.cumulative);
        let mut previous = 0.0;
        let mut marginal = 0.0;
        for (&key, &cumulative) in flow.finals.iter().zip(&flow.cumulative) {
            marginal += (cumulative - previous) * count(key, 0, 6) as f64;
            previous = cumulative;
        }
        marginal /= previous;
        assert!((marginal - 1.0 / 13.0).abs() < 1e-9, "{marginal}");
    }

    /// `Flow::new` must keep the thinned pass when it leaves a final state.
    /// Seat 0 discards its hand face down and draws blind while seat 1
    /// waits: the exact tables reach 84,204 states.
    #[test]
    fn filtering_thins_when_the_thinned_pass_fits_the_log() {
        let (_, entries) = replay(&[
            10, 8, 4, 2, 6, 4, 9, 3, 5, 135, 7, 139, 135, 11, 139, 144, 147, 148, 150, 151, 135, 5,
            139, 135, 1,
        ])
        .unwrap();
        let ops = compile(&entries, 1).ops;
        let cap = 4096;
        assert!(largest_table(&Flow::filter(ops.clone(), [2; NUM_ISLANDS], None)) > cap);
        let flow = Flow::new(ops, [2; NUM_ISLANDS], cap);
        assert!(!flow.finals.is_empty());
        assert!(largest_table(&flow) <= cap);
    }

    #[test]
    fn thinning_keeps_the_total_within_a_step_per_state() {
        // Mostly small weights, plus one heavy state that takes many points.
        // A small cap keeps the table small.
        let cap = 4096;
        let mut table = Table::default();
        for key in 0..3 * cap as Key {
            table.insert(key, (key % 7 + 1) as f64);
        }
        table.insert(5, 20_000.0);
        let total: f64 = table.values().sum();
        let step = total / cap as f64;
        let kept = thin(table.clone(), cap);
        assert!(kept.len() <= cap);
        assert!((kept.values().sum::<f64>() - total).abs() < 1e-9 * total);
        for (key, weight) in &table {
            let diff = (kept.get(key).copied().unwrap_or(0.0) - weight).abs();
            assert!(diff <= step * (1.0 + 1e-9), "{key}: {diff} > {step}");
        }
    }
}
