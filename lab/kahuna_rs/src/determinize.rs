//! Port of `meeple/games/kahuna/determinize.py`: sample a world consistent
//! with everything `viewer` observed. `compile` flattens the log into the
//! viewer's card flow, `Search::run` is the randomized depth-first search
//! over the opponent's hidden draws and face-down discards with the
//! per-epoch balance ledger, and `apply` replays the log through the engine
//! with every hidden identity forced, so the engine's legality checks
//! backstop the construction.

use crate::engine::{
    Entry, State, BRIDGES, DISCARD_BASE, DRAW_BLIND, FACEUP_BASE, NUM_ISLANDS, PLACE_B_BASE,
    REMOVE_AA_BASE, REMOVE_AB_BASE, REMOVE_BB_BASE, SKIP,
};
use crate::rng::Rng;

const MAX_ATTEMPTS: usize = 20;
const SEARCH_BUDGET: i64 = 20_000;
/// The budget of one last search after `MAX_ATTEMPTS` failures, so that a
/// rare hard position costs time rather than the game.
const FALLBACK_BUDGET: i64 = 10_000_000;

type Counts = [i32; NUM_ISLANDS];

#[derive(Clone, Copy)]
enum Op {
    /// Observed deal or draw: pile -> a visible zone.
    DrawSeen(u8),
    /// Decision: pile -> opponent hand, in this epoch.
    DrawHidden(usize),
    /// Witnessed face-up take -> opponent hand.
    Gain(u8),
    /// Opponent's open play: hand -> discards.
    Spend([u8; 2], u8),
    /// Viewer's open play or face-down discard -> discards.
    Shed([u8; 2], u8),
    /// Decision: opponent hand -> hidden discards (log index, epoch).
    DiscardHidden(usize, usize),
    /// Discards become the new pile (the pile must be empty).
    Reshuffle,
}

pub struct Flow {
    ops: Vec<Op>,
    num_epochs: usize,
    observed: Vec<Counts>,
    known_pile: Vec<Counts>,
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

pub fn compile(entries: &[Entry], viewer: usize) -> Flow {
    let mut face_up = [-1i8; 3];
    let mut ops = Vec::with_capacity(entries.len());
    let mut epoch = 0usize;
    let mut previous_was_reshuffle = false;
    let mut observed = vec![[0; NUM_ISLANDS]];
    let mut known_pile = vec![[2; NUM_ISLANDS]];

    for (index, entry) in entries.iter().enumerate() {
        if entry.actor < 0 {
            let card = entry.action;
            if entry.reshuffle {
                if !previous_was_reshuffle {
                    epoch += 1;
                    observed.push([0; NUM_ISLANDS]);
                    known_pile.push([0; NUM_ISLANDS]);
                    ops.push(Op::Reshuffle);
                }
                previous_was_reshuffle = true;
            } else {
                previous_was_reshuffle = false;
            }
            if !entry.reshuffle && entry.dest as usize == 1 - viewer {
                ops.push(Op::DrawHidden(epoch));
            } else {
                if entry.dest >= 2 {
                    face_up[(entry.dest - 2) as usize] = card as i8;
                }
                ops.push(Op::DrawSeen(card));
                observed[epoch][card as usize] += 1;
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
                ops.push(Op::DiscardHidden(index, epoch));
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

    // Open plays and the viewer's face-down discards return into the next
    // epoch's pile.
    let mut epoch = 0usize;
    for op in &ops {
        match *op {
            Op::Reshuffle => epoch += 1,
            Op::Spend(cards, n) | Op::Shed(cards, n) if epoch + 1 < known_pile.len() => {
                for &card in &cards[..n as usize] {
                    known_pile[epoch + 1][card as usize] += 1;
                }
            }
            _ => {}
        }
    }
    Flow {
        ops,
        num_epochs: epoch + 1,
        observed,
        known_pile,
    }
}

enum Undo {
    Pile(u8, i32),
    Hand(u8, i32),
    Discards(u8, i32),
    Reshuffle(Counts, Counts),
}

struct Search<'a> {
    flow: &'a Flow,
    rng: &'a mut Rng,
    pile: Counts,
    hand: Counts,
    discards: Counts,
    lhs: Vec<Counts>,
    rhs: Vec<Counts>,
    pending_draws: Vec<i32>,
    pending_returns: Vec<i32>,
    draw_choices: Vec<u8>,
    discard_choices: Vec<(usize, u8)>,
    budget: i64,
    undo: Vec<Undo>,
}

impl Search<'_> {
    fn balanced(&self, epoch: usize) -> bool {
        for island in 0..NUM_ISLANDS {
            let drawn = self.lhs[epoch][island];
            let in_pile = self.rhs[epoch][island];
            if drawn > in_pile + self.pending_returns[epoch] {
                return false;
            }
            if epoch < self.flow.num_epochs - 1 && in_pile > drawn + self.pending_draws[epoch] {
                return false;
            }
        }
        true
    }

    /// Distinct islands in a copies-weighted random order.
    fn candidates(&mut self, zone: &Counts) -> ([u8; 24], usize) {
        let mut instances = [0u8; 24];
        let mut n = 0;
        for (island, &count) in zone.iter().enumerate() {
            for _ in 0..count {
                instances[n] = island as u8;
                n += 1;
            }
        }
        for i in (1..n).rev() {
            let j = self.rng.below(i + 1);
            instances.swap(i, j);
        }
        let mut out = [0u8; 24];
        let mut seen = [false; NUM_ISLANDS];
        let mut m = 0;
        for &island in &instances[..n] {
            if !seen[island as usize] {
                seen[island as usize] = true;
                out[m] = island;
                m += 1;
            }
        }
        (out, m)
    }

    /// The islands (as a bit mask) whose move into (`draw`, a hidden draw)
    /// or out of (a hidden discard) the opponent's hand
    /// keeps the opponent's later open plays coverable. Before each play
    /// from `from` on, let an island's shortfall be the copies the plays so
    /// far need beyond the hand and the witnessed gains. The shortfalls
    /// together must not outnumber the hidden draws in between, and until
    /// the next reshuffle each must fit in that island's pile minus the
    /// copies seen drawn meanwhile. Later hidden discards (which only
    /// deepen shortfalls) and later epochs' piles are left out, so this
    /// never rejects a feasible choice. Without it, a draw or discard that
    /// starves a later play is found out only at that play, and the search
    /// can spend its whole budget below the mistake.
    fn covers_spends(&self, from: usize, draw: bool) -> u16 {
        let mut allowed = (1u16 << NUM_ISLANDS) - 1;
        // net[i]: plays minus gains of island i since `from`; peak[i]: its
        // running maximum, so the shortfall is max(0, peak[i] - hand[i]);
        // missing: the sum of the shortfalls.
        let mut net = [0i32; NUM_ISLANDS];
        let mut peak = [0i32; NUM_ISLANDS];
        let mut seen = [0i32; NUM_ISLANDS];
        let mut same_epoch = true;
        let mut missing = 0;
        let mut draws = 0;
        for op in &self.flow.ops[from..] {
            match *op {
                Op::DrawHidden(_) => draws += 1,
                Op::DrawSeen(island) => seen[island as usize] += 1,
                Op::Reshuffle => same_epoch = false,
                Op::Gain(island) => net[island as usize] -= 1,
                Op::Spend(cards, n) => {
                    for &card in &cards[..n as usize] {
                        let i = card as usize;
                        net[i] += 1;
                        if net[i] > peak[i] {
                            peak[i] = net[i];
                            if peak[i] > self.hand[i] {
                                missing += 1;
                            }
                        }
                        if same_epoch {
                            // A draw of i lowers both sides by one; a
                            // discard of i deepens a shortfall where
                            // peak[i] >= hand[i] and leaves the pile alone.
                            let supply = self.pile[i] - seen[i];
                            let short = (peak[i] - self.hand[i]).max(0);
                            if short > supply {
                                return 0;
                            }
                            if !draw && peak[i] >= self.hand[i] && short + 1 > supply {
                                allowed &= !(1 << i);
                            }
                        }
                    }
                    // A draw of island i lowers `missing` by one where
                    // peak[i] > hand[i]; a discard raises it where
                    // peak[i] >= hand[i].
                    let slack = draws - missing;
                    let tight = if draw { -1 } else { 0 };
                    if slack < tight {
                        return 0;
                    }
                    if slack == tight {
                        let mut fit = 0u16;
                        for i in 0..NUM_ISLANDS {
                            let fits = if draw {
                                peak[i] > self.hand[i]
                            } else {
                                peak[i] < self.hand[i]
                            };
                            if fits {
                                fit |= 1 << i;
                            }
                        }
                        allowed &= fit;
                    }
                    if allowed == 0 {
                        return 0;
                    }
                }
                _ => {}
            }
        }
        allowed
    }

    fn fail(&mut self, frame: usize) -> bool {
        while self.undo.len() > frame {
            match self.undo.pop().unwrap() {
                Undo::Pile(i, d) => self.pile[i as usize] -= d,
                Undo::Hand(i, d) => self.hand[i as usize] -= d,
                Undo::Discards(i, d) => self.discards[i as usize] -= d,
                Undo::Reshuffle(pile, discards) => {
                    self.pile = pile;
                    self.discards = discards;
                }
            }
        }
        false
    }

    fn run(&mut self, mut position: usize) -> bool {
        let frame = self.undo.len();
        let flow = self.flow;
        while position < flow.ops.len() {
            match flow.ops[position] {
                Op::DrawSeen(island) => {
                    let i = island as usize;
                    if self.pile[i] == 0 {
                        return self.fail(frame);
                    }
                    self.pile[i] -= 1;
                    self.undo.push(Undo::Pile(island, -1));
                }
                Op::Gain(island) => {
                    self.hand[island as usize] += 1;
                    self.undo.push(Undo::Hand(island, 1));
                }
                Op::Spend(cards, n) | Op::Shed(cards, n) => {
                    let spend = matches!(flow.ops[position], Op::Spend(..));
                    for &card in &cards[..n as usize] {
                        let i = card as usize;
                        if spend {
                            if self.hand[i] == 0 {
                                return self.fail(frame);
                            }
                            self.hand[i] -= 1;
                            self.undo.push(Undo::Hand(card, -1));
                        }
                        self.discards[i] += 1;
                        self.undo.push(Undo::Discards(card, 1));
                    }
                }
                Op::Reshuffle => {
                    if self.pile.iter().any(|&c| c > 0) {
                        return self.fail(frame);
                    }
                    self.undo.push(Undo::Reshuffle(self.pile, self.discards));
                    self.pile = self.discards;
                    self.discards = [0; NUM_ISLANDS];
                }
                Op::DrawHidden(epoch) => {
                    self.pending_draws[epoch] -= 1;
                    let zone = self.pile;
                    let (cands, m) = self.candidates(&zone);
                    let allowed = self.covers_spends(position + 1, true);
                    for &island in &cands[..m] {
                        if allowed & (1 << island) == 0 {
                            continue;
                        }
                        if self.budget <= 0 {
                            break;
                        }
                        self.budget -= 1;
                        let i = island as usize;
                        self.pile[i] -= 1;
                        self.hand[i] += 1;
                        self.lhs[epoch][i] += 1;
                        self.draw_choices.push(island);
                        if self.balanced(epoch) && self.run(position + 1) {
                            return true;
                        }
                        self.pile[i] += 1;
                        self.hand[i] -= 1;
                        self.lhs[epoch][i] -= 1;
                        self.draw_choices.pop();
                    }
                    self.pending_draws[epoch] += 1;
                    return self.fail(frame);
                }
                Op::DiscardHidden(index, epoch) => {
                    let return_epoch = if epoch + 1 < flow.num_epochs {
                        Some(epoch + 1)
                    } else {
                        None
                    };
                    if let Some(e) = return_epoch {
                        self.pending_returns[e] -= 1;
                    }
                    let zone = self.hand;
                    let (cands, m) = self.candidates(&zone);
                    let allowed = self.covers_spends(position + 1, false);
                    for &island in &cands[..m] {
                        if allowed & (1 << island) == 0 {
                            continue;
                        }
                        if self.budget <= 0 {
                            break;
                        }
                        self.budget -= 1;
                        let i = island as usize;
                        self.hand[i] -= 1;
                        self.discards[i] += 1;
                        if let Some(e) = return_epoch {
                            self.rhs[e][i] += 1;
                        }
                        self.discard_choices.push((index, island));
                        let ok = match return_epoch {
                            Some(e) => self.balanced(e),
                            None => true,
                        };
                        if ok && self.run(position + 1) {
                            return true;
                        }
                        self.hand[i] += 1;
                        self.discards[i] -= 1;
                        if let Some(e) = return_epoch {
                            self.rhs[e][i] -= 1;
                        }
                        self.discard_choices.pop();
                    }
                    if let Some(e) = return_epoch {
                        self.pending_returns[e] += 1;
                    }
                    return self.fail(frame);
                }
            }
            position += 1;
        }
        true
    }
}

/// The hidden draw identities in op order and the hidden discard identities
/// by log index, or None when this attempt found no consistent world.
type Choices = (Vec<u8>, Vec<(usize, u8)>);

fn search(flow: &Flow, rng: &mut Rng, budget: i64) -> Option<Choices> {
    let mut pending_draws = vec![0; flow.num_epochs];
    let mut pending_returns = vec![0; flow.num_epochs];
    for op in &flow.ops {
        match *op {
            Op::DrawHidden(epoch) => pending_draws[epoch] += 1,
            Op::DiscardHidden(_, epoch) if epoch + 1 < flow.num_epochs => {
                pending_returns[epoch + 1] += 1
            }
            _ => {}
        }
    }
    let mut s = Search {
        flow,
        rng,
        pile: [2; NUM_ISLANDS],
        hand: [0; NUM_ISLANDS],
        discards: [0; NUM_ISLANDS],
        lhs: flow.observed.clone(),
        rhs: flow.known_pile.clone(),
        pending_draws,
        pending_returns,
        draw_choices: Vec::new(),
        discard_choices: Vec::new(),
        budget,
        undo: Vec::with_capacity(flow.ops.len() * 2),
    };
    if !(0..flow.num_epochs).all(|e| s.balanced(e)) {
        return None;
    }
    if s.run(0) {
        Some((s.draw_choices, s.discard_choices))
    } else {
        None
    }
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

/// `resample_from_infostate`: a world drawn from those consistent with
/// `viewer`'s observations of the logged game. `flow` is `compile(entries,
/// viewer)`, which depends only on the log, so callers compile it once.
pub fn resample(
    entries: &[Entry],
    flow: &Flow,
    viewer: usize,
    rng: &mut Rng,
    history: &mut Vec<i64>,
) -> Result<State, String> {
    for attempt in 0..=MAX_ATTEMPTS {
        let budget = if attempt < MAX_ATTEMPTS {
            SEARCH_BUDGET
        } else {
            FALLBACK_BUDGET
        };
        let Some(choices) = search(flow, rng, budget) else {
            continue;
        };
        if let Some(state) = apply(entries, viewer, &choices, history) {
            return Ok(state);
        }
    }
    Err(format!(
        "no world consistent with the log found in {MAX_ATTEMPTS} attempts \
         and a search of {FALLBACK_BUDGET} steps"
    ))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::engine::replay;

    /// Game 619 of `nn-v1-20k-selfplay.jsonl` (seed 126) after 44 actions,
    /// seen by player 1. Player 0's open plays force its first seven hidden
    /// draws to be both 10s and one each of 1, 3, 6, 9 and 11. Without
    /// `covers_spends`, 44% of searches here ran out of budget, so over
    /// millions of resamples twenty failures in a row did happen.
    #[test]
    fn forced_hidden_draws_do_not_exhaust_the_budget() {
        let history = [
            1, 10, 9, 8, 2, 7, 0, 1, 0, 135, 11, 137, 4, 135, 10, 137, 3, 5, 135, 3, 13, 135, 9,
            42, 135, 6, 21, 137, 4, 51, 26, 10, 137, 5, 25, 135, 11, 19, 50, 12, 135, 7, 47, 6,
        ];
        let (_, entries) = replay(&history).unwrap();
        let flow = compile(&entries, 1);
        let mut rng = Rng::new(1);
        let mut scratch = Vec::new();
        for _ in 0..500 {
            let choices = search(&flow, &mut rng, SEARCH_BUDGET).expect("search ran out of budget");
            assert!(apply(&entries, 1, &choices, &mut scratch).is_some());
        }
    }
}
