//! Port of `meeple/games/kahuna/engine.py` and `graph.py`. Hands, the pile
//! and the discards are per-island counts: the Python engine only ever asks
//! a hand for membership, counts and its length, so card order never matters.

pub const NUM_ISLANDS: usize = 12;
pub const NUM_BRIDGES: usize = 27;
pub const BRIDGE_SUPPLY: u8 = 25;
pub const HAND_LIMIT: u8 = 5;

pub const PLACE_A_BASE: u16 = 0;
pub const PLACE_B_BASE: u16 = NUM_BRIDGES as u16;
pub const REMOVE_AA_BASE: u16 = 2 * NUM_BRIDGES as u16;
pub const REMOVE_BB_BASE: u16 = 3 * NUM_BRIDGES as u16;
pub const REMOVE_AB_BASE: u16 = 4 * NUM_BRIDGES as u16;
pub const DRAW_BLIND: u16 = 5 * NUM_BRIDGES as u16;
pub const FACEUP_BASE: u16 = DRAW_BLIND + 1;
pub const SKIP: u16 = FACEUP_BASE + 3;
pub const DISCARD_BASE: u16 = SKIP + 1;
pub const NUM_ACTIONS: usize = DISCARD_BASE as usize + NUM_ISLANDS;

pub const NONE: i8 = -1;

/// Islands in sorted order: ALOA BARI COCO DUDA ELAI FAAA GOLA HUNA IFFI JOJO KAHU LALE.
pub const BRIDGES: [(usize, usize); NUM_BRIDGES] = [
    (0, 1),
    (0, 3),
    (0, 7),
    (1, 2),
    (1, 3),
    (1, 4),
    (1, 5),
    (2, 5),
    (2, 6),
    (2, 10),
    (3, 4),
    (3, 7),
    (4, 5),
    (4, 7),
    (4, 8),
    (4, 9),
    (5, 6),
    (5, 9),
    (6, 9),
    (6, 10),
    (7, 8),
    (7, 11),
    (8, 9),
    (8, 10),
    (8, 11),
    (9, 10),
    (10, 11),
];

const fn degrees() -> [u8; NUM_ISLANDS] {
    let mut d = [0u8; NUM_ISLANDS];
    let mut i = 0;
    while i < NUM_BRIDGES {
        d[BRIDGES[i].0] += 1;
        d[BRIDGES[i].1] += 1;
        i += 1;
    }
    d
}

const fn majorities() -> [u8; NUM_ISLANDS] {
    let d = degrees();
    let mut m = [0u8; NUM_ISLANDS];
    let mut i = 0;
    while i < NUM_ISLANDS {
        m[i] = d[i] / 2 + 1;
        i += 1;
    }
    m
}

/// Strict majority of each island's bridge lines (`graph.MAJORITY`).
pub const MAJORITY: [u8; NUM_ISLANDS] = majorities();

/// Pending chance destinations: hand0, hand1, faceup0..2.
pub const DEST_HAND0: u8 = 0;
pub const DEST_FACEUP0: u8 = 2;

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum Reason {
    Setup = 0,
    Turn = 1,
    Reshuffle = 2,
}

#[derive(Clone)]
pub struct State {
    pub bridges: [i8; NUM_BRIDGES],
    /// Bridges per player touching each island, kept in step with `bridges`.
    pub island_count: [[u8; NUM_ISLANDS]; 2],
    pub total_bridges: [u8; 2],
    pub hands: [[u8; NUM_ISLANDS]; 2],
    pub hand_len: [u8; 2],
    pub face_up: [i8; 3],
    pub pile: [u8; NUM_ISLANDS],
    pub pile_len: u8,
    pub discard: [u8; NUM_ISLANDS],
    pub hidden_discards: [[u8; NUM_ISLANDS]; 2],
    pub to_move: u8,
    pub pending: [u8; 9],
    pub pending_len: u8,
    pub pending_reason: Reason,
    pub scores: [f64; 2],
    pub scoring_count: u8,
    pub previous_turn_was_skip: bool,
    pub final_turns_remaining: i8,
    pub premature_winner: i8,
    pub final_round_winner: i8,
    pub played_card_this_turn: bool,
    pub discarded_this_turn: bool,
    pub faceup_takes: [[u8; NUM_ISLANDS]; 2],
}

/// Up to `NUM_ACTIONS` legal actions without a heap allocation.
pub struct Actions {
    pub items: [u8; NUM_ACTIONS],
    pub len: usize,
}

impl Actions {
    #[inline]
    fn new() -> Self {
        Actions {
            items: [0; NUM_ACTIONS],
            len: 0,
        }
    }
    #[inline]
    fn push(&mut self, a: u16) {
        self.items[self.len] = a as u8;
        self.len += 1;
    }
    #[inline]
    pub fn as_slice(&self) -> &[u8] {
        &self.items[..self.len]
    }
}

impl State {
    pub fn new_initial() -> State {
        State {
            bridges: [NONE; NUM_BRIDGES],
            island_count: [[0; NUM_ISLANDS]; 2],
            total_bridges: [0; 2],
            hands: [[0; NUM_ISLANDS]; 2],
            hand_len: [0; 2],
            face_up: [NONE; 3],
            pile: [2; NUM_ISLANDS],
            pile_len: 24,
            discard: [0; NUM_ISLANDS],
            hidden_discards: [[0; NUM_ISLANDS]; 2],
            to_move: 0,
            // hand0 x3, hand1 x3, faceup0..2
            pending: [0, 0, 0, 1, 1, 1, 2, 3, 4],
            pending_len: 9,
            pending_reason: Reason::Setup,
            scores: [0.0; 2],
            scoring_count: 0,
            previous_turn_was_skip: false,
            final_turns_remaining: NONE,
            premature_winner: NONE,
            final_round_winner: NONE,
            played_card_this_turn: false,
            discarded_this_turn: false,
            faceup_takes: [[0; NUM_ISLANDS]; 2],
        }
    }

    // --- derived board queries ---------------------------------------------

    #[inline]
    pub fn bridge_count(&self, player: usize, island: usize) -> u8 {
        self.island_count[player][island]
    }

    #[inline]
    pub fn controller(&self, island: usize) -> i8 {
        for player in 0..2 {
            if self.island_count[player][island] >= MAJORITY[island] {
                return player as i8;
            }
        }
        NONE
    }

    pub fn controlled_islands(&self, player: usize) -> u32 {
        (0..NUM_ISLANDS)
            .filter(|&i| self.controller(i) == player as i8)
            .count() as u32
    }

    #[inline]
    fn pile_and_faceup_empty(&self) -> bool {
        self.pile_len == 0 && self.face_up.iter().all(|&c| c == NONE)
    }

    #[inline]
    pub fn is_pending(&self) -> bool {
        self.pending_len > 0
    }

    #[inline]
    pub fn is_terminal(&self) -> bool {
        if self.premature_winner != NONE {
            return true;
        }
        self.scoring_count == 3 && self.final_turns_remaining == 0
    }

    /// Player 0's net score at a terminal state (`returns()[0]`).
    pub fn returns0(&self) -> f64 {
        if self.premature_winner != NONE {
            return if self.premature_winner == 0 {
                1.0
            } else {
                -1.0
            };
        }
        self.scores[0] - self.scores[1]
    }

    /// RULES.md's tiebreak; NONE for a draw. Only meaningful when terminal.
    pub fn winner(&self) -> i8 {
        if self.premature_winner != NONE {
            return self.premature_winner;
        }
        if self.scores[0] != self.scores[1] {
            return if self.scores[0] > self.scores[1] {
                0
            } else {
                1
            };
        }
        if self.final_round_winner != NONE {
            return self.final_round_winner;
        }
        let (b0, b1) = (self.total_bridges[0], self.total_bridges[1]);
        if b0 != b1 {
            return if b0 > b1 { 0 } else { 1 };
        }
        NONE
    }

    fn set_bridge(&mut self, pos: usize, owner: i8) {
        let old = self.bridges[pos];
        if old == owner {
            return;
        }
        let (a, b) = BRIDGES[pos];
        if old != NONE {
            let p = old as usize;
            self.island_count[p][a] -= 1;
            self.island_count[p][b] -= 1;
            self.total_bridges[p] -= 1;
        }
        if owner != NONE {
            let p = owner as usize;
            self.island_count[p][a] += 1;
            self.island_count[p][b] += 1;
            self.total_bridges[p] += 1;
        }
        self.bridges[pos] = owner;
    }

    // --- legal actions -------------------------------------------------------

    /// Same actions in the same order as `KahunaState._legal_actions`. The
    /// caller must not call it on a terminal or chance-pending state.
    pub fn legal_actions(&self) -> Actions {
        let mut out = Actions::new();
        let player = self.to_move as usize;
        let opponent = 1 - player;
        let hand = &self.hands[player];

        if self.discarded_this_turn {
            for i in 0..NUM_ISLANDS {
                if hand[i] > 0 {
                    out.push(DISCARD_BASE + i as u16);
                }
            }
            if self.pile_len > 0 {
                out.push(DRAW_BLIND);
            }
            for j in 0..3 {
                if self.face_up[j] != NONE {
                    out.push(FACEUP_BASE + j as u16);
                }
            }
            return out;
        }

        if self.total_bridges[player] < BRIDGE_SUPPLY {
            for (pos, &(a, b)) in BRIDGES.iter().enumerate() {
                if self.bridges[pos] != NONE {
                    continue;
                }
                if hand[a] > 0 {
                    out.push(PLACE_A_BASE + pos as u16);
                }
                if hand[b] > 0 {
                    out.push(PLACE_B_BASE + pos as u16);
                }
            }
        }

        for (pos, &(a, b)) in BRIDGES.iter().enumerate() {
            if self.bridges[pos] != opponent as i8 {
                continue;
            }
            let (ca, cb) = (hand[a], hand[b]);
            if ca >= 2 {
                out.push(REMOVE_AA_BASE + pos as u16);
            }
            if cb >= 2 {
                out.push(REMOVE_BB_BASE + pos as u16);
            }
            if ca > 0 && cb > 0 {
                out.push(REMOVE_AB_BASE + pos as u16);
            }
        }

        if self.hand_len[player] >= HAND_LIMIT {
            if !self.pile_and_faceup_empty() {
                for i in 0..NUM_ISLANDS {
                    if hand[i] > 0 {
                        out.push(DISCARD_BASE + i as u16);
                    }
                }
            }
        } else {
            if self.pile_len > 0 {
                out.push(DRAW_BLIND);
            }
            for j in 0..3 {
                if self.face_up[j] != NONE {
                    out.push(FACEUP_BASE + j as u16);
                }
            }
        }

        if !self.previous_turn_was_skip || self.pile_and_faceup_empty() {
            out.push(SKIP);
        }
        out
    }

    /// `apply_action` with the Python engine's legality checks.
    pub fn apply_checked(&mut self, action: i64) -> Result<(), String> {
        if self.is_pending() {
            if !(0..NUM_ISLANDS as i64).contains(&action) || self.pile[action as usize] == 0 {
                return Err(format!("illegal chance action {action}"));
            }
            self.apply_chance(action as usize);
            return Ok(());
        }
        if self.is_terminal() || !(0..NUM_ACTIONS as i64).contains(&action) {
            return Err(format!("illegal action {action}"));
        }
        let legal = self.legal_actions();
        if !legal.as_slice().contains(&(action as u8)) {
            return Err(format!(
                "illegal action {action}; legal: {:?}",
                legal.as_slice()
            ));
        }
        self.apply_player(action as u16);
        Ok(())
    }

    /// A legal player action (unchecked).
    pub fn apply_player(&mut self, action: u16) {
        if action < PLACE_B_BASE {
            self.apply_place((action - PLACE_A_BASE) as usize, 0);
        } else if action < REMOVE_AA_BASE {
            self.apply_place((action - PLACE_B_BASE) as usize, 1);
        } else if action < REMOVE_BB_BASE {
            let pos = (action - REMOVE_AA_BASE) as usize;
            let (a, _) = BRIDGES[pos];
            self.apply_remove(pos, a, a);
        } else if action < REMOVE_AB_BASE {
            let pos = (action - REMOVE_BB_BASE) as usize;
            let (_, b) = BRIDGES[pos];
            self.apply_remove(pos, b, b);
        } else if action < DRAW_BLIND {
            let pos = (action - REMOVE_AB_BASE) as usize;
            let (a, b) = BRIDGES[pos];
            self.apply_remove(pos, a, b);
        } else if action == DRAW_BLIND {
            self.pending[0] = DEST_HAND0 + self.to_move;
            self.pending_len = 1;
            self.pending_reason = Reason::Turn;
        } else if action < SKIP {
            self.apply_take_faceup((action - FACEUP_BASE) as usize);
        } else if action == SKIP {
            self.finish_turn(true, false);
        } else {
            self.apply_discard_facedown((action - DISCARD_BASE) as usize);
        }
    }

    // --- mutation helpers ----------------------------------------------------

    fn apply_place(&mut self, pos: usize, endpoint: u8) {
        let player = self.to_move as usize;
        let (a, b) = BRIDGES[pos];
        let card = if endpoint == 0 { a } else { b };
        // Rule 2 fires only on a *new* majority, judged before the placement.
        let before = [self.controller(a), self.controller(b)];
        self.hands[player][card] -= 1;
        self.hand_len[player] -= 1;
        self.set_bridge(pos, player as i8);
        self.discard[card] += 1;
        self.played_card_this_turn = true;
        for (k, &island) in [a, b].iter().enumerate() {
            if before[k] != player as i8 {
                self.resolve_new_control(island, player);
            }
        }
        self.check_premature_end();
    }

    fn apply_remove(&mut self, pos: usize, c1: usize, c2: usize) {
        let player = self.to_move as usize;
        self.hands[player][c1] -= 1;
        self.hands[player][c2] -= 1;
        self.hand_len[player] -= 2;
        self.set_bridge(pos, NONE);
        self.discard[c1] += 1;
        self.discard[c2] += 1;
        self.played_card_this_turn = true;
        self.check_premature_end();
    }

    fn resolve_new_control(&mut self, island: usize, player: usize) {
        if self.island_count[player][island] < MAJORITY[island] {
            return;
        }
        let opponent = (1 - player) as i8;
        for pos in 0..NUM_BRIDGES {
            let (a, b) = BRIDGES[pos];
            if (a == island || b == island) && self.bridges[pos] == opponent {
                self.set_bridge(pos, NONE);
            }
        }
    }

    fn check_premature_end(&mut self) {
        if self.scoring_count < 1 {
            return;
        }
        let z0 = self.total_bridges[0] == 0;
        let z1 = self.total_bridges[1] == 0;
        if z0 != z1 {
            self.premature_winner = if z0 { 1 } else { 0 };
        }
    }

    fn apply_take_faceup(&mut self, slot: usize) {
        let player = self.to_move as usize;
        let card = self.face_up[slot] as usize;
        self.hands[player][card] += 1;
        self.hand_len[player] += 1;
        self.face_up[slot] = NONE;
        self.faceup_takes[player][card] += 1;
        if self.pile_len > 0 {
            self.pending[0] = DEST_FACEUP0 + slot as u8;
            self.pending_len = 1;
            self.pending_reason = Reason::Turn;
            return;
        }
        self.finish_turn(false, true);
    }

    fn apply_discard_facedown(&mut self, island: usize) {
        let player = self.to_move as usize;
        self.hands[player][island] -= 1;
        self.hand_len[player] -= 1;
        self.hidden_discards[player][island] += 1;
        self.discarded_this_turn = true;
    }

    fn finish_turn(&mut self, was_skip: bool, just_drew: bool) {
        self.previous_turn_was_skip = was_skip;
        let mut just_entered_final_phase = false;
        if just_drew && self.final_turns_remaining == NONE && self.pile_and_faceup_empty() {
            self.trigger_scoring();
            just_entered_final_phase = self.final_turns_remaining != NONE;
        }
        self.check_premature_end();
        if self.is_terminal() {
            return;
        }
        if self.final_turns_remaining != NONE && !just_entered_final_phase {
            self.final_turns_remaining -= 1;
            if self.final_turns_remaining == 0 {
                self.final_scoring();
                return;
            }
        }
        self.to_move = 1 - self.to_move;
        self.played_card_this_turn = false;
        self.discarded_this_turn = false;
    }

    fn trigger_scoring(&mut self) {
        let scoring_count = self.scoring_count + 1;
        if scoring_count == 3 {
            self.scoring_count = 3;
            self.final_turns_remaining = 2;
            return;
        }
        let (p0, p1) = (self.controlled_islands(0), self.controlled_islands(1));
        let points = if scoring_count == 1 { 1.0 } else { 2.0 };
        if p0 > p1 {
            self.scores[0] += points;
        } else if p1 > p0 {
            self.scores[1] += points;
        }
        let mut pile = [0u8; NUM_ISLANDS];
        let mut total = 0u8;
        for i in 0..NUM_ISLANDS {
            pile[i] = self.discard[i] + self.hidden_discards[0][i] + self.hidden_discards[1][i];
            total += pile[i];
        }
        let num_to_deal = total.min(3);
        self.scoring_count = scoring_count;
        self.pile = pile;
        self.pile_len = total;
        self.discard = [0; NUM_ISLANDS];
        self.hidden_discards = [[0; NUM_ISLANDS]; 2];
        self.face_up = [NONE; 3];
        self.faceup_takes = [[0; NUM_ISLANDS]; 2];
        for j in 0..num_to_deal {
            self.pending[j as usize] = DEST_FACEUP0 + j;
        }
        self.pending_len = num_to_deal;
        self.pending_reason = Reason::Reshuffle;
        if num_to_deal == 0 {
            self.trigger_scoring();
        }
    }

    fn final_scoring(&mut self) {
        let (p0, p1) = (self.controlled_islands(0), self.controlled_islands(1));
        if p0 > p1 {
            self.scores[0] += (p0 - p1) as f64;
            self.final_round_winner = 0;
        } else if p1 > p0 {
            self.scores[1] += (p1 - p0) as f64;
            self.final_round_winner = 1;
        } else {
            self.final_round_winner = NONE;
        }
    }

    /// A chance outcome whose island is in the pile (unchecked).
    pub fn apply_chance(&mut self, island: usize) {
        let destination = self.pending[0];
        for k in 1..self.pending_len as usize {
            self.pending[k - 1] = self.pending[k];
        }
        self.pending_len -= 1;
        self.pile[island] -= 1;
        self.pile_len -= 1;
        if destination < DEST_FACEUP0 {
            let player = destination as usize;
            self.hands[player][island] += 1;
            self.hand_len[player] += 1;
        } else {
            self.face_up[(destination - DEST_FACEUP0) as usize] = island as i8;
        }
        if self.pending_len > 0 {
            return;
        }
        if self.pending_reason == Reason::Turn {
            self.finish_turn(false, true);
        }
    }

    /// The island at position `index` of the sorted pile tuple.
    #[inline]
    pub fn pile_card(&self, mut index: usize) -> usize {
        for i in 0..NUM_ISLANDS {
            let n = self.pile[i] as usize;
            if index < n {
                return i;
            }
            index -= n;
        }
        unreachable!("pile index out of range")
    }
}

/// One log entry: `actor` is 0/1 or -1 for chance; `dest` and `reshuffle`
/// describe a chance entry's destination (`_LogNode.destination`).
#[derive(Clone, Copy, Debug)]
pub struct Entry {
    pub actor: i8,
    pub action: u8,
    pub dest: u8,
    pub reshuffle: bool,
}

/// Replays `history` from the initial state with legality checks, returning
/// the final state and the log entries.
pub fn replay(history: &[i64]) -> Result<(State, Vec<Entry>), String> {
    let mut s = State::new_initial();
    let mut entries = Vec::with_capacity(history.len());
    for (i, &a) in history.iter().enumerate() {
        let entry = if s.is_pending() {
            Entry {
                actor: -1,
                action: a as u8,
                dest: s.pending[0],
                reshuffle: s.pending_reason == Reason::Reshuffle,
            }
        } else {
            Entry {
                actor: s.to_move as i8,
                action: a as u8,
                dest: 0,
                reshuffle: false,
            }
        };
        s.apply_checked(a)
            .map_err(|e| format!("history[{i}]: {e}"))?;
        entries.push(entry);
    }
    Ok((s, entries))
}
