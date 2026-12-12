//! Leaf evaluators: `meeple/games/kahuna/heuristic.py`'s `evaluate` and
//! `lab/value.py`'s fitted logit. Sums run in the Python order so the
//! results agree to the last bit wherever libm does.

use crate::engine::{State, MAJORITY, NONE, NUM_ISLANDS};

const TERMINAL: f64 = 1000.0;
const SCORE: f64 = 10.0;
const CONTROL: f64 = 3.0;
const THREAT: f64 = 1.0;
const BRIDGE: f64 = 0.3;
const CARD: f64 = 0.1;

pub const NUM_FEATURES: usize = 48;

pub fn evaluate(s: &State, player: usize) -> f64 {
    if s.is_terminal() {
        // Not the net points: they are zero for a tiebreak win.
        let w = s.winner();
        return if w == NONE {
            0.0
        } else if w as usize == player {
            TERMINAL
        } else {
            -TERMINAL
        };
    }
    let opponent = 1 - player;
    let mut value = SCORE * (s.scores[player] - s.scores[opponent]);
    for island in 0..NUM_ISLANDS {
        let majority = MAJORITY[island];
        for (who, sign) in [(player, 1.0), (opponent, -1.0)] {
            let count = s.bridge_count(who, island);
            if count >= majority {
                value += sign * CONTROL;
            } else if count == majority - 1 {
                value += sign * THREAT;
            }
        }
    }
    value += BRIDGE * (s.total_bridges[player] as f64 - s.total_bridges[opponent] as f64);
    value += CARD * (s.hand_len[player] as f64 - s.hand_len[opponent] as f64);
    value
}

pub fn features(s: &State) -> [f64; NUM_FEATURES] {
    let mut ctrl = [0i32; NUM_ISLANDS];
    let mut thr = [0i32; NUM_ISLANDS];
    for island in 0..NUM_ISLANDS {
        let m = MAJORITY[island];
        let (c0, c1) = (s.bridge_count(0, island), s.bridge_count(1, island));
        ctrl[island] = (c0 >= m) as i32 - (c1 >= m) as i32;
        thr[island] = (c0 == m - 1) as i32 - (c1 == m - 1) as i32;
    }
    let cd: i32 = ctrl.iter().sum();
    let td: i32 = thr.iter().sum();
    let sgn = (cd > 0) as i32 - (cd < 0) as i32;
    let pile = s.pile_len as f64 / 24.0;
    let mover: i32 = if s.to_move == 0 { 1 } else { -1 };
    let stage = s.scoring_count.min(2) as usize;
    let (cdf, tdf, sgnf) = (cd as f64, td as f64, sgn as f64);
    let mut f = [0.0f64; NUM_FEATURES];
    f[0] = s.scores[0] - s.scores[1];
    f[1] = cdf;
    f[2] = tdf;
    f[3] = sgnf;
    f[4] = mover as f64;
    for k in 0..3 {
        let on = if k == stage { 1.0 } else { 0.0 };
        let base = 5 + 5 * k;
        f[base] = on * cdf;
        f[base + 1] = on * sgnf;
        f[base + 2] = on * tdf;
        f[base + 3] = on * cdf * pile;
        f[base + 4] = on * sgnf * pile;
    }
    f[20] = s.total_bridges[0] as f64 - s.total_bridges[1] as f64;
    f[21] = s.hand_len[0] as f64 - s.hand_len[1] as f64;
    f[22] = (mover * td) as f64;
    f[23] = (mover * sgn) as f64;
    for island in 0..NUM_ISLANDS {
        f[24 + island] = ctrl[island] as f64;
        f[36 + island] = thr[island] as f64;
    }
    f
}

/// Log-odds that player 0 wins (`value.logit`).
pub fn logit(s: &State, coef: &[f64; NUM_FEATURES], intercept: f64) -> f64 {
    let f = features(s);
    let mut total = 0.0;
    for k in 0..NUM_FEATURES {
        total += coef[k] * f[k];
    }
    intercept + total
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn terminal_value_follows_the_tiebreak_winner() {
        let mut s = State::new_initial();
        s.scores = [2.0, 2.0];
        s.scoring_count = 3;
        s.final_turns_remaining = 0;
        assert_eq!(evaluate(&s, 0), 0.0); // no tiebreak either: a draw
        s.final_round_winner = 1;
        assert!(evaluate(&s, 1) > 0.0 && evaluate(&s, 0) < 0.0);
    }
}
