//! Learned leaf value (`leaf="nn"`): an encoding of the full state from the
//! view of the player to move and a plain f32 forward pass of a small MLP
//! (ReLU hidden layers, one output logit) trained by `lab/nn_train.py`.
//!
//! Every input is a small integer over a power of two, so the encoding is
//! exact in float16, which `lab/nn_data.py` stores.

use crate::engine::{State, MAJORITY, NONE, NUM_BRIDGES, NUM_ISLANDS};

/// Bridge owners (mine, theirs, none) per slot, per-island bridge counts and
/// control (mine, theirs), hands by island (mine, theirs), the face-up row by
/// island, pile and discard sizes, hand sizes, bridges placed, the scoring
/// round (one-hot 0..3), scores, the turn phase and the seat.
pub const NUM_INPUTS: usize =
    3 * NUM_BRIDGES + 6 * NUM_ISLANDS + NUM_ISLANDS + 2 + 2 + 2 + 4 + 2 + 5 + 1;

/// Widest layer the forward pass handles without allocating.
pub const MAX_WIDTH: usize = 256;

pub fn encode(s: &State) -> [f32; NUM_INPUTS] {
    let me = s.to_move as usize;
    let them = 1 - me;
    let mut x = [0.0f32; NUM_INPUTS];
    let mut k = 0;
    for pos in 0..NUM_BRIDGES {
        let owner = s.bridges[pos];
        let slot = if owner == me as i8 {
            0
        } else if owner == them as i8 {
            1
        } else {
            2
        };
        x[k + slot] = 1.0;
        k += 3;
    }
    for p in [me, them] {
        for island in 0..NUM_ISLANDS {
            x[k] = s.island_count[p][island] as f32 / 4.0;
            x[k + NUM_ISLANDS] = (s.island_count[p][island] >= MAJORITY[island]) as u8 as f32;
            x[k + 2 * NUM_ISLANDS] = s.hands[p][island] as f32 / 2.0;
            k += 1;
        }
        k += 2 * NUM_ISLANDS;
    }
    for &card in &s.face_up {
        if card != NONE {
            x[k + card as usize] += 0.5;
        }
    }
    k += NUM_ISLANDS;
    let discards: u32 = (0..NUM_ISLANDS)
        .map(|i| (s.discard[i] + s.hidden_discards[0][i] + s.hidden_discards[1][i]) as u32)
        .sum();
    x[k] = s.pile_len as f32 / 32.0;
    x[k + 1] = discards as f32 / 32.0;
    x[k + 2] = s.hand_len[me] as f32 / 8.0;
    x[k + 3] = s.hand_len[them] as f32 / 8.0;
    x[k + 4] = s.total_bridges[me] as f32 / 32.0;
    x[k + 5] = s.total_bridges[them] as f32 / 32.0;
    k += 6;
    x[k + s.scoring_count.min(3) as usize] = 1.0;
    k += 4;
    x[k] = s.scores[me] as f32 / 8.0;
    x[k + 1] = s.scores[them] as f32 / 8.0;
    k += 2;
    x[k] = s.played_card_this_turn as u8 as f32;
    x[k + 1] = s.discarded_this_turn as u8 as f32;
    x[k + 2] = s.previous_turn_was_skip as u8 as f32;
    x[k + 3] = (s.final_turns_remaining == 1) as u8 as f32;
    x[k + 4] = (s.final_turns_remaining == 2) as u8 as f32;
    k += 5;
    x[k] = (me == 0) as u8 as f32;
    k += 1;
    debug_assert_eq!(k, NUM_INPUTS);
    x
}

#[derive(Clone)]
struct Layer {
    inputs: usize,
    outputs: usize,
    /// Input-major (`inputs` rows of `outputs`), so zero inputs are skipped.
    w: Vec<f32>,
    b: Vec<f32>,
}

pub type Net = Mlp<NUM_INPUTS>;

#[derive(Clone)]
pub struct Mlp<const N: usize> {
    layers: Vec<Layer>,
}

impl<const N: usize> Mlp<N> {
    /// `sizes` are the layer widths from the input to the single output;
    /// `flat` holds each layer's weight in PyTorch's (out, in) row-major
    /// order followed by its bias.
    pub fn new(sizes: &[usize], flat: &[f32]) -> Result<Self, String> {
        if sizes.len() < 2 || sizes[0] != N || sizes[sizes.len() - 1] != 1 {
            return Err(format!(
                "nn sizes must run from {N} inputs to 1 output, got {sizes:?}"
            ));
        }
        if sizes.iter().any(|&n| n == 0 || n > MAX_WIDTH) {
            return Err(format!(
                "nn layer widths must be 1..={MAX_WIDTH}, got {sizes:?}"
            ));
        }
        let need: usize = sizes.windows(2).map(|w| w[0] * w[1] + w[1]).sum();
        if flat.len() != need {
            return Err(format!(
                "nn sizes {sizes:?} need {need} weights, got {}",
                flat.len()
            ));
        }
        let mut layers = Vec::with_capacity(sizes.len() - 1);
        let mut at = 0;
        for pair in sizes.windows(2) {
            let (inputs, outputs) = (pair[0], pair[1]);
            let mut w = vec![0.0f32; inputs * outputs];
            for o in 0..outputs {
                for i in 0..inputs {
                    w[i * outputs + o] = flat[at + o * inputs + i];
                }
            }
            at += inputs * outputs;
            let b = flat[at..at + outputs].to_vec();
            at += outputs;
            layers.push(Layer {
                inputs,
                outputs,
                w,
                b,
            });
        }
        Ok(Self { layers })
    }

    /// The output logit for `x`.
    pub fn forward(&self, x: &[f32; N]) -> f32 {
        let mut a = [0.0f32; MAX_WIDTH];
        let mut b = [0.0f32; MAX_WIDTH];
        a[..N].copy_from_slice(x);
        let last = self.layers.len() - 1;
        for (n, layer) in self.layers.iter().enumerate() {
            let out = &mut b[..layer.outputs];
            out.copy_from_slice(&layer.b);
            for i in 0..layer.inputs {
                let xi = a[i];
                if xi == 0.0 {
                    continue;
                }
                let row = &layer.w[i * layer.outputs..(i + 1) * layer.outputs];
                for (o, &w) in out.iter_mut().zip(row) {
                    *o += xi * w;
                }
            }
            if n != last {
                for o in out.iter_mut() {
                    *o = o.max(0.0);
                }
            }
            std::mem::swap(&mut a, &mut b);
        }
        a[0]
    }
}

impl Net {
    /// Log-odds that the player to move in `s` wins.
    #[inline]
    pub fn logit(&self, s: &State) -> f32 {
        self.forward(&encode(s))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A two-unit hidden layer checked by hand; only inputs 0..3 are nonzero.
    #[test]
    fn forward_matches_hand_computation() {
        let sizes = [NUM_INPUTS, 2, 1];
        let mut flat = Vec::new();
        // Layer 1 weight (2, NUM_INPUTS): row 0 reads inputs 0 and 1, row 1
        // reads input 2.
        let mut row0 = vec![0.0f32; NUM_INPUTS];
        row0[0] = 1.0;
        row0[1] = -2.0;
        let mut row1 = vec![0.0f32; NUM_INPUTS];
        row1[2] = 0.5;
        flat.extend(&row0);
        flat.extend(&row1);
        flat.extend([0.25f32, -1.0]); // bias 1
        flat.extend([2.0f32, -3.0]); // layer 2 weight (1, 2)
        flat.push(0.1); // bias 2
        let net = Net::new(&sizes, &flat).unwrap();
        let mut x = [0.0f32; NUM_INPUTS];
        x[0] = 1.0;
        x[1] = 0.25;
        x[2] = 4.0;
        // h0 = relu(1 - 0.5 + 0.25) = 0.75; h1 = relu(2 - 1) = 1.
        let want = 2.0 * 0.75 - 3.0 * 1.0 + 0.1;
        assert!((net.forward(&x) - want).abs() < 1e-6);
        // A negative pre-activation is clipped: h0 = relu(-2 + 0.25) = 0.
        x[0] = 0.0;
        x[1] = 1.0;
        let want = -3.0 * 1.0 + 0.1;
        assert!((net.forward(&x) - want).abs() < 1e-6);
    }

    #[test]
    fn rejects_wrong_shapes() {
        assert!(Net::new(&[NUM_INPUTS, 1], &[0.0; 3]).is_err());
        assert!(Net::new(&[5, 1], &[0.0; 6]).is_err());
        assert!(Net::new(&[NUM_INPUTS, 2], &[0.0; 2 * NUM_INPUTS + 2]).is_err());
        assert!(Net::new(&[NUM_INPUTS, 1], &vec![0.0; NUM_INPUTS + 1]).is_ok());
    }

    /// The encoding is the mover's view: swapping the mover swaps the
    /// mine/theirs blocks and leaves the shared inputs alone.
    #[test]
    fn encoding_is_from_the_movers_view() {
        let mut s = State::new_initial();
        s.pending_len = 0;
        s.hands[0][3] = 2;
        s.hand_len[0] = 2;
        s.scores = [1.0, 0.0];
        s.face_up = [4, 4, NONE];
        let x0 = encode(&s);
        s.to_move = 1;
        let x1 = encode(&s);
        let hands = 3 * NUM_BRIDGES + 2 * NUM_ISLANDS;
        assert_eq!(x0[hands + 3], 1.0);
        let their_hands = hands + 3 * NUM_ISLANDS;
        assert_eq!(x1[their_hands + 3], 1.0);
        let faceup = 3 * NUM_BRIDGES + 6 * NUM_ISLANDS;
        assert_eq!(x0[faceup + 4], 1.0);
        assert_eq!(x1[faceup + 4], 1.0);
        assert_eq!(x0[NUM_INPUTS - 1], 1.0);
        assert_eq!(x1[NUM_INPUTS - 1], 0.0);
    }
}
