//! How far a search may land from the board net's score, read off the net's own hidden
//! layers: a small head trained on the 10% and 90% ends of search score minus net score.

use once_cell::sync::Lazy;
use std::cell::Cell;

/// Units of the net's two hidden layers.
pub const ACTS: usize = 64;
const INPUTS: usize = ACTS + 3;
const HIDDEN: usize = 16;
const LEVELS: usize = 16;

/// Two levels of `scale`, low nibble for the room below the score, high nibble above it.
/// This one is the usual room on both sides.
pub const USUAL: u8 = 0x77;

struct Head {
    w1: [[f32; HIDDEN]; INPUTS],
    b1: [f32; HIDDEN],
    w2: [[f32; 2]; HIDDEN],
    b2: [f32; 2],
}

static HEAD: Lazy<Head> = Lazy::new(|| {
    let mut v = include_bytes!("doubt.bin")
        .as_chunks::<4>()
        .0
        .iter()
        .map(|&b| f32::from_le_bytes(b));
    let mut next = || v.next().expect("doubt.bin is short");
    Head {
        w1: std::array::from_fn(|_| std::array::from_fn(|_| next())),
        b1: std::array::from_fn(|_| next()),
        w2: std::array::from_fn(|_| std::array::from_fn(|_| next())),
        b2: std::array::from_fn(|_| next()),
    }
});

thread_local! {
    /// What the last evaluation on this thread said.
    static LAST: Cell<u8> = const { Cell::new(USUAL) };
}

/// Factors of the levels in 1/1024: 0.15 apart on a log scale, level 7 the usual room.
static SCALE: Lazy<[i32; LEVELS]> = Lazy::new(|| {
    std::array::from_fn(|i| (1024.0 * ((i as f64 - 7.0) * 0.15).exp()).round() as i32)
});

/// The usual room times this over 1024, below and above the score.
#[inline]
pub fn scale(d: u8) -> (i32, i32) {
    let s = &*SCALE;
    (s[usize::from(d & 15)], s[usize::from(d >> 4)])
}

#[inline]
pub fn reset() {
    LAST.set(USUAL);
}

#[inline]
pub fn last() -> u8 {
    LAST.get()
}

/// Notes the doubt about score `v` of a position with `men` on the board.
pub fn note(acts: &[i16; ACTS], v: i32, men: i32) {
    let h = &*HEAD;
    let mut x = [0f32; INPUTS];
    for (o, &a) in x.iter_mut().zip(acts) {
        *o = f32::from(a) / 127.0;
    }
    let s = (v as f32 / 500.0).clamp(-4.0, 4.0);
    (x[ACTS], x[ACTS + 1], x[ACTS + 2]) = (s, s.abs(), men as f32 / 20.0);
    let mut a = h.b1;
    for (row, &x) in h.w1.iter().zip(&x) {
        for (a, &w) in a.iter_mut().zip(row) {
            *a += w * x;
        }
    }
    let mut out = h.b2;
    for (row, &a) in h.w2.iter().zip(&a) {
        let a = a.max(0.0);
        out[0] += row[0] * a;
        out[1] += row[1] * a;
    }
    let level = |z: f32| (z / 0.15 + 7.5).clamp(0.0, 15.0) as u8;
    LAST.set(level(out[0]) | level(out[1]) << 4);
}
