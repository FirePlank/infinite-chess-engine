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
    /// How the net saw that position: see `keys`.
    static KEYS: Cell<(u16, u16, u16)> = const { Cell::new((0, 0, 0)) };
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
    KEYS.set((0, 0, 0));
}

#[inline]
pub fn last() -> u8 {
    LAST.get()
}

/// 14 bits each from the last hidden layer: which units are above their bar in either of two
/// rows; 10 bits from the three strongest. All 0 when the net was not asked.
#[inline]
pub fn keys() -> (u16, u16, u16) {
    KEYS.get()
}

const BARS: [[i16; 32]; 2] = [
    [25, 70, 25, 115, 55, 55, 55, 115, 115, 70, 70, 55, 55, 55, 10, 90, 55, 10, 55, 90, 90, 70, 70, 40, 90, 55, 70, 25, 55, 10, 70, 70],
    [10, 90, 40, 90, 90, 70, 10, 25, 40, 90, 25, 90, 70, 25, 90, 70, 70, 90, 70, 70, 10, 55, 40, 115, 115, 70, 115, 70, 90, 55, 55, 10],
];

fn note_keys(acts: &[i16; ACTS]) {
    const MIX: u64 = 0x9E37_79B9_7F4A_7C15;
    let u: &[i16; 32] = acts[32..].try_into().unwrap();
    let bits = |b: &[i16; 32]| u.iter().zip(b).enumerate().fold(0u32, |k, (i, (&a, &t))| k | u32::from(a > t) << i);
    let mut top = 0u64;
    let mut left = *u;
    for _ in 0..3 {
        let m = left.iter().copied().max().unwrap_or(0);
        let i = left.iter().position(|&a| a == m).unwrap_or(0);
        left[i] = -1;
        top |= 1 << i;
    }
    let h = |k: u64, n: u32| ((k.wrapping_add(1)).wrapping_mul(MIX) >> (64 - n)) as u16;
    KEYS.set((h(u64::from(bits(&BARS[0])), 14).max(1), h(u64::from(bits(&BARS[1])), 14).max(1), h(top, 10).max(1)));
}

/// Notes the doubt about score `v` of a position with `men` on the board.
pub fn note(acts: &[i16; ACTS], v: i32, men: i32) {
    note_keys(acts);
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
