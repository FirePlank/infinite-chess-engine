//! Board NNUE blended with the generic evaluator. Every coloured piece is a sparse feature
//! (own/enemy x type x its offset from a view's first royal, log-bucketed per axis), and a
//! pawn is a second one (own/enemy x its distance to promotion x its file offset), summed
//! into one accumulator per view with shared weights; `relations` adds rows for attacked
//! pieces and safe checks. A head reads both views' activations after the Stage-A inputs and
//! gives the side-to-move score. Integer and exact, so `evalnet/train_nnue.py` reproduces
//! every output.
//!
//! Accumulators are kept per thread on a stack indexed by the game's ply and checked by
//! hash: a position applies the board changes `make_move` logged since its nearest cached
//! ancestor (a view whose royal anchor moved is rebuilt instead). Integer sums are exact in
//! any order, so this always equals a rebuild. The relation rows are added to a copy.

use super::doubt::ACTS;
use super::features::{FeatureCollector, TAC_NET_INPUTS, tac_net_schema_hash};
use super::relations;
use super::weights::{EvalNetWeights, pad32};
use crate::board::{Piece, PieceType, PlayerColor};
use crate::evaluation::eval_kind::EvalKind;
use crate::game::GameState;
use once_cell::sync::Lazy;

/// Piece types King (2) through Pawn (21).
pub const NT: usize = 20;
pub const AXIS: usize = 15;
pub const BUCKETS: usize = AXIS * AXIS;
/// Features of a piece's offset from the anchor; the pawn promotion features follow them.
pub const NUM_BOARD: usize = 2 * NT * BUCKETS;
/// Bands of a pawn's distance to promotion: 1 to 6 exact, 7-9, 10 and more.
pub const PROMO_BANDS: usize = 8;
/// Features kept in the incremental accumulators; the relation rows follow them.
pub const NUM_KEPT: usize = NUM_BOARD + 2 * PROMO_BANDS * AXIS;
pub const NUM_SPARSE: usize = NUM_KEPT + relations::NUM_RELATIONS;
pub const ACC: usize = 192;
/// Accumulator units per 1.0 of activation: the head reads them as its integer inputs,
/// whose float value is x / 64 like every Stage-A input.
pub const QA: i16 = 64;
/// The accumulators sum in steps `1 << ACC_SHIFT` times finer than the head reads them in; half a
/// step of the head's is in the net's biases, so that the shift rounds.
const ACC_SHIFT: u32 = 4;
pub const DENSE: usize = TAC_NET_INPUTS;
pub const HEAD_IN: usize = DENSE + 2 * ACC;
/// Coloured pieces on the board, limited to the range the blend scales with.
#[inline]
fn men(game: &GameState) -> i32 {
    i32::from(game.white_piece_count + game.black_piece_count).clamp(8, 40)
}

/// The NNUE's share of the blended score, in percent: 79 on an empty board, 95 on a full one.
#[inline]
pub fn share(game: &GameState) -> i32 {
    75 + men(game) / 2
}

const MAGIC: &[u8; 8] = b"AINNUE01";
/// The same net with only the rows its variant can reach: their count and indices come first.
const MAGIC_ROWS: &[u8; 8] = b"AINNUE03";

/// Exact offsets within 3 squares, then sign x (4-7, 8-15, 16-63, 64+).
#[inline]
pub fn axis_bucket(d: i64) -> usize {
    if (-3..=3).contains(&d) {
        return (d + 3) as usize;
    }
    let a = d.unsigned_abs();
    let band = if a < 8 {
        0
    } else if a < 16 {
        1
    } else if a < 64 {
        2
    } else {
        3
    };
    7 + 2 * band + usize::from(d > 0)
}

/// `axis_bucket` for offsets in -64..64.
static BUCKET_LUT: [u8; 128] = {
    let mut t = [0u8; 128];
    let mut i = 0;
    while i < 128 {
        let d = i as i64 - 64;
        let a = d.unsigned_abs();
        t[i] = if d >= -3 && d <= 3 {
            (d + 3) as u8
        } else {
            let band = if a < 8 {
                0
            } else if a < 16 {
                1
            } else if a < 64 {
                2
            } else {
                3
            };
            7 + 2 * band + (d > 0) as u8
        };
        i += 1;
    }
    t
};

#[inline(always)]
fn bucket_fast(d: i64) -> usize {
    if (-64..64).contains(&d) {
        BUCKET_LUT[(d + 64) as usize] as usize
    } else {
        13 + usize::from(d > 0)
    }
}

/// An all-zero row after the real ones, for the piece that is a view's own anchor.
const ZERO_ROW: u16 = NUM_SPARSE as u16;

/// The feature of piece `p` on (x, y) in one view anchored on that view's royal (ranks
/// flipped for Black); None for pieces the net does not read.
#[inline(always)]
fn feature(white_view: bool, (ax, ay): (i64, i64), x: i64, y: i64, p: Piece) -> Option<u16> {
    let t = p.piece_type() as usize;
    if t.wrapping_sub(2) >= NT || p.color() == PlayerColor::Neutral {
        return None;
    }
    if x == ax && y == ay {
        return Some(ZERO_ROW);
    }
    let own = (p.color() == PlayerColor::White) == white_view;
    let dy = if white_view {
        y.saturating_sub(ay)
    } else {
        ay.saturating_sub(y)
    };
    Some(
        ((usize::from(!own) * NT + t - 2) * BUCKETS
            + bucket_fast(x.saturating_sub(ax)) * AXIS
            + bucket_fast(dy)) as u16,
    )
}

/// The band of a pawn's distance to the promotion rank ahead of it; None for other pieces
/// and for a pawn with no promotion rank ahead.
#[inline(always)]
fn promo_band(game: &GameState, y: i64, p: Piece) -> Option<usize> {
    if p.piece_type() != PieceType::Pawn {
        return None;
    }
    let d = match p.color() {
        PlayerColor::White => game.white_promo_rank_for(y).saturating_sub(y),
        PlayerColor::Black => y.saturating_sub(game.black_promo_rank_for(y)),
        PlayerColor::Neutral => return None,
    };
    match d {
        1..=6 => Some(d as usize - 1),
        7..=9 => Some(6),
        10.. => Some(7),
        _ => None,
    }
}

/// The promotion feature of the pawn `p` on file `x`, `band` from `promo_band`.
#[inline(always)]
fn pawn_feature(white_view: bool, ax: i64, x: i64, p: Piece, band: usize) -> u16 {
    let own = (p.color() == PlayerColor::White) == white_view;
    (NUM_BOARD
        + (usize::from(!own) * PROMO_BANDS + band) * AXIS
        + bucket_fast(x.saturating_sub(ax))) as u16
}

/// Calls `f` with every sparse feature of `view`; false when `view` has no royal.
pub fn for_each_feature(
    game: &GameState,
    fc: &FeatureCollector,
    view: PlayerColor,
    mut f: impl FnMut(usize),
) -> bool {
    let royals = if view == PlayerColor::White {
        &game.white_royals
    } else {
        &game.black_royals
    };
    let Some(k) = royals.first() else {
        return false;
    };
    for (x, y, p) in game.board.iter_colored() {
        if let Some(i) = feature(view == PlayerColor::White, (k.x, k.y), x, y, p)
            && i != ZERO_ROW
        {
            f(i as usize);
        }
        if let Some(band) = promo_band(game, y, p) {
            f(pawn_feature(view == PlayerColor::White, k.x, x, p, band) as usize);
        }
    }
    let mut rows = relations::Rows::default();
    relations::relation_rows(game, fc, &mut rows);
    let mut rows = rows.list();
    if view != PlayerColor::White {
        relations::mirror(&mut rows);
    }
    for r in rows {
        f(NUM_KEPT + r as usize);
    }
    true
}

/// The ACC i16 lanes stay in registers (ACC / 16 of them) across every row added or
/// subtracted.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn rows_avx2<const ADD: bool>(w: &[i16], acc: &mut [i16; ACC], feats: &[u16]) {
    use std::arch::x86_64::*;
    unsafe {
        let p = acc.as_mut_ptr() as *mut __m256i;
        let mut a = [_mm256_setzero_si256(); ACC / 16];
        for (j, aj) in a.iter_mut().enumerate() {
            *aj = _mm256_loadu_si256(p.add(j));
        }
        for &f in feats {
            debug_assert!((f as usize + 1) * ACC <= w.len());
            let r = w.as_ptr().add(f as usize * ACC) as *const __m256i;
            for (j, aj) in a.iter_mut().enumerate() {
                let row = _mm256_loadu_si256(r.add(j));
                *aj = if ADD {
                    _mm256_add_epi16(*aj, row)
                } else {
                    _mm256_sub_epi16(*aj, row)
                };
            }
        }
        for (j, aj) in a.iter().enumerate() {
            _mm256_storeu_si256(p.add(j), *aj);
        }
    }
}

/// Adds (ADD) or subtracts the rows `feats` of the weights `w` into `acc`, wrapping like the
/// trainer's i16 lanes.
#[inline]
fn add_rows<const ADD: bool>(w: &[i16], acc: &mut [i16; ACC], feats: &[u16]) {
    #[cfg(target_arch = "x86_64")]
    if super::inference::has_avx2() {
        unsafe { rows_avx2::<ADD>(w, acc, feats) };
        return;
    }
    for &f in feats {
        let row = &w[f as usize * ACC..(f as usize + 1) * ACC];
        for (a, &w) in acc.iter_mut().zip(row) {
            *a = if ADD {
                a.wrapping_add(w)
            } else {
                a.wrapping_sub(w)
            };
        }
    }
}

/// Accumulator lanes in the head's steps, clamped to 0..=QA, as bytes.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn crelu_bytes_avx2(acc: &[i16; ACC], out: &mut [u8]) {
    use std::arch::x86_64::*;
    assert!(out.len() == ACC && ACC.is_multiple_of(32));
    unsafe {
        let max = _mm256_set1_epi8(QA as i8);
        for i in (0..ACC).step_by(32) {
            let lo = _mm256_loadu_si256(acc.as_ptr().add(i) as *const __m256i);
            let hi = _mm256_loadu_si256(acc.as_ptr().add(i + 16) as *const __m256i);
            let (lo, hi) = (
                _mm256_srai_epi16::<{ ACC_SHIFT as i32 }>(lo),
                _mm256_srai_epi16::<{ ACC_SHIFT as i32 }>(hi),
            );
            // packus works per 128-bit lane; the permute restores the order.
            let v = _mm256_permute4x64_epi64(_mm256_packus_epi16(lo, hi), 0b11_01_10_00);
            _mm256_storeu_si256(
                out.as_mut_ptr().add(i) as *mut __m256i,
                _mm256_min_epu8(v, max),
            );
        }
    }
}

/// Features gathered before each batch of row additions.
const CHUNK: usize = 64;
/// Plies a cached ancestor may lie back before the accumulators are rebuilt instead.
const MAX_BACK: usize = 8;

/// One ply of a thread's accumulator stack: raw sums of White's and Black's views.
#[derive(Clone, Copy)]
struct Entry {
    valid: bool,
    /// `Nnue::id` of the net the sums belong to.
    net: u8,
    hash: u64,
    anchors: [(i64, i64); 2],
    acc: [[i16; ACC]; 2],
}

impl Entry {
    const EMPTY: Entry = Entry {
        valid: false,
        net: 0,
        hash: 0,
        anchors: [(0, 0); 2],
        acc: [[0; ACC]; 2],
    };
}

thread_local! {
    static STACK: std::cell::RefCell<Vec<Entry>> = const { std::cell::RefCell::new(Vec::new()) };
    static RELATED: std::cell::RefCell<Related> = std::cell::RefCell::new(Related::default());
}

/// The relation rows of a thread's last evaluation, summed in both views, and whose they are.
struct Related {
    net: Option<u8>,
    changes: relations::Changes,
    sum: [[i16; ACC]; 2],
}

impl Default for Related {
    fn default() -> Self {
        Related {
            net: None,
            changes: Default::default(),
            sum: [[0; ACC]; 2],
        }
    }
}

pub struct Nnue {
    /// Tells the nets apart in the accumulator stack, which they share.
    id: u8,
    /// `NUM_SPARSE` rows of `ACC` weights, then the zero row.
    ft_w: Box<[i16]>,
    ft_b: [i16; ACC],
    head: EvalNetWeights,
    /// The head's first layer again, split for the byte kernel.
    #[cfg(target_arch = "x86_64")]
    head_l1: super::inference::SplitLayer,
}

/// Schema of the head's inputs: the Stage-A layout, then the two accumulators.
pub fn schema_hash() -> u64 {
    tac_net_schema_hash()
        ^ 0x494e_4e55_4501_0000
        ^ ((NUM_SPARSE as u64) << 20)
        ^ ((ACC as u64) << 8)
        ^ ACC_SHIFT as u64
}

impl Nnue {
    pub fn from_bytes(id: u8, data: &[u8]) -> Result<Self, &'static str> {
        let rd = |at: usize| -> Result<u32, &'static str> {
            data.get(at..at + 4)
                .map(|b| u32::from_le_bytes([b[0], b[1], b[2], b[3]]))
                .ok_or("short read")
        };
        let listed = data.get(..8) == Some(&MAGIC_ROWS[..]);
        if !listed && data.get(..8) != Some(&MAGIC[..]) {
            return Err("bad magic");
        }
        if rd(8)? as usize != NUM_SPARSE || rd(12)? as usize != ACC || rd(16)? as usize != DENSE {
            return Err("layout mismatch");
        }
        let n_rows = if listed { rd(20)? as usize } else { NUM_SPARSE };
        let ft = if listed { 24 + 2 * n_rows } else { 20 };
        let n = n_rows * ACC;
        let i16s = |at: usize, len: usize| -> Result<Vec<i16>, &'static str> {
            let b = data.get(at..at + 2 * len).ok_or("short read (i16[])")?;
            Ok(b.chunks_exact(2)
                .map(|c| i16::from_le_bytes([c[0], c[1]]))
                .collect())
        };
        let mut ft_w = i16s(ft, n)?;
        if listed {
            let mut all = vec![0i16; NUM_SPARSE * ACC];
            for (k, r) in i16s(24, n_rows)?.into_iter().enumerate() {
                let r = r as u16 as usize;
                if r >= NUM_SPARSE {
                    return Err("row out of range");
                }
                all[r * ACC..(r + 1) * ACC].copy_from_slice(&ft_w[k * ACC..(k + 1) * ACC]);
            }
            ft_w = all;
        }
        ft_w.resize((NUM_SPARSE + 1) * ACC, 0);
        let mut ft_b = [0i16; ACC];
        ft_b.copy_from_slice(&i16s(ft + 2 * n, ACC)?);
        let head = EvalNetWeights::from_bytes(&data[ft + 2 * (n + ACC)..], HEAD_IN, schema_hash())?;
        if !head.perspective {
            return Err("head must be a perspective net");
        }
        Ok(Nnue {
            id,
            ft_w: ft_w.into_boxed_slice(),
            ft_b,
            #[cfg(target_arch = "x86_64")]
            head_l1: super::inference::SplitLayer::new(&head, DENSE),
            head,
        })
    }

    #[inline]
    fn rows<const ADD: bool>(&self, acc: &mut [i16; ACC], feats: &[u16]) {
        add_rows::<ADD>(&self.ft_w, acc, feats);
    }

    /// Rebuilds the views not `done` from every piece, in one pass over the board.
    fn refresh(
        &self,
        game: &GameState,
        anchors: [(i64, i64); 2],
        done: [bool; 2],
        acc: &mut [[i16; ACC]; 2],
    ) {
        let mut feats = [[0u16; CHUNK]; 2];
        let mut n = 0;
        for v in 0..2 {
            if !done[v] {
                acc[v] = self.ft_b;
            }
        }
        for (x, y, p) in game.board.iter_colored() {
            let Some(fw) = feature(true, anchors[0], x, y, p) else {
                continue;
            };
            feats[0][n] = fw;
            feats[1][n] = feature(false, anchors[1], x, y, p).unwrap_or(ZERO_ROW);
            n += 1;
            if let Some(band) = promo_band(game, y, p) {
                feats[0][n] = pawn_feature(true, anchors[0].0, x, p, band);
                feats[1][n] = pawn_feature(false, anchors[1].0, x, p, band);
                n += 1;
            }
            // A piece adds at most two features per view.
            if n >= CHUNK - 1 {
                for v in 0..2 {
                    if !done[v] {
                        self.rows::<true>(&mut acc[v], &feats[v][..n]);
                    }
                }
                n = 0;
            }
        }
        for v in 0..2 {
            if !done[v] {
                self.rows::<true>(&mut acc[v], &feats[v][..n]);
            }
        }
    }

    /// Raw accumulators (White's view, Black's view) of `game`.
    fn accumulators(&self, game: &GameState, anchors: [(i64, i64); 2]) -> [[i16; ACC]; 2] {
        let ply = game.nnue_log.len();
        let hash = game.hash;
        STACK.with(|st| {
            let mut st = st.borrow_mut();
            if st.len() <= ply {
                st.resize(ply + 1, Entry::EMPTY);
            }
            let e = &st[ply];
            if e.valid && e.net == self.id && e.hash == hash && e.anchors == anchors {
                return e.acc;
            }
            let mut acc = [[0i16; ACC]; 2];
            let mut done = [false; 2];
            // The log describes this position only if its last entry ends on it.
            if ply > 0 && game.nnue_log[ply - 1].after == hash {
                let mut k = ply;
                while k > ply.saturating_sub(MAX_BACK) {
                    k -= 1;
                    let ek = &st[k];
                    if !(ek.valid && ek.net == self.id && ek.hash == game.nnue_log[k].before) {
                        continue;
                    }
                    for v in 0..2 {
                        if ek.anchors[v] != anchors[v] {
                            continue;
                        }
                        acc[v] = ek.acc[v];
                        done[v] = true;
                        let mut ops = [[0u16; 12 * MAX_BACK]; 2];
                        let mut n = [0usize; 2];
                        for d in &game.nnue_log[k..ply] {
                            for &(x, y, p, added) in &d.ops {
                                let p = Piece::from_packed(p);
                                let s = usize::from(!added);
                                if let Some(f) = feature(v == 0, anchors[v], x, y, p) {
                                    ops[s][n[s]] = f;
                                    n[s] += 1;
                                }
                                if let Some(band) = promo_band(game, y, p) {
                                    ops[s][n[s]] = pawn_feature(v == 0, anchors[v].0, x, p, band);
                                    n[s] += 1;
                                }
                            }
                        }
                        self.rows::<true>(&mut acc[v], &ops[0][..n[0]]);
                        self.rows::<false>(&mut acc[v], &ops[1][..n[1]]);
                    }
                    break;
                }
            }
            if !(done[0] && done[1]) {
                self.refresh(game, anchors, done, &mut acc);
            }
            st[ply] = Entry {
                valid: true,
                net: self.id,
                hash,
                anchors,
                acc,
            };
            acc
        })
    }

    /// Adds the relation rows of `game` to both views.
    fn add_relations(&self, game: &GameState, fc: &FeatureCollector, acc: &mut [[i16; ACC]; 2]) {
        RELATED.with_borrow_mut(|Related { net, changes, sum }| {
            let fresh = *net != Some(self.id);
            if fresh {
                *net = Some(self.id);
                *sum = [[0; ACC]; 2];
            }
            changes.update(game, fc, fresh);
            for (view, (a, s)) in acc.iter_mut().zip(sum).enumerate() {
                if view == 1 {
                    relations::mirror(&mut changes.added);
                    relations::mirror(&mut changes.gone);
                }
                let w = &self.ft_w[NUM_KEPT * ACC..];
                add_rows::<true>(w, s, &changes.added);
                add_rows::<false>(w, s, &changes.gone);
                for (a, &s) in a.iter_mut().zip(s.iter()) {
                    *a = a.wrapping_add(s);
                }
            }
        });
    }

    /// Side-to-move score in centipawns, or None when a side has no royal.
    pub fn evaluate(&self, game: &GameState, fc: &FeatureCollector) -> Option<i32> {
        self.evaluate_dense(game, Some(fc), &super::net_inputs(game, fc, DENSE, true))
    }

    /// `evaluate` with the Stage-A perspective inputs already built.
    pub fn evaluate_dense(
        &self,
        game: &GameState,
        fc: Option<&FeatureCollector>,
        dense: &[i16],
    ) -> Option<i32> {
        let (Some(wk), Some(bk)) = (game.white_royals.first(), game.black_royals.first()) else {
            return None;
        };
        let mut acc = self.accumulators(game, [(wk.x, wk.y), (bk.x, bk.y)]);
        if let Some(fc) = fc {
            self.add_relations(game, fc, &mut acc);
        }
        let mut x = [0i16; pad32(HEAD_IN)];
        x[..DENSE].copy_from_slice(&dense[..DENSE]);
        // Side to move's view first.
        let us = usize::from(game.turn != PlayerColor::White);
        #[cfg(target_arch = "x86_64")]
        if super::inference::has_avx2() {
            let mut bytes = [0u8; 2 * ACC];
            unsafe {
                crelu_bytes_avx2(&acc[us], &mut bytes[..ACC]);
                crelu_bytes_avx2(&acc[1 - us], &mut bytes[ACC..]);
            }
            return Some(self.noted(game, |acts| {
                super::inference::forward_split(&self.head, &self.head_l1, &x, &bytes, acts)
            }));
        }
        for (o, &a) in x[DENSE..DENSE + ACC].iter_mut().zip(&acc[us]) {
            *o = (a >> ACC_SHIFT).clamp(0, QA);
        }
        for (o, &a) in x[DENSE + ACC..HEAD_IN].iter_mut().zip(&acc[1 - us]) {
            *o = (a >> ACC_SHIFT).clamp(0, QA);
        }
        Some(self.noted(game, |acts| {
            super::inference::forward_acts(&self.head, &x[..HEAD_IN], acts)
        }))
    }

    /// Runs the head; the generic net also notes how far to trust its score.
    #[inline(always)]
    fn noted(&self, game: &GameState, run: impl FnOnce(Option<&mut [i16; ACTS]>) -> i32) -> i32 {
        if self.id != 0 {
            return run(None);
        }
        let mut acts = [0i16; ACTS];
        let v = run(Some(&mut acts));
        let pawns = game.white_pawn_count + game.black_pawn_count;
        let pieces = i32::from(game.white_piece_count + game.black_piece_count - pawns);
        super::doubt::note(&acts, v, pieces);
        v
    }

    /// This net's score alone; a lead counts for more on a full board than on an empty one.
    #[inline]
    pub fn score(&self, game: &GameState, fc: &FeatureCollector, dense: &[i16]) -> Option<i32> {
        let v = self.evaluate_dense(game, Some(fc), dense)?;
        Some(v * (752 + 3 * men(game)) / 800)
    }

    /// The side-to-move score `hce` blended with this net's, or `hce` when it has none.
    #[inline]
    pub fn blend(&self, game: &GameState, fc: &FeatureCollector, dense: &[i16], hce: i32) -> i32 {
        self.blend_at(share(game), game, Some(fc), dense, hce)
    }

    /// `blend` with the net's share of the score given; without `fc` the net reads no
    /// relation rows.
    #[inline]
    pub fn blend_at(
        &self,
        share: i32,
        game: &GameState,
        fc: Option<&FeatureCollector>,
        dense: &[i16],
        hce: i32,
    ) -> i32 {
        match self.evaluate_dense(game, fc, dense) {
            Some(nn) => {
                let v = (hce * (100 - share) + nn * share) / 100;
                // A lead counts for more on a full board than on an empty one.
                let v = v * (752 + 3 * men(game)) / 800;
                // The halves disagree in tense positions, which suit the side that just moved;
                // more so when the hand-written one is the higher.
                let apart = (hce - nn).clamp(-600, 600);
                v - if apart > 0 { apart / 11 } else { -apart / 20 }
            }
            None => hce,
        }
    }
}

/// Trained weights; an empty file means no NNUE.
static NNUE_BYTES: &[u8] = include_bytes!("nnue.bin");

/// A bit of a pair's seed: does the `+` side get direction `i`?
fn drawn(seed: u64, i: usize) -> bool {
    let mut z = seed.wrapping_add((i as u64 + 1).wrapping_mul(0x9E3779B97F4A7C15));
    z = (z ^ (z >> 30)).wrapping_mul(0xBF58476D1CE4E5B9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94D049BB133111EB);
    (z ^ (z >> 31)) & 1 == 1
}

/// Whether this side plays with switch `i`.
pub fn switched(i: usize) -> bool {
    static ON: Lazy<[bool; 3]> = Lazy::new(|| {
        if let Ok(v) = std::env::var("SWITCH") {
            return std::array::from_fn(|i| v.split(',').any(|s| s == i.to_string()));
        }
        let tune = std::env::var("TUNE").ok();
        let Some((seed, side)) = tune.as_deref().and_then(|v| v.split_once(':')) else {
            return [false; 3];
        };
        let seed: u64 = seed.parse().expect("seed");
        std::array::from_fn(|i| drawn(seed, 40 + i) == (side == "+"))
    });
    ON[i]
}

/// The net with the directions of dirs.bin this side plays with.
fn mixed(net: &[u8]) -> Vec<u8> {
    let d: &[u8] = include_bytes!("dirs.bin");
    let u = |at: usize| u32::from_le_bytes(d[at..at + 4].try_into().unwrap()) as usize;
    let (k, secs) = (u(0), u(4));
    let on: Vec<bool> = if let Ok(v) = std::env::var("DIRS") {
        let l: Vec<usize> = v.split(',').filter_map(|s| s.parse().ok()).collect();
        (0..k).map(|i| l.contains(&i)).collect()
    } else if let Some((seed, side)) = std::env::var("TUNE").ok().as_deref().and_then(|v| v.split_once(':')) {
        let seed: u64 = seed.parse().expect("seed");
        (0..k).map(|i| drawn(seed, i) == (side == "+")).collect()
    } else {
        vec![false; k]
    };
    let mut net = net.to_vec();
    if !on.contains(&true) {
        return net;
    }
    let per: usize = (0..secs).map(|j| 4 + u(8 + 16 * j + 4)).sum();
    let mut inside = 0;
    for j in 0..secs {
        let h = 8 + 16 * j;
        let (at, len, width, lim) = (u(h), u(h + 4), u(h + 8), u(h + 12) as f64);
        let mut add = vec![0f64; len];
        for i in (0..k).filter(|&i| on[i]) {
            let b = 8 + 16 * secs + i * per + inside;
            let scale = f32::from_le_bytes(d[b..b + 4].try_into().unwrap()) as f64;
            for (a, &v) in add.iter_mut().zip(&d[b + 4..b + 4 + len]) {
                *a += scale * v as i8 as f64;
            }
        }
        inside += 4 + len;
        for (n, a) in add.iter().enumerate() {
            let p = at + n * width;
            if width == 2 {
                let v = i16::from_le_bytes([net[p], net[p + 1]]) as f64 + a;
                net[p..p + 2].copy_from_slice(&(v.round().clamp(-lim, lim) as i16).to_le_bytes());
            } else {
                let v = i32::from_le_bytes(net[p..p + 4].try_into().unwrap()) as f64 + a;
                net[p..p + 4].copy_from_slice(&(v.round().clamp(-lim, lim) as i32).to_le_bytes());
            }
        }
    }
    net
}

fn load(id: u8, name: &str, bytes: &[u8]) -> Option<Nnue> {
    if bytes.is_empty() || super::killed() {
        return None;
    }
    let own;
    let bytes: &[u8] = if id == 0 {
        own = mixed(bytes);
        &own
    } else {
        bytes
    };
    Nnue::from_bytes(id, bytes)
        .inspect_err(|e| eprintln!("{name} rejected: {e}"))
        .ok()
}

pub static NNUE: Lazy<Option<Nnue>> = Lazy::new(|| load(0, "nnue.bin", NNUE_BYTES));

/// Board nets trained on one variant's games, blended with that variant's own evaluator.
static CHESS_NNUE: Lazy<Option<Nnue>> =
    Lazy::new(|| load(1, "chess_nnue.bin", include_bytes!("chess_nnue.bin")));
static OBSTOCEAN_NNUE: Lazy<Option<Nnue>> = Lazy::new(|| {
    load(
        2,
        "obstocean_nnue.bin",
        include_bytes!("obstocean_nnue.bin"),
    )
});

/// The board net of a specialized evaluator and its share of the score, in percent.
pub fn variant_nnue(kind: EvalKind) -> Option<(&'static Nnue, i32)> {
    match kind {
        EvalKind::Chess => CHESS_NNUE.as_ref().map(|n| (n, 45)),
        EvalKind::Obstocean => OBSTOCEAN_NNUE.as_ref().map(|n| (n, 25)),
        _ => None,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn every_shipped_net_loads() {
        assert!(NNUE.is_some());
        assert!(variant_nnue(EvalKind::Chess).is_some());
        assert!(variant_nnue(EvalKind::Obstocean).is_some());
    }

    #[test]
    fn buckets_cover_the_axis() {
        let got: Vec<usize> = [-1000, -20, -9, -5, -3, 0, 3, 5, 9, 20, 1000]
            .iter()
            .map(|&d| axis_bucket(d))
            .collect();
        assert_eq!(got, vec![13, 11, 9, 7, 0, 3, 6, 8, 10, 12, 14]);
        assert!((-5000..5000).all(|d| axis_bucket(d) == bucket_fast(d)));
    }

    /// A net with random feature weights and a zero head, enough to compare accumulators.
    fn random_net() -> Nnue {
        let mut s = 0x9E37_79B9_7F4A_7C15u64;
        let mut next = move || {
            s ^= s << 13;
            s ^= s >> 7;
            s ^= s << 17;
            (s % 41) as i16 - 20
        };
        let mut ft_w: Vec<i16> = (0..NUM_SPARSE * ACC).map(|_| next()).collect();
        ft_w.resize((NUM_SPARSE + 1) * ACC, 0);
        let mut blob = Vec::new();
        blob.extend_from_slice(b"AEVNET01");
        for v in [2u32, HEAD_IN as u32, 16, 16, 6, 6] {
            blob.extend_from_slice(&v.to_le_bytes());
        }
        blob.extend_from_slice(&schema_hash().to_le_bytes());
        blob.extend_from_slice(&1.0f32.to_le_bytes());
        blob.resize(
            blob.len() + 16 * HEAD_IN + 16 * 4 + 16 * 16 + 16 * 4 + 16 + 4,
            0,
        );
        let head = EvalNetWeights::from_bytes(&blob, HEAD_IN, schema_hash()).unwrap();
        Nnue {
            id: 0,
            ft_w: ft_w.into_boxed_slice(),
            ft_b: [3; ACC],
            #[cfg(target_arch = "x86_64")]
            head_l1: super::super::inference::SplitLayer::new(&head, DENSE),
            head,
        }
    }

    /// Plays pseudo-random legal lines with make/undo (null moves included) in several
    /// variants and checks the incremental accumulators against a rebuild at every node.
    #[test]
    fn incremental_equals_rebuild() {
        use crate::Variant;
        let net = random_net();
        let mut seed = 12345u64;
        let mut rnd = move |n: usize| {
            seed = seed
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            ((seed >> 33) as usize) % n.max(1)
        };
        let mut checked = 0;
        for variant in [
            Variant::Classical,
            Variant::CoaIP,
            Variant::Palace,
            Variant::Knightline,
            Variant::Space,
        ] {
            let mut g = GameState::default();
            g.setup_variant(variant);
            let mut path = Vec::new();
            for _ in 0..600 {
                let moves = g.get_pseudo_legal_moves();
                if (moves.is_empty() || rnd(4) == 0) && !path.is_empty() {
                    match path.pop().unwrap() {
                        Some((m, u)) => g.undo_move(&m, u),
                        None => g.unmake_null_move(),
                    }
                } else if rnd(10) == 0 {
                    g.make_null_move();
                    path.push(None);
                } else if !moves.is_empty() {
                    let m = moves[rnd(moves.len())];
                    let u = g.make_move(&m);
                    if g.is_move_illegal() {
                        g.undo_move(&m, u);
                    } else {
                        path.push(Some((m, u)));
                    }
                }
                let (Some(wk), Some(bk)) = (g.white_royals.first(), g.black_royals.first()) else {
                    continue;
                };
                let anchors = [(wk.x, wk.y), (bk.x, bk.y)];
                let inc = net.accumulators(&g, anchors);
                let mut full = [[0i16; ACC]; 2];
                net.refresh(&g, anchors, [false; 2], &mut full);
                assert_eq!(inc, full, "{variant:?} after {} plies", path.len());
                checked += 1;
            }
        }
        assert!(checked > 2000);
    }

    /// The byte kernel of the head must agree with the generic layer, extremes included.
    #[cfg(target_arch = "x86_64")]
    #[test]
    fn split_head_matches_generic_head() {
        use super::super::inference::{forward, forward_split, has_avx2};
        let Some(n) = NNUE.as_ref().filter(|_| has_avx2()) else {
            return;
        };
        let mut seed = 1u32;
        let mut next = |m: u32| {
            seed = seed.wrapping_mul(1664525).wrapping_add(1013904223);
            (seed >> 8) % m
        };
        for round in 0..200 {
            let mut x = [0i16; pad32(HEAD_IN)];
            for v in &mut x[..DENSE] {
                *v = next(4095) as i16 - 2047;
            }
            let bytes: Vec<u8> = (0..2 * ACC)
                .map(|_| {
                    if round == 0 {
                        QA as u8
                    } else {
                        next(QA as u32 + 1) as u8
                    }
                })
                .collect();
            let split = forward_split(&n.head, &n.head_l1, &x, &bytes, None);
            for (o, &b) in x[DENSE..].iter_mut().zip(&bytes) {
                *o = b as i16;
            }
            assert_eq!(split, forward(&n.head, &x[..HEAD_IN]), "round {round}");
        }
    }
}

#[cfg(test)]
mod timing {
    use super::*;

    #[test]
    #[ignore]
    fn component_times() {
        let mut g = GameState::default();
        g.setup_variant(crate::Variant::Classical);
        let n = NNUE.as_ref().expect("embed a net to time it");
        let mut fc = FeatureCollector::default();
        crate::evaluation::base::evaluate_inner_traced(&g, &mut fc);
        let dense = super::super::net_inputs(&g, &fc, DENSE, true);
        let it = 1_000_000;
        let anchors = [
            (g.white_royals[0].x, g.white_royals[0].y),
            (g.black_royals[0].x, g.black_royals[0].y),
        ];
        let t = std::time::Instant::now();
        for _ in 0..it {
            let mut acc = [[0i16; ACC]; 2];
            n.refresh(std::hint::black_box(&g), anchors, [false; 2], &mut acc);
            std::hint::black_box(acc);
        }
        println!("rebuild both views {:?}/eval", t.elapsed() / it);
        let mut x = [0i16; pad32(HEAD_IN)];
        x[..DENSE].copy_from_slice(&dense);
        let t = std::time::Instant::now();
        for _ in 0..it {
            std::hint::black_box(super::super::inference::forward(
                &n.head,
                std::hint::black_box(&x[..HEAD_IN]),
            ));
        }
        println!("head {:?}/eval", t.elapsed() / it);
        let t = std::time::Instant::now();
        for _ in 0..it {
            std::hint::black_box(super::super::net_inputs(
                std::hint::black_box(&g),
                &fc,
                DENSE,
                true,
            ));
        }
        println!("net_inputs {:?}/eval", t.elapsed() / it);
        let t = std::time::Instant::now();
        for _ in 0..it {
            std::hint::black_box(n.evaluate_dense(std::hint::black_box(&g), Some(&fc), &dense));
        }
        println!(
            "evaluate_dense, cached accumulators {:?}/eval",
            t.elapsed() / it
        );
    }
}
