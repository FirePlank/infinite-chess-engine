//! NNUE features between pieces, which the piece-and-offset features cannot express: every
//! attacked piece (type, cheapest attacker, how it is defended) and every piece with a check
//! on the enemy's first royal (with a safe check square or without), and how many squares
//! that royal can step to, now and after the safe check that leaves the fewest. Built from
//! scratch each evaluation and added on top of the incremental accumulators.

use super::features::FeatureCollector;
use super::nnue::NT;
use crate::attacks::*;
use crate::board::{Coordinate, Piece, PieceType, PlayerColor};
use crate::game::GameState;
use crate::moves::{LineEnd, is_piece_attacking_square, rose_reaches};
use crate::tiles::{Tile, local_index, masks, tile_coords};
use smallvec::SmallVec;

/// Attacker classes from cheapest: pawn, minor, rook-like, queen-like, royal.
const CLASSES: usize = 5;
/// Not defended, by a piece only, by a pawn.
const DEFENCES: usize = 3;
const PER_PIECE: usize = CLASSES * DEFENCES;
const NUM_SAFETY: usize = 2 * NT * PER_PIECE;
/// Rows of this module, numbered from 0.
pub const NUM_RELATIONS: usize = NUM_BETWEEN + 4 * NT * NT;
/// Where the pieces by how they are defended start.
const NUM_DEFENDED: usize = NUM_CHECKED + 2 * 4 * NUM_BUCKETS;
/// Where the pieces alone between an enemy slider and their king start.
const NUM_BETWEEN: usize = NUM_DEFENDED + 2 * NT * DEFENCES;
/// Where the rows of a royal's escape squares start.
const NUM_CHECKED: usize = NUM_SAFETY + 2 * NT * 2;
/// Buckets of a number of escape squares.
const NUM_BUCKETS: usize = 6;
const ESCAPES: [usize; 9] = [0, 1, 2, 3, 4, 4, 5, 5, 5];

/// Rows compared at a time.
const BLOCK: usize = 32;

/// How often each relation row is on in White's view, up to 255; [`mirror`] gives Black's.
pub struct Rows([[u8; BLOCK]; NUM_RELATIONS.div_ceil(BLOCK)]);

impl Default for Rows {
    fn default() -> Self {
        Rows([[0; BLOCK]; NUM_RELATIONS.div_ceil(BLOCK)])
    }
}

impl Rows {
    #[inline(always)]
    fn push(&mut self, r: u16) {
        let n = &mut self.0.as_flattened_mut()[r as usize];
        *n = n.saturating_add(1);
    }

    /// Every row as often as it is on.
    pub fn list(&self) -> Vec<u16> {
        let on = self.0.as_flattened().iter().enumerate();
        on.flat_map(|(r, &n)| std::iter::repeat_n(r as u16, n as usize))
            .collect()
    }
}

/// Each row seen from the other side.
static MIRROR: [u16; NUM_RELATIONS] = {
    let mut t = [0; NUM_RELATIONS];
    // Each block holds its rows for the view's own pieces, then as many for the enemy's.
    let ends = [
        NUM_SAFETY,
        NUM_CHECKED,
        NUM_DEFENDED,
        NUM_BETWEEN,
        NUM_RELATIONS,
    ];
    let (mut from, mut b) = (0, 0);
    while b < ends.len() {
        let half = (ends[b] - from) / 2;
        let mut i = 0;
        while i < half {
            t[from + i] = (from + half + i) as u16;
            t[from + half + i] = (from + i) as u16;
            i += 1;
        }
        from = ends[b];
        b += 1;
    }
    t
};

/// The rows one evaluation has and the one before it had not (`added`), and the reverse.
#[derive(Default)]
pub struct Changes {
    last: Rows,
    now: Rows,
    pub added: Vec<u16>,
    pub gone: Vec<u16>,
}

impl Changes {
    /// Compares the rows of `game` with the last ones, or with none if `fresh`.
    pub fn update(&mut self, game: &GameState, fc: &FeatureCollector, fresh: bool) {
        std::mem::swap(&mut self.last, &mut self.now);
        if fresh {
            self.last = Rows::default();
        }
        relation_rows(game, fc, &mut self.now);
        self.added.clear();
        self.gone.clear();
        #[cfg(target_arch = "x86_64")]
        if super::inference::has_avx2() {
            unsafe { self.compare_avx2() };
            return;
        }
        self.compare(unequal);
    }

    #[cfg(target_arch = "x86_64")]
    #[target_feature(enable = "avx2")]
    unsafe fn compare_avx2(&mut self) {
        use std::arch::x86_64::*;
        self.compare(
            #[inline(always)]
            |a, b| unsafe {
                let [a, b] = [a, b].map(|v| _mm256_loadu_si256(v.as_ptr().cast()));
                !_mm256_movemask_epi8(_mm256_cmpeq_epi8(a, b)) as u32
            },
        );
    }

    /// `unequal` gives a bit per place where two blocks differ.
    #[inline(always)]
    fn compare(&mut self, unequal: impl Fn(&[u8; BLOCK], &[u8; BLOCK]) -> u32) {
        for (b, (now, last)) in self.now.0.iter().zip(&self.last.0).enumerate() {
            let mut left = unequal(now, last);
            while left != 0 {
                let i = left.trailing_zeros() as usize;
                left &= left - 1;
                let (n, l) = (now[i], last[i]);
                let to = if n > l {
                    &mut self.added
                } else {
                    &mut self.gone
                };
                to.extend(std::iter::repeat_n(
                    (b * BLOCK + i) as u16,
                    n.abs_diff(l) as usize,
                ));
            }
        }
    }
}

#[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
fn unequal(a: &[u8; BLOCK], b: &[u8; BLOCK]) -> u32 {
    use std::arch::wasm32::*;
    let half = |i: usize| {
        let [a, b] = [a, b].map(|v| unsafe { v128_load(v[i..i + 16].as_ptr().cast()) });
        i8x16_bitmask(i8x16_ne(a, b)) as u32
    };
    half(0) | half(16) << 16
}

#[cfg(not(all(target_arch = "wasm32", target_feature = "simd128")))]
fn unequal(a: &[u8; BLOCK], b: &[u8; BLOCK]) -> u32 {
    let both = a.iter().zip(b).enumerate();
    both.fold(0, |d, (i, (a, b))| d | u32::from(a != b) << i)
}

/// Turns rows of one view into the same rows of the other.
pub fn mirror(rows: &mut [u16]) {
    rows.iter_mut().for_each(|r| *r = MIRROR[*r as usize]);
}

/// Squares of one tile hit by [White, Black] per attacker class.
type Marks = [[u64; CLASSES]; 2];

/// Tiles around the origin found by table; the rare ones further out are searched for.
const GRID: i64 = 64;

/// Marks that take the hits on tiles without men, one per neighbour so that they need not
/// wait for each other.
const SPARE: usize = 9;

thread_local! {
    /// Per tile of the grid, SPARE + its place in the list of tiles with men on them, else 0
    /// (all zero between calls); and the marks, kept for their allocation.
    static SCRATCH: std::cell::RefCell<([u16; (GRID * GRID) as usize], Vec<Marks>)> =
        const { std::cell::RefCell::new(([0; (GRID * GRID) as usize], Vec::new())) };
}

#[inline(always)]
fn grid_index(cx: i64, cy: i64) -> Option<usize> {
    let (x, y) = (
        cx.wrapping_add(GRID / 2) as u64,
        cy.wrapping_add(GRID / 2) as u64,
    );
    (x < GRID as u64 && y < GRID as u64).then_some((y * GRID as u64 + x) as usize)
}

/// Attacker class per piece type.
static CLASS: [u8; 32] = {
    use PieceType::*;
    let mut t = [1u8; 32];
    t[Pawn as usize] = 0;
    let rooks = [Rook, Archbishop, Knightrider, Rose, Hawk];
    let queens = [Queen, Amazon, Chancellor];
    let royals = [King, RoyalQueen, RoyalCentaur];
    let mut i = 0;
    while i < 5 {
        t[rooks[i] as usize] = 2;
        if i < 3 {
            t[queens[i] as usize] = 3;
            t[royals[i] as usize] = 4;
        }
        i += 1;
    }
    t
};

#[inline(always)]
fn class(t: PieceType) -> usize {
    CLASS[t as usize & 31] as usize
}

type Leaps = [[u64; 9]; 64];

/// Per piece type, the squares it leaps to from each square, in the 3x3 tiles around it.
static LEAPS: [Option<&Leaps>; 32] = {
    use PieceType::*;
    let mut t: [Option<&Leaps>; 32] = [None; 32];
    let knights = [Knight, Archbishop, Chancellor, Amazon];
    let mut i = 0;
    while i < 4 {
        t[knights[i] as usize] = Some(&masks::KNIGHT_MASKS);
        i += 1;
    }
    t[King as usize] = Some(&masks::KING_MASKS);
    t[Guard as usize] = Some(&masks::KING_MASKS);
    t[Centaur as usize] = Some(&masks::CLOSE_MASKS);
    t[RoyalCentaur as usize] = Some(&masks::CLOSE_MASKS);
    t[Camel as usize] = Some(&masks::CAMEL_MASKS);
    t[Giraffe as usize] = Some(&masks::GIRAFFE_MASKS);
    t[Zebra as usize] = Some(&masks::ZEBRA_MASKS);
    t[Hawk as usize] = Some(&masks::HAWK_MASKS);
    t
};

const ANY_LEAPER: PieceTypeMask =
    KNIGHT_MASK | KING_MASK | CAMEL_MASK | GIRAFFE_MASK | ZEBRA_MASK | HAWK_MASK;
/// Movers with neither a line nor a leap mask: their attacks are tested piece by piece.
pub(crate) const ODD: PieceTypeMask =
    make_mask(&[PieceType::Knightrider, PieceType::Rose, PieceType::Huygen]);

/// What the evaluator's pass over the lines leaves for the rows.
#[derive(Default)]
pub struct SliderHits {
    /// Squares hit: x, y, then colour * CLASSES + attacker class.
    squares: Vec<(i64, i64, u8)>,
    /// Rows of the pieces alone between a slider and a king.
    between: Vec<u16>,
}

impl SliderHits {
    pub const EMPTY: SliderHits = SliderHits {
        squares: Vec::new(),
        between: Vec::new(),
    };

    pub fn clear(&mut self) {
        self.squares.clear();
        self.between.clear();
    }

    /// Notes the piece `p` that stands alone between an enemy slider and the king of `own`.
    #[inline]
    pub fn add_between(&mut self, own: PlayerColor, slider: PieceType, p: Piece) {
        let (s, t) = (
            slider as usize - 2,
            (p.piece_type() as usize).wrapping_sub(2),
        );
        if p.color() != PlayerColor::Neutral && s < NT && t < NT {
            let block = 2 * usize::from(own == PlayerColor::White) + usize::from(p.color() == own);
            self.between
                .push((NUM_BETWEEN + (block * NT + s) * NT + t) as u16);
        }
    }
}

/// Notes the squares both ends of a slider's line stand on.
#[inline]
pub fn add_hits(
    hits: &mut SliderHits,
    own: PlayerColor,
    t: PieceType,
    ends: [LineEnd; 2],
    at: impl Fn(i64) -> (i64, i64),
) {
    let k = (usize::from(own != PlayerColor::White) * CLASSES + class(t)) as u8;
    for (c, _) in ends.into_iter().flatten() {
        let (x, y) = at(c);
        hits.squares.push((x, y, k));
    }
}

/// The squares the pawns `p` of one tile hit in the tiles left, same and right of it:
/// (in its own row of tiles, in the row of tiles ahead).
#[inline(always)]
fn pawn_hits(p: u64, white: bool) -> [(u64, u64); 3] {
    const A: u64 = 0x0101_0101_0101_0101;
    const H: u64 = A << 7;
    let (l, r) = (p & !A, p & !H);
    let (a, h) = (p & A, p & H);
    if white {
        [
            (a << 15, a >> 49),
            (l << 7 | r << 9, l >> 57 | r >> 55),
            (h << 1, h >> 63),
        ]
    } else {
        [
            (a >> 1, a << 63),
            (l >> 9 | r >> 7, l << 55 | r << 57),
            (h >> 15, h << 49),
        ]
    }
}

/// Writes the relation rows of `game` to `out`; `fc` holds what its evaluation noted.
pub fn relation_rows(game: &GameState, fc: &FeatureCollector, out: &mut Rows) {
    *out = Rows::default();
    fc.hits.between.iter().for_each(|&r| out.push(r));
    let tiles = &game.board.tiles;
    SCRATCH.with_borrow_mut(|(place, marks)| {
        let mut men: SmallVec<[(i64, i64, &Tile); 32]> = SmallVec::new();
        let mut types = 0;
        let mut far = false;
        for (cx, cy, tile) in tiles.iter() {
            if tile.occ_white | tile.occ_black != 0 {
                types |= tile.type_mask_white | tile.type_mask_black;
                men.push((cx, cy, tile));
                match grid_index(cx, cy) {
                    Some(g) => place[g] = (SPARE + men.len() - 1) as u16,
                    None => far = true,
                }
            }
        }
        marks.clear();
        marks.resize(SPARE + men.len(), Marks::default());
        let marks = &mut marks[..];
        let at = |cx: i64, cy: i64| match grid_index(cx, cy) {
            Some(g) => place[g] as usize,
            None if far => men
                .iter()
                .position(|t| (t.0, t.1) == (cx, cy))
                .map_or(0, |i| SPARE + i),
            None => 0,
        };
        let mut hit = |x: i64, y: i64, c: usize, k: usize| {
            let (tx, ty) = tile_coords(x, y);
            marks[at(tx, ty)][c][k] |= 1 << local_index(x, y);
        };
        for &(x, y, k) in &fc.hits.squares {
            hit(x, y, k as usize / CLASSES, k as usize % CLASSES);
        }
        for &(cx, cy, tile) in men.iter().filter(|_| types & ODD != 0) {
            let mut bits = (tile.occ_white | tile.occ_black) & !tile.occ_pawns;
            while bits != 0 {
                let i = bits.trailing_zeros() as usize;
                bits &= bits - 1;
                let p = Piece::from_packed(tile.piece[i]);
                let t = p.piece_type();
                if matches_mask(t, ODD) {
                    let c = usize::from(tile.occ_white >> i & 1 == 0);
                    let from = Coordinate::new(cx * 8 + (i % 8) as i64, cy * 8 + (i / 8) as i64);
                    for &(x, y) in game.white_pieces.iter().chain(&game.black_pieces) {
                        if odd_hits(game, &p, &from, &Coordinate::new(x, y)) {
                            hit(x, y, c, class(t));
                        }
                    }
                }
            }
        }
        for &(cx, cy, tile) in &men {
            let leapers = (tile.type_mask_white | tile.type_mask_black) & ANY_LEAPER != 0;
            if tile.occ_pawns == 0 && !leapers {
                continue;
            }
            // The tile and its neighbours, row by row.
            const G: usize = GRID as usize;
            let mut near: [usize; 9] = match grid_index(cx, cy) {
                Some(g) if g > G && g < G * G - G - 1 && g % G != 0 && g % G != G - 1 => {
                    let row = |r: usize| -> [u16; 3] { place[r - 1..r + 2].try_into().unwrap() };
                    let (a, b, c) = (row(g - G), row(g), row(g + G));
                    [a[0], a[1], a[2], b[0], b[1], b[2], c[0], c[1], c[2]].map(usize::from)
                }
                _ => std::array::from_fn(|n| at(cx + n as i64 % 3 - 1, cy + n as i64 / 3 - 1)),
            };
            near.iter_mut()
                .enumerate()
                .for_each(|(n, s)| *s = n.max(*s));
            if tile.occ_pawns != 0 {
                for (c, occ) in [tile.occ_white, tile.occ_black].into_iter().enumerate() {
                    let ahead = if c == 0 { 6 } else { 0 };
                    let hits = pawn_hits(tile.occ_pawns & occ, c == 0);
                    for (dx, (own, next)) in hits.into_iter().enumerate() {
                        marks[near[3 + dx]][c][0] |= own;
                        marks[near[ahead + dx]][c][0] |= next;
                    }
                }
            }
            if !leapers {
                continue;
            }
            let mut bits = (tile.occ_white | tile.occ_black)
                & !(tile.occ_pawns | tile.occ_rooks | tile.occ_bishops | tile.occ_queens);
            while bits != 0 {
                let i = bits.trailing_zeros() as usize;
                bits &= bits - 1;
                let t = Piece::from_packed(tile.piece[i]).piece_type();
                let c = usize::from(tile.occ_white >> i & 1 == 0);
                if let Some(leaps) = LEAPS[t as usize & 31] {
                    for (&m, s) in leaps[i].iter().zip(near) {
                        marks[s][c][class(t)] |= m;
                    }
                }
            }
        }
        for (&(cx, cy, tile), m) in men.iter().zip(marks[SPARE..].iter()) {
            if let Some(g) = grid_index(cx, cy) {
                place[g] = 0;
            }
            for (c, occ) in [tile.occ_white, tile.occ_black].into_iter().enumerate() {
                let by_piece = m[c][1] | m[c][2] | m[c][3] | m[c][4];
                let defence = |i: usize| {
                    if m[c][0] >> i & 1 != 0 {
                        2
                    } else {
                        (by_piece >> i & 1) as usize
                    }
                };
                let mut bits = occ;
                while bits != 0 {
                    let i = bits.trailing_zeros() as usize;
                    bits &= bits - 1;
                    push(
                        out,
                        c,
                        Piece::from_packed(tile.piece[i]).piece_type(),
                        |q| NUM_DEFENDED + q * DEFENCES + defence(i),
                    );
                }
                let mut left = occ & m[1 - c].iter().fold(0, |a, b| a | b);
                for (k, hit) in m[1 - c].iter().enumerate() {
                    if left == 0 {
                        break;
                    }
                    let mut bits = left & hit;
                    left &= !bits;
                    while bits != 0 {
                        let i = bits.trailing_zeros() as usize;
                        bits &= bits - 1;
                        push(
                            out,
                            c,
                            Piece::from_packed(tile.piece[i]).piece_type(),
                            |q| q * PER_PIECE + k * DEFENCES + defence(i),
                        );
                    }
                }
            }
        }
    });
    for (royal, checks) in fc.checkers.iter().enumerate() {
        for &(p, safe) in &checks.pieces {
            push(out, 1 - royal, p.piece_type(), |q| {
                NUM_SAFETY + q * 2 + usize::from(safe)
            });
        }
        if let Some(e) = &checks.escapes {
            let fewest = e.left.into_iter().flatten().min();
            let counts = [e.left[0], e.left[1], Some(e.now), fewest];
            for (k, n) in counts.into_iter().enumerate() {
                let Some(n) = n else { continue };
                let r = NUM_CHECKED + k * NUM_BUCKETS + ESCAPES[n as usize];
                out.push((r + royal * 4 * NUM_BUCKETS) as u16);
            }
        }
    }
}

/// Adds the row `f(type index, own pieces first)` of a piece of colour `c`.
#[inline]
fn push(out: &mut Rows, c: usize, t: PieceType, f: impl Fn(usize) -> usize) {
    let t = (t as usize).wrapping_sub(2);
    if t < NT {
        out.push(f(c * NT + t) as u16);
    }
}

/// Whether the knightrider, rose or huygen `p` hits `to`.
pub(crate) fn odd_hits(game: &GameState, p: &Piece, from: &Coordinate, to: &Coordinate) -> bool {
    let (dx, dy) = (from.x.abs_diff(to.x), from.y.abs_diff(to.y));
    match p.piece_type() {
        PieceType::Knightrider => {
            (dx == dy.wrapping_mul(2) || dy == dx.wrapping_mul(2))
                && dx != 0
                && crate::moves::knightrider_path_clear(&game.board, from.x, from.y, to.x, to.y)
        }
        PieceType::Huygen if dx != 0 && dy != 0 => false,
        PieceType::Rose => rose_reaches(&game.board, from.x, from.y, to.x, to.y),
        _ => {
            (dx | dy) != 0
                && is_piece_attacking_square(
                    &game.board,
                    p,
                    from,
                    to,
                    &game.spatial_indices,
                    &game.game_rules,
                )
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::Variant;

    fn rows(g: &GameState) -> Vec<u16> {
        let mut fc = FeatureCollector::default();
        crate::evaluation::base::evaluate_inner_traced(g, &mut fc);
        let mut r = Rows::default();
        relation_rows(g, &fc, &mut r);
        r.list()
    }

    /// The attacked pieces' rows, found by testing every pair of pieces.
    fn safety_by_pairs(g: &GameState) -> Vec<u16> {
        let men: Vec<_> = g
            .board
            .iter_colored()
            .map(|(x, y, p)| (Coordinate::new(x, y), p))
            .collect();
        let mut out = Rows::default();
        for (to, target) in &men {
            let (mut cheapest, mut def) = (None, 0);
            for (from, p) in &men {
                let hits = match p.piece_type() {
                    t if from == to || t.is_neutral_type() => false,
                    t if matches_mask(t, ODD) => odd_hits(g, p, from, to),
                    _ => is_piece_attacking_square(
                        &g.board,
                        p,
                        from,
                        to,
                        &g.spatial_indices,
                        &g.game_rules,
                    ),
                };
                if hits && p.color() == target.color() {
                    def = def.max(1 + usize::from(p.piece_type() == PieceType::Pawn));
                } else if hits {
                    let k = class(p.piece_type());
                    cheapest = Some(cheapest.map_or(k, |c: usize| c.min(k)));
                }
            }
            if let Some(k) = cheapest {
                let c = usize::from(target.color() != PlayerColor::White);
                push(&mut out, c, target.piece_type(), |q| {
                    q * PER_PIECE + k * DEFENCES + def
                });
            }
        }
        out.list()
    }

    /// A queen can check from (5, 7), next to the king: only a defended one takes that square.
    #[test]
    fn escape_rows_see_what_defends_the_checker() {
        let left_after_close_check = |defender: &str| {
            let mut g = GameState::new();
            g.setup_position_from_icn(&format!("w 0/100 1 (8|1) K20,1|Q1,3|k5,8|n9,20{defender}"));
            let mut black = rows(&g);
            mirror(&mut black);
            let first = NUM_CHECKED as u16;
            black
                .iter()
                .find(|r| (first..first + NUM_BUCKETS as u16).contains(r))
                .map(|r| r - first)
        };
        assert_eq!(left_after_close_check(""), None);
        // A pawn, a bishop behind the queen, and a rook that also takes a flight square.
        assert_eq!(left_after_close_check("|P6,6"), Some(2));
        assert_eq!(left_after_close_check("|B0,2"), Some(2));
        assert_eq!(left_after_close_check("|P6,6|R4,30"), Some(1));
    }

    #[test]
    fn safety_rows_match_pairwise_attacks() {
        let mut seed = 7u64;
        let mut checked = 0;
        for variant in [
            Variant::Classical,
            Variant::CoaIP,
            Variant::Palace,
            Variant::Knightline,
            Variant::Space,
        ] {
            for _ in 0..4 {
                let mut g = GameState::default();
                g.setup_variant(variant);
                for _ in 0..60 {
                    let moves = g.get_pseudo_legal_moves();
                    if moves.is_empty() {
                        break;
                    }
                    seed = seed
                        .wrapping_mul(6364136223846793005)
                        .wrapping_add(1442695040888963407);
                    let m = moves[(seed >> 33) as usize % moves.len()];
                    let u = g.make_move(&m);
                    if g.is_move_illegal() {
                        g.undo_move(&m, u);
                        continue;
                    }
                    let mut got = rows(&g);
                    got.retain(|r| (*r as usize) < NUM_SAFETY);
                    assert_eq!(got, safety_by_pairs(&g), "{variant:?}");
                    checked += 1;
                }
            }
        }
        assert!(checked > 500);
    }

    #[test]
    fn check_rows_tell_safe_checks_from_covered_ones() {
        let check = |icn: &str| {
            let mut g = GameState::new();
            g.setup_position_from_icn(icn);
            rows(&g)
                .iter()
                .filter(|&&r| r as usize >= NUM_SAFETY)
                .map(|&r| r as usize - NUM_SAFETY)
                .collect::<Vec<_>>()
        };
        let enemy = |t: PieceType| (NT + t as usize - 2) * 2;
        // The knight checks from (3, 2) and (6, 3): one covered, then both.
        assert!(
            check("w (8;q|1;q) K5,1|k5,40|n4,4|q90,-70|P5,2")
                .contains(&(enemy(PieceType::Knight) + 1))
        );
        assert!(
            check("w (8;q|1;q) K5,1|k5,40|n4,4|q90,-70|P5,2|P2,1|R3,-9|R6,-9")
                .contains(&enemy(PieceType::Knight))
        );
    }
}
