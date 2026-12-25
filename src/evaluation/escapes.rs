//! How many squares a royal can still step to after the enemy's best safe check.

use super::base::KingRays;
use crate::attacks::*;
use crate::board::{Coordinate, Piece, PieceType, PlayerColor};
use crate::eval_net::relations::{ODD, odd_hits};
use crate::game::GameState;
use crate::moves::{Move, get_coord_bounds};
use crate::search::see_ge;
use crate::tiles::{Tile, local_coord};
use smallvec::SmallVec;
use std::cell::{Cell, LazyCell};

/// Squares next to a royal that it may step to.
pub struct Escapes {
    pub now: u32,
    /// The fewest that a safe check leaves: one that nothing can block, one along a line.
    pub left: [Option<u32>; 2],
    /// Of each kind, a check that leaves none.
    pub last: [Option<Move>; 2],
}

thread_local! {
    /// The checks that leave the enemy king no square, by the side to move of the position
    /// evaluated last.
    pub static LAST_CHECKS: Cell<[Option<Move>; 2]> = const { Cell::new([None; 2]) };
}

/// Whether the exchange on `to` does not lose the piece moved there.
#[inline(never)]
fn holds(game: &GameState, piece: Piece, from: (i64, i64), to: (i64, i64)) -> bool {
    let (from, to) = (Coordinate::new(from.0, from.1), Coordinate::new(to.0, to.1));
    see_ge(game, &Move::new(from, to, piece), 0)
}

/// The squares around a royal, in king_rays order: bit `i` of a ring mask is `RING[i]`.
const RING: [(i64, i64); 8] = [
    (1, 1),
    (1, -1),
    (-1, 1),
    (-1, -1),
    (1, 0),
    (-1, 0),
    (0, 1),
    (0, -1),
];

/// The ring squares on each column, row, rising and falling diagonal near the royal, the lines
/// numbered 2 + x, y, x - y and x + y: those one step before the royal's place on the line, at
/// it and one step after it.
static RING_LINES: [[[u8; 3]; 5]; 4] = {
    let mut t = [[[0; 3]; 5]; 4];
    let mut i = 0;
    while i < 8 {
        let (x, y) = RING[i];
        let (px, py) = ((x + 1) as usize, (y + 1) as usize);
        t[0][px + 1][py] |= 1 << i;
        t[1][py + 1][px] |= 1 << i;
        t[2][2 + px - py][px] |= 1 << i;
        t[3][px + py][px] |= 1 << i;
        i += 1;
    }
    t
};

/// Whether a piece on `from` may hit a square around `king` at all. Written without branches:
/// it runs for every piece.
#[inline(always)]
fn may_hit_ring(piece: Piece, from: (i64, i64), king: (i64, i64)) -> bool {
    let kind = 1 << piece.piece_type() as u8;
    let within = |v: i64, n: i64| v.wrapping_add(n) as u64 <= 2 * n as u64;
    let (vx, vy) = (king.0 - from.0, king.1 - from.1);
    (within(vx, 5) & within(vy, 5))
        | ((kind & ORTHO_MASK != 0) & (within(vx, 1) | within(vy, 1)))
        | ((kind & DIAG_MASK != 0) & (within(vx - vy, 2) | within(vx + vy, 2)))
}

/// The 8x8 squares from (-3, -3) to (4, 4) around local square `at` of the middle tile, of the
/// bitboard `of` each tile.
#[inline(always)]
fn window(tiles: &[Option<&Tile>; 9], at: (i64, i64), of: impl Fn(&Tile) -> u64) -> u64 {
    let (x, y) = (at.0 - 3, at.1 - 3);
    let first = (y.div_euclid(8) + 1) * 3 + x.div_euclid(8) + 1;
    let (sx, sy) = (x.rem_euclid(8), y.rem_euclid(8));
    let keep = 0x0101_0101_0101_0101 * (0xff >> sx);
    let row = |n: i64| {
        let t = |n: i64| tiles[n as usize].map_or(0, &of);
        (t(n) >> sx & keep) | (t(n + 1) << (8 - sx) & !keep)
    };
    row(first) >> (8 * sy) | row(first + 3).checked_shl(64 - 8 * sy as u32).unwrap_or(0)
}

/// The bit of the offset (x, y) from the royal in a [`window`].
#[inline(always)]
const fn bit(x: i64, y: i64) -> u64 {
    1 << ((y + 3) * 8 + x + 3)
}

/// The ring squares set in a [`window`].
#[inline(always)]
fn ring_of(w: u64) -> u8 {
    RING.iter()
        .enumerate()
        .fold(0, |m, (i, r)| m | u8::from(w & bit(r.0, r.1) != 0) << i)
}

/// The squares around `king` that `piece` on `from` hits, seeing through `king`; all of those
/// in `want`, maybe not the others. Leaves out roses and huygens, and knightriders past
/// their first hop.
#[inline(never)]
fn ring_hits(game: &GameState, piece: Piece, from: (i64, i64), king: (i64, i64), want: u8) -> u8 {
    let pt = piece.piece_type();
    // Of the ring square (rx, ry), seen from the piece: (vx + rx, vy + ry).
    let (vx, vy) = (king.0 - from.0, king.1 - from.1);
    let mut mask = 0;
    if vx.abs().max(vy.abs()) <= 5 {
        mask |= ring_leaps(pt, offset_index(-vx, -vy));
    }
    let idx = &game.spatial_indices;
    let near = |v: i64, n: i64| v.wrapping_add(n) as u64 <= 2 * n as u64;
    let mut lines = 0;
    if matches_mask(pt, ORTHO_MASK) {
        lines |= u8::from(near(vx, 1)) | u8::from(near(vy, 1)) << 1;
    }
    if matches_mask(pt, DIAG_MASK) {
        lines |= u8::from(near(vx - vy, 2)) << 2 | u8::from(near(vx + vy, 2)) << 3;
    }
    // Every line through the ring that the piece stands on.
    while lines != 0 {
        let k = lines.trailing_zeros() as usize;
        lines &= lines - 1;
        // Its place among the lines of its kind, and where the piece and the royal are on it.
        let (n, start, to_king) = match k {
            0 => (2 - vx, from.1, vy),
            1 => (2 - vy, from.0, vx),
            2 => (2 - vx + vy, from.0, vx),
            _ => (2 - vx - vy, from.0, vx),
        };
        let on = &RING_LINES[k][n as usize];
        if (on[0] | on[1] | on[2]) & want == 0 {
            continue;
        }
        let line = match k {
            0 => idx.cols.get(&from.0),
            1 => idx.rows.get(&from.1),
            2 => idx.diag1.get(&(from.0 - from.1)),
            _ => idx.diag2.get(&(from.0 + from.1)),
        };
        let (dx, dy) = [(0, 1), (1, 0), (1, 1), (1, -1)][k];
        for way in [1, -1] {
            // The ring squares are `last` - 2 to `last` steps away.
            let last = to_king * way + 1;
            if last <= 0 {
                continue;
            }
            // How far the piece sees this way.
            let (mut at, mut end) = (start, last);
            while let Some((next, _)) = line.and_then(|l| l.find_nearest(at, way)) {
                let d = (next - start) * way;
                if d >= last {
                    break;
                }
                let sq = (from.0 + d * dx * way, from.1 + d * dy * way);
                if sq != king {
                    end = d;
                    break;
                }
                at = next;
            }
            for (t, squares) in on.iter().enumerate() {
                let d = last - 2 + if way > 0 { t as i64 } else { 2 - t as i64 };
                mask |= if d > 0 && d <= end { *squares } else { 0 };
            }
        }
    }
    mask
}

/// The ring squares on the line through the royal and `RING[i]`: that one and its opposite.
fn line_of(i: usize) -> u8 {
    1 << i | 1 << if i < 4 { 3 - i } else { i ^ 1 }
}

/// Index of the offset (x, y) from a royal, both within 5, in the tables below.
const fn offset_index(x: i64, y: i64) -> usize {
    ((y + 5) * 11 + x + 5) as usize
}

/// The place of the offset (x, y) in `RING`, 8 if it is not there.
const fn ring_index(x: i64, y: i64) -> u8 {
    let mut i = 0;
    while i < 8 && (RING[i].0 != x || RING[i].1 != y) {
        i += 1;
    }
    i as u8
}

/// Per offset and direction (as `RING`), the ring squares a slider there meets in turn, seeing
/// through the royal; 8 for none.
static RING_RAYS: [[[u8; 3]; 8]; 121] = {
    let mut t = [[[8; 3]; 8]; 121];
    let mut n = 0;
    while n < 121 * 8 {
        let (mut x, mut y) = ((n / 8 % 11) as i64 - 5, (n / 8 / 11) as i64 - 5);
        let (mut k, mut step) = (0, 0);
        while step < 7 {
            (x, y) = (x + RING[n % 8].0, y + RING[n % 8].1);
            if ring_index(x, y) < 8 {
                t[n / 8][n % 8][k] = ring_index(x, y);
                k += 1;
            }
            step += 1;
        }
        n += 1;
    }
    t
};

/// Per offset, for diagonal and straight sliders: every ring square on their lines, and those
/// with another behind them, where a piece would cut the line.
static RING_SEES: [[(u8, u8); 2]; 121] = {
    let mut t = [[(0, 0); 2]; 121];
    let mut n = 0;
    while n < 121 * 8 * 3 {
        let (ray, k, s) = (
            &RING_RAYS[n / 24][n / 3 % 8],
            n % 3,
            &mut t[n / 24][n / 12 % 2],
        );
        if ray[k] < 8 {
            s.0 |= 1 << ray[k];
            if k < 2 && ray[k + 1] < 8 {
                s.1 |= 1 << ray[k];
            }
        }
        n += 1;
    }
    t
};

/// Per piece type and offset, the ring squares it leaps to.
static RING_LEAPS: [[u8; 121]; 32] = {
    let mut t = [[0; 121]; 32];
    let mut n = 0;
    while n < 32 * 121 * 8 {
        let (pt, at, r) = (n / 968, n / 8 % 121, RING[n % 8]);
        let x = (r.0 - (at as i64 % 11 - 5)).abs();
        let y = (r.1 - (at as i64 / 11 - 5)).abs();
        let kinds = match if x < y { (x, y) } else { (y, x) } {
            (1, 2) => KNIGHT_MASK | KNIGHTRIDER_MASK,
            (_, 1) => KING_MASK,
            (1, 3) => CAMEL_MASK,
            (1, 4) => GIRAFFE_MASK,
            (2, 3) => ZEBRA_MASK,
            (0 | 2, 2) | (0 | 3, 3) => HAWK_MASK,
            _ => 0,
        };
        t[pt][at] |= ((kinds >> pt & 1) as u8) << (n % 8);
        n += 1;
    }
    t
};

/// The ring squares a `pt` leaps to from the offset `at` (see [`offset_index`]).
#[inline(always)]
fn ring_leaps(pt: PieceType, at: usize) -> u8 {
    RING_LEAPS[pt as usize & 31][at]
}

/// The ring squares a pawn hits from the offset `at`, for a pawn that moves by `up`.
fn ring_pawn(x: i64, y: i64, up: i64) -> u8 {
    [x - 1, x + 1]
        .iter()
        .fold(0, |m, &x| m | (1u16 << ring_index(x, y + up)) as u8)
}

/// A check next to the king: the squares it leaves, the piece, where from and where to.
type CloseCheck = (u32, Piece, (i64, i64), (i64, i64));

/// Reports one check: the piece, where it stands, where it checks from, whether it leaps, and
/// a test of whether it is safe there.
type NoteCheck<'a> =
    &'a mut dyn FnMut(Piece, (i64, i64), (i64, i64), bool, &mut dyn FnMut() -> bool);

/// The [`Escapes`] of `king` from the checks of `them` that `each_check` reports, to which this
/// adds those by pawns and those a piece uncovers by moving off a line. What a checking piece
/// stops guarding where it came from is left out: it does not make the net any better.
#[inline(never)]
pub(crate) fn escapes(
    game: &GameState,
    king: (i64, i64),
    them: PlayerColor,
    king_rays: &KingRays,
    pieces: &[(i64, i64, Piece)],
    each_check: impl FnOnce(NoteCheck),
) -> Option<Escapes> {
    let (kx, ky) = king;
    let idx = &game.spatial_indices;
    let white = them == PlayerColor::White;
    let up = if white { 1 } else { -1 };
    let pawn = Piece::new(PieceType::Pawn, them);
    let at = |i: usize| (kx + RING[i].0, ky + RING[i].1);

    // Everything looked up on the board is within three squares of the king.
    let tiles = game.board.get_neighborhood(kx, ky);
    let place = (local_coord(kx) as i64, local_coord(ky) as i64);
    let own = |t: &Tile| if white { t.occ_white } else { t.occ_black };
    let all = LazyCell::new(|| window(&tiles, place, |t| t.occ_all));
    let theirs = LazyCell::new(|| window(&tiles, place, own));
    let pawns = window(&tiles, place, |t| own(t) & t.occ_pawns);

    // Built when a check first needs them: the squares the king can step to now, and those
    // where a line stops.
    let ring = LazyCell::new(|| {
        let (min_x, max_x, min_y, max_y) = get_coord_bounds();
        let on = (0..8).fold(0, |m, i| {
            let (x, y) = at(i);
            let on = (min_x..=max_x).contains(&x) & (min_y..=max_y).contains(&y);
            m | u8::from(on) << i
        });
        let open = on & ring_of(!*all | *theirs);
        // The pawns that hit the ring stand at most two files from the king, so none of its
        // squares is reached around the window's edge.
        let pawn_hits = if white {
            pawns << 7 | pawns << 9
        } else {
            pawns >> 7 | pawns >> 9
        };
        let mut steps = open & !ring_of(pawn_hits);
        for &(x, y, p) in pieces {
            if steps == 0 {
                break;
            }
            if (p.color() == them) & may_hit_ring(p, (x, y), king) {
                steps &= !ring_hits(game, p, (x, y), king, steps);
            }
        }
        let c = usize::from(!white);
        if idx.has_knightrider[c] || idx.has_rose[c] || idx.has_huygen[c] {
            for &(x, y, p) in pieces {
                if p.color() != them || !matches_mask(p.piece_type(), ODD) {
                    continue;
                }
                let (from, mut left) = (Coordinate::new(x, y), steps);
                while left != 0 {
                    let i = left.trailing_zeros();
                    left &= left - 1;
                    let (x, y) = at(i as usize);
                    steps &= !(u8::from(odd_hits(game, &p, &from, &Coordinate::new(x, y))) << i);
                }
            }
        }
        (steps, !open | ring_of(*theirs))
    });
    // The ring squares that `piece`, come from `from`, hits from the offset (vx, vy).
    let covers = |piece: Piece, from: (i64, i64), vx: i64, vy: i64| -> u8 {
        if piece == pawn {
            return ring_pawn(vx, vy, up);
        }
        if vx.abs().max(vy.abs()) > 5 {
            // Down a line to the king, or a knightrider's last hop but one.
            let on_line = vx == 0 || vy == 0 || vx.abs() == vy.abs();
            return if on_line {
                line_of(ring_index(vx.signum(), vy.signum()) as usize)
            } else {
                0
            };
        }
        let (pt, n) = (piece.piece_type(), offset_index(vx, vy));
        let mut m = ring_leaps(pt, n);
        // Between a check square and the ring there is nothing but ring squares.
        let full = ring.1;
        for (kind, mask) in [DIAG_MASK, ORTHO_MASK].into_iter().enumerate() {
            if !matches_mask(pt, mask) {
                continue;
            }
            let (all, passed) = RING_SEES[n][kind];
            if full & passed == 0 {
                m |= all;
                continue;
            }
            for ray in &RING_RAYS[n][4 * kind..][..4] {
                for &q in ray.iter().take_while(|&&q| q < 8) {
                    m |= 1 << q;
                    if full >> q & 1 != 0 && at(q as usize) != from {
                        break;
                    }
                }
            }
        }
        m
    };

    let mut fewest: [Option<u32>; 2] = [None; 2];
    let mut last = [None; 2];
    let step = |piece: Piece, from: (i64, i64), to: (i64, i64)| {
        Some(Move::new(
            Coordinate::new(from.0, from.1),
            Coordinate::new(to.0, to.1),
            piece,
        ))
    };
    // Checks next to the king that it cannot take: the exchange still has to decide on them.
    let mut close: SmallVec<[CloseCheck; 8]> = SmallVec::new();
    let mut note = |piece: Piece,
                    from: (i64, i64),
                    s: (i64, i64),
                    leaps: bool,
                    is_safe: &mut dyn FnMut() -> bool| {
        let (vx, vy) = (s.0 - kx, s.1 - ky);
        let near = vx.abs().max(vy.abs()) == 1;
        let kind = usize::from(!leaps && !near);
        let f = &mut fewest[kind];
        // The first safe check needs the ring, so ask whether it is one before building that.
        let first = f.is_none();
        if *f == Some(0) || (first && !near && !is_safe()) {
            return;
        }
        let to = ring.0 & !covers(piece, from, vx, vy);
        let n = to.count_ones();
        if f.is_some_and(|f| n >= f) {
            return;
        }
        if near {
            if to >> ring_index(vx, vy) & 1 == 0 {
                if piece == pawn {
                    *f = Some(n);
                    last[0] = step(piece, from, s).filter(|_| n == 0);
                } else {
                    close.push((n, piece, from, s));
                }
            }
        } else if first || is_safe() {
            *f = Some(n);
            last[kind] = step(piece, from, s).filter(|_| n == 0);
        }
    };
    each_check(&mut note);
    for sx in [-1, 1] {
        // A pawn checks by a step to an empty square, or by taking there.
        let is_pawn = |x: &i64| pawns & bit(*x, -2 * up) != 0;
        if ![sx - 1, sx, sx + 1].iter().any(is_pawn) {
            continue;
        }
        let to = bit(sx, -up);
        let from = if *all & to == 0 {
            Some(sx).filter(is_pawn)
        } else if window(&tiles, place, |t| t.occ_white | t.occ_black) & !*theirs & to != 0 {
            [sx - 1, sx + 1].into_iter().find(is_pawn)
        } else {
            None
        };
        if let Some(x) = from {
            let (from, to) = ((kx + x, ky - 2 * up), (kx + sx, ky - up));
            note(pawn, from, to, true, &mut || true);
        }
    }

    for (i, &(d, _, color, pt)) in king_rays.iter().enumerate() {
        let (dx, dy) = RING[i];
        if color != them || (pt == PieceType::Pawn && dx == 0) || fewest[0] == Some(0) {
            continue;
        }
        let (x, y) = (kx + d * dx, ky + d * dy);
        let (line, start, step) = if dx == 0 {
            (idx.cols.get(&x), y, dy)
        } else if dy == 0 {
            (idx.rows.get(&y), x, dx)
        } else if dx == dy {
            (idx.diag1.get(&(x - y)), x, dx)
        } else {
            (idx.diag2.get(&(x + y)), x, dx)
        };
        let slides = if i < 4 { DIAG_MASK } else { ORTHO_MASK };
        if let Some((_, packed)) = line.and_then(|l| l.find_nearest(start, step)) {
            let behind = Piece::from_packed(packed);
            if behind.color() == them && matches_mask(behind.piece_type(), slides) {
                // The line hits the square before the king and the one after it.
                let n = (ring.0 & !line_of(i)).count_ones();
                fewest[0] = Some(fewest[0].map_or(n, |f| f.min(n)));
            }
        }
    }
    // Best first, so that the first one that holds settles it.
    while let Some(i) = (0..close.len()).min_by_key(|&i| close[i].0) {
        let (n, piece, from, to) = close.swap_remove(i);
        if fewest[0].is_some_and(|f| f <= n) {
            break;
        }
        if holds(game, piece, from, to) {
            fewest[0] = Some(n);
            last[0] = step(piece, from, to).filter(|_| n == 0);
            break;
        }
    }
    fewest.iter().any(Option::is_some).then(|| Escapes {
        now: ring.0.count_ones(),
        left: fewest,
        last,
    })
}
