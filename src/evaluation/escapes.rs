//! How many squares a royal can still step to after the enemy's best safe check.

use super::base::KingRays;
use crate::attacks::*;
use crate::board::{Coordinate, Piece, PieceType, PlayerColor};
use crate::game::GameState;
use crate::moves::{Move, get_coord_bounds, is_square_attacked};
use crate::search::see_ge;
use crate::tiles::{local_index, tile_coords};
use arrayvec::ArrayVec;
use smallvec::SmallVec;
use std::cell::LazyCell;

/// Squares next to a royal that it may step to.
pub struct Escapes {
    pub now: u32,
    /// The fewest that a safe check leaves: one that nothing can block, one along a line.
    pub left: [Option<u32>; 2],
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

/// The squares around `king` that `piece` on `from` hits, seeing through `king` and `gone`.
/// Leaves out roses and huygens, and knightriders past their first hop.
#[inline(never)]
fn ring_hits(
    game: &GameState,
    piece: Piece,
    from: (i64, i64),
    king: (i64, i64),
    gone: (i64, i64),
) -> u8 {
    let pt = piece.piece_type();
    // Of the ring square (rx, ry), seen from the piece: (vx + rx, vy + ry).
    let (vx, vy) = (king.0 - from.0, king.1 - from.1);
    let mut mask = 0;
    if vx.abs().max(vy.abs()) <= 5 {
        mask |= ring_leaps(pt, offset_index(-vx, -vy));
    }
    let idx = &game.spatial_indices;
    // Every line through the ring that the piece stands on, walked once each way it leads in.
    let mut walk = |(dx, dy): (i64, i64)| {
        // The ring squares on it, as steps from the piece.
        let mut on: ArrayVec<(i64, usize), 3> = Default::default();
        for (i, (rx, ry)) in RING.into_iter().enumerate() {
            let (x, y) = (vx + rx, vy + ry);
            let t = if dx != 0 { x * dx } else { y * dy };
            if (x, y) == (t * dx, t * dy) && t != 0 {
                on.push((t, i));
            }
        }
        if on.is_empty() {
            return;
        }
        let (line, start, step) = if dx == 0 {
            (idx.cols.get(&from.0), from.1, dy)
        } else if dy == 0 {
            (idx.rows.get(&from.1), from.0, dx)
        } else if dx == dy {
            (idx.diag1.get(&(from.0 - from.1)), from.0, dx)
        } else {
            (idx.diag2.get(&(from.0 + from.1)), from.0, dx)
        };
        for way in [1, -1] {
            let Some(last) = on.iter().map(|o| o.0 * way).filter(|&t| t > 0).max() else {
                continue;
            };
            // How far the piece sees this way.
            let (mut at, mut end) = (start, last);
            while let Some((next, _)) = line.and_then(|l| l.find_nearest(at, step * way)) {
                let d = (next - start).abs();
                if d >= last {
                    break;
                }
                let sq = (from.0 + d * dx * way, from.1 + d * dy * way);
                if sq != king && sq != gone {
                    end = d;
                    break;
                }
                at = next;
            }
            let seen = on.iter().filter(|o| (1..=end).contains(&(o.0 * way)));
            mask |= seen.fold(0, |m, o| m | 1 << o.1);
        }
    };
    if matches_mask(pt, ORTHO_MASK) {
        if vx.abs() <= 1 {
            walk((0, 1));
        }
        if vy.abs() <= 1 {
            walk((1, 0));
        }
    }
    if matches_mask(pt, DIAG_MASK) {
        if (vx - vy).abs() <= 2 {
            walk((1, 1));
        }
        if (vx + vy).abs() <= 2 {
            walk((1, -1));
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

/// Per kind of leaper (knight, king, camel, giraffe, zebra, hawk) and offset, the ring squares
/// it hits.
static RING_LEAPS: [[u8; 121]; 6] = {
    let mut t = [[0; 121]; 6];
    let mut n = 0;
    while n < 121 * 8 {
        let x = (RING[n % 8].0 - ((n / 8 % 11) as i64 - 5)).abs();
        let y = (RING[n % 8].1 - ((n / 8 / 11) as i64 - 5)).abs();
        let kind = match if x < y { (x, y) } else { (y, x) } {
            (1, 2) => 0,
            (_, 1) => 1,
            (1, 3) => 2,
            (1, 4) => 3,
            (2, 3) => 4,
            (0 | 2, 2) | (0 | 3, 3) => 5,
            _ => 6,
        };
        if kind < 6 {
            t[kind][n / 8] |= 1 << (n % 8);
        }
        n += 1;
    }
    t
};

/// The ring squares a `pt` leaps to from the offset `at` (see [`offset_index`]).
fn ring_leaps(pt: PieceType, at: usize) -> u8 {
    const KINDS: [PieceTypeMask; 6] = [
        KNIGHT_MASK | KNIGHTRIDER_MASK,
        KING_MASK,
        CAMEL_MASK,
        GIRAFFE_MASK,
        ZEBRA_MASK,
        HAWK_MASK,
    ];
    let hit =
        |(kind, t): (&PieceTypeMask, &[u8; 121])| if matches_mask(pt, *kind) { t[at] } else { 0 };
    KINDS.iter().zip(&RING_LEAPS).fold(0, |m, k| m | hit(k))
}

/// The ring squares a pawn hits from the offset `at`, for a pawn that moves by `up`.
fn ring_pawn(x: i64, y: i64, up: i64) -> u8 {
    [x - 1, x + 1]
        .iter()
        .fold(0, |m, &x| m | (1u16 << ring_index(x, y + up)) as u8)
}

/// Reports one check: the piece, where it stands, where it checks from, whether it leaps, and
/// a test of whether it is safe there.
type NoteCheck<'a> =
    &'a mut dyn FnMut(Piece, (i64, i64), (i64, i64), bool, &mut dyn FnMut() -> bool);

/// The [`Escapes`] of `king` from the checks of `them` that `each_check` reports, to which this
/// adds those by pawns and those a piece uncovers by moving off a line.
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
    let up = if them == PlayerColor::White { 1 } else { -1 };
    let pawn = Piece::new(PieceType::Pawn, them);
    // Everything looked up below is within three squares of the king.
    let tiles = game.board.get_neighborhood(kx, ky);
    let (tx, ty) = tile_coords(kx, ky);
    let piece_at = |x: i64, y: i64| {
        let (cx, cy) = tile_coords(x, y);
        tiles[((cy - ty + 1) * 3 + cx - tx + 1) as usize]
            .and_then(|t| t.get_piece(local_index(x, y)))
    };
    let is_pawn = |x: i64, y: i64| piece_at(x, y) == Some(pawn);
    // Pawns that may guard a ring square, as offsets from the king.
    let mut pawns: ArrayVec<(i64, i64), 15> = Default::default();
    for (n, tile) in tiles.iter().enumerate() {
        let Some(t) = tile else { continue };
        let mut bits = t.occ_pawns & if up > 0 { t.occ_white } else { t.occ_black };
        let (x0, y0) = (
            (tx + n as i64 % 3 - 1) * 8 - kx,
            (ty + n as i64 / 3 - 1) * 8 - ky,
        );
        while bits != 0 {
            let i = i64::from(bits.trailing_zeros());
            bits &= bits - 1;
            let (x, y) = (x0 + i % 8, y0 + i / 8);
            if x.abs() <= 2 && (y + up).abs() <= 1 {
                pawns.push((x, y));
            }
        }
    }
    let at = |i: usize| (kx + RING[i].0, ky + RING[i].1);

    // Built on the first check: the squares it could step to, those guarded now, and what
    // each piece that is near enough guards.
    struct Around {
        open: u8,
        /// Squares with a piece of `them`.
        theirs: u8,
        held: u8,
        by_piece: SmallVec<[(i64, i64, Piece, u8); 32]>,
    }
    let look = LazyCell::new(|| {
        let (min_x, max_x, min_y, max_y) = get_coord_bounds();
        let mut a = Around {
            open: 0,
            theirs: 0,
            held: 0,
            by_piece: SmallVec::new(),
        };
        let mut odd = false;
        for &(x, y, p) in pieces.iter().filter(|p| p.2.color() == them) {
            let m = ring_hits(game, p, (x, y), king, king);
            a.held |= m;
            a.by_piece.push((x, y, p, m));
            odd |= matches!(
                p.piece_type(),
                PieceType::Rose | PieceType::Huygen | PieceType::Knightrider
            );
        }
        for &(x, y) in pawns.iter() {
            a.held |= ring_pawn(x, y, up);
        }
        for i in 0..8 {
            let (x, y) = at(i);
            let on = piece_at(x, y);
            if (min_x..=max_x).contains(&x)
                && (min_y..=max_y).contains(&y)
                && on.is_none_or(|p| p.color() == them)
            {
                a.open |= 1 << i;
                a.theirs |= u8::from(on.is_some()) << i;
                if odd && a.held >> i & 1 == 0 {
                    let c = Coordinate::new(x, y);
                    let far = is_square_attacked(&game.board, &c, them, idx);
                    a.held |= u8::from(far) << i;
                }
            }
        }
        a
    });
    // Squares left once `piece` has gone from `from` and its check hits `covers`. It no longer
    // guards what it left behind, unless another does too.
    let left = |piece: Piece, from: (i64, i64), covers: u8| -> u8 {
        let a = &*look;
        let free = a.open & !covers;
        let gone = match a.by_piece.iter().find(|p| (p.0, p.1) == from) {
            Some(p) => p.3,
            None if piece == pawn => ring_pawn(from.0 - kx, from.1 - ky, up),
            None => 0,
        };
        let mut lost = free & a.held & gone;
        if lost != 0 {
            for &(x, y, p, m) in a.by_piece.iter().filter(|p| (p.0, p.1) != from) {
                // One lined up with it may have stood behind it.
                let (dx, dy) = ((x - from.0).abs(), (y - from.1).abs());
                let behind = (dx == 0 || dy == 0 || dx == dy)
                    && matches_mask(p.piece_type(), ORTHO_MASK | DIAG_MASK);
                lost &= !if behind {
                    ring_hits(game, p, (x, y), king, from)
                } else {
                    m
                };
            }
            let others = pawns.iter().filter(|&&(x, y)| (kx + x, ky + y) != from);
            lost &= !others.fold(0, |m, &(x, y)| m | ring_pawn(x, y, up));
        }
        free & (!a.held | lost)
    };

    let mut fewest: [Option<u32>; 2] = [None; 2];
    let mut note = |piece: Piece,
                    from: (i64, i64),
                    s: (i64, i64),
                    leaps: bool,
                    is_safe: &mut dyn FnMut() -> bool| {
        let near = RING.iter().position(|&(dx, dy)| (kx + dx, ky + dy) == s);
        let f = &mut fewest[usize::from(!leaps && near.is_none())];
        if *f == Some(0) {
            return;
        }
        let (vx, vy) = (s.0 - kx, s.1 - ky);
        let covers = if vx.abs().max(vy.abs()) > 5 {
            // Down a line to the king, or a knightrider's last hop but one.
            let on_line = vx == 0 || vy == 0 || vx.abs() == vy.abs();
            if on_line {
                line_of(ring_index(vx.signum(), vy.signum()) as usize)
            } else {
                0
            }
        } else if piece == pawn {
            ring_pawn(vx, vy, up)
        } else {
            // Between a check square and the ring there is nothing but ring squares.
            let mut m = ring_leaps(piece.piece_type(), offset_index(vx, vy));
            let full = !look.open | look.theirs;
            let rays = &RING_RAYS[offset_index(vx, vy)];
            let diagonal = matches_mask(piece.piece_type(), DIAG_MASK).then_some(&rays[..4]);
            let straight = matches_mask(piece.piece_type(), ORTHO_MASK).then_some(&rays[4..]);
            for ray in diagonal.into_iter().chain(straight).flatten() {
                for &q in ray.iter().take_while(|&&q| q < 8) {
                    m |= 1 << q;
                    if full >> q & 1 != 0 && at(q as usize) != from {
                        break;
                    }
                }
            }
            m
        };
        let to = left(piece, from, covers);
        let n = to.count_ones();
        // Next to the king, which attacks that square, the exchange decides, unless the king
        // can just take.
        let mut stays = || match near {
            Some(i) => to >> i & 1 == 0 && holds(game, piece, from, s),
            None => is_safe(),
        };
        if f.is_none_or(|f| n < f) && stays() {
            *f = Some(n);
        }
    };
    each_check(&mut note);
    for sx in [kx - 1, kx + 1] {
        let (sy, py) = (ky - up, ky - 2 * up);
        let from = match piece_at(sx, sy) {
            None => Some(sx).filter(|&x| is_pawn(x, py)),
            Some(p) if p.color() == them.opponent() => {
                [sx - 1, sx + 1].into_iter().find(|&x| is_pawn(x, py))
            }
            _ => None,
        };
        if let Some(x) = from {
            note(pawn, (x, py), (sx, sy), true, &mut || true);
        }
    }

    for (i, &(d, _, color, pt)) in king_rays.iter().enumerate() {
        let (dx, dy) = RING[i];
        if color != them || (pt == PieceType::Pawn && dx == 0) {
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
        let slides = if dx == 0 || dy == 0 {
            ORTHO_MASK
        } else {
            DIAG_MASK
        };
        if let Some((_, packed)) = line.and_then(|l| l.find_nearest(start, step)) {
            let behind = Piece::from_packed(packed);
            if behind.color() == them && matches_mask(behind.piece_type(), slides) {
                // The line hits the square before the king and the one after it.
                let n = left(Piece::new(pt, them), (x, y), line_of(i)).count_ones();
                fewest[0] = Some(fewest[0].map_or(n, |f| f.min(n)));
            }
        }
    }
    fewest.iter().any(Option::is_some).then(|| {
        let now = (look.open & !look.held).count_ones();
        Escapes { now, left: fewest }
    })
}
