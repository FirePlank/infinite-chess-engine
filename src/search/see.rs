use crate::board::{Coordinate, Piece, PieceType, PlayerColor};
use crate::game::GameState;
use crate::moves::Move;

/// Hop cap for knightrider rays, matching `is_square_attacked`'s own limit.
const KNIGHTRIDER_SEE_HOPS: i64 = 20;

/// Tests if SEE value of move is >= threshold.
/// Uses early cutoffs to avoid full SEE calculation when possible.
#[inline(always)]
pub(crate) fn see_ge(game: &GameState, m: &Move, threshold: i32) -> bool {
    let mover_color = m.piece.color();

    // Material won before any recapture: the captured piece plus any promotion gain.
    // A promotion leaves the promoted piece on the square, so that is what is at risk.
    let captured_val = if game.is_en_passant(m) {
        game.get_piece_value(PieceType::Pawn, mover_color.opponent())
    } else {
        match game.board.get_piece(m.to.x, m.to.y) {
            Some(p) => game.get_piece_value(p.piece_type(), p.color()),
            None => 0,
        }
    };
    let (promo_gain, mover_val) = match m.promotion {
        Some(promo) => {
            let pv = game.get_piece_value(promo, mover_color);
            (
                pv - game.get_piece_value(m.piece.piece_type(), mover_color),
                pv,
            )
        }
        None => (0, game.get_piece_value(m.piece.piece_type(), mover_color)),
    };
    let victim_val = captured_val + promo_gain;
    let attacker_val = mover_val;

    // Early cutoff 1: if the move cannot reach the threshold even when the moved
    // piece is never recaptured, fail. For a quiet move victim_val == 0, so any
    // positive threshold fails here without touching the board.
    let swap = victim_val - threshold;
    if swap < 0 {
        return false;
    }

    // Early cutoff 2: if we still meet the threshold even after losing the moved
    // piece, pass.
    let swap = attacker_val - swap;
    if swap <= 0 {
        return true;
    }

    // Need full SEE for complex cases
    static_exchange_eval_impl(game, m, threshold) >= threshold
}

/// Net material gain in centipawns for the side to move if both sides capture
/// optimally on `m`'s destination square. Once it is sure to be below `floor` an upper
/// bound that is also below it is returned instead.
pub(crate) fn static_exchange_eval_impl(game: &GameState, m: &Move, floor: i32) -> i32 {
    let target_x = m.to.x;
    let target_y = m.to.y;

    // Material captured by the move itself. 0 for a quiet (non-capturing) move
    // (SEE then measures whether the moved piece can be safely placed on the
    // target square); a pawn for en passant (whose victim sits off m.to).
    let captured_val = if game.is_en_passant(m) {
        game.get_piece_value(PieceType::Pawn, m.piece.color().opponent())
    } else {
        match game.board.get_piece(m.to.x, m.to.y) {
            Some(p) => game.get_piece_value(p.piece_type(), p.color()),
            None => 0,
        }
    };

    // The piece that ends up standing on the target square (and is thus exposed
    // to recapture). For a promotion this is the promoted piece, not the pawn,
    // and the promotion is itself an immediate material gain.
    let mover_color = m.piece.color();
    let (promo_gain, mover_val) = match m.promotion {
        Some(promo) => {
            let pv = game.get_piece_value(promo, mover_color);
            (
                pv - game.get_piece_value(m.piece.piece_type(), mover_color),
                pv,
            )
        }
        None => (0, game.get_piece_value(m.piece.piece_type(), mover_color)),
    };

    /// Represents an attacker looking on the target square.
    #[derive(Clone, Copy, Debug)]
    struct Attacker {
        value: i32,
        color: PlayerColor,
        pos: Coordinate,
        ray_idx: Option<usize>,
        is_royal: bool,
    }

    // 1. Initial State
    let mut gain: [i32; 32] = [0; 32];
    let mut depth = 1;
    gain[0] = captured_val + promo_gain;

    let mut side = mover_color;
    let mut occ_val = mover_val;

    // An enemy piece that can recapture leaves us at most this: the recapture comes from it
    // or a cheaper one, and all we can win back is the piece that made it.
    let bound = |value: i32, color: PlayerColor| {
        let left = gain[0] - mover_val + value;
        (color != mover_color && left < floor).then_some(left)
    };

    // 2. Active Attacker Collection
    // We use a SmallVec for the active attackers (those we've already found)
    let mut attackers: smallvec::SmallVec<[Attacker; 32]> = smallvec::SmallVec::new();

    // Directions for 16-ray lazy discovery
    // 0-3 Ortho, 4-7 Diag, 8-15 Knightrider
    use crate::attacks::*;
    static RAY_DIRS: [(i64, i64); 16] = [
        (1, 0),
        (-1, 0),
        (0, 1),
        (0, -1),
        (1, 1),
        (1, -1),
        (-1, 1),
        (-1, -1),
        (1, 2),
        (1, -2),
        (2, 1),
        (2, -1),
        (-1, 2),
        (-1, -2),
        (-2, 1),
        (-2, -1),
    ];

    // A. 3x3 Neighborhood Bitboard Scan (Covers all pawns, knights, kings, and exotic leapers)
    // This is O(1) and covers most tactic-heavy areas.
    let neighborhood = game.board.get_neighborhood(target_x, target_y);
    let local_idx = crate::tiles::local_index(target_x, target_y);
    use crate::tiles::masks;

    const NEAR_MASK: PieceTypeMask = KNIGHT_MASK
        | KING_MASK
        | CAMEL_MASK
        | GIRAFFE_MASK
        | ZEBRA_MASK
        | HAWK_MASK
        | 1 << PieceType::Pawn as u8;

    for (n, maybe_tile) in neighborhood.iter().enumerate() {
        let Some(tile) = maybe_tile else { continue };
        let occ = tile.occ_all;
        let types = tile.type_mask_white | tile.type_mask_black;
        let close = occ & masks::CLOSE_MASKS[local_idx][n];
        if types & NEAR_MASK == 0 || close == 0 && types & masks::FAR_LEAPERS == 0 {
            continue;
        }

        let (tx, ty) = crate::tiles::tile_coords(target_x, target_y);
        let nx = tx + (n as i64 % 3) - 1;
        let ny = ty + (n as i64 / 3) - 1;

        for (masks, req_mask) in masks::LEAPERS {
            if types & req_mask == 0 {
                continue;
            }
            let mut bits = occ & masks[local_idx][n];
            while bits != 0 {
                let i = bits.trailing_zeros() as usize;
                bits &= bits - 1;
                let p = Piece::from_packed(tile.piece[i]);
                if matches_mask(p.piece_type(), req_mask) {
                    let pos = Coordinate::new(nx * 8 + (i % 8) as i64, ny * 8 + (i / 8) as i64);
                    if pos != m.from {
                        let value = game.get_piece_value(p.piece_type(), p.color());
                        let is_royal = p.piece_type().is_royal();
                        if !is_royal && let Some(left) = bound(value, p.color()) {
                            return left;
                        }
                        attackers.push(Attacker {
                            value,
                            color: p.color(),
                            pos,
                            ray_idx: None,
                            is_royal,
                        });
                    }
                }
            }
        }

        // Special Case: Pawns (they attack differently for White vs Black)
        for (color, mask) in [
            (
                PlayerColor::White,
                masks::pawn_attacker_masks(true)[local_idx][n],
            ),
            (
                PlayerColor::Black,
                masks::pawn_attacker_masks(false)[local_idx][n],
            ),
        ] {
            let mut bits = (if color == PlayerColor::White {
                tile.occ_white
            } else {
                tile.occ_black
            }) & tile.occ_pawns
                & mask;
            while bits != 0 {
                let i = bits.trailing_zeros() as usize;
                bits &= bits - 1;
                let pos = Coordinate::new(nx * 8 + (i % 8) as i64, ny * 8 + (i / 8) as i64);
                if pos != m.from {
                    let value = game.get_piece_value(PieceType::Pawn, color);
                    if let Some(left) = bound(value, color) {
                        return left;
                    }
                    attackers.push(Attacker {
                        value,
                        color,
                        pos,
                        ray_idx: None,
                        is_royal: false,
                    });
                }
            }
        }
    }

    // Huygens attack from prime distances off the 3x3 tile scan, so without this they
    // neither attack nor defend in an exchange. (Roses measured too slow to add here.)
    let idx = &game.spatial_indices;
    if idx.has_huygen.iter().any(|&h| h) {
        const BITS: u32 = 1u32 << (PieceType::Huygen as u8);
        let target = Coordinate::new(target_x, target_y);
        for (cx, cy, tile) in game.board.tiles.iter() {
            if (tile.type_mask_white | tile.type_mask_black) & BITS == 0 {
                continue;
            }
            // Huygens jump along ranks and files only: just the target's row and column.
            let (x0, y0) = (cx * 8, cy * 8);
            if !(x0..x0 + 8).contains(&target_x) && !(y0..y0 + 8).contains(&target_y) {
                continue;
            }
            let mut bits = tile.occ_white | tile.occ_black;
            while bits != 0 {
                let i = bits.trailing_zeros() as usize;
                bits &= bits - 1;
                let p = Piece::from_packed(tile.piece[i]);
                if p.piece_type() != PieceType::Huygen {
                    continue;
                }
                let pos = Coordinate::new(cx * 8 + (i % 8) as i64, cy * 8 + (i / 8) as i64);
                if pos != m.from
                    && (pos.x == target_x || pos.y == target_y)
                    && crate::moves::is_piece_attacking_square(
                        &game.board,
                        &p,
                        &pos,
                        &target,
                        idx,
                        &game.game_rules,
                    )
                {
                    attackers.push(Attacker {
                        value: game.get_piece_value(p.piece_type(), p.color()),
                        color: p.color(),
                        pos,
                        ray_idx: None,
                        is_royal: false,
                    });
                }
            }
        }
    }

    // B. Lazy Ray Discovery (Sliding Pieces + Distant Knights/Kings)
    // We only find the FIRST blocker on each ray. One scan per line yields both of its
    // rays; each line is looked up when its first ray comes up.
    let mut slider_first: [Option<(i64, i64, Piece)>; 8] = [None; 8];
    let (k1, k2) = (target_x - target_y, target_x + target_y);
    let at = |e: crate::moves::LineEnd, to_xy: &dyn Fn(i64) -> (i64, i64)| {
        e.map(|(c, packed)| {
            let (x, y) = to_xy(c);
            (x, y, Piece::from_packed(packed))
        })
    };
    let riders = game.spatial_indices.has_knightrider;
    let rays = if riders[0] || riders[1] { 16 } else { 8 };
    for (r, &(dx, dy)) in RAY_DIRS[..rays].iter().enumerate() {
        let mut found_pos: Option<(i64, i64, Piece)> = None;

        if r < 8 {
            match r {
                0 => {
                    if let Some(l) = idx.rows.get(&target_y) {
                        let (f, b) = l.neighbors(target_x);
                        slider_first[0] = at(f, &|c| (c, target_y));
                        slider_first[1] = at(b, &|c| (c, target_y));
                    }
                }
                2 => {
                    if let Some(l) = idx.cols.get(&target_x) {
                        let (f, b) = l.neighbors(target_y);
                        slider_first[2] = at(f, &|c| (target_x, c));
                        slider_first[3] = at(b, &|c| (target_x, c));
                    }
                }
                4 => {
                    if let Some(l) = idx.diag1.get(&k1) {
                        let (f, b) = l.neighbors(target_x);
                        slider_first[4] = at(f, &|c| (c, c - k1));
                        slider_first[7] = at(b, &|c| (c, c - k1));
                    }
                }
                5 => {
                    if let Some(l) = idx.diag2.get(&k2) {
                        let (f, b) = l.neighbors(target_x);
                        slider_first[5] = at(f, &|c| (c, k2 - c));
                        slider_first[6] = at(b, &|c| (c, k2 - c));
                    }
                }
                _ => {}
            }
            found_pos = slider_first[r];
        } else {
            // Knightrider Rays. Capped at the same hop count `is_square_attacked`
            // uses, so the exchange and the legality check agree on who attacks.
            let mut k = 1;
            while k <= KNIGHTRIDER_SEE_HOPS {
                let x = target_x + dx * k;
                let y = target_y + dy * k;
                // Optimization: Tile boundary check
                if let Some(p) = game.board.get_piece(x, y) {
                    found_pos = Some((x, y, p));
                    break;
                }
                k += 1;
            }
        }

        if let Some((vx, vy, p)) = found_pos {
            // When the mover is itself the first blocker, a piece behind it x-rays the
            // target once it leaves, so look past the mover rather than dropping the
            // ray.
            let (vx, vy, p) = if Coordinate::new(vx, vy) == m.from {
                let behind = if r < 8 {
                    game.spatial_indices
                        .find_first_blocker(m.from.x, m.from.y, dx, dy)
                } else {
                    let mut nb = None;
                    let mut k = 1;
                    while k <= KNIGHTRIDER_SEE_HOPS {
                        let x = m.from.x + dx * k;
                        let y = m.from.y + dy * k;
                        if let Some(np) = game.board.get_piece(x, y) {
                            nb = Some((x, y, np));
                            break;
                        }
                        k += 1;
                    }
                    nb
                };
                match behind {
                    Some(b) => b,
                    None => continue,
                }
            } else {
                (vx, vy, p)
            };

            let pos = Coordinate::new(vx, vy);
            // Already in the exchange from the leaper/pawn scan: give it this ray, so the
            // slider behind it joins once it has recaptured.
            if let Some(a) = attackers
                .iter_mut()
                .find(|a| a.pos == pos && a.ray_idx.is_none())
            {
                a.ray_idx = Some(r);
                continue;
            }
            let pt = p.piece_type();
            let dist = (vx - target_x).abs().max((vy - target_y).abs());

            let can_attack = if r < 4 {
                is_ortho_slider(pt) || (dist == 1 && attacks_like_king(pt))
            } else if r < 8 {
                is_diag_slider(pt) || (dist == 1 && attacks_like_king(pt))
            } else {
                pt == PieceType::Knightrider || (dist == 1 && attacks_like_knight(pt))
            };

            if can_attack {
                // Avoid double-counting a piece already added by the 3x3 scan.
                if dist > 8 || !attackers.iter().any(|a| a.pos == pos) {
                    let value = game.get_piece_value(pt, p.color());
                    if !pt.is_royal()
                        && let Some(left) = bound(value, p.color())
                    {
                        return left;
                    }
                    attackers.push(Attacker {
                        value,
                        color: p.color(),
                        pos,
                        ray_idx: Some(r),
                        is_royal: pt.is_royal(),
                    });
                }
            }
        }
    }

    // 3. Recapture Sequence Loop
    loop {
        side = side.opponent();
        if depth >= 32 {
            break;
        }

        let mut best_i: Option<usize> = None;
        let mut best_val = i32::MAX;

        for i in 0..attackers.len() {
            let a = &attackers[i];
            // A royal goes last whatever its value: a Checkmate king is worth less than a knight.
            let key = if a.is_royal { i32::MAX - 1 } else { a.value };
            if a.color == side && key < best_val {
                best_val = key;
                best_i = Some(i);
            }
        }

        if let Some(i) = best_i {
            // A royal cannot recapture into a defended square, so any remaining enemy
            // attacker ends the exchange here.
            if attackers[i].is_royal && attackers.iter().any(|a| a.color == side.opponent()) {
                break;
            }

            let chosen = attackers.swap_remove(i);
            gain[depth] = occ_val - gain[depth - 1];
            occ_val = chosen.value;

            // X-Ray Discovery!
            if let Some(r) = chosen.ray_idx {
                let (dx, dy) = RAY_DIRS[r];
                let mut next_blocker: Option<(i64, i64, Piece)> = None;

                if r < 8 {
                    next_blocker =
                        game.spatial_indices
                            .find_first_blocker(chosen.pos.x, chosen.pos.y, dx, dy);
                } else if game.spatial_indices.has_knightrider[0]
                    || game.spatial_indices.has_knightrider[1]
                {
                    let mut k = 1;
                    while k <= KNIGHTRIDER_SEE_HOPS {
                        let nx = chosen.pos.x + dx * k;
                        let ny = chosen.pos.y + dy * k;
                        if let Some(np) = game.board.get_piece(nx, ny) {
                            next_blocker = Some((nx, ny, np));
                            break;
                        }
                        k += 1;
                    }
                }

                if let Some((nx, ny, np)) = next_blocker {
                    let npt = np.piece_type();
                    let can_xray = if r < 4 {
                        is_ortho_slider(npt)
                    } else if r < 8 {
                        is_diag_slider(npt)
                    } else {
                        npt == PieceType::Knightrider
                    };

                    if can_xray {
                        attackers.push(Attacker {
                            value: game.get_piece_value(npt, np.color()),
                            color: np.color(),
                            pos: Coordinate::new(nx, ny),
                            ray_idx: Some(r),
                            is_royal: npt.is_royal(),
                        });
                    }
                }
            }
            depth += 1;
        } else {
            break;
        }
    }

    // 4. Negamax to find optimal outcome
    while depth > 1 {
        depth -= 1;
        gain[depth - 1] = -std::cmp::max(-gain[depth - 1], gain[depth]);
    }
    gain[0]
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::board::{Coordinate, Piece, PieceType, PlayerColor};
    use crate::game::GameState;
    use crate::moves::Move;

    fn create_test_game() -> GameState {
        GameState::new()
    }

    fn create_test_game_from_icn(icn: &str) -> GameState {
        let mut game = create_test_game();
        game.setup_position_from_icn(icn);
        game
    }

    #[test]
    fn test_see_simple_pawn_takes_pawn() {
        let mut game = create_test_game_from_icn("w (8;q|1;q) P4,4|p5,5");
        game.turn = PlayerColor::White;

        let m = Move::new(
            Coordinate::new(4, 4),
            Coordinate::new(5, 5),
            Piece::new(PieceType::Pawn, PlayerColor::White),
        );

        let see_val = static_exchange_eval_impl(&game, &m, i32::MIN);
        assert_eq!(see_val, 100, "Pawn takes pawn should yield 100 cp");
    }

    #[test]
    fn test_see_queen_takes_defended_pawn() {
        let mut game = create_test_game_from_icn("w (8;q|1;q) Q4,4|p5,5|p6,6");
        game.turn = PlayerColor::White;

        let m = Move::new(
            Coordinate::new(4, 4),
            Coordinate::new(5, 5),
            Piece::new(PieceType::Queen, PlayerColor::White),
        );

        let see_val = static_exchange_eval_impl(&game, &m, i32::MIN);
        // Queen takes pawn (+100), then pawn takes queen (-1350), net = -1250
        assert!(
            see_val < 0,
            "Queen taking defended pawn should be negative: {}",
            see_val
        );
    }

    #[test]
    fn test_see_ge_threshold_pass() {
        let mut game = create_test_game_from_icn("w (8;q|1;q) P4,4|q5,5");
        game.turn = PlayerColor::White;

        let m = Move::new(
            Coordinate::new(4, 4),
            Coordinate::new(5, 5),
            Piece::new(PieceType::Pawn, PlayerColor::White),
        );

        // Pawn takes queen = +1350, easily passes threshold 0
        assert!(see_ge(&game, &m, 0));
        assert!(see_ge(&game, &m, 1000));
    }

    #[test]
    fn test_see_ge_threshold_fail() {
        let mut game = create_test_game_from_icn("w (8;q|1;q) Q4,4|p5,5");
        game.turn = PlayerColor::White;

        let m = Move::new(
            Coordinate::new(4, 4),
            Coordinate::new(5, 5),
            Piece::new(PieceType::Queen, PlayerColor::White),
        );

        // Queen takes pawn = +100, but very high threshold should fail
        assert!(!see_ge(&game, &m, 500));
    }

    #[test]
    fn test_see_no_capture_returns_zero() {
        let mut game = create_test_game_from_icn("w (8;q|1;q) R4,4");
        game.turn = PlayerColor::White;

        let m = Move::new(
            Coordinate::new(4, 4),
            Coordinate::new(4, 5), // Empty square
            Piece::new(PieceType::Rook, PlayerColor::White),
        );

        let see_val = static_exchange_eval_impl(&game, &m, i32::MIN);
        assert_eq!(see_val, 0, "Non-capture should return 0");
    }

    #[test]
    fn test_see_quiet_safe_thresholds() {
        // Rook to an empty, unattacked square: SEE == 0, and see_ge reflects that
        // a quiet move can never *gain* material.
        let mut game = create_test_game_from_icn("w (8;q|1;q) R5,1");
        game.turn = PlayerColor::White;
        let m = Move::new(
            Coordinate::new(5, 1),
            Coordinate::new(5, 5),
            Piece::new(PieceType::Rook, PlayerColor::White),
        );
        assert_eq!(static_exchange_eval_impl(&game, &m, i32::MIN), 0);
        assert!(see_ge(&game, &m, 0), "Safe quiet move meets threshold 0");
        assert!(!see_ge(&game, &m, 1), "Quiet move can never gain material");
    }

    #[test]
    fn test_see_quiet_hanging_piece() {
        // White rook moves to an empty square attacked by a black pawn with no
        // white defender: the rook is lost for nothing.
        let mut game = create_test_game_from_icn("w (8;q|1;q) R5,1|p6,6");
        game.turn = PlayerColor::White;
        let m = Move::new(
            Coordinate::new(5, 1),
            Coordinate::new(5, 5), // empty, attacked by p6,6
            Piece::new(PieceType::Rook, PlayerColor::White),
        );

        let rook = game.get_piece_value(PieceType::Rook, PlayerColor::White);
        assert_eq!(
            static_exchange_eval_impl(&game, &m, i32::MIN),
            -rook,
            "Quiet move hanging the rook to a pawn should be -rook"
        );
        assert!(
            !see_ge(&game, &m, 0),
            "Hanging quiet move must fail see_ge(>= 0)"
        );
        assert!(
            see_ge(&game, &m, -rook),
            "Hanging quiet move still meets a threshold equal to the loss"
        );
    }

    #[test]
    fn test_see_promotion_safe() {
        // Pawn promotes to a queen on a safe empty square: net gain ~ queen - pawn.
        let mut game = create_test_game_from_icn("w (8;q|1;q) P5,7");
        game.turn = PlayerColor::White;
        let mut m = Move::new(
            Coordinate::new(5, 7),
            Coordinate::new(5, 8),
            Piece::new(PieceType::Pawn, PlayerColor::White),
        );
        m.promotion = Some(PieceType::Queen);

        let q = game.get_piece_value(PieceType::Queen, PlayerColor::White);
        let p = game.get_piece_value(PieceType::Pawn, PlayerColor::White);
        assert_eq!(
            static_exchange_eval_impl(&game, &m, i32::MIN),
            q - p,
            "Safe promotion should net queen minus pawn"
        );
        assert!(see_ge(&game, &m, 0), "Safe promotion is winning");
    }

    #[test]
    fn test_see_promotion_hanging() {
        // Pawn promotes on a square attacked by a black pawn, undefended: we
        // promote (+queen-pawn) then lose the queen (-queen) => net -pawn.
        let mut game = create_test_game_from_icn("w (8;q|1;q) P5,7|p6,9");
        game.turn = PlayerColor::White;
        let mut m = Move::new(
            Coordinate::new(5, 7),
            Coordinate::new(5, 8),
            Piece::new(PieceType::Pawn, PlayerColor::White),
        );
        m.promotion = Some(PieceType::Queen);

        let p = game.get_piece_value(PieceType::Pawn, PlayerColor::White);
        assert_eq!(
            static_exchange_eval_impl(&game, &m, i32::MIN),
            -p,
            "Promotion hanging the new queen to a pawn nets -pawn"
        );
    }

    #[test]
    fn test_see_en_passant_wins_a_pawn() {
        use crate::game::EnPassantState;
        // Black pawn just double-pushed to (4,5); white pawn on (5,5) can capture
        // en passant to the empty square (4,6), winning the pawn (undefended).
        let mut game = create_test_game_from_icn("w (8;q|1;q) P5,5|p4,5");
        game.turn = PlayerColor::White;
        game.en_passant = Some(EnPassantState {
            square: Coordinate::new(4, 6),
            pawn_square: Coordinate::new(4, 5),
            hashed: true,
        });
        let m = Move::new(
            Coordinate::new(5, 5),
            Coordinate::new(4, 6),
            Piece::new(PieceType::Pawn, PlayerColor::White),
        );

        assert!(
            game.is_en_passant(&m),
            "move should be detected as en passant"
        );
        let p = game.get_piece_value(PieceType::Pawn, PlayerColor::White);
        assert_eq!(
            static_exchange_eval_impl(&game, &m, i32::MIN),
            p,
            "En passant should be valued as winning a pawn, not 0 (quiet)"
        );
        assert!(see_ge(&game, &m, 0));
        assert!(!see_ge(&game, &m, p + 1));
    }

    #[test]
    fn test_see_battery_xray_behind_mover() {
        // Doubled white rooks take a defended black rook: the rear rook x-rays through
        // the square the front one vacates to win the exchange. Without battery
        // discovery the rear rook is never seen and SEE collapses to 0.
        let mut game = create_test_game_from_icn("w (8;q|1;q) R5,5|R5,4|r5,8|r5,9");
        game.turn = PlayerColor::White;

        let m = Move::new(
            Coordinate::new(5, 5),
            Coordinate::new(5, 8),
            Piece::new(PieceType::Rook, PlayerColor::White),
        );

        let r = game.get_piece_value(PieceType::Rook, PlayerColor::White);
        assert_eq!(
            static_exchange_eval_impl(&game, &m, i32::MIN),
            r,
            "Rook battery should win a rook through the vacated square"
        );
        assert!(see_ge(&game, &m, 0));
    }

    #[test]
    fn test_see_ignores_pins() {
        // SEE is deliberately pin-blind: the pin maps it used to consult are built at
        // setup and never maintained by make/undo, so inside the tree they described
        // the root position. The white rook here is pinned and SEE still counts it.
        let mut game = create_test_game_from_icn("w (8;q|1;q) K1,1|R3,3|B1,5|b3,7|q3,8|k1,10|b6,6");
        game.turn = PlayerColor::White;

        let m = Move::new(
            Coordinate::new(1, 5),
            Coordinate::new(3, 7),
            Piece::new(PieceType::Bishop, PlayerColor::White),
        );

        assert_ne!(
            static_exchange_eval_impl(&game, &m, i32::MIN),
            0,
            "pins are ignored, so the pinned white rook still defends the bishop"
        );
    }

    #[test]
    fn test_see_piece_is_not_pinned_in_all_pieces_captured() {
        // The rook is not pinned under AllRoyalsCaptured, where the king is capturable.
        let mut game = create_test_game_from_icn(
            "w (8;q|1;q) allroyalscaptured K1,1|R3,3|B1,5|b3,7|q3,8|k1,10|b6,6",
        );
        game.turn = PlayerColor::White;

        let m = Move::new(
            Coordinate::new(1, 5),
            Coordinate::new(3, 7),
            Piece::new(PieceType::Bishop, PlayerColor::White),
        );

        assert_ne!(
            static_exchange_eval_impl(&game, &m, i32::MIN),
            0,
            "The black queen should not take the bishop, because the rook is not pinned to the king in AllPiecesCaptured."
        );
    }

    #[test]
    fn test_see_pinned_piece_can_recapture_on_same_line() {
        // The pin runs along the capture direction, so the white bishop may recapture
        // and the exchange is sound whether or not pins are modelled.
        let mut game = create_test_game_from_icn("w 1 (8;q|1;q) K0,4|R3,3|B1,5|b3,7|q3,8|k1,10");
        game.turn = PlayerColor::White;

        let m = Move::new(
            Coordinate::new(3, 3),
            Coordinate::new(3, 7),
            Piece::new(PieceType::Rook, PlayerColor::White),
        );

        let b = game.get_piece_value(PieceType::Bishop, PlayerColor::White);
        assert_eq!(
            static_exchange_eval_impl(&game, &m, i32::MIN),
            b,
            "The black queen should not take the bishop because the pinned white bishop can recapture the black queen, \
            as it is in the same direction as the pin."
        );
    }

    #[test]
    fn test_see_king_cannot_recapture_into_defense() {
        // Doubled black rooks recapture, and the white king cannot take back into a
        // still-defended square, so the exchange nets a rook for a pawn.
        let mut game = create_test_game_from_icn("w (8;q|1;q) R5,1|K4,5|p5,5|r5,8|r5,9");
        game.turn = PlayerColor::White;

        let m = Move::new(
            Coordinate::new(5, 1),
            Coordinate::new(5, 5),
            Piece::new(PieceType::Rook, PlayerColor::White),
        );

        let r = game.get_piece_value(PieceType::Rook, PlayerColor::White);
        let p = game.get_piece_value(PieceType::Pawn, PlayerColor::White);
        assert_eq!(
            static_exchange_eval_impl(&game, &m, i32::MIN),
            p - r,
            "King may not recapture into a defended square; rook is lost for a pawn"
        );
        assert!(!see_ge(&game, &m, 0));
    }

    /// Stopping early must never change which side of the threshold an exchange lands on.
    #[test]
    fn test_see_early_stop_agrees_with_the_full_exchange() {
        use crate::Variant::*;
        let (mut rng, mut stopped) = (1u64, 0);
        for v in [Classical, CoaIP, CoaIPNO, Space, Palace, Knightline] {
            let mut g = create_test_game_from_icn(v.starting_icn());
            for _ in 0..80 {
                let moves = g.get_pseudo_legal_moves();
                for m in &moves {
                    let full = static_exchange_eval_impl(&g, m, i32::MIN);
                    for t in [-700, -205, -75, -18, 0, 1, 150, 600] {
                        let quick = static_exchange_eval_impl(&g, m, t);
                        assert_eq!(quick >= t, full >= t, "{v:?} {m:?} {t}: {quick} {full}");
                        assert!(quick >= full, "not an upper bound");
                        stopped += i32::from(quick != full);
                    }
                }
                rng = rng
                    .wrapping_mul(6364136223846793005)
                    .wrapping_add(1442695040888963407);
                let Some(m) = moves.get((rng >> 33) as usize % moves.len().max(1)) else {
                    break;
                };
                let undo = g.make_move(m);
                if g.is_move_illegal() {
                    g.undo_move(m, undo);
                }
            }
        }
        assert!(stopped > 1000);
    }
}
