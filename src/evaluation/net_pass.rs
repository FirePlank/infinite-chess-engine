//! The pass over the board that gathers what the board net reads, and nothing else: the
//! inputs it was trained on and the notes its relation rows need.

use super::base::{
    self, EMPTY_RAY, EvaluationTracer, effective_phase, king_rays_from_indices,
    king_rays_with_tactics, pawn_net_inputs, safe_check_units,
};
use crate::attacks::{is_diag_slider, is_ortho_slider};
use crate::board::{Coordinate, Piece, PieceType, PlayerColor};
use crate::eval_net::features::{KingExposure, SliderRays, summarize_rays};
use crate::eval_net::{EvalNetInputs, FeatureCollector};
use crate::game::GameState;

/// The squares of tile (`cx`, `cy`) within two steps of `k`.
#[inline(always)]
fn near(k: Coordinate, cx: i64, cy: i64) -> u64 {
    // The first and last of the five lines, counted from the tile's own first.
    let (x, y) = (k.x.wrapping_sub(cx * 8 + 2), k.y.wrapping_sub(cy * 8 + 2));
    if !(-4..=7).contains(&x) || !(-4..=7).contains(&y) {
        return 0;
    }
    let line = |a: i64| (0xFFu64 >> (3 - a).max(0)) & (0xFF << a.max(0));
    let (files, ranks) = (line(x), line(y));
    let mut m = 0;
    for r in 0..8 {
        if ranks >> r & 1 != 0 {
            m |= files << (8 * r);
        }
    }
    m
}

/// Fills `fc` with the board net's inputs for `game`, in which both sides have a royal.
pub fn gather(game: &GameState, fc: &mut FeatureCollector) {
    let royals = [game.white_royals.as_slice(), game.black_royals.as_slice()];
    let kings = royals.map(|r| r[0]);
    let mut n = EvalNetInputs::default();
    let (mut sliders, mut exposure) = (SliderRays::default(), KingExposure::default());
    let mut near_king = [-1; 2];
    let mut promo = [i64::MAX; 2];
    let mut shades = [[false; 2]; 2];
    let indices = &game.spatial_indices;

    base::EVAL_PIECE_LIST.with(|list| {
        // One evaluation runs at a time per thread, and nothing below starts another.
        let pieces = unsafe { &mut *list.get() };
        pieces.clear();
        for (cx, cy, tile) in game.board.tiles.iter() {
            if tile.occ_all == 0 {
                continue;
            }
            let neutral = tile.occ_all & !(tile.occ_white | tile.occ_black);
            if neutral != 0 {
                let mut bits = neutral;
                while bits != 0 {
                    let pt = Piece::from_packed(tile.piece[bits.trailing_zeros() as usize]);
                    bits &= bits - 1;
                    let void = pt.piece_type() == PieceType::Void;
                    n.void_count += i32::from(void);
                    n.wall_count += i32::from(void || pt.piece_type() == PieceType::Obstacle);
                }
            }
            for (c, own) in [tile.occ_white, tile.occ_black].into_iter().enumerate() {
                near_king[c] += (near(kings[c], cx, cy) & (own | neutral)).count_ones() as i32;
                if own == 0 {
                    continue;
                }
                n.diag_sliders[c] += (tile.occ_diag_sliders & own).count_ones() as i32;
                n.ortho_sliders[c] += (tile.occ_ortho_sliders & own).count_ones() as i32;
                n.non_pawn_non_royal[c] += (own & !tile.occ_pawns).count_ones() as i32;

                // Pawns of one rank are equally far from promotion.
                let mut pawns = tile.occ_pawns & own;
                while pawns != 0 {
                    let r = pawns.trailing_zeros() / 8;
                    pawns &= !(0xFF << (8 * r));
                    let y = cy * 8 + i64::from(r);
                    let (from, to) = if c == 0 {
                        (y, game.white_promo_rank_for(y))
                    } else {
                        (game.black_promo_rank_for(y), y)
                    };
                    // An extreme rank stands for none ahead: compare first.
                    if from < to {
                        promo[c] = promo[c].min(to - from);
                    }
                }
            }

            let mut bits = (tile.occ_white | tile.occ_black) & !tile.occ_pawns;
            let lines = tile.occ_diag_sliders | tile.occ_ortho_sliders;
            while bits != 0 {
                let i = bits.trailing_zeros() as usize;
                bits &= bits - 1;
                let piece = Piece::from_packed(tile.piece[i]);
                let (x, y) = (cx * 8 + (i % 8) as i64, cy * 8 + (i / 8) as i64);
                pieces.push((x, y, piece));
                if lines >> i & 1 == 0 {
                    continue;
                }
                let (pt, own) = (piece.piece_type(), piece.color());
                exposure.add(own, pt);
                if pt == PieceType::Bishop {
                    let c = usize::from(own != PlayerColor::White);
                    n.bishops[c] += 1;
                    shades[c][((x + y) % 2 != 0) as usize] = true;
                }
                // Both ends of a line share one binary search.
                if is_ortho_slider(pt) {
                    if let Some(l) = indices.rows.get(&y) {
                        let (f, b) = l.neighbors(x);
                        sliders.add(own, x, f);
                        sliders.add(own, x, b);
                        fc.slider_hits(own, pt, [f, b], |c| (c, y));
                    }
                    if let Some(l) = indices.cols.get(&x) {
                        let (f, b) = l.neighbors(y);
                        sliders.add(own, y, f);
                        sliders.add(own, y, b);
                        fc.slider_hits(own, pt, [f, b], |c| (x, c));
                    }
                }
                if is_diag_slider(pt) {
                    if let Some(l) = indices.diag1.get(&(x - y)) {
                        let (f, b) = l.neighbors(x);
                        sliders.add(own, x, f);
                        sliders.add(own, x, b);
                        fc.slider_hits(own, pt, [f, b], |c| (c, c - (x - y)));
                    }
                    if let Some(l) = indices.diag2.get(&(x + y)) {
                        let (f, b) = l.neighbors(x);
                        sliders.add(own, x, f);
                        sliders.add(own, x, b);
                        fc.slider_hits(own, pt, [f, b], |c| (c, x + y - c));
                    }
                }
            }
        }

        let mut first = [[EMPTY_RAY; 8]; 2];
        for (c, own) in [PlayerColor::White, PlayerColor::Black]
            .into_iter()
            .enumerate()
        {
            let k = kings[c];
            // The first royal also reads pins and discovered-check setups.
            let (rays, _, tactics) =
                king_rays_with_tactics(indices, k.x, k.y, own, |s, p| fc.king_line(own, s, p));
            n.king_tactics[c] = tactics;
            safe_check_units(game, &k, own, &rays, pieces, Some(&mut fc.checkers[c]));
            // The summaries take each direction's nearest piece over every royal.
            let mut nearest = rays;
            for k in &royals[c][1..] {
                let (r, _) = king_rays_from_indices(indices, k.x, k.y, own);
                for (a, b) in nearest.iter_mut().zip(r) {
                    if b.0 < a.0 {
                        *a = b;
                    }
                }
            }
            (
                n.ray_open[c],
                n.ray_enemy_min_dist[c],
                n.ray_enemy_value[c],
                n.ray_cover[c],
            ) = summarize_rays(&nearest[..4], own);
            (
                n.ortho_open[c],
                n.ortho_enemy_min_dist[c],
                n.ortho_enemy_value[c],
                n.ortho_cover[c],
            ) = summarize_rays(&nearest[4..], own);
            first[c] = rays;
            n.non_pawn_non_royal[c] -= royals[c].len() as i32;
            n.bishop_pair[c] = i32::from(shades[c][0] && shades[c][1]);
            // `i64::MAX`, no pawn on its way, reads as far.
            n.promo_dist[c] = promo[c].clamp(1, 100) as i32;
        }
        n.king_exposure = exposure.finish([Some(&first[0]), Some(&first[1])], near_king);
    });
    n.slider_rays = sliders.0;
    n.phase = effective_phase(game.total_phase, game.initial_phase);
    n.king_dist = (kings[0].x - kings[1].x)
        .abs()
        .max((kings[0].y - kings[1].y).abs())
        .min(255) as i32;
    pawn_net_inputs(game, n.phase, fc);
    fc.record_inputs(&n);
}
