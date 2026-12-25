// Relation rows of a position (`--att`), for each view (mover's royal first, then the opponent's):
// attacks, safety, mobility, checks. Zone = ring of the piece around the view's royal x ahead/behind.
use apeiron::board::{Coordinate, Piece, PieceType, PlayerColor};
use apeiron::game::GameState;

pub const ATT: usize = 40 * 40 * 8; // attacker kind+side, target kind+side, target zone
pub const SAFE: usize = 40 * 18 * 8; // kind+side, cheapest attacker x defence, zone
pub const MOB: usize = 40 * 8 * 8; // kind+side, squares it reaches, zone
pub const CHK: usize = 40 * 2; // kind+side of a checking move, landing square safe or not
static ATT_OUT: std::sync::OnceLock<Mutex<(BufWriter<File>, BufWriter<File>, BufWriter<File>)>> =
    std::sync::OnceLock::new();

/// The board itself (`.pos`): turn, halfmove clock, en passant flag, piece count (u8 each), then per
/// piece x, y (i32, clamped) and type + 32 for Black, + 64 for neutral.
pub fn board_bytes(g: &GameState) -> Vec<u8> {
    let ps: Vec<_> = g.board.iter_all_pieces().take(255).collect();
    let mut o = vec![
        u8::from(g.turn == PlayerColor::Black),
        (g.halfmove_clock as u32).min(255) as u8,
        u8::from(g.en_passant.is_some()),
        ps.len() as u8,
    ];
    for (x, y, p) in ps {
        for c in [x, y] {
            o.extend_from_slice(&(c.clamp(i32::MIN as i64, i32::MAX as i64) as i32).to_le_bytes());
        }
        o.push(p.piece_type() as u8 + match p.color() {
            PlayerColor::White => 0,
            PlayerColor::Black => 32,
            PlayerColor::Neutral => 64,
        });
    }
    o
}

fn class(t: PieceType) -> usize {
    use PieceType::*;
    match t {
        Pawn => 1,
        King | RoyalQueen | RoyalCentaur => 5,
        Queen | Amazon | Chancellor => 4,
        Rook | Archbishop | Knightrider | Rose | Hawk => 3,
        _ => 2,
    }
}

fn attacks(g: &GameState, p: &Piece, a: &Coordinate, b: &Coordinate) -> bool {
    if p.piece_type() == PieceType::Knightrider {
        let (dx, dy) = ((b.x as i128 - a.x as i128).abs(), (b.y as i128 - a.y as i128).abs());
        return dx > 0
            && dy > 0
            && (dx == 2 * dy || dy == 2 * dx)
            && apeiron::moves::knightrider_path_clear(&g.board, a.x, a.y, b.x, b.y);
    }
    apeiron::moves::is_piece_attacking_square(&g.board, p, a, b, &g.spatial_indices, &g.game_rules)
}

pub fn relation_rows(pos: &GameState) -> [Vec<u16>; 2] {
    let ps: Vec<(Coordinate, Piece)> = pos
        .board
        .iter_colored()
        .filter(|(_, _, p)| (2..22).contains(&(p.piece_type() as usize)))
        .map(|(x, y, p)| (Coordinate::new(x, y), p))
        .collect();
    let n = ps.len();
    let mut out = [Vec::new(), Vec::new()];
    // Mobility: ray squares up to 7 per ray for sliders, all moves for the rest.
    let mut mob = vec![0usize; n];
    let mut checks = vec![[0usize; 2]; n];
    let pinned = rustc_hash::FxHashMap::default();
    for side in [PlayerColor::White, PlayerColor::Black] {
        let mut g = pos.clone();
        g.turn = side;
        let ctx = apeiron::moves::MoveGenContext {
            pinned: &pinned,
            special_rights: &g.special_rights,
            en_passant: &None,
            game_rules: &g.game_rules,
            indices: &g.spatial_indices,
            enemy_king_pos: g.enemy_king_pos(),
        };
        for (i, (c, p)) in ps.iter().enumerate() {
            if p.color() != side {
                continue;
            }
            let ml = apeiron::moves::get_pseudo_legal_moves_for_piece(&g.board, p, c, &ctx);
            for m in ml.iter() {
                if m.partner_x == apeiron::moves::NO_PARTNER
                    && apeiron::search::movegen::StagedMoveGen::move_gives_check_fast(&g, m)
                {
                    let hit = apeiron::moves::is_square_attacked(
                        &g.board, &m.to, side.opponent(), &g.spatial_indices,
                    );
                    checks[i][usize::from(!hit)] += 1;
                }
            }
            use apeiron::attacks::{is_diag_slider, is_ortho_slider};
            let t = p.piece_type();
            let mut k = 0;
            for (on, dirs) in [
                (is_ortho_slider(t), [(1, 0), (-1, 0), (0, 1), (0, -1)]),
                (is_diag_slider(t), [(1, 1), (-1, -1), (1, -1), (-1, 1)]),
            ] {
                for (dx, dy) in dirs {
                    if on {
                        k += match g.spatial_indices.find_first_blocker(c.x, c.y, dx, dy) {
                            None => 7,
                            Some((bx, by, b)) => {
                                let d = bx.abs_diff(c.x).max(by.abs_diff(c.y)).min(8) as usize;
                                if b.color() == side { d - 1 } else { d.min(7) }
                            }
                        };
                    }
                }
            }
            mob[i] = if k > 0 || is_ortho_slider(t) || is_diag_slider(t) { k } else { ml.len() };
        }
    }
    let mut pairs = Vec::new();
    let mut cheap = vec![0usize; n];
    let mut def = vec![0usize; n];
    for (i, (a, p)) in ps.iter().enumerate() {
        for (j, (b, q)) in ps.iter().enumerate() {
            if i == j || !attacks(pos, p, a, b) {
                continue;
            }
            pairs.push((i, j));
            let k = class(p.piece_type());
            if p.color() == q.color() {
                def[j] = def[j].max(if k == 1 { 2 } else { 1 });
            } else if cheap[j] == 0 || k < cheap[j] {
                cheap[j] = k;
            }
        }
    }
    let bucket = |m: usize| match m {
        0..=2 => m,
        3..=4 => 3,
        5..=7 => 4,
        8..=12 => 5,
        13..=20 => 6,
        _ => 7,
    };
    for (v, view) in [pos.turn, pos.turn.opponent()].into_iter().enumerate() {
        let k = if view == PlayerColor::White { pos.white_royals[0] } else { pos.black_royals[0] };
        let kind = |p: &Piece| usize::from(p.color() != view) * 20 + p.piece_type() as usize - 2;
        let zone: Vec<usize> = ps
            .iter()
            .map(|(c, _)| {
                let d = c.x.abs_diff(k.x).max(c.y.abs_diff(k.y));
                let ring = match d {
                    0..=1 => 0,
                    2..=3 => 1,
                    4..=8 => 2,
                    _ => 3,
                };
                let ahead = if view == PlayerColor::White { c.y >= k.y } else { c.y <= k.y };
                ring * 2 + usize::from(ahead)
            })
            .collect();
        let o = &mut out[v];
        for &(i, j) in &pairs {
            o.push(((kind(&ps[i].1) * 40 + kind(&ps[j].1)) * 8 + zone[j]) as u16);
        }
        for (i, (_, p)) in ps.iter().enumerate() {
            let q = kind(p);
            o.push((ATT + (q * 18 + cheap[i] * 3 + def[i]) * 8 + zone[i]) as u16);
            o.push((ATT + SAFE + (q * 8 + bucket(mob[i])) * 8 + zone[i]) as u16);
            for s in 0..2 {
                // At most 4 of one kind of check per piece.
                for _ in 0..checks[i][s].min(4) {
                    o.push((ATT + SAFE + MOB + q * 2 + s) as u16);
                }
            }
        }
    }
    out
}

/// `PREFIX.pos` boards -> `PREFIX.rl` (u16 rows, the mover's view first) and `.rln` (two u16 counts each).
pub fn rows_of(prefix: &std::path::Path, threads: usize) {
    let b = std::fs::read(prefix.with_extension("pos")).unwrap();
    let mut at = Vec::new();
    let mut i = 0;
    while i < b.len() {
        at.push(i);
        i += 4 + 9 * b[i + 3] as usize;
    }
    let game = |i: usize| {
        let mut g = GameState::new();
        for p in b[i + 4..i + 4 + 9 * b[i + 3] as usize].chunks_exact(9) {
            let c = |k: usize| i32::from_le_bytes(p[k..k + 4].try_into().unwrap()) as i64;
            let col = [PlayerColor::White, PlayerColor::Black, PlayerColor::Neutral][(p[8] >> 5) as usize];
            g.board.set_piece(c(0), c(4), Piece::new(PieceType::from_u8(p[8] & 31), col));
        }
        g.turn = if b[i] == 1 { PlayerColor::Black } else { PlayerColor::White };
        g.recompute_piece_counts();
        g
    };
    if std::env::var_os("BENCH").is_some() {
        return bench(&at.iter().step_by(at.len() / 3000 + 1).map(|&i| game(i)).collect::<Vec<_>>());
    }
    if std::env::var_os("EXTRA").is_some() {
        let v: Vec<Vec<f32>> = std::thread::scope(|s| {
            let hs: Vec<_> = at.chunks(at.len().div_ceil(threads)).map(|c| { let game = &game; s.spawn(move || c.iter().flat_map(|&i| extra(&game(i))).collect()) }).collect();
            hs.into_iter().map(|h| h.join().unwrap()).collect()
        });
        std::fs::write(prefix.with_extension("ext"), v.iter().flatten().flat_map(|f| f.to_le_bytes()).collect::<Vec<_>>()).unwrap();
        return;
    }
    let parts: Vec<(Vec<u8>, Vec<u8>)> = std::thread::scope(|s| {
        let hs: Vec<_> = at
            .chunks(at.len().div_ceil(threads))
            .map(|c| {
                let (b, game) = (&b, &game);
                s.spawn(move || {
                    let (mut r, mut n) = (Vec::new(), Vec::new());
                    for &i in c {
                        let mut rows = rows_with(&game(i));
                        if b[i] == 1 {
                            rows.reverse();
                        }
                        for v in rows {
                            n.extend_from_slice(&(v.len() as u16).to_le_bytes());
                            v.iter().for_each(|f| r.extend_from_slice(&f.to_le_bytes()));
                        }
                    }
                    (r, n)
                })
            })
            .collect();
        hs.into_iter().map(|h| h.join().unwrap()).collect()
    });
    std::fs::write(prefix.with_extension("rl"), parts.iter().flat_map(|p| p.0.clone()).collect::<Vec<_>>()).unwrap();
    std::fs::write(prefix.with_extension("rln"), parts.iter().flat_map(|p| p.1.clone()).collect::<Vec<_>>()).unwrap();
    println!("{} positions", at.len());
}

/// Nanoseconds per position of the relation rows and of the whole evaluation.
pub fn bench(ps: &[GameState]) {
    use std::hint::black_box;
    let time = |f: &dyn Fn(&GameState)| {
        let mut best = f64::MAX;
        for _ in 0..12 {
            let t = std::time::Instant::now();
            for g in &ps[..200] {
                (0..40).for_each(|_| f(g));
            }
            best = best.min(t.elapsed().as_nanos() as f64 / 8000.0);
        }
        best
    };
    let fcs: std::collections::HashMap<usize, FeatureCollector> =
        ps.iter().map(|g| (g as *const GameState as usize, collect(g))).collect();
    let r = time(&|g| {
        black_box(apeiron::eval_net::relations::relation_rows(g, &fcs[&(g as *const GameState as usize)]));
    });
    let e = time(&|g| {
        black_box(apeiron::evaluation::evaluate(g));
    });
    println!("relation rows {r:.0} ns, one evaluation {e:.0} ns");
}

fn collect(g: &GameState) -> FeatureCollector {
    let mut fc = FeatureCollector::default();
    apeiron::evaluation::base::evaluate_inner_traced(g, &mut fc);
    fc
}

fn rows_with(g: &GameState) -> apeiron::eval_net::relations::Rows {
    apeiron::eval_net::relations::relation_rows(g, &collect(g))
}

/// Facts a net could be told next, per side (mover first), 24 each. `EXTRA=1 --rows PREFIX` -> PREFIX.ext (f32).
fn extra(g0: &GameState) -> Vec<f32> {
    let mut out = Vec::new();
    for side in [g0.turn, g0.turn.opponent()] {
        let mut g = g0.clone();
        g.turn = side;
        let opp = side.opponent();
        let o0 = out.len();
        out.resize(o0 + 52, 0f32);
        let royals = if side == PlayerColor::White { g.white_royals.clone() } else { g.black_royals.clone() };
        let Some(&k) = royals.first() else { continue };
        let val = |p: PieceType| g0.get_piece_value(p, side) as f32;
        let checked = apeiron::moves::is_square_attacked(&g.board, &k, opp, &g.spatial_indices);
        let mut ring = 0;
        for dx in -1..=1 {
            for dy in -1..=1 {
                if (dx, dy) != (0, 0) && apeiron::moves::is_square_attacked(&g.board, &Coordinate::new(k.x + dx, k.y + dy), opp, &g.spatial_indices) {
                    ring += 1;
                }
            }
        }
        let enemies: Vec<(Coordinate, Piece)> = g.board.iter_colored().filter(|(_, _, p)| p.color() == opp).map(|(x, y, p)| (Coordinate::new(x, y), p)).collect();
        let ml = g.get_pseudo_legal_moves();
        let mut per: rustc_hash::FxHashMap<(i64, i64), (PieceType, u32, u32, u32)> = Default::default(); // pseudo, legal, safe
        let mut sees: Vec<(f32, i64, i64)> = Vec::new();
        let (mut legal, mut kingmoves, mut checks, mut safechecks, mut minrep, mut mates) = (0, 0, 0, 0, 40usize, 0);
        let (mut fork, mut nfork, mut threat, mut dthreat) = (0f32, 0, 0f32, 0f32);
        let mut safe_cls = [0f32; 6];
        let mut fc = [0f32; 4];
        // Fewest free squares a safe check leaves the king: [cannot be blocked, can be]; 9 = no such check.
        let mut esc = [9f32; 2];
        let ek = if side == PlayerColor::White { g0.black_royals.first().copied() } else { g0.white_royals.first().copied() };
        for m in ml.iter() {
            let t = m.piece.piece_type();
            let e = per.entry((m.from.x, m.from.y)).or_insert((t, 0, 0, 0));
            e.1 += 1;
            let see = apeiron::search::see_of(&g, m) as f32;
            let cap = g.board.get_piece(m.to.x, m.to.y).is_some_and(|q| q.color() == opp);
            let u = g.make_move(m);
            if g.is_move_illegal() {
                g.undo_move(m, u);
                continue;
            }
            e.2 += 1;
            legal += 1;
            let royal = t.is_royal();
            kingmoves += usize::from(royal);
            if see >= 0. {
                e.3 += 1;
                safe_cls[class(t) - 1] += 1.;
            }
            if cap && see > 0. {
                sees.push((see, m.to.x, m.to.y));
            }
            if g.is_in_check() {
                checks += 1;
                safechecks += usize::from(see >= 0.);
                if let (true, Some(ek)) = (see >= 0., ek) {
                    let mut n = 0f32;
                    // Lines go through the king, it cannot hide behind itself.
                    let kp = g.board.get_piece(ek.x, ek.y).unwrap();
                    g.board.remove_piece(&ek.x, &ek.y);
                    g.spatial_indices.remove(ek.x, ek.y);
                    for dx in -1..=1i64 {
                        for dy in -1..=1i64 {
                            let c = Coordinate::new(ek.x + dx, ek.y + dy);
                            let own = g.board.get_piece(c.x, c.y).is_some_and(|q| q.color() == opp || q.color() == PlayerColor::Neutral);
                            if (dx, dy) != (0, 0) && !own && !apeiron::moves::is_square_attacked(&g.board, &c, side, &g.spatial_indices) {
                                n += 1.;
                            }
                        }
                    }
                    g.board.set_piece(ek.x, ek.y, kp);
                    g.spatial_indices.add(ek.x, ek.y, kp.packed());
                    let (dx, dy) = (m.to.x.abs_diff(ek.x), m.to.y.abs_diff(ek.y));
                    let far = usize::from(dx.max(dy) > 1 && (dx == 0 || dy == 0 || dx == dy));
                    if n < esc[far] {
                        let disc = !attacks(&g, &m.piece, &m.to, &ek);
                        let near = dx.max(dy) == 1;
                        out[o0 + 48 + far] = t as u8 as f32 + 100. * disc as u8 as f32 + 200. * m.promotion.is_some() as u8 as f32 + 400. * near as u8 as f32;
                    }
                    esc[far] = esc[far].min(n);
                }
                let ev = g.get_pseudo_legal_moves();
                let mut n = 0;
                for r in ev.iter() {
                    let u2 = g.make_move(r);
                    n += usize::from(!g.is_move_illegal());
                    g.undo_move(r, u2);
                    if n >= minrep { break; }
                }
                minrep = minrep.min(n);
                mates += usize::from(n == 0);
            }
            if !cap && see >= 0. && !royal {
                let v = val(t);
                let mut hit: Vec<f32> = Vec::new();
                for (c, q) in &enemies {
                    let qt = q.piece_type();
                    if attacks(&g, &m.piece, &m.to, c) && !attacks(g0, &m.piece, &m.from, c) {
                        let w = if qt.is_royal() { 2000. } else { val(qt) };
                        let gain = if apeiron::moves::is_square_attacked(&g.board, c, opp, &g.spatial_indices) && !qt.is_royal() { w - v } else { w };
                        if gain > 0. { hit.push(gain); }
                    }
                }
                hit.sort_by(|a, b| b.total_cmp(a));
                if let Some(&h) = hit.first() { threat = threat.max(h); }
                if hit.len() > 1 { nfork += 1; fork = fork.max(hit[1]); let k = (class(t) - 1).min(3); fc[k] = fc[k].max(hit[1]); }
                // Discovered attacks: other sliders of ours that newly hit something bigger.
                let _ = &mut dthreat;
            }
            g.undo_move(m, u);
        }
        sees.sort_by(|a, b| b.0.total_cmp(&a.0));
        let second = sees.iter().find(|s| (s.1, s.2) != (sees[0].1, sees[0].2)).map_or(0., |s| s.0);
        let (mut pin, mut pinv, mut stuck, mut stuckv) = (0f32, 0f32, 0f32, 0f32);
        for (t, _, l, s) in per.values() {
            if !t.is_royal() && *t != PieceType::Pawn {
                if *l == 0 && !checked { pin += 1.; pinv += val(*t); }
                if *s == 0 { stuck += 1.; stuckv += val(*t); }
            }
        }
        let f = [
            sees.first().map_or(0., |s| s.0), second, sees.len() as f32,
            ring as f32, kingmoves as f32, checked as u8 as f32,
            (legal as f32).min(150.), pin, pinv,
            stuck, stuckv, safe_cls[1], safe_cls[2], safe_cls[3],
            mates as f32, minrep as f32, checks as f32, safechecks as f32,
            fork, nfork as f32, threat, fc[0], fc[1], fc[2], fc[3], (legal == 0) as u8 as f32, esc[0], esc[1],
        ];
        out[o0..o0 + 28].copy_from_slice(&f);
        out[o0 + 50] = apeiron::moves::is_square_attacked(&g0.board, &ek.unwrap_or(k), side, &g0.spatial_indices) as u8 as f32;
        // Pieces of this side that nothing defends and nothing attacks yet, by kind.
        for (x, y, p) in g0.board.iter_colored() {
            let c = Coordinate::new(x, y);
            let t = p.piece_type() as usize;
            if p.color() == side && (2..22).contains(&t) && !apeiron::moves::is_square_attacked(&g0.board, &c, side, &g0.spatial_indices) && !apeiron::moves::is_square_attacked(&g0.board, &c, opp, &g0.spatial_indices) {
                out[o0 + 28 + t - 2] += 1.;
            }
        }
    }
    out
}
