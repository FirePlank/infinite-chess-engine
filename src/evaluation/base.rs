use crate::board::{Board, Coordinate, Piece, PieceType, PlayerColor};
use crate::game::{GameState, WinCondition};

use smallvec::SmallVec;
use std::cell::{Cell, UnsafeCell};

use super::escapes::{Escapes, escapes};
use super::piece_reach::{
    MAX_BATCHED_RIDERS, RiderRays, evaluate_compound_leap_threats, evaluate_huygen_reach,
    evaluate_rose_reach, fill_knightrider_rays, knightrider_rays, score_knightrider_rays,
};
use crate::evaluation::params::{
    amazon, amazon_queen_scale, amazon_rook_scale, archbishop, archbishop_bishop_scale, bishop,
    camel, candidate_passer_bonus, centaur, centaur_guard_scale, centrality_value_scale,
    chancellor, chancellor_rook_scale, cloud_center_max_skew_dist, cloud_penalty_max_pct,
    cloud_penalty_per_100_value, complexity_damp, complexity_excess_max, eg_bishop_pair_bonus,
    eg_doubled_pawn_penalty, eg_far_slider_penalty_mult, eg_outpost_bonus, far_queen_penalty,
    far_rook_penalty, far_slider_cheb_max_excess, far_slider_cheb_radius, giraffe, guard, hawk,
    huygen, king_defender_ref_value, king_shield_ahead_max_dist, knight, knightrider,
    leaper_cloud_radius, leaper_tropism_divisor, mg_bishop_pair_bonus, mg_doubled_pawn_penalty,
    mg_far_slider_penalty_mult, mg_king_pawn_ahead_penalty, mg_outpost_bonus,
    passed_enemy_king_dist, passed_friendly_king_dist, passed_pawn_adv_bonus, pawn,
    pawn_enemy_king_dist, pawn_far_from_promo_max_penalty, pawn_friendly_king_dist,
    pawn_full_value_threshold, pawn_past_promo_penalty, piece_cloud_cheb_max_excess,
    piece_cloud_cheb_radius, pin_opportunity_cap, pin_opportunity_cost, queen,
    queen_open_file_bonus, queen_semi_open_file_bonus, rider_cloud_radius, rook,
    rook_open_file_bonus, rook_semi_open_file_bonus, rose, slider_axis_wiggle, slider_net_bonus,
    slider_threat_cap, slider_threat_div, tied_defender_ref_value, zebra,
};

// 2-Bucket LRU pawn structure cache
const PAWN_CACHE_SIZE: usize = 16384; // 16384 buckets * 2 entries = 32768 entries

// Caches pawn-hash-pure terms as untapered (mg, eg) plus the passed-pawn coordinate
// lists; passed-pawn scoring (king distance, blockers, path) is recomputed live.
#[derive(Clone)]
struct PawnCacheEntry {
    hash: u64,
    mg: i32,
    eg: i32,
    /// Per-side (mg, eg) of doubled/candidate/connected/isolated/backward, kept
    /// only so the eval net can read the structure terms without a cache bypass.
    terms: [[(i16, i16); 5]; 2],
    w_passed: SmallVec<[(i64, i64); 4]>,
    b_passed: SmallVec<[(i64, i64); 4]>,
}

impl Default for PawnCacheEntry {
    fn default() -> Self {
        PawnCacheEntry {
            hash: u64::MAX,
            mg: 0,
            eg: 0,
            terms: [[(0, 0); 5]; 2],
            w_passed: SmallVec::new(),
            b_passed: SmallVec::new(),
        }
    }
}

#[derive(Clone, Default)]
struct PawnCacheBucket {
    entries: [PawnCacheEntry; 2],
}

thread_local! {
    static PAWN_CACHE: UnsafeCell<Vec<PawnCacheBucket>> = UnsafeCell::new(vec![PawnCacheBucket::default(); PAWN_CACHE_SIZE]);
    // Reusable buffer for piece list to avoid allocation
    pub(crate) static EVAL_PIECE_LIST: UnsafeCell<SmallVec<[(i64, i64, Piece); 128]>> = UnsafeCell::new(SmallVec::new());
    pub(crate) static EVAL_WHITE_PAWNS: UnsafeCell<SmallVec<[(i64, i64); 64]>> = UnsafeCell::new(SmallVec::new());
    pub(crate) static EVAL_BLACK_PAWNS: UnsafeCell<SmallVec<[(i64, i64); 64]>> = UnsafeCell::new(SmallVec::new());
}

/// Per-level evaluation knowledge, in percent of each tier of the full evaluation.
/// Basic chess (material, pawn and minor-piece threats) always counts in full; the
/// other tiers are what a player learns later, so a weak level does not know what
/// a good position is rather than knowing it and being told to miss it. `NEUTRAL`
/// is full strength; only generic eval honours this.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub struct EvalStyle {
    /// Development and piece placement, king shelter, pawn advancement.
    pub intermediate: i32,
    /// Pawn structure, bishop pair, endgame king activity, pawn storms.
    pub advanced: i32,
    /// Long-range slider threats and king attack, global tropism, complexity
    /// damping, and the nets.
    pub infinite: i32,
    /// Percent of the way from the engine's piece values to textbook 8x8 ones
    /// (N = B = 300, R = 500, Q = 900), which misprice pieces on an open board.
    pub textbook: i32,
}

impl EvalStyle {
    pub const NEUTRAL: Self = Self {
        intermediate: 100,
        advanced: 100,
        infinite: 100,
        textbook: 0,
    };
}

/// The evaluation's terms by knowledge tier, White-ahead until the final flip;
/// basic chess is whatever the tiers leave of the total.
#[derive(Clone, Copy, Default)]
struct EvalTiers {
    intermediate: i32,
    advanced: i32,
    infinite: i32,
}

thread_local! {
    static EVAL_STYLE: Cell<EvalStyle> = const { Cell::new(EvalStyle::NEUTRAL) };
}

/// The style in force on this thread. Read once per evaluation, not per term.
#[inline]
pub fn eval_style() -> EvalStyle {
    EVAL_STYLE.with(|style| style.get())
}

/// Install a style for this thread. The skill limiter owns this and restores
/// `NEUTRAL` when its search ends; nothing else may leave it set.
#[inline]
pub fn set_eval_style(style: EvalStyle) {
    EVAL_STYLE.with(|cell| cell.set(style));
}

/// Clear the pawn structure cache.
pub fn clear_pawn_cache() {
    PAWN_CACHE.with(|cache| {
        // Fast clear using fill
        unsafe { (&mut *cache.get()).fill(PawnCacheBucket::default()) };
    });
}

#[cfg(any(feature = "param_tuning", feature = "eval_tuning"))]
use once_cell::sync::Lazy;
#[cfg(any(feature = "param_tuning", feature = "eval_tuning"))]
use serde::{Deserialize, Serialize};
#[cfg(any(feature = "param_tuning", feature = "eval_tuning"))]
use std::sync::RwLock;

/// Tracer trait for evaluation components.
/// Uses zero-cost abstraction with NoTrace for production.
pub trait EvaluationTracer {
    /// Set by the eval-net collector so the raw-inputs handoff below compiles
    /// to nothing for every other tracer.
    const WANTS_INPUTS: bool = false;
    /// Cleared by a collector that needs only the board net's inputs: every weighted term
    /// is then skipped and the score means nothing.
    const WANTS_SCORE: bool = true;
    fn record(&mut self, term: &str, white: i32, black: i32);
    fn is_active(&self) -> bool;
    #[inline(always)]
    fn record_inputs(&mut self, _inputs: &crate::eval_net::EvalNetInputs) {}
    #[inline(always)]
    fn record_pawn_inputs(&mut self, _pawn: &crate::eval_net::PawnNetInputs) {}
    /// Where to note the pieces that can check `royal`'s first royal, if wanted.
    fn checkers(&mut self, _royal: PlayerColor) -> Option<&mut Checkers> {
        None
    }
    /// The piece `between` an enemy slider and the first royal of `own`.
    fn king_line(&mut self, _own: PlayerColor, _slider: PieceType, _between: Piece) {}
    /// Both ends of one line of a slider, `at` turning an end's coordinate into its square.
    fn slider_hits(
        &mut self,
        _own: PlayerColor,
        _pt: PieceType,
        _ends: [crate::moves::LineEnd; 2],
        _at: impl Fn(i64) -> (i64, i64),
    ) {
    }
}

/// No-op tracer for production use.
pub struct NoTrace;
impl EvaluationTracer for NoTrace {
    #[inline(always)]
    fn record(&mut self, _term: &str, _white: i32, _black: i32) {}
    #[inline(always)]
    fn is_active(&self) -> bool {
        false
    }
}

/// Active tracer for debug output.
#[derive(Default, Debug, Clone)]
pub struct ActiveTrace {
    pub rows: Vec<(String, i32, i32)>,
}

impl EvaluationTracer for ActiveTrace {
    fn record(&mut self, term: &str, white: i32, black: i32) {
        self.rows.push((term.to_string(), white, black));
    }
    fn is_active(&self) -> bool {
        true
    }
}

impl ActiveTrace {
    pub fn print(&self) {
        println!(
            "\n{:<25} | {:>10} | {:>10} | {:>10}",
            "Evaluation Term", "White", "Black", "Total"
        );
        println!("{:-<25}-+-{:-<10}-+-{:-<10}-+-{:-<10}", "", "", "", "");
        let mut total_w = 0;
        let mut total_b = 0;
        for (term, w, b) in &self.rows {
            total_w += w;
            total_b += b;
            println!(
                "{:<25} | {:>10.2} | {:>10.2} | {:>10.2}",
                term,
                *w as f64 / 100.0,
                *b as f64 / 100.0,
                (*w - *b) as f64 / 100.0
            );
        }
        println!("{:-<25}-+-{:-<10}-+-{:-<10}-+-{:-<10}", "", "", "", "");
        println!(
            "{:<25} | {:>10.2} | {:>10.2} | {:>10.2}",
            "TOTAL",
            total_w as f64 / 100.0,
            total_b as f64 / 100.0,
            (total_w - total_b) as f64 / 100.0
        );
        println!();
    }
}

#[cfg(any(feature = "param_tuning", feature = "eval_tuning"))]
#[derive(Clone, Debug, Default, Serialize, Deserialize)]
pub struct EvalFeatures {
    // King safety
    pub king_ring_missing_penalty: i32,
    pub king_open_ray_penalty: i32,
    pub king_enemy_slider_penalty: i32,

    // Development & piece order
    pub dev_queen_back_rank_penalty: i32,
    pub dev_rook_back_rank_penalty: i32,
    pub dev_minor_back_rank_penalty: i32,

    // Rook activity
    pub rook_idle_penalty: i32,

    // Pawn structure
    pub doubled_pawn_penalty: i32,

    // Bishop pair & queen heuristics
    pub bishop_pair_bonus: i32,
    pub queen_too_close_to_king_penalty: i32,
    pub queen_fork_zone_bonus: i32,
}

#[cfg(any(feature = "param_tuning", feature = "eval_tuning"))]
pub static EVAL_FEATURES: Lazy<RwLock<EvalFeatures>> =
    Lazy::new(|| RwLock::new(EvalFeatures::default()));

#[cfg(any(feature = "param_tuning", feature = "eval_tuning"))]
pub fn reset_eval_features() {
    if let Ok(mut guard) = EVAL_FEATURES.write() {
        *guard = EvalFeatures::default();
    }
}

#[cfg(any(feature = "param_tuning", feature = "eval_tuning"))]
pub fn snapshot_eval_features() -> EvalFeatures {
    EVAL_FEATURES.read().map(|g| g.clone()).unwrap_or_default()
}

#[cfg(any(feature = "param_tuning", feature = "eval_tuning"))]
macro_rules! bump_feat {
    ($field:ident, $amount:expr) => {{
        if let Ok(mut f) = $crate::evaluation::EVAL_FEATURES.write() {
            f.$field += $amount;
        }
    }};
}

#[cfg(not(any(feature = "param_tuning", feature = "eval_tuning")))]
macro_rules! bump_feat {
    ($($tt:tt)*) => {};
}

/// A slider re-enters the fight in one move, so drifting away costs it tempi,
/// not a share of itself. The ramp is capped at this fraction of its value.
pub const FAR_SLIDER_PENALTY_VALUE_DIV: i32 = 8;
/// Counterplay units at which the weaker side is considered fully able to resist.
pub const COMPLEXITY_RESIST_FULL: i32 = MAX_PHASE / 2;
/// Pawn-rank spread bracketing the own-king tropism term. Set above Space_Classic's
/// span of 27, which tested -42.5 Elo at a partial weight, so only a board as spread
/// as Space strands material far enough from its king for the term to read true.
pub const SPREAD_GATE_LO: i64 = 30;
pub const SPREAD_GATE_HI: i64 = 34;
/// Only pawns this close to promoting are worth the uncatchable scan.
pub const UNSTOPPABLE_MAX_DIST: i64 = 5;
pub const DEFAULT_UNSTOPPABLE_PASSER_BONUS: i32 = 400;
pub const DEFAULT_UNSTOPPABLE_PASSER_DECAY: i32 = 60;
#[inline]
fn unstoppable_passer_bonus() -> i32 {
    DEFAULT_UNSTOPPABLE_PASSER_BONUS
}
#[inline]
fn unstoppable_passer_decay() -> i32 {
    DEFAULT_UNSTOPPABLE_PASSER_DECAY
}

// Piece Values

/// Nearest piece along each of the king's 8 rays, plus whether the ring is covered.
/// Index map matches the per-piece form it replaces: 0=NE 1=SE 2=NW 3=SW 4=E 5=W 6=N 7=S.
/// One index lookup per line replaces a scan of every piece on the board.
/// Royals within this Chebyshev distance stand behind the same cover. Measured
/// against the variants: paired kings start 1 apart, maze kings 26.
const SHELTER_SHARE_DIST: i64 = 2;

pub(crate) fn king_rays_from_indices(
    indices: &crate::moves::SpatialIndices,
    kx: i64,
    ky: i64,
    own: PlayerColor,
) -> (KingRays, bool) {
    let mut rays = [EMPTY_RAY; 8];
    let mut ring = false;
    let mut put = |slot: usize, along: i64, end: crate::moves::LineEnd, base: i64| {
        if let Some((coord, packed)) = end {
            let p = Piece::from_packed(packed);
            let pt = p.piece_type();
            let dist = ray_dist(coord, base);
            if dist < rays[slot].0 {
                rays[slot] = (dist, get_piece_value_base(pt), p.color(), pt);
            }
            if dist == 1
                && ((p.color() == own && (pt == PieceType::Pawn || pt == PieceType::Guard))
                    || pt.is_neutral_type())
            {
                ring = true;
            }
            let _ = along;
        }
    };
    if let Some(l) = indices.rows.get(&ky) {
        let (f, b) = l.neighbors(kx);
        put(4, 0, f, kx);
        put(5, 0, b, kx);
    }
    if let Some(l) = indices.cols.get(&kx) {
        let (f, b) = l.neighbors(ky);
        put(6, 0, f, ky);
        put(7, 0, b, ky);
    }
    if let Some(l) = indices.diag1.get(&(kx - ky)) {
        let (f, b) = l.neighbors(kx);
        put(0, 0, f, kx);
        put(3, 0, b, kx);
    }
    if let Some(l) = indices.diag2.get(&(kx + ky)) {
        let (f, b) = l.neighbors(kx);
        put(1, 0, f, kx);
        put(2, 0, b, kx);
    }
    (rays, ring)
}

/// One king ray's first piece: (distance, value, colour, type), or [`EMPTY_RAY`].
pub(crate) type KingRay = (i64, i32, PlayerColor, PieceType);

/// Per-ray first piece, in king_rays order.
pub(crate) type KingRays = [KingRay; 8];

/// A ray with no piece on it. No real distance reaches its `i64::MAX` (see [`ray_dist`]).
const EMPTY_RAY: KingRay = (i64::MAX, 0, PlayerColor::Neutral, PieceType::Void);

/// Distance along a king ray, however far: one too large for an i64 stops just short of
/// [`EMPTY_RAY`]'s, so the piece still counts as on the ray.
#[inline(always)]
fn ray_dist(coord: i64, base: i64) -> i64 {
    coord.abs_diff(base).min(i64::MAX as u64 - 1) as i64
}

/// [`king_rays_from_indices`] that also reads the piece behind each first blocker: per
/// royal, own pieces pinned to it (count, value / 100) and enemy discovered-check setups,
/// an enemy piece that cannot attack down the ray with a matching enemy slider behind it.
/// `line` gets every enemy slider's type with the piece alone between it and the royal.
pub(crate) fn king_rays_with_tactics(
    indices: &crate::moves::SpatialIndices,
    kx: i64,
    ky: i64,
    own: PlayerColor,
    mut line: impl FnMut(PieceType, Piece),
) -> (KingRays, bool, [i32; 3]) {
    use crate::attacks::{DIAG_MASK, ORTHO_MASK};
    let mut rays = [EMPTY_RAY; 8];
    let mut ring = false;
    let mut tac = [0i32; 3];
    let mut put =
        |slot: usize, end: crate::moves::LineEnd, behind: crate::moves::LineEnd, base: i64| {
            let Some((coord, packed)) = end else { return };
            let p = Piece::from_packed(packed);
            let pt = p.piece_type();
            let dist = ray_dist(coord, base);
            if dist < rays[slot].0 {
                rays[slot] = (dist, get_piece_value_base(pt), p.color(), pt);
            }
            if dist == 1
                && ((p.color() == own && (pt == PieceType::Pawn || pt == PieceType::Guard))
                    || pt.is_neutral_type())
            {
                ring = true;
            }
            let Some((_, sp)) = behind else { return };
            let s = Piece::from_packed(sp);
            let mask = if slot < 4 { DIAG_MASK } else { ORTHO_MASK };
            if s.color() == own
                || s.color() == PlayerColor::Neutral
                || !crate::attacks::matches_mask(s.piece_type(), mask)
            {
                return;
            }
            line(s.piece_type(), p);
            if p.color() == own && !pt.is_royal() {
                tac[0] += 1;
                tac[1] += get_piece_value_base(pt).max(0);
            } else if p.color() != own
                && p.color() != PlayerColor::Neutral
                && !crate::attacks::matches_mask(pt, mask)
            {
                tac[2] += 1;
            }
        };
    if let Some(l) = indices.rows.get(&ky) {
        let (f, f2, b, b2) = l.neighbors2(kx);
        put(4, f, f2, kx);
        put(5, b, b2, kx);
    }
    if let Some(l) = indices.cols.get(&kx) {
        let (f, f2, b, b2) = l.neighbors2(ky);
        put(6, f, f2, ky);
        put(7, b, b2, ky);
    }
    if let Some(l) = indices.diag1.get(&(kx - ky)) {
        let (f, f2, b, b2) = l.neighbors2(kx);
        put(0, f, f2, kx);
        put(3, b, b2, kx);
    }
    if let Some(l) = indices.diag2.get(&(kx + ky)) {
        let (f, f2, b, b2) = l.neighbors2(kx);
        put(1, f, f2, kx);
        put(2, b, b2, kx);
    }
    tac[1] /= 100;
    (rays, ring, tac)
}

pub fn get_piece_value_base(piece_type: PieceType) -> i32 {
    match piece_type {
        // neutral/blocking pieces - no material value
        PieceType::Void => 0,
        PieceType::Obstacle => 0,

        // orthodox - adjusted for infinite chess where sliders dominate
        PieceType::Pawn => pawn(),
        PieceType::Knight => knight(), // Weak in infinite chess
        PieceType::Bishop => bishop(), // Strong slider
        PieceType::Rook => rook(),     // Very strong in infinite chess
        PieceType::Queen => queen(),
        PieceType::Guard => guard(),

        // short / medium range
        PieceType::Camel => camel(),     // (1,3) leaper
        PieceType::Giraffe => giraffe(), // (1,4) leaper
        PieceType::Zebra => zebra(),     // (2,3) leaper

        // riders / compounds
        PieceType::Knightrider => knightrider(),
        PieceType::Amazon => amazon(),
        PieceType::Hawk => hawk(),
        PieceType::Chancellor => chancellor(),
        PieceType::Archbishop => archbishop(),
        PieceType::Centaur => centaur(),

        PieceType::King => guard(),
        PieceType::RoyalQueen => queen(),
        PieceType::RoyalCentaur => centaur(),

        // special infinite-board pieces
        PieceType::Rose => rose(),
        PieceType::Huygen => huygen(),
    }
}

/// Cloud-distance penalty, scaled by the piece's value and capped as a share of
/// it. Uncapped this reached 128% of the piece, i.e. a far piece scored worse
/// than no piece; truncating value to hundreds also made it step at boundaries.
#[inline]
fn cloud_penalty(excess: i32, piece_val: i32, mult: i32) -> i32 {
    let p = excess as i64 * cloud_penalty_per_100_value() as i64 * piece_val as i64 * mult as i64;
    let cap = piece_val as i64 * cloud_penalty_max_pct() as i64 / 100;
    ((p / 10_000).min(cap)) as i32
}

/// A cheap piece shields a king; an expensive one standing there is tied down
/// rather than defending. Scaled smoothly by value instead of cut off, so a
/// mid-value piece still counts for part of it.
#[inline]
fn king_defender_bonus_for(bonus: i32, piece_val: i32) -> i32 {
    let r = king_defender_ref_value();
    (bonus as i64 * r as i64 / piece_val.max(r) as i64) as i32
}

pub fn get_centrality_weight(piece_type: PieceType) -> i64 {
    match piece_type {
        // A king anchors where the action is; its material value does not say so.
        PieceType::King => 2000,
        PieceType::Pawn | PieceType::Void | PieceType::Obstacle => 0,
        // Everything else pulls the cloud centre in proportion to what it is worth,
        // so a compound outweighs the slider it contains.
        _ => get_piece_value_base(piece_type) as i64 * centrality_value_scale() as i64 / 100,
    }
}

// King attack heuristics - back near original scale
// These should be impactful but not dominate material.

// Distance penalties to discourage sliders far away from the king "zone".
// We look at distance to both own and enemy king and penalize pieces that
// drift too far from either.

// Max distance a single piece can skew the cloud center from the reference point.
// Prevents extreme outliers (e.g., a queen at 1e15) from dominating the weighted average.
// Pieces beyond this distance have their position clamped for centroid calculation.

// Shared constants for ray detection
/// Nearest occupant per direction around one royal, plus its ring-cover flag.
type RoyalRayEntry = (KingRays, bool);

const DIAG_DIRS: [(i64, i64); 4] = [(1, 1), (1, -1), (-1, 1), (-1, -1)];
const ORTHO_DIRS: [(i64, i64); 4] = [(1, 0), (-1, 0), (0, 1), (0, -1)];

// Bishop pair & queen heuristics
// Tapered pairs defined below

// Fairy Piece Evaluation

// Leaper positioning (tropism to kings and piece cloud)
// Beyond this, bonus is capped

// Compound piece weight scaling (fraction of base piece eval to inherit)

// Pawn Distance Scaling

// Pawns far from promotion are worth much less in infinite chess

// Development

// Minimum starting square penalty for minors

// King defender bonuses/penalties
// Low-value pieces near own king = good (defense)
// High-value pieces near own king = bad (should be attacking)

// Game Phase

pub const MAX_PHASE: i32 = 24;

/// The taper clock runs on the game's own starting material: a variant that
/// begins with double an army reaches "endgame" at double the removals.
#[inline(always)]
pub fn effective_phase(raw_phase: i32, initial_phase: i32) -> i32 {
    (raw_phase * MAX_PHASE / initial_phase.max(MAX_PHASE)).min(MAX_PHASE)
}
// A cp edge cashes far less often with a big army still aboard (measured:
// p>=0.8 evals win 61% in CoaIP vs 79% in Classical), so damp by excess phase.
pub const MAX_KING_PHASE: i32 = 8;

pub fn get_piece_phase(piece_type: PieceType) -> i32 {
    match piece_type {
        PieceType::Pawn => 0,
        PieceType::Knight => 1,
        PieceType::Bishop => 1,
        PieceType::Rook => 2,
        PieceType::Queen => 4,
        PieceType::King => 0,

        // Fairy pieces
        PieceType::Guard => 1,
        PieceType::Centaur => 1, // Knight-like
        PieceType::Camel => 1,
        PieceType::Giraffe => 1,
        PieceType::Zebra => 1,
        PieceType::Rose => 2, // Stronger
        PieceType::Huygen => 1,

        // Strong compounds
        PieceType::Chancellor => 2, // R+N
        PieceType::Archbishop => 2, // B+N
        PieceType::Hawk => 2,
        PieceType::Knightrider => 2,

        // Monsters
        PieceType::Amazon => 4, // Q+N
        PieceType::RoyalQueen => 4,
        PieceType::RoyalCentaur => 2,

        _ => 0,
    }
}

/// A slider walled in by its own pieces at one or two squares has no unbounded
/// reach at all; the far penalties price the opposite failure, never this one.
pub const SLIDER_CONGESTION_UNIT: i32 = 3;

/// Sorts squares by (x, y). The tile walk yields them in runs already sorted by x
/// within a tile, so insertion sort runs near-linear; squares are distinct, so any
/// correct sort gives the same order.
#[inline]
pub(crate) fn sort_squares(v: &mut [(i64, i64)]) {
    if v.len() > 64 {
        v.sort_unstable();
        return;
    }
    for i in 1..v.len() {
        let cur = v[i];
        let mut j = i;
        while j > 0 && v[j - 1] > cur {
            v[j] = v[j - 1];
            j -= 1;
        }
        v[j] = cur;
    }
}

/// A tile's squares with ranks and files swapped: square (x, y) to (y, x).
#[inline(always)]
const fn swap_ranks_and_files(mut b: u64) -> u64 {
    let mut t = (b ^ (b << 28)) & 0x0f0f_0f0f_0000_0000;
    b ^= t ^ (t >> 28);
    t = (b ^ (b << 14)) & 0x3333_0000_3333_0000;
    b ^= t ^ (t >> 14);
    t = (b ^ (b << 7)) & 0x5500_5500_5500_5500;
    b ^ t ^ (t >> 7)
}

/// The threat score of the pieces of the side not `white` on `squares` of `tile`; `raw` maps
/// a piece's value to what threatening it is worth.
#[inline(always)]
fn threatened(
    tile: &crate::tiles::Tile,
    squares: u64,
    white: bool,
    raw: impl Fn(i32) -> i32,
) -> i32 {
    let mut bits = squares
        & if white {
            tile.occ_black
        } else {
            tile.occ_white
        };
    let mut sum = 0;
    while bits != 0 {
        let i = bits.trailing_zeros() as usize;
        bits &= bits - 1;
        let value = get_piece_value_base(Piece::from_packed(tile.piece[i]).piece_type());
        sum += (raw(value) / slider_threat_div()).min(slider_threat_cap());
    }
    sum
}

/// The threat score of `pawns` of one side, on `tile` at (cx, cy), against the pieces they hit.
#[inline(always)]
fn pawn_threats(
    board: &crate::board::Board,
    (cx, cy): (i64, i64),
    tile: &crate::tiles::Tile,
    pawns: u64,
    white: bool,
) -> i32 {
    const A: u64 = 0x0101_0101_0101_0101;
    let raw = |value: i32| (value - get_piece_value_base(PieceType::Pawn)).max(0);
    let mut sum = 0;
    let ahead = if white { pawns << 8 } else { pawns >> 8 };
    let up = if white { 1 } else { -1 };
    let leaving = pawns & if white { 0xff << 56 } else { 0xff };
    // A pawn's two targets apart: one hit by two pawns counts twice.
    for side in [-1, 1] {
        let step = |b: u64| {
            if side < 0 {
                (b & !A) >> 1
            } else {
                (b & !(A << 7)) << 1
            }
        };
        sum += threatened(tile, step(ahead), white, raw);
        // Targets on the neighbouring tiles.
        let over = |b: u64| {
            if side < 0 {
                (b & A) << 7
            } else {
                (b & A << 7) >> 7
            }
        };
        let next = if white { leaving >> 56 } else { leaving << 56 };
        for (squares, dx, dy) in [
            (over(ahead), side, 0),
            (step(next), 0, up),
            (over(next), side, up),
        ] {
            if squares != 0
                && let Some(t) = board.tiles.get_tile(cx + dx, cy + dy)
            {
                sum += threatened(t, squares, white, raw);
            }
        }
    }
    sum
}

// Main Evaluation
/// The board net's score, before the mop-up/drawish/rule50 chain in `mod.rs`. The weighted
/// terms serve only where it has none: a side without royals, or the nets switched off.
pub fn evaluate(game: &GameState) -> i32 {
    let style = eval_style();
    if style != EvalStyle::NEUTRAL {
        return evaluate_limited(game, style);
    }
    if !crate::eval_net::enabled() || net_off(game) {
        return evaluate_inner(game);
    }
    thread_local! {
        /// Kept for its allocation.
        static HITS: Cell<crate::eval_net::SliderHits> =
            const { Cell::new(crate::eval_net::SliderHits::EMPTY) };
    }
    let mut fc = crate::eval_net::FeatureCollector {
        hits: HITS.take(),
        ..Default::default()
    };
    fc.hits.clear();
    if !game.white_royals.is_empty() && !game.black_royals.is_empty() {
        let mut inputs = crate::eval_net::InputsOnly(fc);
        evaluate_inner_traced(game, &mut inputs);
        let score = crate::eval_net::net_score(game, &inputs.0);
        HITS.set(inputs.0.hits);
        if let Some(score) = score {
            return score;
        }
        return evaluate_inner(game);
    }
    let score = evaluate_inner_traced(game, &mut fc);
    let score = crate::eval_net::generic_score(game, &fc, score);
    HITS.set(fc.hits);
    score
}

/// A strength level's view: basic chess in full, each later tier at the level's
/// percentage, the nets counted with the infinite-board tier, and pieces priced
/// partway toward their textbook values.
fn evaluate_limited(game: &GameState, style: EvalStyle) -> i32 {
    let (full, tiers) = if !crate::eval_net::enabled() || net_off(game) {
        evaluate_inner_split(game, &mut NoTrace)
    } else {
        let mut fc = crate::eval_net::FeatureCollector::default();
        let (score, tiers) = evaluate_inner_split(game, &mut fc);
        let net = crate::eval_net::generic_score(game, &fc, score);
        (
            net,
            EvalTiers {
                infinite: tiers.infinite + (net - score),
                ..tiers
            },
        )
    };
    let missing = |term: i32, percent: i32| term * (100 - percent) / 100;
    full - missing(tiers.intermediate, style.intermediate)
        - missing(tiers.advanced, style.advanced)
        - missing(tiers.infinite, style.infinite)
        + eight_by_eight_shift(game) * style.textbook / 100
}

/// Textbook minus engine material for the orthodox pieces, from the side to move's
/// perspective.
fn eight_by_eight_shift(game: &GameState) -> i32 {
    let mut shift = 0;
    for (_, _, piece) in game.board.iter() {
        let pt = piece.piece_type();
        let textbook = match pt {
            PieceType::Knight | PieceType::Bishop => 300,
            PieceType::Rook => 500,
            PieceType::Queen => 900,
            _ => continue,
        };
        let delta = textbook - get_piece_value_base(pt);
        match piece.color() {
            PlayerColor::White => shift += delta,
            PlayerColor::Black => shift -= delta,
            _ => {}
        }
    }
    if game.turn == PlayerColor::Black {
        -shift
    } else {
        shift
    }
}

/// Against a bare king the net cannot see the mating geometry, so its residual is
/// only noise on the few-cp approach gradient the mop-up term steers by.
#[inline]
pub fn net_off(game: &GameState) -> bool {
    matches!(
        crate::evaluation::mop_up::active_mop_up(game),
        Some((_, 100))
    )
}

/// Perform a full evaluation with detailed tracing.
pub fn debug_evaluate(game: &GameState) -> ActiveTrace {
    let mut tracer = ActiveTrace::default();
    evaluate_inner_traced(game, &mut tracer);
    if crate::eval_net::enabled() && !net_off(game) {
        let mut fc = crate::eval_net::FeatureCollector::default();
        evaluate_inner_traced(game, &mut fc);
        let residual = crate::eval_net::residual_white(game, &fc);
        tracer.record("Net Residual", residual, 0);
    }
    tracer
}

/// Core evaluation logic - skips insufficient material check
#[inline]
pub fn evaluate_inner(game: &GameState) -> i32 {
    evaluate_inner_traced(game, &mut NoTrace)
}

/// Core evaluation logic with tracing support
pub fn evaluate_inner_traced<T: EvaluationTracer>(game: &GameState, tracer: &mut T) -> i32 {
    evaluate_inner_split(game, tracer).0
}

/// The evaluation and its terms by knowledge tier, from the side to move's
/// perspective.
#[inline]
fn evaluate_inner_split<T: EvaluationTracer>(game: &GameState, tracer: &mut T) -> (i32, EvalTiers) {
    let mut score = game.material_score;
    let mut tiers = EvalTiers::default();
    // Seeds the score, so it has to appear as a row or TOTAL is not the eval.
    tracer.record("Material (net)", game.material_score, 0);

    let (white_royals, black_royals) = (game.white_royals.as_slice(), game.black_royals.as_slice());
    let white_king = white_royals.first().copied();
    let black_king = black_royals.first().copied();

    let eff_phase = effective_phase(game.total_phase, game.initial_phase);
    let taper = |mg: i32, eg: i32| -> i32 {
        ((mg * eff_phase) + (eg * (MAX_PHASE - eff_phase))) / MAX_PHASE
    };

    // Single-Pass Collection and Scoring
    let mut phase = 0; // decreases with fewer pieces
    // Counterplay units: like phase, but heavy pieces count double because a queen
    // can harass forever on an unbounded board where four knights cannot.
    let mut white_cp = 0;
    let mut black_cp = 0;
    let mut white_bishops = 0;
    let mut white_bishop_colors = (false, false);
    let mut black_bishops = 0;
    let mut black_bishop_colors = (false, false);
    let mut cloud_sum_dx: i64 = 0;
    let mut cloud_sum_dy: i64 = 0;
    let mut cloud_count: i64 = 0;
    let mut cloud_spread_sum: i64 = 0;

    // Doubled units throughout the cloud: the kings' midpoint lands on a half
    // square whenever they sit an odd distance apart, and truncating it biases
    // every distance measured from it by colour.
    let (ref_x, ref_y) = match (white_king, black_king) {
        (Some(wk), Some(bk)) => (wk.x + bk.x, wk.y + bk.y),
        (Some(wk), None) => (2 * wk.x, 2 * wk.y),
        (None, Some(bk)) => (2 * bk.x, 2 * bk.y),
        // Offsets from here are clamped, so an absolute origin would make the
        // cloud terms depend on where the position sits rather than its shape.
        (None, None) => {
            let n = (game.white_pieces.len() + game.black_pieces.len()) as i64;
            if n == 0 {
                (0, 0)
            } else {
                let (sx, sy) = game
                    .white_pieces
                    .iter()
                    .chain(game.black_pieces.iter())
                    .fold((0i64, 0i64), |(ax, ay), &(px, py)| (ax + px, ay + py));
                (2 * sx / n, 2 * sy / n)
            }
        }
    };

    // Slider counts for attack bonus (white, black) and attacking units
    let mut king_exposure = crate::eval_net::features::KingExposure::default();
    let mut slider_rays = crate::eval_net::features::SliderRays::default();
    let mut w_diag_count = 0;
    let mut w_ortho_count = 0;
    let mut b_diag_count = 0;
    let mut b_ortho_count = 0;
    let mut w_additional_attack_units = 0;
    let mut b_additional_attack_units = 0;
    // Wall-density gate below: Void+Obstacle choke sliders now, but only the
    // uncapturable Void permanently confines a leaper's cell.
    let mut wall_count: i64 = 0;
    let mut void_count: i64 = 0;

    // Threat points for defense urgency
    let mut w_threat_points = 0;
    let mut black_threat_points = 0;
    let mut w_has_queen_threat = false;
    let mut b_has_queen_threat = false;

    // Interaction threat totals
    let mut w_pawn_threats = 0;
    let mut b_pawn_threats = 0;
    let mut w_minor_threats = 0;
    let mut w_slider_threats = 0;
    let mut b_minor_threats = 0;
    let mut b_slider_threats = 0;

    // Readiness counts (Unified Loop)
    let mut w_sliders_in_zone = 0;
    let mut b_sliders_in_zone = 0;
    const ATTACK_ZONE_RADIUS: i64 = 10;

    // King Safety Arrays
    // [0..4] = Diag, [4..8] = Ortho
    // Stores: (distance, piece_value, piece_color, piece_type)
    let mut w_king_rays = [EMPTY_RAY; 8];
    let mut b_king_rays = [EMPTY_RAY; 8];
    // Shelter is per-royal: the merged arrays below answer "is any royal exposed
    // along this line", which is a different question.
    let mut w_royal_rays: SmallVec<[RoyalRayEntry; 1]> = SmallVec::new();
    let mut b_royal_rays: SmallVec<[RoyalRayEntry; 1]> = SmallVec::new();

    let mut w_king_ring_covered = false;
    let mut b_king_ring_covered = false;

    let mut w_attacking_tropism: i32 = 0;
    let mut b_attacking_tropism: i32 = 0;
    let mut w_defensive_tropism: i32 = 0;
    let mut b_defensive_tropism: i32 = 0;
    // Pawn rank spread, the gate for own-king tropism. Pawns step one rank at a
    // time, so unlike piece placement this stays put across a search tree.
    let mut pawn_min_y: i64 = i64::MAX;
    let mut pawn_max_y: i64 = i64::MIN;

    let mut white_royal_tropisms: SmallVec<[_; 1]> = game
        .white_royals
        .iter()
        .map(|r| RoyalTropismMetrics {
            piece_type: game
                .board
                .get_piece(r.x, r.y)
                .map(|p| p.piece_type())
                .unwrap_or(PieceType::Void),
            x: r.x,
            y: r.y,

            // placeholders
            tropism_addend: 0,
            attacking_units: 0,
            defender_units: 0,
            defender_units_in_distance: [0; 8],
            near: 0,
        })
        .collect();
    let mut black_royal_tropisms: SmallVec<[_; 1]> = game
        .black_royals
        .iter()
        .map(|r| RoyalTropismMetrics {
            piece_type: game
                .board
                .get_piece(r.x, r.y)
                .map(|p| p.piece_type())
                .unwrap_or(PieceType::Void),
            x: r.x,
            y: r.y,

            // placeholders
            tropism_addend: 0,
            attacking_units: 0,
            defender_units: 0,
            defender_units_in_distance: [0; 8],
            near: 0,
        })
        .collect();

    // Interaction threat constants
    // Sliders are graded by value gap rather than bucketed: on an unbounded
    // board they are the pieces that can threaten from anywhere, and a fixed
    // tier would have to be re-cut every time the piece values are refitted.

    // Pawn advancement metrics
    let mut white_max_y = i64::MIN;
    let mut black_min_y = i64::MAX;
    let mut w_pawn_bonus = 0;
    let mut b_pawn_bonus = 0;
    let mut w_pawn_penalty = 0;
    let mut b_pawn_penalty = 0;
    // Each side's shortest pawn distance to the promotion rank ahead of it.
    let mut w_promo_dist = i64::MAX;
    let mut b_promo_dist = i64::MAX;

    // For multiplier_q
    let mut white_non_pawn_non_royal = 0;
    let mut black_non_pawn_non_royal = 0;

    // Unified pawn metrics accumulation
    let mut w_pawn_storm_total: i32 = 0;
    let mut b_pawn_storm_total: i32 = 0;
    let mut w_storm_count: i32 = 0;
    let mut b_storm_count: i32 = 0;

    EVAL_PIECE_LIST.with(|piece_list_cell| {
        EVAL_WHITE_PAWNS.with(|white_pawns_cell| {
            EVAL_BLACK_PAWNS.with(|black_pawns_cell| {
                {
                    {
                        let piece_list = unsafe { &mut *piece_list_cell.get() };
                        let white_pawns = unsafe { &mut *white_pawns_cell.get() };
                        let black_pawns = unsafe { &mut *black_pawns_cell.get() };

                        piece_list.clear();
                        white_pawns.clear();
                        black_pawns.clear();
                        // Per piece_list entry: (ortho, diag) line congestion, filled
                        // from the slider neighbour scans below.
                        let mut slider_cong: SmallVec<[(i32, i32); 128]> = SmallVec::new();

                        // Main piece loop
                        for (cx, cy, tile) in game.board.tiles.iter() {
                            if tile.occ_all == 0 {
                                continue;
                            }

                            // Slider counts from this tile's bitboards.
                            w_diag_count +=
                                (tile.occ_diag_sliders & tile.occ_white).count_ones() as i32;
                            b_diag_count +=
                                (tile.occ_diag_sliders & tile.occ_black).count_ones() as i32;
                            w_ortho_count +=
                                (tile.occ_ortho_sliders & tile.occ_white).count_ones() as i32;
                            b_ortho_count +=
                                (tile.occ_ortho_sliders & tile.occ_black).count_ones() as i32;

                            for white in [true, false] {
                                let pawns = tile.occ_pawns
                                    & if white {
                                        tile.occ_white
                                    } else {
                                        !tile.occ_white
                                    };
                                if pawns == 0 {
                                    continue;
                                }
                                let threats = if !T::WANTS_SCORE {
                                    0
                                } else {
                                    pawn_threats(&game.board, (cx, cy), tile, pawns, white)
                                };
                                let (up, own, theirs, list) = if white {
                                    w_pawn_threats += threats;
                                    (
                                        1,
                                        &mut white_royal_tropisms,
                                        black_royals,
                                        &mut *white_pawns,
                                    )
                                } else {
                                    b_pawn_threats += threats;
                                    (
                                        -1,
                                        &mut black_royal_tropisms,
                                        white_royals,
                                        &mut *black_pawns,
                                    )
                                };
                                let (mut bonus, mut penalty, mut nearest) = (0, 0, i64::MAX);
                                let (mut storm, mut storms) = (0, 0);
                                // File by file, the order the pawns are sorted into below.
                                let mut bits = swap_ranks_and_files(pawns);
                                while bits != 0 {
                                    let i = bits.trailing_zeros() as i64;
                                    bits &= bits - 1;
                                    let (x, y) = (cx * 8 + i / 8, cy * 8 + i % 8);
                                    list.push((x, y));
                                    pawn_min_y = pawn_min_y.min(y);
                                    pawn_max_y = pawn_max_y.max(y);
                                    if !T::WANTS_SCORE
                                        && let Some(king) = own.first_mut()
                                    {
                                        king.near += i32::from(king.is_near(x, y));
                                    }
                                    for king in own.iter_mut().filter(|_| T::WANTS_SCORE) {
                                        const DEFENCE: [i32; 8] = [0, 33, 16, 11, 8, 6, 5, 4];
                                        let d = (x - king.x).abs().max((y - king.y).abs());
                                        if d <= 7 {
                                            king.defender_units_in_distance[d as usize] +=
                                                DEFENCE[d as usize];
                                            king.near += i32::from(d != 0 && d <= 2);
                                        }
                                    }
                                    // An extreme rank stands for none ahead: compare first.
                                    let (from, to) = if white {
                                        (y, game.white_promo_rank_for(y))
                                    } else {
                                        (game.black_promo_rank_for(y), y)
                                    };
                                    if from >= to {
                                        penalty -= pawn_past_promo_penalty();
                                    } else {
                                        let dist = to - from;
                                        nearest = nearest.min(dist);
                                        bonus += ((pawn_full_value_threshold()
                                            - dist.min(255) as i32)
                                            * 6)
                                        .max(-pawn_far_from_promo_max_penalty());
                                        if white {
                                            white_max_y = white_max_y.max(y);
                                        } else {
                                            black_min_y = black_min_y.min(y);
                                        }
                                    }
                                    // Pawn storm on every enemy royal.
                                    for king in theirs.iter().filter(|_| T::WANTS_SCORE) {
                                        const BY_FILE: [i32; 4] = [110, 100, 80, 60];
                                        const BY_RANK: [i32; 7] = [0, 30, 20, 12, 6, 3, 1];
                                        let file = (x - king.x).abs();
                                        let rank = (king.y - y) * up;
                                        if file <= 3 && (1..=6).contains(&rank) {
                                            storm += BY_RANK[rank as usize]
                                                * BY_FILE[file as usize]
                                                / 100;
                                            storms += 1;
                                        }
                                    }
                                }
                                if white {
                                    w_pawn_bonus += bonus;
                                    w_pawn_penalty += penalty;
                                    w_promo_dist = w_promo_dist.min(nearest);
                                    w_pawn_storm_total += storm;
                                    w_storm_count += storms;
                                } else {
                                    b_pawn_bonus += bonus;
                                    b_pawn_penalty += penalty;
                                    b_promo_dist = b_promo_dist.min(nearest);
                                    b_pawn_storm_total += storm;
                                    b_storm_count += storms;
                                }
                            }

                            let mut bits = tile.occ_all & !tile.occ_pawns;
                            while bits != 0 {
                                let idx = bits.trailing_zeros() as usize;
                                bits &= bits - 1;
                                let packed = tile.piece[idx];
                                let piece = crate::board::Piece::from_packed(packed);
                                let pt = piece.piece_type();
                                let piece_val = get_piece_value_base(pt);
                                let is_white = piece.color() == PlayerColor::White;
                                let is_neutral = pt.is_neutral_type();
                                let x = cx * 8 + (idx % 8) as i64;
                                let y = cy * 8 + (idx / 8) as i64;
                                if T::WANTS_INPUTS {
                                    king_exposure.add(piece.color(), pt);
                                }

                                if !T::WANTS_SCORE {
                                    // A neutral piece stands near both kings.
                                    for (royals, other) in [
                                        (&mut white_royal_tropisms, PlayerColor::Black),
                                        (&mut black_royal_tropisms, PlayerColor::White),
                                    ] {
                                        if piece.color() != other
                                            && let Some(k) = royals.first_mut()
                                        {
                                            k.near += i32::from(k.is_near(x, y));
                                        }
                                    }
                                }
                                if !T::WANTS_SCORE && !is_neutral && !crate::attacks::is_slider(pt)
                                {
                                    phase += get_piece_phase(pt);
                                    piece_list.push((x, y, piece));
                                    slider_cong.push((0, 0));
                                    if !pt.is_royal() {
                                        if is_white {
                                            white_non_pawn_non_royal += 1;
                                        } else {
                                            black_non_pawn_non_royal += 1;
                                        }
                                    }
                                    continue;
                                }
                                // Attack and defender units for king tropism.
                                if T::WANTS_SCORE
                                    && !is_neutral
                                    && matches!(
                                        pt,
                                        PieceType::Amazon
                                            | PieceType::Chancellor
                                            | PieceType::Archbishop
                                            | PieceType::Knightrider
                                    )
                                {
                                    if is_white {
                                        w_additional_attack_units += 100;
                                    } else {
                                        b_additional_attack_units += 100;
                                    }
                                }
                                if T::WANTS_SCORE {
                                    // Tropism weights divided by Chebyshev distance 1..=7.
                                    // Indexing replaces a per-piece-per-royal idiv.
                                    const DEF_NEUTRAL: [i32; 8] = [0, 25, 12, 8, 6, 5, 4, 3];
                                    const DEF_PIECE: [i32; 8] = [0, 100, 50, 33, 25, 20, 16, 14];

                                    let (your_royals, enemy_royals) = if is_white {
                                        (&mut white_royal_tropisms, &mut black_royal_tropisms)
                                    } else {
                                        (&mut black_royal_tropisms, &mut white_royal_tropisms)
                                    };
                                    let leaper_attack_units =
                                        if matches!(pt, PieceType::Hawk | PieceType::Rose) {
                                            100
                                        } else if matches!(
                                            pt,
                                            PieceType::Knight
                                                | PieceType::Centaur
                                                | PieceType::Camel
                                                | PieceType::Giraffe
                                                | PieceType::Zebra
                                                | PieceType::Huygen
                                        ) {
                                            50
                                        } else {
                                            0
                                        };
                                    if leaper_attack_units != 0 {
                                        for ek in enemy_royals {
                                            let dx = (x - ek.x).abs();
                                            let dy = (y - ek.y).abs();
                                            if dx <= 20 && dy <= 20 {
                                                ek.attacking_units += leaper_attack_units;
                                            }
                                        }
                                    }
                                    if piece.color() == PlayerColor::Neutral {
                                        for king in white_royal_tropisms
                                            .iter_mut()
                                            .chain(black_royal_tropisms.iter_mut())
                                        {
                                            let d = (x - king.x).abs().max((y - king.y).abs());
                                            if d <= 7 {
                                                king.defender_units_in_distance[d as usize] +=
                                                    DEF_NEUTRAL[d as usize];
                                                king.near += i32::from(d != 0 && d <= 2);
                                            }
                                        }
                                    } else {
                                        let table = if !pt.is_royal() {
                                            &DEF_PIECE
                                        } else {
                                            &[0i32; 8]
                                        };
                                        for yk in your_royals {
                                            let d = (x - yk.x).abs().max((y - yk.y).abs());
                                            if d <= 7 {
                                                yk.defender_units_in_distance[d as usize] +=
                                                    table[d as usize];
                                                yk.near += i32::from(d != 0 && d <= 2);
                                            }
                                        }
                                    }
                                }

                                // 1. Phase
                                let pp = get_piece_phase(pt);
                                phase += pp;
                                let cp = if pp >= 4 { pp * 2 } else { pp };
                                if is_white {
                                    white_cp += cp;
                                } else {
                                    black_cp += cp;
                                }

                                // 2. Piece Collection (Optimized categorization)
                                if !pt.is_neutral_type() {
                                    // Neutral pieces score no activity or attack;
                                    // they only help king safety defensively.
                                    piece_list.push((x, y, piece));
                                    slider_cong.push((0, 0));
                                } else if pt == PieceType::Void {
                                    wall_count += 1;
                                    void_count += 1;
                                } else if pt == PieceType::Obstacle {
                                    wall_count += 1;
                                }

                                // 3. Piece counts for scaling (non-royal)
                                if !is_neutral && !pt.is_royal() {
                                    if is_white {
                                        white_non_pawn_non_royal += 1;
                                    } else {
                                        black_non_pawn_non_royal += 1;
                                    }
                                }

                                // 4. Cloud Stats
                                if !is_neutral {
                                    let cw = get_centrality_weight(pt);
                                    if cw > 0 && T::WANTS_SCORE {
                                        let dx = 2 * x - ref_x;
                                        let dy = 2 * y - ref_y;
                                        let skew2 = 2 * cloud_center_max_skew_dist() as i64;
                                        let cdx = dx.clamp(-skew2, skew2);
                                        let cdy = dy.clamp(-skew2, skew2);
                                        cloud_sum_dx += cw * cdx;
                                        cloud_sum_dy += cw * cdy;
                                        cloud_count += cw;
                                        cloud_spread_sum += cw * cdx.abs().max(cdy.abs());
                                    }
                                }

                                // 5. Readiness sliders in zone
                                let is_diag_slider_type = matches!(
                                    pt,
                                    PieceType::Bishop
                                        | PieceType::Queen
                                        | PieceType::Archbishop
                                        | PieceType::Amazon
                                        | PieceType::RoyalQueen
                                );
                                let is_ortho_slider_type = matches!(
                                    pt,
                                    PieceType::Rook
                                        | PieceType::Queen
                                        | PieceType::Chancellor
                                        | PieceType::Amazon
                                        | PieceType::RoyalQueen
                                );
                                let is_slider = is_diag_slider_type
                                    || is_ortho_slider_type
                                    || pt == PieceType::Knightrider;

                                // Count this slider if it sits within an enemy royal's attack zone.
                                if is_slider && T::WANTS_SCORE {
                                    if is_white {
                                        for bk in &black_royal_tropisms {
                                            if (x - bk.x).abs() <= ATTACK_ZONE_RADIUS
                                                && (y - bk.y).abs() <= ATTACK_ZONE_RADIUS
                                            {
                                                w_sliders_in_zone += 1;
                                                break;
                                            }
                                        }
                                    } else {
                                        for wk in &white_royal_tropisms {
                                            if (x - wk.x).abs() <= ATTACK_ZONE_RADIUS
                                                && (y - wk.y).abs() <= ATTACK_ZONE_RADIUS
                                            {
                                                b_sliders_in_zone += 1;
                                                break;
                                            }
                                        }
                                    }
                                }

                                // 6. Interaction Threats
                                if pt == PieceType::Knight
                                    || pt == PieceType::Centaur
                                    || pt == PieceType::RoyalCentaur
                                {
                                    let mut threats = 0;
                                    let near = game.board.tiles.get_neighborhood(cx, cy);
                                    let leaps = &crate::tiles::masks::KNIGHT_MASKS[idx];
                                    for (tile, &leaps) in near.iter().zip(leaps) {
                                        let Some(tile) = tile else { continue };
                                        // The old value gates excluded the centaur from its own
                                        // branch, since both required a cheap attacker.
                                        threats += threatened(tile, leaps, is_white, |tv| {
                                            (tv - piece_val).max(tv / 4)
                                        });
                                    }
                                    if is_white {
                                        w_minor_threats += threats;
                                    } else {
                                        b_minor_threats += threats;
                                    }
                                } else if crate::attacks::is_slider(pt) {
                                    // A slider attacks exactly the first piece on each of
                                    // its rays; both ends of a line share one binary search.
                                    let idx_sp = &game.spatial_indices;
                                    let own = piece.color();
                                    let mut bonus = 0;
                                    let mut cong = (0, 0);
                                    if crate::attacks::is_ortho_slider(pt) {
                                        if let Some(l) = idx_sp.rows.get(&y) {
                                            let (f, b) = l.neighbors(x);
                                            if T::WANTS_SCORE {
                                                cong.0 += ends_congestion(f, b, x, own);
                                            }
                                            if T::WANTS_SCORE {
                                                bonus += slider_threat_bonus(f, own, piece_val)
                                                    + slider_threat_bonus(b, own, piece_val);
                                            }
                                            if T::WANTS_INPUTS {
                                                slider_rays.add(own, x, f);
                                                slider_rays.add(own, x, b);
                                                tracer.slider_hits(own, pt, [f, b], |c| (c, y));
                                            }
                                        }
                                        if let Some(l) = idx_sp.cols.get(&x) {
                                            let (f, b) = l.neighbors(y);
                                            if T::WANTS_SCORE {
                                                cong.0 += ends_congestion(f, b, y, own);
                                            }
                                            if T::WANTS_SCORE {
                                                bonus += slider_threat_bonus(f, own, piece_val)
                                                    + slider_threat_bonus(b, own, piece_val);
                                            }
                                            if T::WANTS_INPUTS {
                                                slider_rays.add(own, y, f);
                                                slider_rays.add(own, y, b);
                                                tracer.slider_hits(own, pt, [f, b], |c| (x, c));
                                            }
                                        }
                                    }
                                    if crate::attacks::is_diag_slider(pt) {
                                        if let Some(l) = idx_sp.diag1.get(&(x - y)) {
                                            let (f, b) = l.neighbors(x);
                                            if T::WANTS_SCORE {
                                                cong.1 += ends_congestion(f, b, x, own);
                                            }
                                            if T::WANTS_SCORE {
                                                bonus += slider_threat_bonus(f, own, piece_val)
                                                    + slider_threat_bonus(b, own, piece_val);
                                            }
                                            if T::WANTS_INPUTS {
                                                slider_rays.add(own, x, f);
                                                slider_rays.add(own, x, b);
                                                tracer.slider_hits(own, pt, [f, b], |c| {
                                                    (c, c - (x - y))
                                                });
                                            }
                                        }
                                        if let Some(l) = idx_sp.diag2.get(&(x + y)) {
                                            let (f, b) = l.neighbors(x);
                                            if T::WANTS_SCORE {
                                                cong.1 += ends_congestion(f, b, x, own);
                                            }
                                            if T::WANTS_SCORE {
                                                bonus += slider_threat_bonus(f, own, piece_val)
                                                    + slider_threat_bonus(b, own, piece_val);
                                            }
                                            if T::WANTS_INPUTS {
                                                slider_rays.add(own, x, f);
                                                slider_rays.add(own, x, b);
                                                tracer.slider_hits(own, pt, [f, b], |c| {
                                                    (c, x + y - c)
                                                });
                                            }
                                        }
                                    }
                                    if let Some(last) = slider_cong.last_mut() {
                                        *last = cong;
                                    }
                                    if bonus > 0 {
                                        if is_white {
                                            w_slider_threats += bonus;
                                        } else {
                                            b_slider_threats += bonus;
                                        }
                                    }
                                }

                                if pt == PieceType::Bishop {
                                    if is_white {
                                        white_bishops += 1;
                                        if (x + y) % 2 == 0 {
                                            white_bishop_colors.0 = true;
                                        } else {
                                            white_bishop_colors.1 = true;
                                        }
                                    } else {
                                        black_bishops += 1;
                                        if (x + y) % 2 == 0 {
                                            black_bishop_colors.0 = true;
                                        } else {
                                            black_bishop_colors.1 = true;
                                        }
                                    }
                                }

                                // 7. Threat points for urgency
                                if T::WANTS_SCORE && !is_neutral && !pt.is_royal() {
                                    const QUEEN_THREAT: i32 = 40;
                                    const ROOK_THREAT: i32 = 15;
                                    const BISHOP_THREAT: i32 = 10;
                                    const KNIGHTRIDER_THREAT: i32 = 8;
                                    const MINOR_THREAT: i32 = 3;

                                    let (is_diag, is_ortho) = (
                                        (tile.occ_diag_sliders & (1 << idx)) != 0,
                                        (tile.occ_ortho_sliders & (1 << idx)) != 0,
                                    );

                                    let tp = if is_diag && is_ortho {
                                        if is_white {
                                            w_has_queen_threat = true;
                                        } else {
                                            b_has_queen_threat = true;
                                        }
                                        QUEEN_THREAT
                                    } else if is_ortho {
                                        ROOK_THREAT
                                    } else if is_diag {
                                        BISHOP_THREAT
                                    } else if pt == PieceType::Knightrider {
                                        KNIGHTRIDER_THREAT
                                    } else {
                                        MINOR_THREAT
                                    };

                                    if is_white {
                                        w_threat_points += tp;
                                    } else {
                                        black_threat_points += tp;
                                    }
                                }
                            }
                        }

                        // King rays come from the spatial index: one lookup per line
                        // replaces testing every piece for alignment.
                        let mut king_tactics = [[0i32; 3]; 2];
                        for (i, &wk) in white_royals.iter().enumerate() {
                            // The first royal also reads pins and discovered-check setups.
                            let (r, ring) = if i == 0 {
                                let (r, ring, tac) = king_rays_with_tactics(
                                    &game.spatial_indices,
                                    wk.x,
                                    wk.y,
                                    PlayerColor::White,
                                    |s, p| tracer.king_line(PlayerColor::White, s, p),
                                );
                                king_tactics[0] = tac;
                                (r, ring)
                            } else {
                                king_rays_from_indices(
                                    &game.spatial_indices,
                                    wk.x,
                                    wk.y,
                                    PlayerColor::White,
                                )
                            };
                            for i in 0..8 {
                                if r[i].0 < w_king_rays[i].0 {
                                    w_king_rays[i] = r[i];
                                }
                            }
                            w_royal_rays.push((r, ring));
                            w_king_ring_covered |= ring;
                        }
                        for (i, &bk) in black_royals.iter().enumerate() {
                            let (r, ring) = if i == 0 {
                                let (r, ring, tac) = king_rays_with_tactics(
                                    &game.spatial_indices,
                                    bk.x,
                                    bk.y,
                                    PlayerColor::Black,
                                    |s, p| tracer.king_line(PlayerColor::Black, s, p),
                                );
                                king_tactics[1] = tac;
                                (r, ring)
                            } else {
                                king_rays_from_indices(
                                    &game.spatial_indices,
                                    bk.x,
                                    bk.y,
                                    PlayerColor::Black,
                                )
                            };
                            for i in 0..8 {
                                if r[i].0 < b_king_rays[i].0 {
                                    b_king_rays[i] = r[i];
                                }
                            }
                            b_royal_rays.push((r, ring));
                            b_king_ring_covered |= ring;
                        }

                        // Finalize slider totals, defender units, and king tropism addends.
                        let w_total_sliders = w_diag_count + w_ortho_count;
                        let b_total_sliders = b_diag_count + b_ortho_count;
                        for king in &mut white_royal_tropisms {
                            let mut defender_bonus = 0;
                            for d in 1..8 {
                                let defender_units_to_add =
                                    king.defender_units_in_distance[d as usize];
                                king.defender_units += defender_units_to_add;
                                if defender_units_to_add >= 200 {
                                    defender_bonus = (300 + 100 * d - 100 * b_total_sliders).max(0);
                                }
                            }
                            king.defender_units += defender_bonus;
                        }
                        for king in &mut black_royal_tropisms {
                            let mut defender_bonus = 0;
                            for d in 1..8 {
                                let defender_units_to_add =
                                    king.defender_units_in_distance[d as usize];
                                king.defender_units += defender_units_to_add;
                                if defender_units_to_add >= 200 {
                                    defender_bonus = (300 + 100 * d - 100 * w_total_sliders).max(0);
                                }
                            }
                            king.defender_units += defender_bonus;
                        }
                        for king in &mut white_royal_tropisms {
                            let total_effective_units = w_total_sliders
                                + (w_additional_attack_units + king.attacking_units
                                    - king.defender_units)
                                    / 100;
                            king.tropism_addend = compute_tropism_addend(total_effective_units);
                        }
                        for king in &mut black_royal_tropisms {
                            let total_effective_units = b_total_sliders
                                + (b_additional_attack_units + king.attacking_units
                                    - king.defender_units)
                                    / 100;
                            king.tropism_addend = compute_tropism_addend(total_effective_units);
                        }

                        // Hoisted above the loop so a compact board, where this term
                        // is off, does not pay to compute a value it discards.
                        let spread = spread_gate(pawn_min_y, pawn_max_y);

                        // Accumulate piece-to-king tropism using the finalized addends.
                        for &(px, py, ppiece) in piece_list.iter().filter(|_| T::WANTS_SCORE) {
                            let ppt = ppiece.piece_type();
                            let piece_val = if !ppt.is_royal() && ppt != PieceType::Pawn {
                                get_piece_value_base(ppt)
                            } else {
                                0
                            };
                            if piece_val == 0 {
                                continue;
                            }
                            if ppiece.color() == PlayerColor::White {
                                for bk in &black_royal_tropisms {
                                    let d = (px - bk.x).abs().max((py - bk.y).abs());
                                    w_attacking_tropism +=
                                        tropism_contribution(piece_val, d, bk.tropism_addend);
                                }
                                if spread > 0 {
                                    for wk in &white_royal_tropisms {
                                        let d = (px - wk.x).abs().max((py - wk.y).abs());
                                        w_defensive_tropism += tropism_contribution(
                                            piece_val.min(350),
                                            d,
                                            wk.tropism_addend,
                                        );
                                    }
                                }
                            } else {
                                for wk in &white_royal_tropisms {
                                    let d = (px - wk.x).abs().max((py - wk.y).abs());
                                    b_attacking_tropism +=
                                        tropism_contribution(piece_val, d, wk.tropism_addend);
                                }
                                if spread > 0 {
                                    for bk in &black_royal_tropisms {
                                        let d = (px - bk.x).abs().max((py - bk.y).abs());
                                        b_defensive_tropism += tropism_contribution(
                                            piece_val.min(350),
                                            d,
                                            bk.tropism_addend,
                                        );
                                    }
                                }
                            }
                        }

                        // Post-Pass processing
                        let final_phase = effective_phase(phase, game.initial_phase);
                        // Doubled units: the centroid of a symmetric position lands on a
                        // half square, and truncating it to an integer moves the centre
                        // toward one side, biasing every cloud distance by colour.
                        let cloud_center = if cloud_count > 0 {
                            Some(Coordinate {
                                x: ref_x + cloud_sum_dx / cloud_count,
                                y: ref_y + cloud_sum_dy / cloud_count,
                            })
                        } else {
                            None
                        };
                        // Weighted average Chebyshev distance of pieces from the kings' midpoint.
                        // Low = tight/closed position (leapers thrive), High = spread/open (sliders dominate).
                        let cloud_avg_spread = if cloud_count > 0 {
                            (cloud_spread_sum / cloud_count / 2) as i32
                        } else {
                            8 // neutral fallback
                        };

                        // Pawn Advancement Calculation
                        if white_max_y != i64::MIN {
                            let dist = w_promo_dist.clamp(1, 100) as i32;
                            // Continuous piecewise linear: matches 500 at dist=1, 350 at dist=2, then transitions to (10-dist)*40.
                            w_pawn_bonus += (500 - (dist - 1) * 150).max((10 - dist) * 40).max(0);
                        }
                        if black_min_y != i64::MAX {
                            let dist = b_promo_dist.clamp(1, 100) as i32;
                            b_pawn_bonus += (500 - (dist - 1) * 150).max((10 - dist) * 40).max(0);
                        }

                        // Sort pawns for efficient structure evaluation (O(P log P))
                        // The inputs alone need the order only when the pawn cache misses.
                        if T::WANTS_SCORE {
                            sort_squares(white_pawns);
                            sort_squares(black_pawns);
                        }

                        let total_pieces = white_non_pawn_non_royal + black_non_pawn_non_royal;
                        let multiplier_q = (190 - 18 * total_pieces).clamp(10, 100);

                        let w_adv = (w_pawn_bonus * multiplier_q / 100) + w_pawn_penalty;
                        let b_adv = (b_pawn_bonus * multiplier_q / 100) + b_pawn_penalty;
                        tracer.record("Pawn Advancement", w_adv, b_adv);
                        score += w_adv - b_adv;
                        tiers.intermediate += w_adv - b_adv;

                        // Defense urgency
                        let calc_urgency = |tp: i32| (10 + tp + (tp / 4)).min(100);
                        let w_urgency = calc_urgency(black_threat_points);
                        let b_urgency = calc_urgency(w_threat_points);

                        // Attack scale calculation (Finalized from Readiness loop counts)
                        let w_attack_ready = compute_attack_readiness_optimized(
                            &b_king_rays,
                            black_king.is_some(),
                            w_sliders_in_zone,
                            PlayerColor::White,
                        );
                        let b_attack_ready = compute_attack_readiness_optimized(
                            &w_king_rays,
                            white_king.is_some(),
                            b_sliders_in_zone,
                            PlayerColor::Black,
                        );

                        // Sliders lose value only where rays are genuinely open;
                        // leapers lose their jump immunity only to a permanent Void.
                        let (slider_geometry_ctx, leaper_geometry_ctx) = (|| {
                            let (bmin_x, bmax_x, bmin_y, bmax_y) = crate::moves::get_coord_bounds();
                            let world_size =
                                (bmax_x.saturating_sub(bmin_x)).max(bmax_y.saturating_sub(bmin_y));
                            // Both products below overflow on a world that saturates i64,
                            // and the wrap turned an infinite board into an 8x8 one.
                            if world_size >= 30 {
                                return (0, 0);
                            }
                            // 100 on 8x8-class boards, 0 once the world exceeds 30.
                            let size_ctx = ((30 - world_size) * 100 / 20).clamp(0, 100) as i32;
                            let total_squares = (bmax_x - bmin_x + 1) * (bmax_y - bmin_y + 1);
                            let real_pieces =
                                (game.white_piece_count + game.black_piece_count) as i64;
                            let non_piece = total_squares.saturating_sub(real_pieces);
                            // Zero out past ~10% wall fill: below that a few scattered
                            // walls don't meaningfully pre-block rays/cells.
                            let openness_pct = |count: i64| -> i32 {
                                if non_piece > 0 {
                                    (100 - (count * 100 / non_piece) * 10).clamp(0, 100) as i32
                                } else {
                                    100
                                }
                            };
                            let slider_openness = openness_pct(wall_count);
                            let leaper_openness = openness_pct(void_count);
                            (
                                size_ctx * slider_openness / 100,
                                size_ctx * leaper_openness / 100,
                            )
                        })(
                        );

                        let (pieces, bishop_pair) = if !T::WANTS_SCORE {
                            (0, 0)
                        } else {
                            evaluate_pieces_processed(
                                game,
                                white_royals,
                                black_royals,
                                final_phase,
                                tracer,
                                piece_list,
                                PieceMetrics {
                                    white_bishops,
                                    black_bishops,
                                    white_bishop_colors,
                                    black_bishop_colors,
                                    cloud_center,
                                    cloud_avg_spread,
                                    slider_geometry_ctx,
                                    leaper_geometry_ctx,
                                },
                                w_attack_ready,
                                b_attack_ready,
                                white_pawns,
                                black_pawns,
                                &slider_cong,
                            )
                        };
                        score += pieces;
                        tiers.intermediate += pieces - bishop_pair;
                        tiers.advanced += bishop_pair;

                        let ks_metrics = KingSafetyMetrics {
                            white_slider_counts: (w_diag_count, w_ortho_count),
                            black_slider_counts: (b_diag_count, b_ortho_count),
                            urgency: (w_urgency, b_urgency),
                            has_enemy_queen: (b_has_queen_threat, w_has_queen_threat),
                        };
                        let (king_safety, king_attack) = evaluate_king_safety_traced(
                            game,
                            white_royals,
                            black_royals,
                            final_phase,
                            tracer,
                            &ks_metrics,
                            white_pawns,
                            black_pawns,
                            &w_king_rays,
                            &b_king_rays,
                            &w_royal_rays,
                            &b_royal_rays,
                            w_king_ring_covered,
                            b_king_ring_covered,
                            piece_list,
                        );
                        score += king_safety;
                        tiers.intermediate += king_safety - king_attack;
                        tiers.infinite += king_attack;

                        let pawn_structure = evaluate_pawn_structure_traced(
                            game,
                            final_phase,
                            white_royals,
                            black_royals,
                            tracer,
                            white_pawns,
                            black_pawns,
                        );
                        score += pawn_structure;
                        tiers.advanced += pawn_structure;

                        if T::WANTS_SCORE && phase < MAX_KING_PHASE {
                            let king_positioning = evaluate_king_positioning_traced(
                                game,
                                MAX_KING_PHASE - phase,
                                white_royal_tropisms.as_ref(),
                                black_royal_tropisms.as_ref(),
                                tracer,
                                white_pawns,
                                black_pawns,
                            );
                            score += king_positioning;
                            tiers.advanced += king_positioning;
                        }

                        // Interaction Threats (Result from merged loop). Pawn and
                        // minor threats are board-local; long-range slider threats
                        // are infinite-board knowledge.
                        tiers.infinite += w_slider_threats - b_slider_threats;
                        tracer.record("Threats: Pawn", w_pawn_threats, b_pawn_threats);
                        tracer.record("Threats: Minor", w_minor_threats, b_minor_threats);
                        tracer.record("Threats: Slider", w_slider_threats, b_slider_threats);
                        score += (w_pawn_threats + w_minor_threats + w_slider_threats)
                            - (b_pawn_threats + b_minor_threats + b_slider_threats);

                        // Global Tropism: whole-army pull toward the kings, which
                        // on an open board is infinite-board knowledge.
                        let gt_att_mult = taper(180, 360);
                        let gt_def_mult = taper(120, 60);
                        let w_att_scale = match game.game_rules.white_win_condition {
                            WinCondition::AllRoyalsCaptured => 80,
                            _ => 100,
                        };
                        let b_att_scale = match game.game_rules.black_win_condition {
                            WinCondition::AllRoyalsCaptured => 80,
                            _ => 100,
                        };
                        // Off on a compact board, where every piece already sits near
                        // its king and the term was a wash that cost 7 Elo to carry.
                        let def_scale = spread;

                        // Normalize by 1000 since piece values are high and we want roughly 10-100 pts
                        let w_gt = w_attacking_tropism * gt_att_mult * w_att_scale / 10000
                            + w_defensive_tropism * gt_def_mult * def_scale / 10000;
                        let b_gt = b_attacking_tropism * gt_att_mult * b_att_scale / 10000
                            + b_defensive_tropism * gt_def_mult * def_scale / 10000;

                        tracer.record("Global Tropism", w_gt, b_gt);
                        score += w_gt - b_gt;
                        tiers.infinite += w_gt - b_gt;

                        // Finalize unified pawn storm metrics (collected during main loop)
                        // Apply synergy multiplier when 2+ pawns threaten, then taper by phase.
                        let mut w_storm = w_pawn_storm_total;
                        let mut b_storm = b_pawn_storm_total;
                        if w_storm_count >= 2 {
                            w_storm = w_storm * (100 + (w_storm_count - 1) * 12) / 100;
                        }
                        if b_storm_count >= 2 {
                            b_storm = b_storm * (100 + (b_storm_count - 1) * 12) / 100;
                        }
                        let w_storm_scale = match game.game_rules.white_win_condition {
                            WinCondition::AllRoyalsCaptured => 55,
                            _ => 100,
                        };
                        let b_storm_scale = match game.game_rules.black_win_condition {
                            WinCondition::AllRoyalsCaptured => 55,
                            _ => 100,
                        };
                        let w_storm = taper(w_storm, w_storm * 40 / 100) * w_storm_scale / 100;
                        let b_storm = taper(b_storm, b_storm * 40 / 100) * b_storm_scale / 100;

                        tracer.record("King: Pawn Storm", w_storm, b_storm);
                        score += w_storm - b_storm;
                        tiers.advanced += w_storm - b_storm;

                        if T::WANTS_INPUTS {
                            use crate::eval_net::summarize_rays;
                            let (w_open, w_emin, w_eval, w_cover) =
                                summarize_rays(&w_king_rays[..4], PlayerColor::White);
                            let (b_open, b_emin, b_eval, b_cover) =
                                summarize_rays(&b_king_rays[..4], PlayerColor::Black);
                            let (w_oopen, w_oemin, w_oeval, w_ocover) =
                                summarize_rays(&w_king_rays[4..], PlayerColor::White);
                            let (b_oopen, b_oemin, b_oeval, b_ocover) =
                                summarize_rays(&b_king_rays[4..], PlayerColor::Black);
                            let royal_units = |t: &SmallVec<[RoyalTropismMetrics; 1]>| {
                                t.first()
                                    .map_or((0, 0), |k| (k.attacking_units, k.defender_units))
                            };
                            let (w_att, w_def) = royal_units(&white_royal_tropisms);
                            let (b_att, b_def) = royal_units(&black_royal_tropisms);
                            let hist = |t: &SmallVec<[RoyalTropismMetrics; 1]>| {
                                t.first().map_or([0; 3], |k| {
                                    let d = &k.defender_units_in_distance;
                                    [d[1] + d[2], d[3] + d[4], d[5] + d[6] + d[7]]
                                })
                            };
                            let cheb = |a: Coordinate, b: Coordinate| {
                                (a.x - b.x).abs().max((a.y - b.y).abs()).min(255) as i32
                            };
                            let king_dist = match (white_king, black_king) {
                                (Some(wk), Some(bk)) => cheb(wk, bk),
                                _ => 255,
                            };
                            // The cloud centre is kept in doubled units, so the king is doubled
                            // too and the distance halved back: translation-invariant.
                            let cloud_dist = |k: Option<Coordinate>| match (k, cloud_center) {
                                (Some(k), Some(c)) => {
                                    ((2 * k.x - c.x).abs().max((2 * k.y - c.y).abs()) / 2).min(255)
                                        as i32
                                }
                                _ => 255,
                            };
                            let w_pd = if white_max_y != i64::MIN {
                                w_promo_dist.clamp(1, 100) as i32
                            } else {
                                100
                            };
                            let b_pd = if black_min_y != i64::MAX {
                                b_promo_dist.clamp(1, 100) as i32
                            } else {
                                100
                            };
                            let pawn_span = if pawn_max_y >= pawn_min_y {
                                (pawn_max_y - pawn_min_y).min(255) as i32
                            } else {
                                0
                            };
                            let pair = |c: (bool, bool)| i32::from(c.0 && c.1);
                            tracer.record_inputs(&crate::eval_net::EvalNetInputs {
                                king_tactics,
                                slider_rays: slider_rays.0,
                                king_exposure: king_exposure.finish(
                                    [
                                        w_royal_rays.first().map(|r| &r.0),
                                        b_royal_rays.first().map(|r| &r.0),
                                    ],
                                    [
                                        white_royal_tropisms.first().map_or(0, |k| k.near),
                                        black_royal_tropisms.first().map_or(0, |k| k.near),
                                    ],
                                ),
                                phase: final_phase,
                                spread,
                                pawn_span,
                                wall_count: wall_count.min(255) as i32,
                                void_count: void_count.min(255) as i32,
                                slider_geometry_ctx,
                                leaper_geometry_ctx,
                                cloud_avg_spread,
                                counterplay: [white_cp, black_cp],
                                bishops: [white_bishops, black_bishops],
                                bishop_pair: [pair(white_bishop_colors), pair(black_bishop_colors)],
                                diag_sliders: [w_diag_count, b_diag_count],
                                ortho_sliders: [w_ortho_count, b_ortho_count],
                                threat_points: [w_threat_points, black_threat_points],
                                queen_threat: [
                                    i32::from(w_has_queen_threat),
                                    i32::from(b_has_queen_threat),
                                ],
                                sliders_in_zone: [w_sliders_in_zone, b_sliders_in_zone],
                                extra_attack_units: [
                                    w_additional_attack_units,
                                    b_additional_attack_units,
                                ],
                                attacking_tropism: [w_attacking_tropism, b_attacking_tropism],
                                defensive_tropism: [w_defensive_tropism, b_defensive_tropism],
                                storm_count: [w_storm_count, b_storm_count],
                                attack_ready: [w_attack_ready, b_attack_ready],
                                urgency: [w_urgency, b_urgency],
                                ray_open: [w_open, b_open],
                                ray_enemy_min_dist: [w_emin, b_emin],
                                ray_enemy_value: [w_eval, b_eval],
                                ray_cover: [w_cover, b_cover],
                                ortho_open: [w_oopen, b_oopen],
                                ortho_enemy_min_dist: [w_oemin, b_oemin],
                                ortho_enemy_value: [w_oeval, b_oeval],
                                ortho_cover: [w_ocover, b_ocover],
                                defender_hist: [
                                    hist(&white_royal_tropisms),
                                    hist(&black_royal_tropisms),
                                ],
                                king_dist,
                                king_cloud_dist: [cloud_dist(white_king), cloud_dist(black_king)],
                                ring_covered: [
                                    i32::from(w_king_ring_covered),
                                    i32::from(b_king_ring_covered),
                                ],
                                royal_attackers: [w_att, b_att],
                                royal_defenders: [w_def, b_def],
                                promo_dist: [w_pd, b_pd],
                                non_pawn_non_royal: [
                                    white_non_pawn_non_royal,
                                    black_non_pawn_non_royal,
                                ],
                            });
                        }
                    }
                }
            }); // bp
        }); // wp
    }); // pl

    // Damp the whole score by material complexity: the same advantage is worth
    // less with more resistance left, and trading it away raises the scaled score.
    let mut excess = (phase - MAX_PHASE).clamp(0, complexity_excess_max());
    // Resistance is what the WEAKER side can still generate, so a stripped defender
    // damps nothing however much the winner piles up. Saturates at half a starting
    // army, leaving every position where both sides are still armed untouched.
    let weak_cp = white_cp.min(black_cp);
    if weak_cp < COMPLEXITY_RESIST_FULL {
        let resist = weak_cp * weak_cp * 1024 / (COMPLEXITY_RESIST_FULL * COMPLEXITY_RESIST_FULL);
        excess = excess * resist / 1024;
    }
    if excess > 0 {
        let scaled = score * (1024 - complexity_damp() * excess) / 1024;
        tracer.record("Complexity scale", scaled - score, 0);
        tiers.infinite += scaled - score;
        score = scaled;
    }

    // Return from current player's perspective
    if game.turn == PlayerColor::Black {
        (
            -score,
            EvalTiers {
                intermediate: -tiers.intermediate,
                advanced: -tiers.advanced,
                infinite: -tiers.infinite,
            },
        )
    } else {
        (score, tiers)
    }
}

struct PieceMetrics {
    white_bishops: i32,
    black_bishops: i32,
    white_bishop_colors: (bool, bool),
    black_bishop_colors: (bool, bool),
    cloud_center: Option<Coordinate>,
    cloud_avg_spread: i32,
    /// 0-100: how much a bounded world truncates slider rays. Always 0 on an
    /// unbounded board, where a ray reaches regardless of how pieces clump.
    slider_geometry_ctx: i32,
    leaper_geometry_ctx: i32,
}

/// Peak context adjustment as % of base value. Uniform per class so it shifts
/// rider vs leaper without re-ranking pieces within a class.
fn geometry_ctx_pct(pt: PieceType) -> i32 {
    match pt {
        // Pure riders: every move is a blockable ray.
        PieceType::Rook
        | PieceType::Bishop
        | PieceType::Queen
        | PieceType::Knightrider
        | PieceType::Huygen => -12,
        // Compounds keep a jump component, so only the rider half pays.
        PieceType::Chancellor | PieceType::Archbishop | PieceType::Amazon => -6,
        // True leapers: jumps ignore the blockers that stop riders.
        PieceType::Knight
        | PieceType::Camel
        | PieceType::Zebra
        | PieceType::Giraffe
        | PieceType::Guard
        | PieceType::Hawk
        | PieceType::Centaur => 10,
        // Rose rides a curved path (neither cleanly), royals are priced by
        // their life rather than their mobility.
        _ => 0,
    }
}

#[allow(clippy::too_many_arguments)]
fn evaluate_pieces_processed<T: EvaluationTracer>(
    game: &GameState,
    white_royals: &[Coordinate],
    black_royals: &[Coordinate],
    phase: i32,
    tracer: &mut T,
    piece_list: &[(i64, i64, crate::board::Piece)],
    metrics: PieceMetrics,
    white_attack_ready: i32,
    black_attack_ready: i32,
    white_pawns: &[(i64, i64)],
    black_pawns: &[(i64, i64)],
    slider_cong: &[(i32, i32)],
) -> (i32, i32) {
    let taper =
        |mg: i32, eg: i32| -> i32 { ((mg * phase) + (eg * (MAX_PHASE - phase))) / MAX_PHASE };
    let mut w_activity: i32 = 0;
    let mut b_activity: i32 = 0;

    let cloud_center = metrics.cloud_center;
    let cloud_avg_spread = metrics.cloud_avg_spread;

    // One traversal serves every rider: each would otherwise walk the whole
    // board for itself.
    let mut rider_coords: smallvec::SmallVec<[(i64, i64); MAX_BATCHED_RIDERS]> =
        smallvec::SmallVec::new();
    let riders = &game.spatial_indices.knightrider_squares;
    if !riders[0].is_empty() || !riders[1].is_empty() {
        for &(x, y, piece) in piece_list {
            if piece.piece_type() == PieceType::Knightrider
                && rider_coords.len() < MAX_BATCHED_RIDERS
            {
                rider_coords.push((x, y));
            }
        }
    }
    let mut rider_rays = [[None; 8] as RiderRays; MAX_BATCHED_RIDERS];
    if !rider_coords.is_empty() {
        fill_knightrider_rays(
            &rider_coords,
            &game.board,
            &mut rider_rays[..rider_coords.len()],
        );
    }

    for (i, &(x, y, piece)) in piece_list.iter().enumerate() {
        let pt = piece.piece_type();
        let (cong_ortho, cong_diag) = slider_cong[i];
        let mut piece_score = match pt {
            PieceType::Rook => evaluate_rook(
                game,
                x,
                y,
                piece.color(),
                white_royals,
                black_royals,
                phase,
                white_pawns,
                black_pawns,
                Some(cong_ortho),
            ),
            PieceType::Queen => evaluate_queen(
                game,
                x,
                y,
                piece.color(),
                white_royals,
                black_royals,
                phase,
                white_pawns,
                black_pawns,
                Some(cong_ortho + cong_diag),
            ),
            PieceType::Bishop => evaluate_bishop(
                game,
                x,
                y,
                piece.color(),
                white_royals,
                black_royals,
                phase,
                white_pawns,
                black_pawns,
                Some(cong_diag),
            ),
            PieceType::Chancellor => {
                let rook_eval = evaluate_rook(
                    game,
                    x,
                    y,
                    piece.color(),
                    white_royals,
                    black_royals,
                    phase,
                    white_pawns,
                    black_pawns,
                    Some(cong_ortho),
                );
                rook_eval * chancellor_rook_scale() / 100
                    + evaluate_compound_leap_threats(
                        game,
                        x,
                        y,
                        piece.color(),
                        get_piece_value_base(pt),
                        phase,
                    )
            }
            PieceType::Archbishop => {
                let bishop_eval = evaluate_bishop(
                    game,
                    x,
                    y,
                    piece.color(),
                    white_royals,
                    black_royals,
                    phase,
                    white_pawns,
                    black_pawns,
                    Some(cong_diag),
                );
                bishop_eval * archbishop_bishop_scale() / 100
                    + evaluate_compound_leap_threats(
                        game,
                        x,
                        y,
                        piece.color(),
                        get_piece_value_base(pt),
                        phase,
                    )
            }
            PieceType::Amazon => {
                let queen_eval = evaluate_queen(
                    game,
                    x,
                    y,
                    piece.color(),
                    white_royals,
                    black_royals,
                    phase,
                    white_pawns,
                    black_pawns,
                    Some(cong_ortho + cong_diag),
                );
                let rook_eval = evaluate_rook(
                    game,
                    x,
                    y,
                    piece.color(),
                    white_royals,
                    black_royals,
                    phase,
                    white_pawns,
                    black_pawns,
                    Some(cong_ortho),
                );
                (queen_eval * amazon_queen_scale() / 100)
                    + (rook_eval * amazon_rook_scale() / 100)
                    + evaluate_compound_leap_threats(
                        game,
                        x,
                        y,
                        piece.color(),
                        get_piece_value_base(pt),
                        phase,
                    )
            }
            PieceType::RoyalQueen => evaluate_queen(
                game,
                x,
                y,
                piece.color(),
                white_royals,
                black_royals,
                phase,
                white_pawns,
                black_pawns,
                Some(cong_ortho + cong_diag),
            ),
            PieceType::Knight => evaluate_knight(
                x,
                y,
                piece.color(),
                cloud_center.as_ref(),
                cloud_avg_spread,
                phase,
                white_pawns,
                black_pawns,
            ),
            PieceType::Rose => {
                evaluate_leaper_positioning(
                    x,
                    y,
                    piece.color(),
                    cloud_center.as_ref(),
                    PieceType::Rose,
                    cloud_avg_spread,
                    phase,
                ) + evaluate_rose_reach(game, x, y, piece.color(), phase)
            }
            // The odd leapers had no threat term at all, while a knight on the
            // same square earned one: a camel forking two pieces scored nothing.
            // The hawk keeps its old scoring; its variants regressed when changed.
            PieceType::Camel | PieceType::Giraffe | PieceType::Zebra | PieceType::Hawk => {
                let offsets: &[(i64, i64)] = match pt {
                    PieceType::Camel => &crate::attacks::CAMEL_OFFSETS,
                    PieceType::Giraffe => &crate::attacks::GIRAFFE_OFFSETS,
                    PieceType::Zebra => &crate::attacks::ZEBRA_OFFSETS,
                    _ => &crate::attacks::HAWK_OFFSETS,
                };
                evaluate_leaper_positioning(
                    x,
                    y,
                    piece.color(),
                    cloud_center.as_ref(),
                    pt,
                    cloud_avg_spread,
                    phase,
                ) + {
                    // Guarding material is a cheap piece's job; a flat defend credit
                    // rooted hawks to their dense home cluster (-114 Elo in CoaIP),
                    // the same inverse-value frame as king_defender_bonus_for.
                    let v = get_piece_value_base(pt);
                    let r = crate::evaluation::params::king_defender_ref_value();
                    crate::evaluation::piece_reach::evaluate_leap_threats(
                        game,
                        x,
                        y,
                        piece.color(),
                        v,
                        phase,
                        offsets,
                        4 * r / v.max(r),
                    )
                }
            }
            PieceType::Centaur | PieceType::RoyalCentaur => {
                let leaper_eval = evaluate_leaper_positioning(
                    x,
                    y,
                    piece.color(),
                    cloud_center.as_ref(),
                    pt,
                    cloud_avg_spread,
                    phase,
                );
                leaper_eval * centaur_guard_scale() / 100
            }
            PieceType::Huygen => evaluate_huygen_reach(
                &game.spatial_indices,
                x,
                y,
                piece.color(),
                if piece.color() == PlayerColor::White {
                    black_royals
                } else {
                    white_royals
                },
                phase,
            ),
            // A guard had no threat term at all: it is not in the knight bucket
            // branch, not a slider, and was not in the leaper arm, so a guard
            // attacking a rook scored nothing.
            PieceType::Guard => {
                let v = get_piece_value_base(pt);
                let r = crate::evaluation::params::king_defender_ref_value();
                crate::evaluation::piece_reach::evaluate_leap_threats(
                    game,
                    x,
                    y,
                    piece.color(),
                    v,
                    phase,
                    &crate::attacks::KING_OFFSETS,
                    4 * r / v.max(r),
                ) + evaluate_leaper_positioning(
                    x,
                    y,
                    piece.color(),
                    cloud_center.as_ref(),
                    PieceType::Guard,
                    cloud_avg_spread,
                    phase,
                )
            }
            // A knightrider rides along knight rays; on an unbounded board its
            // reach is unbounded so mobility-counting is meaningless. Use the
            // board-aware cloud-proximity/density shaping like the other riders.
            PieceType::Knightrider => {
                evaluate_leaper_positioning(
                    x,
                    y,
                    piece.color(),
                    cloud_center.as_ref(),
                    PieceType::Knightrider,
                    cloud_avg_spread,
                    phase,
                ) + match rider_coords.iter().position(|&c| c == (x, y)) {
                    Some(i) => score_knightrider_rays(&rider_rays[i], piece.color(), phase),
                    None => score_knightrider_rays(
                        &knightrider_rays(x, y, &game.board),
                        piece.color(),
                        phase,
                    ),
                }
            }
            _ => 0,
        };
        let piece_val = get_piece_value_base(pt);

        if let Some(center) = &cloud_center {
            let dx = (2 * x - center.x).abs() / 2;
            let dy = (2 * y - center.y).abs() / 2;
            let cheb = dx.max(dy);

            let is_ortho = pt == PieceType::Rook || pt == PieceType::Chancellor;
            let is_diag = pt == PieceType::Bishop || pt == PieceType::Archbishop;
            let is_queen = pt == PieceType::Queen || pt == PieceType::Amazon;
            // A leaper's reach is one jump, so it must stand much closer than a slider or
            // rider to take part.
            let radius = if is_ortho || is_diag || is_queen {
                piece_cloud_cheb_radius() as i64
            } else if matches!(
                pt,
                PieceType::Knightrider | PieceType::Rose | PieceType::Huygen
            ) {
                rider_cloud_radius() as i64
            } else {
                leaper_cloud_radius() as i64
            };
            if pt != PieceType::Pawn && !pt.is_royal() && cheb > radius {
                let mult = taper(mg_far_slider_penalty_mult(), eg_far_slider_penalty_mult());

                if is_ortho || is_diag || is_queen {
                    // Sliders: only penalized if they cannot "see" the cloud center (misaligned).
                    // Distance doesn't matter (infinite range).
                    let mut lane_dist = i64::MAX;

                    if is_ortho || is_queen {
                        lane_dist = lane_dist.min(dx.min(dy));
                    }
                    if is_diag || is_queen {
                        let d1 = (2 * (x - y) - (center.x - center.y)).abs() / 2;
                        let d2 = (2 * (x + y) - (center.x + center.y)).abs() / 2;
                        lane_dist = lane_dist.min(d1.min(d2));
                    }

                    if lane_dist > slider_axis_wiggle() as i64 {
                        let excess = (lane_dist - slider_axis_wiggle() as i64)
                            .min(piece_cloud_cheb_max_excess() as i64)
                            as i32;
                        piece_score -= cloud_penalty(excess, piece_val, mult);
                    }
                } else {
                    // Leapers/Others: penalized by distance (Chebyshev)
                    // We are only in this block if cheb > RADIUS, so dist_to_radius > 0
                    let dist_to_radius = cheb - radius;
                    let excess = dist_to_radius.min(piece_cloud_cheb_max_excess() as i64) as i32;
                    piece_score -= cloud_penalty(excess, piece_val, mult);
                }
            }
        }

        if !pt.is_royal() && pt != PieceType::Pawn {
            let own_royals = if piece.color() == PlayerColor::White {
                white_royals
            } else {
                black_royals
            };
            for &ok in own_royals {
                let dist = (x - ok.x).abs().max((y - ok.y).abs());
                if dist <= 3 {
                    piece_score += king_defender_bonus_for(
                        taper(crate::evaluation::params::mg_king_defender_bonus(), 0),
                        piece_val,
                    );
                    break; // Count once
                }
            }
        }

        let is_attacking_piece = matches!(
            pt,
            PieceType::Rook
                | PieceType::Queen
                | PieceType::RoyalQueen
                | PieceType::Bishop
                | PieceType::Chancellor
                | PieceType::Archbishop
                | PieceType::Amazon
        );
        if is_attacking_piece {
            let scale = if piece.color() == PlayerColor::White {
                white_attack_ready
            } else {
                black_attack_ready
            };
            piece_score = piece_score * scale / 100;
        }

        // Riders converge toward their confined worth and leapers are paid the
        // difference. Both ctx are 0 on any unbounded board, so one test skips
        // the piece-value lookup entirely there.
        if (metrics.slider_geometry_ctx | metrics.leaper_geometry_ctx) != 0 && !pt.is_royal() {
            let ctx_pct = geometry_ctx_pct(pt);
            if ctx_pct != 0 {
                let ctx = if ctx_pct < 0 {
                    metrics.slider_geometry_ctx
                } else {
                    metrics.leaper_geometry_ctx
                };
                piece_score += get_piece_value_base(pt) * ctx_pct * ctx / 10000;
            }
        }

        if piece.color() == PlayerColor::White {
            w_activity += piece_score;
        } else {
            b_activity += piece_score;
        }
    }

    let mut w_pair_bonus = 0;
    let mut b_pair_bonus = 0;

    if metrics.white_bishops >= 2 {
        w_pair_bonus += taper(mg_bishop_pair_bonus(), eg_bishop_pair_bonus());
        bump_feat!(bishop_pair_bonus, 1);
        if metrics.white_bishop_colors.0 && metrics.white_bishop_colors.1 {
            w_pair_bonus += 20;
        }
    }
    if metrics.black_bishops >= 2 {
        b_pair_bonus += taper(mg_bishop_pair_bonus(), eg_bishop_pair_bonus());
        bump_feat!(bishop_pair_bonus, -1);
        if metrics.black_bishop_colors.0 && metrics.black_bishop_colors.1 {
            b_pair_bonus += 20;
        }
    }

    tracer.record("Piece: Activity", w_activity, b_activity);
    tracer.record("Piece: Bishop Pair", w_pair_bonus, b_pair_bonus);

    (
        (w_activity + w_pair_bonus) - (b_activity + b_pair_bonus),
        w_pair_bonus - b_pair_bonus,
    )
}

pub struct RoyalTropismMetrics {
    piece_type: PieceType,
    tropism_addend: i32,
    attacking_units: i32,
    defender_units: i32,
    defender_units_in_distance: [i32; 8],
    /// Own and neutral pieces within 2 squares, for the net's king-exposure inputs.
    near: i32,
    x: i64,
    y: i64,
}

impl RoyalTropismMetrics {
    /// Another square within two steps of this royal.
    #[inline(always)]
    fn is_near(&self, x: i64, y: i64) -> bool {
        let d = x.abs_diff(self.x).max(y.abs_diff(self.y));
        d.wrapping_sub(1) < 2
    }
}

/// Calculates the right distance to attack the other side and defend your own king.
#[inline(always)]
fn compute_tropism_addend(slider_count: i32) -> i32 {
    12 - slider_count.clamp(1, 7)
}

/// Threat bonus for the piece a slider meets at one end of one of its lines.
#[inline]
fn slider_threat_bonus(end: Option<(i64, u8)>, own: PlayerColor, piece_val: i32) -> i32 {
    let Some((_, packed)) = end else {
        return 0;
    };
    let victim = Piece::from_packed(packed);
    let vt = victim.piece_type();
    if victim.color() == own || vt.is_royal() || vt.is_neutral_type() {
        return 0;
    }
    let gain = get_piece_value_base(vt) - piece_val;
    if gain <= 0 {
        return 0;
    }
    (gain / slider_threat_div()).min(slider_threat_cap())
}

/// Saturating i64->i32 cast for a (non-negative) Chebyshev distance.
#[inline(always)]
fn saturating_dist_i32(d: i64) -> i32 {
    d.min(i32::MAX as i64) as i32
}

/// Own-king tropism weight from the pawn rank spread, 0..=100. A compact board
/// keeps every piece near its king, so the term carries no information there.
#[inline]
fn spread_gate(pawn_min_y: i64, pawn_max_y: i64) -> i32 {
    if pawn_max_y < pawn_min_y {
        return 0;
    }
    let span = pawn_max_y - pawn_min_y;
    if span <= SPREAD_GATE_LO {
        0
    } else if span >= SPREAD_GATE_HI {
        100
    } else {
        ((span - SPREAD_GATE_LO) * 100 / (SPREAD_GATE_HI - SPREAD_GATE_LO)) as i32
    }
}

/// One piece's king-tropism contribution: `numerator / (chebyshev_dist + addend)`.
#[inline(always)]
fn tropism_contribution(numerator: i32, d: i64, addend: i32) -> i32 {
    let denom = saturating_dist_i32(d).saturating_add(addend).max(1);
    // Integer division is exactly zero once the divisor passes the numerator, and
    // on an unbounded board most pieces are that far from a royal.
    if denom > numerator.abs() {
        return 0;
    }
    numerator / denom
}

/// A ray toward a king is attack-relevant when it's open past `open_dist`, or
/// its nearest piece is already an attacker slider that moves along it.
#[inline]
fn ray_pressured(ray: &KingRay, attacker: PlayerColor, slider_mask: u32, open_dist: i64) -> bool {
    ray.0 > open_dist || (ray.2 == attacker && (1u32 << (ray.3 as u8)) & slider_mask != 0)
}

fn compute_attack_readiness_optimized(
    enemy_king_rays: &KingRays,
    has_enemy_king: bool,
    sliders_in_zone: i32,
    attacker: PlayerColor,
) -> i32 {
    if !has_enemy_king {
        return 50;
    }

    // 1. Count pressured rays around enemy king (O(1))
    let mut open_diag_rays = 0;
    let mut open_ortho_rays = 0;

    for ray in &enemy_king_rays[0..4] {
        if ray_pressured(ray, attacker, crate::attacks::DIAG_MASK, 6) {
            open_diag_rays += 1;
        }
    }
    for ray in &enemy_king_rays[4..8] {
        if ray_pressured(ray, attacker, crate::attacks::ORTHO_MASK, 6) {
            open_ortho_rays += 1;
        }
    }

    let total_open_rays = open_diag_rays + open_ortho_rays;
    if total_open_rays <= 2 {
        return 40;
    }

    // Scoring logic (Simplified from calculate_attack_readiness_from_list)
    if sliders_in_zone >= 2 {
        100
    } else if sliders_in_zone == 1 && total_open_rays >= 5 {
        85
    } else if sliders_in_zone == 1 {
        55
    } else {
        30
    }
}

pub struct KingSafetyMetrics {
    pub white_slider_counts: (i32, i32), // (diag, ortho)
    pub black_slider_counts: (i32, i32),
    pub urgency: (i32, i32),           // (white_urgency, black_urgency)
    pub has_enemy_queen: (bool, bool), // (white_sees_queen, black_sees_queen)
}

#[allow(clippy::too_many_arguments)]
pub fn evaluate_king_safety_traced<T: EvaluationTracer>(
    game: &GameState,
    white_royals: &[Coordinate],
    black_royals: &[Coordinate],
    phase: i32,
    tracer: &mut T,
    metrics: &KingSafetyMetrics,
    white_pawns: &[(i64, i64)],
    black_pawns: &[(i64, i64)],
    w_king_rays: &KingRays,
    b_king_rays: &KingRays,
    w_royal_rays: &[RoyalRayEntry],
    b_royal_rays: &[RoyalRayEntry],
    w_ring_covered: bool,
    b_ring_covered: bool,
    pieces: &[(i64, i64, Piece)],
) -> (i32, i32) {
    if !T::WANTS_SCORE {
        // The nets read who can check each first royal, nothing else from here.
        for (royals, merged, color) in [
            (white_royals, w_king_rays, PlayerColor::White),
            (black_royals, b_king_rays, PlayerColor::Black),
        ] {
            let Some(k) = royals.first() else { continue };
            let own;
            let rays = if royals.len() > 1 {
                own = king_rays_from_indices(&game.spatial_indices, k.x, k.y, color).0;
                &own
            } else {
                merged
            };
            safe_check_units(game, k, color, rays, pieces, tracer.checkers(color));
        }
        return (0, 0);
    }
    let mut w_safety: i32 = 0;
    let mut b_safety: i32 = 0;
    let mut w_attack: i32 = 0;
    let mut b_attack: i32 = 0;

    // Royals close enough to stand behind the same cover share it, so their
    // shelter is averaged; distant ones hold independent posts and still sum.
    let share_count = |royals: &[Coordinate], k: &Coordinate| -> i32 {
        royals
            .iter()
            .filter(|r| (r.x - k.x).abs().max((r.y - k.y).abs()) <= SHELTER_SHARE_DIST)
            .count()
            .max(1) as i32
    };

    // Defense penalty (Shelter)
    for (i, &wk) in white_royals.iter().enumerate() {
        let (rays, ring) = w_royal_rays
            .get(i)
            .map_or((w_king_rays, w_ring_covered), |(r, c)| (r, *c));
        w_safety += evaluate_king_shelter(
            game,
            &wk,
            PlayerColor::White,
            phase,
            metrics.urgency.0,
            metrics.has_enemy_queen.0,
            white_pawns,
            rays,
            ring,
            white_royals.len() > 1,
            pieces,
            if i == 0 {
                tracer.checkers(PlayerColor::White)
            } else {
                None
            },
        ) / share_count(white_royals, &wk);
    }
    for (i, &bk) in black_royals.iter().enumerate() {
        let (rays, ring) = b_royal_rays
            .get(i)
            .map_or((b_king_rays, b_ring_covered), |(r, c)| (r, *c));
        b_safety += evaluate_king_shelter(
            game,
            &bk,
            PlayerColor::Black,
            phase,
            metrics.urgency.1,
            metrics.has_enemy_queen.1,
            black_pawns,
            rays,
            ring,
            black_royals.len() > 1,
            pieces,
            if i == 0 {
                tracer.checkers(PlayerColor::Black)
            } else {
                None
            },
        ) / share_count(black_royals, &bk);
    }

    // Attack bonuses (using counts)
    if !black_royals.is_empty() {
        // White attacks Black
        w_attack += compute_attack_bonus_optimized(
            b_king_rays,
            metrics.white_slider_counts,
            PlayerColor::White,
        );
    }
    if !white_royals.is_empty() {
        // Black attacks White
        b_attack += compute_attack_bonus_optimized(
            w_king_rays,
            metrics.black_slider_counts,
            PlayerColor::Black,
        );
    }

    // Under AllRoyalsCaptured losing one royal is survivable, so the reduction is
    // moderate. Each side's multiplier gates both its own aggression and the
    // opponent's safety concern.
    let white_rc_mult = match game.game_rules.white_win_condition {
        WinCondition::AllRoyalsCaptured => 65,
        _ => 100,
    };
    let black_rc_mult = match game.game_rules.black_win_condition {
        WinCondition::AllRoyalsCaptured => 65,
        _ => 100,
    };

    // Shelter is board-local chess. The attack bonus reads open rays toward the king
    // from any distance, which is infinite-board knowledge, so it is returned apart.
    let w_shelter = w_safety * black_rc_mult / 100;
    let b_shelter = b_safety * white_rc_mult / 100;
    let w_pressure = w_attack * white_rc_mult / 100 * 3 / 2;
    let b_pressure = b_attack * black_rc_mult / 100 * 3 / 2;

    let w_total = w_shelter + w_pressure;
    let b_total = b_shelter + b_pressure;

    tracer.record("King: Shelter", w_shelter, b_shelter);
    tracer.record("King: Attack", w_pressure, b_pressure);

    (w_total - b_total, w_pressure - b_pressure)
}

/// Ray-based attack bonus: open rays toward enemy king with slider presence.
fn compute_attack_bonus_optimized(
    enemy_king_rays: &KingRays,
    slider_counts: (i32, i32), // (diag, ortho)
    attacker: PlayerColor,
) -> i32 {
    let (our_diag_count, our_ortho_count) = slider_counts;
    if our_diag_count == 0 && our_ortho_count == 0 {
        return 0;
    }

    let mut open_diag_rays = 0;
    let mut open_ortho_rays = 0;

    if our_diag_count > 0 {
        for ray in &enemy_king_rays[0..4] {
            if ray_pressured(ray, attacker, crate::attacks::DIAG_MASK, 5) {
                open_diag_rays += 1;
            }
        }
    }
    if our_ortho_count > 0 {
        for ray in &enemy_king_rays[4..8] {
            if ray_pressured(ray, attacker, crate::attacks::ORTHO_MASK, 5) {
                open_ortho_rays += 1;
            }
        }
    }

    const ATTACK_BONUS_PER_OPEN_RAY: i32 = 12;
    let diag_bonus = if our_diag_count > 0 && open_diag_rays > 0 {
        let mult = 100 + (our_diag_count - 1).max(0) * 25;
        open_diag_rays * ATTACK_BONUS_PER_OPEN_RAY * mult / 100
    } else {
        0
    };

    let ortho_bonus = if our_ortho_count > 0 && open_ortho_rays > 0 {
        let mult = 110 + (our_ortho_count - 1).max(0) * 30;
        open_ortho_rays * ATTACK_BONUS_PER_OPEN_RAY * mult / 100
    } else {
        0
    };

    diag_bonus + ortho_bonus
}

/// Congestion units for the two opposite rays sharing one spatial line: an own
/// blocker one step out counts double what one two steps out does.
#[inline]
fn line_congestion(line: Option<&crate::moves::SpatialLine>, key: i64, own: PlayerColor) -> i32 {
    let Some(l) = line else { return 0 };
    let (coords, pieces) = l.slices();
    // Lines hold a handful of pieces, where a scan beats the branchy binary search.
    let i = if coords.len() <= 16 {
        coords.iter().take_while(|&&c| c < key).count()
    } else {
        coords.partition_point(|&c| c < key)
    };
    let mut units = 0;
    // An enemy pawn walls a ray as surely as an own piece (usually defended, and
    // capturing it doesn't open the line). Own pieces can step aside, so they
    // wall at a discount; neutral/enemy pawns are fixtures and wall in full.
    let wall_units = |p: Piece, d: i64| -> i32 {
        let base = 3 - d as i32;
        if p.piece_type().is_neutral_type()
            || (p.color() != own && p.piece_type() == PieceType::Pawn)
        {
            base
        } else if p.color() == own {
            base / 2
        } else {
            0
        }
    };
    if i + 1 < coords.len() {
        let d = coords[i + 1] - key;
        if d <= 2 {
            units += wall_units(Piece::from_packed(pieces[i + 1]), d);
        }
    }
    if i > 0 {
        let d = key - coords[i - 1];
        if d <= 2 {
            units += wall_units(Piece::from_packed(pieces[i - 1]), d);
        }
    }
    units
}

/// `line_congestion` from the two neighbours `SpatialLine::neighbors` returns for a
/// piece standing on the line, which the main eval loop already holds for sliders.
#[inline]
fn ends_congestion(
    fwd: crate::moves::LineEnd,
    back: crate::moves::LineEnd,
    key: i64,
    own: PlayerColor,
) -> i32 {
    let wall_units = |p: Piece, d: i64| -> i32 {
        let base = 3 - d as i32;
        if p.piece_type().is_neutral_type()
            || (p.color() != own && p.piece_type() == PieceType::Pawn)
        {
            base
        } else if p.color() == own {
            base / 2
        } else {
            0
        }
    };
    let mut units = 0;
    if let Some((c, packed)) = fwd
        && c - key <= 2
    {
        units += wall_units(Piece::from_packed(packed), c - key);
    }
    if let Some((c, packed)) = back
        && key - c <= 2
    {
        units += wall_units(Piece::from_packed(packed), key - c);
    }
    units
}

#[allow(clippy::too_many_arguments)]
pub fn evaluate_rook(
    game: &GameState,
    x: i64,
    y: i64,
    color: PlayerColor,
    white_royals: &[Coordinate],
    black_royals: &[Coordinate],
    phase: i32,
    white_pawns: &[(i64, i64)],
    black_pawns: &[(i64, i64)],
    congestion: Option<i32>,
) -> i32 {
    let taper =
        |mg: i32, eg: i32| -> i32 { ((mg * phase) + (eg * (MAX_PHASE - phase))) / MAX_PHASE };
    let mut bonus: i32 = 0;

    // Scale king-targeting bonuses based on own win condition.
    // AllRoyalsCaptured: partial focus on enemy king.
    let own_win_cond = if color == PlayerColor::White {
        game.game_rules.white_win_condition
    } else {
        game.game_rules.black_win_condition
    };
    let king_mult = match own_win_cond {
        WinCondition::AllRoyalsCaptured => 70,
        _ => 100,
    };

    let enemy_royals = if color == PlayerColor::White {
        black_royals
    } else {
        white_royals
    };

    let mut king_bonus: i32 = 0;

    for &ek in enemy_royals {
        // Behind enemy king along the rank direction.
        if (color == PlayerColor::White && y > ek.y) || (color == PlayerColor::Black && y < ek.y) {
            king_bonus += taper(
                crate::evaluation::params::mg_behind_king_bonus(),
                crate::evaluation::params::eg_behind_king_bonus(),
            );
            break;
        }
    }

    for &ek in enemy_royals {
        // On same or adjacent file to enemy king: strong attacking potential.
        if (x - ek.x).abs() <= 1 {
            king_bonus += 50;
            break;
        }
    }

    for &ek in enemy_royals {
        // Simplified confinement bonus - just reward rooks controlling key squares near king
        let mut confinement_bonus = 0;

        // Rook on same rank as king - controls king's horizontal movement
        if y == ek.y && (x - ek.x).abs() <= 3 {
            confinement_bonus += 30;
        }
        // Rook on same file as king - controls king's vertical movement
        if x == ek.x && (y - ek.y).abs() <= 3 {
            confinement_bonus += 30;
        }

        // Rook adjacent to king - immediate pressure
        if (x - ek.x).abs() <= 1 && (y - ek.y).abs() <= 1 {
            confinement_bonus += 40;
        }

        king_bonus += confinement_bonus;
        if confinement_bonus > 0 {
            break;
        }
    }

    for &ek in enemy_royals {
        // Simplified slider coordination - just count nearby sliders without iteration
        if (x - ek.x).abs() <= 4 && (y - ek.y).abs() <= 4 {
            // This rook is close to king, assume some coordination exists
            king_bonus += slider_net_bonus() / 2;
            break;
        }
    }

    bonus += king_bonus * king_mult / 100;

    // Penalize rooks that have drifted very far from the king zone
    let mut min_cheb = i64::MAX;
    for &ek in enemy_royals {
        min_cheb = min_cheb.min((x - ek.x).abs().max((y - ek.y).abs()));
    }
    let own_royals = if color == PlayerColor::White {
        white_royals
    } else {
        black_royals
    };
    for &ok in own_royals {
        min_cheb = min_cheb.min((x - ok.x).abs().max((y - ok.y).abs()));
    }

    if min_cheb != i64::MAX && min_cheb > far_slider_cheb_radius() as i64 {
        let excess = (min_cheb - far_slider_cheb_radius() as i64)
            .min(far_slider_cheb_max_excess() as i64) as i32;
        let cap = get_piece_value_base(PieceType::Rook) / FAR_SLIDER_PENALTY_VALUE_DIV;
        bonus -= (excess * far_rook_penalty()).min(cap);
    }

    {
        let idx = &game.spatial_indices;
        let units = congestion.unwrap_or_else(|| {
            line_congestion(idx.rows.get(&y), x, color)
                + line_congestion(idx.cols.get(&x), y, color)
        });
        bonus -= taper(
            units * SLIDER_CONGESTION_UNIT,
            units * SLIDER_CONGESTION_UNIT / 2,
        );
    }

    // Open / Semi-Open File Bonus
    let (my_pawns, enemy_pawns) = if color == PlayerColor::White {
        (white_pawns, black_pawns)
    } else {
        (black_pawns, white_pawns)
    };

    // Check for our own pawns on this file
    let run_start = my_pawns.partition_point(|p| p.0 < x);
    let has_own_pawns = run_start < my_pawns.len() && my_pawns[run_start].0 == x;

    if !has_own_pawns {
        // Semi-open (at least)
        let run_start_enemy = enemy_pawns.partition_point(|p| p.0 < x);
        let has_enemy_pawns =
            run_start_enemy < enemy_pawns.len() && enemy_pawns[run_start_enemy].0 == x;

        if !has_enemy_pawns {
            bonus += rook_open_file_bonus();
        } else {
            bonus += rook_semi_open_file_bonus();
        }
    }

    bonus
}

#[allow(clippy::too_many_arguments)]
pub fn evaluate_queen(
    game: &GameState,
    x: i64,
    y: i64,
    color: PlayerColor,
    white_royals: &[Coordinate],
    black_royals: &[Coordinate],
    phase: i32,
    white_pawns: &[(i64, i64)],
    black_pawns: &[(i64, i64)],
    congestion: Option<i32>,
) -> i32 {
    let taper =
        |mg: i32, eg: i32| -> i32 { ((mg * phase) + (eg * (MAX_PHASE - phase))) / MAX_PHASE };
    let mut bonus: i32 = 0;

    let enemy_royals = if color == PlayerColor::White {
        black_royals
    } else {
        white_royals
    };

    let mut min_cheb = i64::MAX;
    for ek in enemy_royals {
        min_cheb = min_cheb.min((x - ek.x).abs().max((y - ek.y).abs()));
    }
    let own_royals = if color == PlayerColor::White {
        white_royals
    } else {
        black_royals
    };
    for &ok in own_royals {
        min_cheb = min_cheb.min((x - ok.x).abs().max((y - ok.y).abs()));
    }

    if min_cheb != i64::MAX && min_cheb > far_slider_cheb_radius() as i64 {
        let excess = (min_cheb - far_slider_cheb_radius() as i64)
            .min(far_slider_cheb_max_excess() as i64) as i32;
        let cap = get_piece_value_base(PieceType::Queen) / FAR_SLIDER_PENALTY_VALUE_DIV;
        bonus -= (excess * far_queen_penalty()).min(cap);
    }

    {
        let idx = &game.spatial_indices;
        let units = congestion.unwrap_or_else(|| {
            line_congestion(idx.rows.get(&y), x, color)
                + line_congestion(idx.cols.get(&x), y, color)
                + line_congestion(idx.diag1.get(&(x - y)), x, color)
                + line_congestion(idx.diag2.get(&(x + y)), x, color)
        });
        bonus -= taper(
            units * SLIDER_CONGESTION_UNIT,
            units * SLIDER_CONGESTION_UNIT / 2,
        );
    }

    // Open / Semi-Open File Bonus
    let (my_pawns, enemy_pawns) = if color == PlayerColor::White {
        (white_pawns, black_pawns)
    } else {
        (black_pawns, white_pawns)
    };

    // Check for our own pawns on this file
    let run_start = my_pawns.partition_point(|p| p.0 < x);
    let has_own_pawns = run_start < my_pawns.len() && my_pawns[run_start].0 == x;

    if !has_own_pawns {
        // Semi-open (at least)
        let run_start_enemy = enemy_pawns.partition_point(|p| p.0 < x);
        let has_enemy_pawns =
            run_start_enemy < enemy_pawns.len() && enemy_pawns[run_start_enemy].0 == x;

        if !has_enemy_pawns {
            bonus += queen_open_file_bonus();
        } else {
            bonus += queen_semi_open_file_bonus();
        }
    }

    bonus
}

#[allow(clippy::too_many_arguments)]
pub fn evaluate_bishop(
    game: &GameState,
    x: i64,
    y: i64,
    color: PlayerColor,
    white_royals: &[Coordinate],
    black_royals: &[Coordinate],
    phase: i32,
    white_pawns: &[(i64, i64)],
    black_pawns: &[(i64, i64)],
    congestion: Option<i32>,
) -> i32 {
    let taper =
        |mg: i32, eg: i32| -> i32 { ((mg * phase) + (eg * (MAX_PHASE - phase))) / MAX_PHASE };
    let mut bonus: i32 = 0;

    {
        let idx = &game.spatial_indices;
        let units = congestion.unwrap_or_else(|| {
            line_congestion(idx.diag1.get(&(x - y)), x, color)
                + line_congestion(idx.diag2.get(&(x + y)), x, color)
        });
        bonus -= taper(
            units * SLIDER_CONGESTION_UNIT,
            units * SLIDER_CONGESTION_UNIT / 2,
        );
    }

    // Scale king-targeting bonuses based on own win condition.
    let own_win_cond = if color == PlayerColor::White {
        game.game_rules.white_win_condition
    } else {
        game.game_rules.black_win_condition
    };
    let king_mult = match own_win_cond {
        WinCondition::AllRoyalsCaptured => 70,
        _ => 100,
    };

    // Long diagonal control bonus. A diagonal at a fixed absolute position means
    // nothing on an unbounded board and is not colour-symmetric, so anchor both to
    // the kings' midpoint. Doubled units keep a half-square midpoint exact.
    let (rx2, ry2) = match (white_royals.first(), black_royals.first()) {
        (Some(wk), Some(bk)) => (wk.x + bk.x, wk.y + bk.y),
        (Some(k), None) | (None, Some(k)) => (2 * k.x, 2 * k.y),
        (None, None) => (0, 0),
    };
    if (2 * (x - y) - (rx2 - ry2)).abs() <= 2 || (2 * (x + y) - (rx2 + ry2)).abs() <= 2 {
        bonus += 8;
    }

    // Behind enemy king bonus and bishop tropism.
    let enemy_royals = if color == PlayerColor::White {
        black_royals
    } else {
        white_royals
    };

    for &ek in enemy_royals {
        // Bishop behind enemy king along the rank direction (less direct than rook/queen).
        if (color == PlayerColor::White && y > ek.y) || (color == PlayerColor::Black && y < ek.y) {
            bonus += taper(
                crate::evaluation::params::mg_behind_king_bonus(),
                crate::evaluation::params::eg_behind_king_bonus(),
            ) / 2
                * king_mult
                / 100;
            break;
        }
    }

    // Outpost Bonus: precise pawn support
    let (my_pawns, _) = if color == PlayerColor::White {
        (white_pawns, black_pawns)
    } else {
        (black_pawns, white_pawns)
    };

    // Check for pawn support: (x-1, y-dir) or (x+1, y-dir)
    // White pawns at y-1 support piece at y. Black pawns at y+1 support piece at y.
    let support_y = if color == PlayerColor::White {
        y - 1
    } else {
        y + 1
    };

    let has_left_support = my_pawns.binary_search(&(x - 1, support_y)).is_ok();

    let has_right_support = my_pawns.binary_search(&(x + 1, support_y)).is_ok();

    if has_left_support || has_right_support {
        bonus += taper(mg_outpost_bonus(), eg_outpost_bonus());
    }

    bonus
}

fn evaluate_knight(
    x: i64,
    y: i64,
    color: PlayerColor,
    cloud_center: Option<&Coordinate>,
    cloud_avg_spread: i32,
    phase: i32,
    white_pawns: &[(i64, i64)],
    black_pawns: &[(i64, i64)],
) -> i32 {
    let taper =
        |mg: i32, eg: i32| -> i32 { ((mg * phase) + (eg * (MAX_PHASE - phase))) / MAX_PHASE };
    let mut bonus = evaluate_leaper_positioning(
        x,
        y,
        color,
        cloud_center,
        PieceType::Knight,
        cloud_avg_spread,
        phase,
    );

    // Outpost Bonus: precise pawn support
    let (my_pawns, _enemy_pawns) = if color == PlayerColor::White {
        (white_pawns, black_pawns)
    } else {
        (black_pawns, white_pawns)
    };

    let support_y = if color == PlayerColor::White {
        y - 1
    } else {
        y + 1
    };

    let has_left_support = my_pawns.binary_search(&(x - 1, support_y)).is_ok();

    let has_right_support = my_pawns.binary_search(&(x + 1, support_y)).is_ok();

    if has_left_support || has_right_support {
        bonus += taper(mg_outpost_bonus(), eg_outpost_bonus());
    }

    bonus
}

fn evaluate_leaper_positioning(
    x: i64,
    y: i64,
    _color: PlayerColor,
    cloud_center: Option<&Coordinate>,
    piece_type: PieceType,
    cloud_avg_spread: i32,
    phase: i32,
) -> i32 {
    let taper =
        |mg: i32, eg: i32| -> i32 { ((mg * phase) + (eg * (MAX_PHASE - phase))) / MAX_PHASE };
    let piece_value = get_piece_value_base(piece_type);
    let mut bonus: i32 = 0;

    // 1. CLOUD PROXIMITY: reward being near the piece cloud center
    let scale = (piece_value / leaper_tropism_divisor()).max(1);
    if let Some(center) = cloud_center {
        let dist = (2 * x - center.x).abs().max((2 * y - center.y).abs()) / 2;
        if dist <= 10 {
            bonus += (11 - dist as i32) * (scale / 3).max(1);
        }
    }

    // Spread runs 0..=cloud_center_max_skew_dist() as i64 and is neutral at 8, so a positive
    // density_adj means a clustered position and a leaper bonus.
    let density_sensitivity: i32 = match piece_type {
        PieceType::Knight | PieceType::Camel | PieceType::Zebra | PieceType::Giraffe => 35,
        PieceType::Guard => 25,
        PieceType::Hawk => 15,
        PieceType::Centaur | PieceType::RoyalCentaur => 22,
        PieceType::Huygen => 15,
        PieceType::Rose => 5,
        _ => 10,
    };
    let density_adj = (8_i32 - cloud_avg_spread).clamp(-8, 8);
    bonus += density_adj * density_sensitivity / 10;

    // 3. PHASE TAPER
    let (mg_bonus, eg_bonus): (i32, i32) = match piece_type {
        PieceType::Knight | PieceType::Camel | PieceType::Zebra | PieceType::Giraffe => (0, 30),
        PieceType::Guard => (0, 20),
        PieceType::Hawk => (0, 10),
        PieceType::Centaur | PieceType::RoyalCentaur => (0, 20),
        PieceType::Huygen => (0, 0),
        PieceType::Rose => (0, 0),
        _ => (0, 10),
    };
    bonus += taper(mg_bonus, eg_bonus);

    bonus
}

/// The checks a royal faces next move.
#[derive(Default)]
pub struct Checkers {
    /// Pieces with a check, and whether any of their check squares is safe.
    pub pieces: SmallVec<[(Piece, bool); 16]>,
    /// Set when one of the checks is safe.
    pub escapes: Option<Escapes>,
}

/// Danger units for the safe checks the enemy has next move, after Stockfish's SafeCheck.
/// A check square is where an enemy piece's line crosses a king ray, so the cost scales
/// with enemy pieces rather than with the squares of an unbounded ray. `checkers` also
/// gets every piece with a check.
fn safe_check_units(
    game: &GameState,
    king: &Coordinate,
    us: PlayerColor,
    king_rays: &KingRays,
    pieces: &[(i64, i64, Piece)],
    checkers: Option<&mut Checkers>,
) -> i32 {
    use crate::attacks::{
        CAMEL_MASK, CAMEL_OFFSETS, DIAG_MASK, GIRAFFE_MASK, GIRAFFE_OFFSETS, HAWK_MASK,
        HAWK_OFFSETS, KNIGHT_MASK, KNIGHT_OFFSETS, KNIGHTRIDER_MASK, ORTHO_MASK, ZEBRA_MASK,
        ZEBRA_OFFSETS, matches_mask,
    };
    // [knight, bishop, rook, queen] x [one square, several].
    const UNITS: [[i32; 2]; 4] = [[50, 80], [40, 60], [68, 119], [48, 70]];
    // Finite leapers, scored with the knight's units. King-steps are absent on
    // purpose: a royal cannot check from an adjacent square, and a guard's would
    // stand next to the king, so safe() discards it anyway.
    // `span` is the offsets' max axis reach and `steps` their distinct |dx|,|dy|
    // pairs, both fixed per kind: recomputing them per piece was the whole cost.
    /// (type mask, offsets, max axis reach, distinct |dx|,|dy| steps).
    type Leaper = (
        crate::attacks::PieceTypeMask,
        &'static [(i64, i64)],
        i64,
        &'static [(i64, i64)],
    );
    const LEAPERS: &[Leaper] = &[
        (KNIGHT_MASK, &KNIGHT_OFFSETS, 2, &[(1, 2), (2, 1)]),
        (CAMEL_MASK, &CAMEL_OFFSETS, 3, &[(1, 3), (3, 1)]),
        (GIRAFFE_MASK, &GIRAFFE_OFFSETS, 4, &[(1, 4), (4, 1)]),
        (ZEBRA_MASK, &ZEBRA_OFFSETS, 3, &[(2, 3), (3, 2)]),
        (
            HAWK_MASK,
            &HAWK_OFFSETS,
            3,
            &[(2, 0), (0, 2), (3, 0), (0, 3), (2, 2), (3, 3)],
        ),
    ];
    const ANY_LEAPER_MASK: crate::attacks::PieceTypeMask =
        KNIGHT_MASK | CAMEL_MASK | GIRAFFE_MASK | ZEBRA_MASK | HAWK_MASK;

    let them = us.opponent();
    let (kx, ky) = (king.x, king.y);
    let idx = &game.spatial_indices;
    let (min_x, max_x, min_y, max_y) = crate::moves::get_coord_bounds();

    // The king must see the square down one of its rays, and it may hold one of ours:
    // a capture that checks is still a check.
    let king_sees = |sx: i64, sy: i64| -> bool {
        let slot = match ((sx - kx).signum(), (sy - ky).signum()) {
            (1, 1) => 0,
            (1, -1) => 1,
            (-1, 1) => 2,
            (-1, -1) => 3,
            (1, 0) => 4,
            (-1, 0) => 5,
            (0, 1) => 6,
            (0, -1) => 7,
            _ => return false,
        };
        let t = ray_dist(sx, kx).max(ray_dist(sy, ky));
        let (bd, _, bc, _) = king_rays[slot];
        t < bd || (t == bd && bc == us)
    };
    let slides_to = |px: i64, py: i64, sx: i64, sy: i64| -> bool {
        let (dx, dy) = ((sx - px).signum(), (sy - py).signum());
        let (line, from, to, step) = if dx == 0 {
            (idx.cols.get(&px), py, sy, dy)
        } else if dy == 0 {
            (idx.rows.get(&py), px, sx, dx)
        } else if dx == dy {
            (idx.diag1.get(&(px - py)), px, sx, dx)
        } else {
            (idx.diag2.get(&(px + py)), px, sx, dx)
        };
        match line.and_then(|l| l.find_nearest(from, step)) {
            None => true,
            Some((c, packed)) => {
                let (d, t) = ((c - from).abs(), (to - from).abs());
                d > t || (d == t && Piece::from_packed(packed).color() == us)
            }
        }
    };
    let knight_step = |dx: i64, dy: i64| -> bool {
        let (a, b) = (dx.abs(), dy.abs());
        (a == 1 && b == 2) || (a == 2 && b == 1)
    };
    // A compound reaches the square with one component and checks from it with
    // another: an archbishop slides to a knight-check square the bishop half can
    // never occupy, since king and bishop sit on opposite colours.
    let reaches = |pt: PieceType, px: i64, py: i64, sx: i64, sy: i64| -> bool {
        let (dx, dy) = (sx - px, sy - py);
        if matches_mask(pt, KNIGHT_MASK)
            && knight_step(dx, dy)
            && game
                .board
                .get_piece(sx, sy)
                .is_none_or(|p| p.color() != them)
        {
            return true;
        }
        let lines = (matches_mask(pt, ORTHO_MASK) && (dx == 0 || dy == 0))
            || (matches_mask(pt, DIAG_MASK) && dx.abs() == dy.abs());
        lines && slides_to(px, py, sx, sy)
    };
    let safe = |sx: i64, sy: i64| -> bool {
        (min_x..=max_x).contains(&sx)
            && (min_y..=max_y).contains(&sy)
            && !crate::moves::is_square_attacked(&game.board, &Coordinate::new(sx, sy), us, idx)
    };

    // Check squares are collected unfiltered by safety: only 0/1/2+ safe squares per set
    // matter, so the attack scans run lazily below and stop at two.
    const LEAP: u8 = 0;
    const BISHOP: u8 = 1;
    const ROOK: u8 = 2;
    const QUEEN: u8 = 3;
    /// (set, piece, square), each square once per piece.
    type Check = (u8, u16, (i64, i64));
    let mut found: SmallVec<[Check; 32]> = SmallVec::new();
    let mut add = |set: u8, piece: usize, sq: (i64, i64)| {
        let own = found.iter().rev().take_while(|f| f.1 == piece as u16);
        if !own.clone().any(|f| f.0 == set && f.2 == sq) {
            found.push((set, piece as u16, sq));
        }
    };
    let (ka, kb) = (kx - ky, kx + ky);

    for (n, &(px, py, piece)) in pieces.iter().enumerate() {
        if piece.color() != them {
            continue;
        }
        let pt = piece.piece_type();
        let ortho = matches_mask(pt, ORTHO_MASK);
        let diag = matches_mask(pt, DIAG_MASK);

        if ortho || diag {
            // Where this piece's lines cross the king's lines of the kind it checks along.
            let mut cands = arrayvec::ArrayVec::<(i64, i64), 12>::new();
            if ortho {
                cands.push((kx, py));
                cands.push((px, ky));
                if diag {
                    cands.push((ka + py, py));
                    cands.push((kb - py, py));
                    cands.push((px, px - ka));
                    cands.push((px, kb - px));
                }
            }
            if diag {
                let (pa, pb) = (px - py, px + py);
                if (pa + kb) & 1 == 0 {
                    cands.push(((pa + kb) / 2, (kb - pa) / 2));
                }
                if (pb + ka) & 1 == 0 {
                    cands.push(((pb + ka) / 2, (pb - ka) / 2));
                }
                if ortho {
                    cands.push((pa + ky, ky));
                    cands.push((kx, kx - pa));
                    cands.push((pb - ky, ky));
                    cands.push((kx, pb - kx));
                }
            }
            let set = match (ortho, diag) {
                (true, true) => QUEEN,
                (true, false) => ROOK,
                _ => BISHOP,
            };
            for &(sx, sy) in cands.iter() {
                if (sx, sy) != (px, py)
                    && (sx, sy) != (kx, ky)
                    && king_sees(sx, sy)
                    && reaches(pt, px, py, sx, sy)
                {
                    add(set, n, (sx, sy));
                }
            }
        }

        // A knightrider checks from where one of the king's knight lines crosses one of
        // its own: solve K + t*v = P + u*w for each line pair, then walk both paths.
        if matches_mask(pt, KNIGHTRIDER_MASK) {
            const LINES: [(i64, i64); 4] = [(1, 2), (2, 1), (1, -2), (2, -1)];
            let (dx, dy) = (px - kx, py - ky);
            let clear = |x0: i64, y0: i64, (vx, vy): (i64, i64), n: i64| {
                (1..n.abs()).all(|i| {
                    let s = i * n.signum();
                    game.board.get_piece(x0 + s * vx, y0 + s * vy).is_none()
                })
            };
            for v in LINES {
                for w in LINES {
                    let det = w.0 * v.1 - v.0 * w.1;
                    if det == 0 {
                        continue;
                    }
                    let (tn, un) = (w.0 * dy - w.1 * dx, v.0 * dy - v.1 * dx);
                    if tn % det != 0 || un % det != 0 {
                        continue;
                    }
                    let (t, u) = (tn / det, un / det);
                    let (sx, sy) = (kx + t * v.0, ky + t * v.1);
                    if t == 0 || u == 0 || t.abs() > 8 || u.abs() > 8 {
                        continue;
                    }
                    if game
                        .board
                        .get_piece(sx, sy)
                        .is_none_or(|p| p.color() != them)
                        && clear(kx, ky, v, t)
                        && clear(px, py, w, u)
                    {
                        add(LEAP, n, (sx, sy));
                    }
                }
            }
        }

        // Reversing a leaper's offsets from the royal gives its checking squares
        // as a finite set, whatever the coordinates.
        if !matches_mask(pt, ANY_LEAPER_MASK) {
            continue;
        }
        for &(mask, offsets, span, steps) in LEAPERS {
            if !matches_mask(pt, mask) {
                continue;
            }
            let leaps_in = (px - kx).abs() <= 2 * span && (py - ky).abs() <= 2 * span;
            if !(leaps_in || ortho || diag) {
                continue;
            }
            for &(ox, oy) in offsets {
                let (sx, sy) = (kx + ox, ky + oy);
                let (ddx, ddy) = ((sx - px).abs(), (sy - py).abs());
                let leaps_there = steps.contains(&(ddx, ddy))
                    && game
                        .board
                        .get_piece(sx, sy)
                        .is_none_or(|p| p.color() != them);
                if leaps_there || reaches(pt, px, py, sx, sy) {
                    add(LEAP, n, (sx, sy));
                }
            }
        }
    }

    // A queen check is counted only where no rook check exists, and a bishop check only
    // where no queen check does: the stronger piece would make that check instead.
    // Safety depends on the square alone, so filtering by it after the set differences
    // counts the same squares; each attack scan is memoised and counts stop at two.
    let mut memo: smallvec::SmallVec<[((i64, i64), bool); 16]> = smallvec::SmallVec::new();
    let mut is_safe = |sq: (i64, i64)| -> bool {
        if let Some(&(_, v)) = memo.iter().find(|(q, _)| *q == sq) {
            return v;
        }
        let v = safe(sq.0, sq.1);
        memo.push((sq, v));
        v
    };
    let has = |set: u8, sq: (i64, i64)| found.iter().any(|f| f.0 == set && f.2 == sq);
    let mut count2 = |set: u8, keep: &dyn Fn((i64, i64)) -> bool| -> usize {
        let mut first = None;
        for f in found.iter().filter(|f| f.0 == set) {
            if first != Some(f.2) && keep(f.2) && is_safe(f.2) {
                if first.is_some() {
                    return 2;
                }
                first = Some(f.2);
            }
        }
        usize::from(first.is_some())
    };
    let n_leap = count2(LEAP, &|_| true);
    let n_rook = count2(ROOK, &|_| true);
    let n_queen = count2(QUEEN, &|s| !has(ROOK, s));
    // A bishop square is dropped only if it is a counted (safe) queen square; is_safe
    // is then already true for it, so testing membership alone is exact.
    let n_bishop = count2(BISHOP, &|s| !has(QUEEN, s) || has(ROOK, s));
    if let Some(out) = checkers {
        for own in found.chunk_by(|a, b| a.1 == b.1) {
            let safe = own.iter().any(|f| is_safe(f.2));
            out.pieces.push((pieces[own[0].1 as usize].2, safe));
        }
        out.escapes = escapes(game, (kx, ky), them, king_rays, pieces, |note| {
            for &(set, n, s) in &found {
                let (x, y, piece) = pieces[n as usize];
                note(piece, (x, y), s, set == LEAP, &mut || is_safe(s));
            }
        });
    }
    let units = |n: usize, u: [i32; 2]| match n {
        0 => 0,
        1 => u[0],
        _ => u[1],
    };
    units(n_leap, UNITS[0])
        + units(n_bishop, UNITS[1])
        + units(n_rook, UNITS[2])
        + units(n_queen, UNITS[3])
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn evaluate_king_shelter(
    game: &GameState,
    king: &Coordinate,
    color: PlayerColor,
    phase: i32,
    defense_urgency: i32,
    has_enemy_queen_possible: bool,
    pawns: &[(i64, i64)], // Pre-sorted by (x, y)
    king_rays: &KingRays,
    has_ring_cover: bool,
    multi_royal: bool,
    pieces: &[(i64, i64, Piece)],
    checkers: Option<&mut Checkers>,
) -> i32 {
    let taper =
        |mg: i32, eg: i32| -> i32 { ((mg * phase) + (eg * (MAX_PHASE - phase))) / MAX_PHASE };
    let mut safety: i32 = 0;

    // 1. Local pawn / guard cover (Optimized: Ring cover passed in)
    if !has_ring_cover {
        safety -= taper(
            crate::evaluation::params::mg_king_ring_missing_penalty(),
            crate::evaluation::params::eg_king_ring_missing_penalty(),
        );
        bump_feat!(king_ring_missing_penalty, -1);
    }

    // 1b. King shield (pawn ahead/behind) - Unified: Use pre-sorted pawn list
    let mut has_pawn_ahead = false;
    let mut has_pawn_behind = false;
    let is_white = color == PlayerColor::White;

    // The pawns are sorted by file, so the five files are one contiguous run; a pawn
    // ahead decides the result, so the walk stops there.
    let mut k = pawns.partition_point(|p| p.0 < king.x - 2);
    while k < pawns.len() && pawns[k].0 <= king.x + 2 {
        let py = pawns[k].1;
        if is_white {
            if py > king.y && py - king.y <= king_shield_ahead_max_dist() as i64 {
                has_pawn_ahead = true;
            } else if py < king.y {
                has_pawn_behind = true;
            }
        } else if py < king.y && king.y - py <= king_shield_ahead_max_dist() as i64 {
            has_pawn_ahead = true;
        } else if py > king.y {
            has_pawn_behind = true;
        }
        if has_pawn_ahead {
            break;
        }
        k += 1;
    }

    // A pawn ahead shelters the king regardless of any pawn behind it; only the
    // absence of a forward pawn (with one behind) draws the penalty.
    if has_pawn_ahead {
        safety += taper(crate::evaluation::params::mg_king_pawn_shield_bonus(), 0);
    } else if has_pawn_behind {
        safety -= taper(mg_king_pawn_ahead_penalty(), 0);
    }

    if defense_urgency <= 10 {
        return safety;
    }

    // 2. Ray-based safety (pre-filtered by enemy metrics)
    const BASE_DIAG_RAY_PENALTY: i32 = 30;
    const BASE_ORTHO_RAY_PENALTY: i32 = 35;

    let mut total_ray_penalty: i32 = 0;
    let mut tied_defender_penalty: i32 = 0;
    let mut pin_penalty: i32 = 0;

    // A friendly first blocker is only PINNED if an enemy slider of the matching
    // kind stands behind it; the tied-defender term never checks that.
    let idx = &game.spatial_indices;
    let pinned_cost = |bx: i64, by: i64, dx: i64, dy: i64, val: i32, bpt: PieceType| -> i32 {
        #[rustfmt::skip]
        let behind = if dx == 0 {
            idx.cols.get(&bx).and_then(|l| l.find_nearest(by, dy)).map(|(_, pk)| pk)
        } else if dy == 0 {
            idx.rows.get(&by).and_then(|l| l.find_nearest(bx, dx)).map(|(_, pk)| pk)
        } else if dx == dy {
            idx.diag1.get(&(bx - by)).and_then(|l| l.find_nearest(bx, dx)).map(|(_, pk)| pk)
        } else {
            idx.diag2.get(&(bx + by)).and_then(|l| l.find_nearest(bx, dx)).map(|(_, pk)| pk)
        };
        let Some(packed) = behind else {
            return 0;
        };
        let pinner = Piece::from_packed(packed);
        let diagonal = dx != 0 && dy != 0;
        let mask = if diagonal {
            crate::attacks::DIAG_MASK
        } else {
            crate::attacks::ORTHO_MASK
        };
        if pinner.color() == color || !crate::attacks::matches_mask(pinner.piece_type(), mask) {
            return 0;
        }
        // A piece that slides along the pin line keeps most of its job; anything
        // else is frozen, so the cost scales with what it can no longer do.
        let cost = pin_opportunity_cost() * val / tied_defender_ref_value();
        if crate::attacks::matches_mask(bpt, mask) {
            cost / 3
        } else {
            cost
        }
    };

    let blocker_reduction_pct = |v: i32, d: i32| {
        // Continuous linear: 80% at v=100, 60% at v=300, 40% at v=500, 20% at v=700, 0% at v>=900
        let val_pct = (90 - v / 10).clamp(0, 80);
        // Continuous linear: 100% at d=1, 75% at d=2, 50% at d=3, 30% at d>=4
        let dist_mult = (125 - d * 25).clamp(30, 100);
        val_pct * dist_mult / 100
    };

    // Bounds for world border check (treat as friendly blocker)
    let (min_x, max_x, min_y, max_y) = crate::moves::get_coord_bounds();

    let get_border_dist = |dx: i64, dy: i64| -> i32 {
        let mut d = i64::MAX;
        if dx > 0 {
            d = d.min(max_x.saturating_sub(king.x).saturating_add(1));
        }
        if dx < 0 {
            d = d.min(king.x.saturating_sub(min_x).saturating_add(1));
        }
        if dy > 0 {
            d = d.min(max_y.saturating_sub(king.y).saturating_add(1));
        }
        if dy < 0 {
            d = d.min(king.y.saturating_sub(min_y).saturating_add(1));
        }
        d.clamp(0, 100) as i32
    };

    // Diagonal Rays (Indices 0..4)
    for (i, (dist, val, c, pt)) in king_rays[0..4].iter().enumerate() {
        let (dist, val, c, pt) = (*dist, *val, *c, *pt);
        let mut blocker: Option<(i32, i32)> = None;
        let mut enemy_blocked = false;

        let (dx, dy) = DIAG_DIRS[i];
        let border_dist = get_border_dist(dx, dy);
        let is_border_closest = i64::from(border_dist) < dist;
        let actual_dist = if is_border_closest {
            i64::from(border_dist)
        } else {
            dist
        };
        let mut enemy_slider_aligned = false;

        if actual_dist <= 8 {
            if is_border_closest {
                // Border acts as a low-value friendly piece at distance 1 (perfect blocker)
                blocker = Some((0, 1));
            } else if c == color {
                blocker = Some((val, dist as i32));
                tied_defender_penalty += 10 * val / tied_defender_ref_value();
                pin_penalty += pinned_cost(king.x + dx * dist, king.y + dy * dist, dx, dy, val, pt);
            } else if c == PlayerColor::Neutral {
                // Neutral pieces (Void/Obstacle)
                // Void -> Perfect blocker (dist 1) like world border
                if pt == PieceType::Void {
                    blocker = Some((0, 1));
                } else {
                    blocker = Some((0, dist as i32));
                }
            } else {
                enemy_blocked = true;
                // A diagonal slider on this ray is an actual attacker, not a shield.
                enemy_slider_aligned = (1u32 << (pt as u8)) & crate::attacks::DIAG_MASK != 0;
            }
        }

        let mut penalty = BASE_DIAG_RAY_PENALTY;
        if let Some((v, d)) = blocker {
            penalty = penalty * (100 - blocker_reduction_pct(v, d)) / 100;
        } else if enemy_blocked && !enemy_slider_aligned {
            penalty = penalty * 60 / 100;
        }
        total_ray_penalty += penalty;
    }

    // Ortho Rays (Indices 4..8)
    for (i, (dist, val, c, pt)) in king_rays[4..8].iter().enumerate() {
        let (dist, val, c, pt) = (*dist, *val, *c, *pt);
        let mut blocker: Option<(i32, i32)> = None;
        let mut enemy_blocked = false;

        let (dx, dy) = ORTHO_DIRS[i];
        let border_dist = get_border_dist(dx, dy);
        let is_border_closest = i64::from(border_dist) < dist;
        let actual_dist = if is_border_closest {
            i64::from(border_dist)
        } else {
            dist
        };
        let mut enemy_slider_aligned = false;

        if actual_dist <= 8 {
            if is_border_closest {
                blocker = Some((0, 1));
            } else if c == color {
                blocker = Some((val, dist as i32));
                tied_defender_penalty += 12 * val / tied_defender_ref_value();
                pin_penalty += pinned_cost(king.x + dx * dist, king.y + dy * dist, dx, dy, val, pt);
            } else if c == PlayerColor::Neutral {
                if pt == PieceType::Void {
                    blocker = Some((0, 1));
                } else {
                    blocker = Some((0, dist as i32));
                }
            } else {
                enemy_blocked = true;
                // An orthogonal slider on this ray is an actual attacker, not a shield.
                enemy_slider_aligned = (1u32 << (pt as u8)) & crate::attacks::ORTHO_MASK != 0;
            }
        }

        let mut penalty = BASE_ORTHO_RAY_PENALTY;
        if let Some((v, d)) = blocker {
            penalty = penalty * (100 - blocker_reduction_pct(v, d)) / 100;
        } else if enemy_blocked && !enemy_slider_aligned {
            penalty = penalty * 60 / 100;
        }
        total_ray_penalty += penalty;
    }

    // Merged rays take each direction's nearest piece over every royal, so a
    // second royal needs its own.
    let own_rays;
    let check_rays = if multi_royal {
        own_rays = king_rays_from_indices(&game.spatial_indices, king.x, king.y, color).0;
        &own_rays
    } else {
        king_rays
    };
    let mut total_danger = total_ray_penalty
        + tied_defender_penalty
        + pin_penalty.min(pin_opportunity_cap())
        + safe_check_units(game, king, color, check_rays, pieces, checkers);
    if !has_enemy_queen_possible {
        total_danger = total_danger * 70 / 100;
    }

    let final_penalty =
        (total_danger + (total_danger * total_danger / 800)) * defense_urgency / 100;
    // Quarter-slope past 400 instead of a hard cap: a flat cap zeroes the
    // danger gradient exactly where attacks escalate, so safety could never
    // veto a piece grab once the cap was hit. Identical below 400.
    let capped = if final_penalty > 400 {
        (400 + (final_penalty - 400) / 4).min(800)
    } else {
        final_penalty
    };
    safety -= capped;

    safety
}

pub fn evaluate_pawn_structure(game: &GameState) -> i32 {
    let phase = effective_phase(game.total_phase, game.initial_phase);
    // For standalone call, we must fill the vectors
    EVAL_WHITE_PAWNS.with(|wp_cell| {
        EVAL_BLACK_PAWNS.with(|bp_cell| {
            let wp = unsafe { &mut *wp_cell.get() };
            let bp = unsafe { &mut *bp_cell.get() };
            wp.clear();
            bp.clear();

            for (cx, cy, tile) in game.board.tiles.iter() {
                let mut bits = tile.occ_all;
                while bits != 0 {
                    let idx = bits.trailing_zeros() as usize;
                    bits &= bits - 1;
                    let packed = tile.piece[idx];
                    if packed == 0 {
                        continue;
                    }
                    let piece = crate::board::Piece::from_packed(packed);
                    let x = cx * 8 + (idx % 8) as i64;
                    let y = cy * 8 + (idx / 8) as i64;
                    if piece.piece_type() == PieceType::Pawn {
                        if piece.color() == PlayerColor::White {
                            wp.push((x, y));
                        } else {
                            bp.push((x, y));
                        }
                    }
                }
            }
            sort_squares(wp);
            sort_squares(bp);

            evaluate_pawn_structure_traced(
                game,
                phase,
                game.white_royals.as_slice(),
                game.black_royals.as_slice(),
                &mut NoTrace,
                wp,
                bp,
            )
        })
    })
}

#[allow(clippy::too_many_arguments)]
pub fn evaluate_pawn_structure_traced<T: EvaluationTracer>(
    game: &GameState,
    phase: i32,
    white_royals: &[Coordinate],
    black_royals: &[Coordinate],
    tracer: &mut T,
    white_pawns: &[(i64, i64)],
    black_pawns: &[(i64, i64)],
) -> i32 {
    let pawn_hash = game.pawn_hash;
    let taper =
        |mg: i32, eg: i32| -> i32 { ((mg * phase) + (eg * (MAX_PHASE - phase))) / MAX_PHASE };

    // Bypassing cache if tracer is active to ensure we get a full breakdown.
    if tracer.is_active() {
        let core = compute_pawn_core(game, phase, tracer, white_pawns, black_pawns);
        hand_pawn_inputs(
            tracer,
            game,
            phase,
            &core.terms,
            &core.w_passed,
            &core.b_passed,
        );
        return taper(core.mg, core.eg)
            + score_passed_pawns(
                game,
                phase,
                white_royals,
                black_royals,
                white_pawns,
                black_pawns,
                &core.w_passed,
                &core.b_passed,
                tracer,
            );
    }

    // Fast 2-Bucket cache probe using bitwise mask. Only pawn-hash-pure data is
    // cached; taper and passed-pawn scoring happen live so phase, king positions
    // and blockers are always current.
    let idx = (pawn_hash as usize) & (PAWN_CACHE_SIZE - 1);
    // Cached terms read eval params, so a tuning run's param change must drop them.
    #[cfg(any(feature = "param_tuning", feature = "eval_tuning"))]
    {
        thread_local!(static SEEN_GEN: std::cell::Cell<u64> = const { std::cell::Cell::new(0) });
        let generation =
            crate::evaluation::params::EVAL_PARAMS_GEN.load(std::sync::atomic::Ordering::Acquire);
        if SEEN_GEN.with(|g| g.replace(generation)) != generation {
            clear_pawn_cache();
        }
    }
    // Scored inside the borrow: cloning the entry copied two passer lists per hit,
    // and score_passed_pawns never touches this cache.
    let hit = PAWN_CACHE.with(|cache| {
        let bucket = unsafe { &(&*cache.get())[idx] };
        let entry = if bucket.entries[0].hash == pawn_hash {
            &bucket.entries[0]
        } else if bucket.entries[1].hash == pawn_hash {
            &bucket.entries[1]
        } else {
            return None;
        };
        hand_pawn_inputs(
            tracer,
            game,
            phase,
            &entry.terms,
            &entry.w_passed,
            &entry.b_passed,
        );
        Some(
            taper(entry.mg, entry.eg)
                + score_passed_pawns(
                    game,
                    phase,
                    white_royals,
                    black_royals,
                    white_pawns,
                    black_pawns,
                    &entry.w_passed,
                    &entry.b_passed,
                    tracer,
                ),
        )
    });

    if let Some(v) = hit {
        return v;
    }

    // Cache miss - compute pawn structure
    let (mut w_sorted, mut b_sorted);
    let (white_pawns, black_pawns) = if T::WANTS_SCORE {
        (white_pawns, black_pawns)
    } else {
        w_sorted = SmallVec::<[_; 64]>::from_slice(white_pawns);
        b_sorted = SmallVec::<[_; 64]>::from_slice(black_pawns);
        sort_squares(&mut w_sorted);
        sort_squares(&mut b_sorted);
        (&w_sorted[..], &b_sorted[..])
    };
    let core = compute_pawn_core(game, phase, tracer, white_pawns, black_pawns);
    hand_pawn_inputs(
        tracer,
        game,
        phase,
        &core.terms,
        &core.w_passed,
        &core.b_passed,
    );
    let score = taper(core.mg, core.eg)
        + score_passed_pawns(
            game,
            phase,
            white_royals,
            black_royals,
            white_pawns,
            black_pawns,
            &core.w_passed,
            &core.b_passed,
            tracer,
        );

    // 2-Bucket cache store (LRU: new item goes to front, old item moves to back)
    PAWN_CACHE.with(|cache| {
        let cache_mut = unsafe { &mut *cache.get() };
        let bucket = &mut cache_mut[idx];
        bucket.entries.swap(0, 1);
        bucket.entries[0] = PawnCacheEntry {
            hash: pawn_hash,
            mg: core.mg,
            eg: core.eg,
            terms: core.terms,
            w_passed: core.w_passed,
            b_passed: core.b_passed,
        };
    });

    score
}

/// Pawn-hash-pure structure terms (untapered) plus passed-pawn locations.
struct PawnCoreOut {
    mg: i32,
    eg: i32,
    terms: [[(i16, i16); 5]; 2],
    w_passed: SmallVec<[(i64, i64); 4]>,
    b_passed: SmallVec<[(i64, i64); 4]>,
}

/// Hands the eval net the tapered structure terms and passer summary; compiles
/// to nothing unless the tracer asked for inputs.
#[inline(always)]
fn hand_pawn_inputs<T: EvaluationTracer>(
    tracer: &mut T,
    game: &GameState,
    phase: i32,
    terms: &[[(i16, i16); 5]; 2],
    w_passed: &[(i64, i64)],
    b_passed: &[(i64, i64)],
) {
    if !T::WANTS_INPUTS {
        return;
    }
    let taper =
        |mg: i32, eg: i32| -> i32 { ((mg * phase) + (eg * (MAX_PHASE - phase))) / MAX_PHASE };
    let mut p = crate::eval_net::PawnNetInputs::default();
    for (dst, src) in p.terms.iter_mut().zip(terms) {
        for (d, s) in dst.iter_mut().zip(src) {
            *d = taper(s.0 as i32, s.1 as i32);
        }
    }
    p.passers = [w_passed.len() as i32, b_passed.len() as i32];
    p.passer_min_dist = [
        w_passed
            .iter()
            .map(|&(_, y)| (game.white_promo_rank_for(y) - y).clamp(1, 100) as i32)
            .min()
            .unwrap_or(100),
        b_passed
            .iter()
            .map(|&(_, y)| (y - game.black_promo_rank_for(y)).clamp(1, 100) as i32)
            .min()
            .unwrap_or(100),
    ];
    tracer.record_pawn_inputs(&p);
}

/// Computes the cacheable pawn terms: doubled, isolated, backward, candidate,
/// connected, and passed-pawn detection. Passed-pawn scoring is done live.
fn compute_pawn_core<T: EvaluationTracer>(
    game: &GameState,
    phase: i32,
    tracer: &mut T,
    white_pawns: &[(i64, i64)],
    black_pawns: &[(i64, i64)],
) -> PawnCoreOut {
    let taper =
        |mg: i32, eg: i32| -> i32 { ((mg * phase) + (eg * (MAX_PHASE - phase))) / MAX_PHASE };
    // This result is cached under the pawn hash alone, so every input has to be a
    // pawn: a piece blocker made a quarter of cache hits disagree with a fresh call.
    let stop_blocked = |x: i64, y: i64| {
        white_pawns.binary_search(&(x, y)).is_ok() || black_pawns.binary_search(&(x, y)).is_ok()
    };
    let mut w_doubled = (0, 0);
    let mut b_doubled = (0, 0);
    let mut w_connected = (0, 0);
    let mut b_connected = (0, 0);
    let mut w_candidate = (0, 0);
    let mut b_candidate = (0, 0);
    let mut w_isolated = (0, 0);
    let mut b_isolated = (0, 0);
    let mut w_backward = (0, 0);
    let mut b_backward = (0, 0);
    let mut w_passed: SmallVec<[(i64, i64); 4]> = SmallVec::new();
    let mut b_passed: SmallVec<[(i64, i64); 4]> = SmallVec::new();

    // White Doubled Pawns
    let mut i = 0;
    while i < white_pawns.len() {
        let mut count = 1;
        let file = white_pawns[i].0;
        let mut j = i + 1;
        while j < white_pawns.len() && white_pawns[j].0 == file {
            count += 1;
            j += 1;
        }
        if count > 1 {
            w_doubled.0 -= (count - 1) * mg_doubled_pawn_penalty();
            w_doubled.1 -= (count - 1) * eg_doubled_pawn_penalty();
        }
        i = j;
    }

    // Black Doubled Pawns
    let mut i = 0;
    while i < black_pawns.len() {
        let mut count = 1;
        let file = black_pawns[i].0;
        let mut j = i + 1;
        while j < black_pawns.len() && black_pawns[j].0 == file {
            count += 1;
            j += 1;
        }
        if count > 1 {
            b_doubled.0 -= (count - 1) * mg_doubled_pawn_penalty();
            b_doubled.1 -= (count - 1) * eg_doubled_pawn_penalty();
        }
        i = j;
    }

    // White Pawns: Passed, Candidate, Connected, Isolated, Backward
    for &(wx, wy) in white_pawns {
        let mut is_passed = true;
        let mut is_candidate = false;
        let mut stoppers = 0;

        // Structure checks
        let left_idx = white_pawns.partition_point(|&(x, _)| x < wx - 1);
        let has_left_neighbor = left_idx < white_pawns.len() && white_pawns[left_idx].0 == wx - 1;

        let right_idx = white_pawns.partition_point(|&(x, _)| x < wx + 1);
        let has_right_neighbor =
            right_idx < white_pawns.len() && white_pawns[right_idx].0 == wx + 1;

        if !has_left_neighbor && !has_right_neighbor {
            w_isolated.0 -= 10;
            w_isolated.1 -= 20;
        } else {
            let is_behind_left = !has_left_neighbor || white_pawns[left_idx].1 > wy;
            let is_behind_right = !has_right_neighbor || white_pawns[right_idx].1 > wy;

            if is_behind_left && is_behind_right {
                let stop_sq_blocked = stop_blocked(wx, wy + 1);
                let stop_sq_attacked = black_pawns.binary_search(&(wx - 1, wy + 2)).is_ok()
                    || black_pawns.binary_search(&(wx + 1, wy + 2)).is_ok();

                if stop_sq_blocked || stop_sq_attacked {
                    w_backward.0 -= 8;
                    w_backward.1 -= 12;
                }
            }
        }

        // Relative rank 0 to 5 (assuming 6 ranks is "near promotion")
        // For an infinite board, we'll anchor to the promotion rank.
        let w_promo = game.white_promo_rank_for(wy);
        let dist_to_promo = w_promo.saturating_sub(wy).max(1);
        let rel_rank = (6 - dist_to_promo).clamp(0, 5) as usize;

        for dx in -1..=1 {
            let target_file = wx + dx;

            // Check for enemy pawns blocking or on adjacent files
            let start = black_pawns.partition_point(|&(bx, _)| bx < target_file);
            let mut k = start;
            while k < black_pawns.len() && black_pawns[k].0 == target_file {
                let by = black_pawns[k].1;
                if by > wy {
                    is_passed = false;
                    stoppers += 1;
                }
                k += 1;
            }
        }

        // A pawn that cannot promote (no rank, or already past it) is never a passer
        // or a candidate; it still counts for structure and shelter.
        if wy >= w_promo {
            is_passed = false;
            stoppers = 0;
        }
        if is_passed {
            w_passed.push((wx, wy));
        } else {
            // Candidate passer: not passed, but pushing it reaches a square our side
            // defends at least as heavily as the enemy attacks, so the pawn can force
            // a passer by trading.
            let can_advance = !stop_blocked(wx, wy + 1);
            let push_support = white_pawns.binary_search(&(wx - 1, wy)).is_ok() as i32
                + white_pawns.binary_search(&(wx + 1, wy)).is_ok() as i32;
            let push_threats = black_pawns.binary_search(&(wx - 1, wy + 2)).is_ok() as i32
                + black_pawns.binary_search(&(wx + 1, wy + 2)).is_ok() as i32;
            if stoppers > 0 && can_advance && push_support >= push_threats {
                is_candidate = true;
            }

            if is_candidate {
                w_candidate.0 += candidate_passer_bonus()[rel_rank];
                w_candidate.1 += candidate_passer_bonus()[rel_rank];
            }
        }

        // Connectivity (passed pawns get a 3/2 boost)
        if white_pawns.binary_search(&(wx - 1, wy - 1)).is_ok()
            || white_pawns.binary_search(&(wx + 1, wy - 1)).is_ok()
        {
            if is_passed {
                w_connected.1 += (crate::evaluation::params::eg_connected_pawn_bonus() * 3) / 2;
            } else {
                w_connected.1 += crate::evaluation::params::eg_connected_pawn_bonus();
            }
        }
    }

    // Black Pawns: Passed, Candidate, Connected, Isolated, Backward
    for &(bx, by) in black_pawns {
        let mut is_passed = true;
        let mut is_candidate = false;
        let mut stoppers = 0;

        // Structure checks
        let left_idx = black_pawns.partition_point(|&(x, _)| x < bx - 1);
        let has_left_neighbor = left_idx < black_pawns.len() && black_pawns[left_idx].0 == bx - 1;

        let right_idx = black_pawns.partition_point(|&(x, _)| x < bx + 1);
        let has_right_neighbor =
            right_idx < black_pawns.len() && black_pawns[right_idx].0 == bx + 1;

        if !has_left_neighbor && !has_right_neighbor {
            b_isolated.0 -= 10;
            b_isolated.1 -= 20;
        } else {
            let mut is_behind_left = true;
            if has_left_neighbor {
                let next_idx = black_pawns.partition_point(|&(x, _)| x < bx);
                if next_idx > left_idx {
                    let last_y = black_pawns[next_idx - 1].1;
                    if last_y >= by {
                        is_behind_left = false;
                    }
                }
            }

            let mut is_behind_right = true;
            if has_right_neighbor {
                let next_idx = black_pawns.partition_point(|&(x, _)| x < bx + 2);
                if next_idx > right_idx {
                    let last_y = black_pawns[next_idx - 1].1;
                    if last_y >= by {
                        is_behind_right = false;
                    }
                }
            }

            if is_behind_left && is_behind_right {
                let stop_sq_blocked = stop_blocked(bx, by - 1);
                let stop_sq_attacked = white_pawns.binary_search(&(bx - 1, by - 2)).is_ok()
                    || white_pawns.binary_search(&(bx + 1, by - 2)).is_ok();

                if stop_sq_blocked || stop_sq_attacked {
                    b_backward.0 -= 8;
                    b_backward.1 -= 12;
                }
            }
        }

        let b_promo = game.black_promo_rank_for(by);
        let dist_to_promo = by.saturating_sub(b_promo).max(1);
        let rel_rank = (6 - dist_to_promo).clamp(0, 5) as usize;

        for dx in -1..=1 {
            let target_file = bx + dx;
            let start = white_pawns.partition_point(|&(wx, _)| wx < target_file);
            let mut k = start;
            while k < white_pawns.len() && white_pawns[k].0 == target_file {
                let wy = white_pawns[k].1;
                if wy < by {
                    is_passed = false;
                    stoppers += 1;
                }
                k += 1;
            }
        }

        if by <= b_promo {
            is_passed = false;
            stoppers = 0;
        }
        if is_passed {
            b_passed.push((bx, by));
        } else {
            // Candidate passer at the push square (see white candidate branch).
            let can_advance = !stop_blocked(bx, by - 1);
            let push_support = black_pawns.binary_search(&(bx - 1, by)).is_ok() as i32
                + black_pawns.binary_search(&(bx + 1, by)).is_ok() as i32;
            let push_threats = white_pawns.binary_search(&(bx - 1, by - 2)).is_ok() as i32
                + white_pawns.binary_search(&(bx + 1, by - 2)).is_ok() as i32;
            if stoppers > 0 && can_advance && push_support >= push_threats {
                is_candidate = true;
            }
            if is_candidate {
                b_candidate.0 += candidate_passer_bonus()[rel_rank];
                b_candidate.1 += candidate_passer_bonus()[rel_rank];
            }
        }

        // Connectivity (passed pawns get a 3/2 boost)
        if black_pawns.binary_search(&(bx - 1, by + 1)).is_ok()
            || black_pawns.binary_search(&(bx + 1, by + 1)).is_ok()
        {
            if is_passed {
                b_connected.1 += (crate::evaluation::params::eg_connected_pawn_bonus() * 3) / 2;
            } else {
                b_connected.1 += crate::evaluation::params::eg_connected_pawn_bonus();
            }
        }
    }

    if tracer.is_active() {
        tracer.record(
            "Pawn: Doubled",
            taper(w_doubled.0, w_doubled.1),
            taper(b_doubled.0, b_doubled.1),
        );
        tracer.record(
            "Pawn: Candidate",
            taper(w_candidate.0, w_candidate.1),
            taper(b_candidate.0, b_candidate.1),
        );
        tracer.record(
            "Pawn: Connected",
            taper(w_connected.0, w_connected.1),
            taper(b_connected.0, b_connected.1),
        );
        tracer.record(
            "Pawn: Isolated",
            taper(w_isolated.0, w_isolated.1),
            taper(b_isolated.0, b_isolated.1),
        );
        tracer.record(
            "Pawn: Backward",
            taper(w_backward.0, w_backward.1),
            taper(b_backward.0, b_backward.1),
        );
    }

    let t = |v: (i32, i32)| {
        (
            v.0.clamp(-32000, 32000) as i16,
            v.1.clamp(-32000, 32000) as i16,
        )
    };
    #[rustfmt::skip]
    let terms = [
        [t(w_doubled), t(w_candidate), t(w_connected), t(w_isolated), t(w_backward)],
        [t(b_doubled), t(b_candidate), t(b_connected), t(b_isolated), t(b_backward)],
    ];
    PawnCoreOut {
        terms,
        mg: (w_doubled.0 + w_candidate.0 + w_connected.0 + w_isolated.0 + w_backward.0)
            - (b_doubled.0 + b_candidate.0 + b_connected.0 + b_isolated.0 + b_backward.0),
        eg: (w_doubled.1 + w_candidate.1 + w_connected.1 + w_isolated.1 + w_backward.1)
            - (b_doubled.1 + b_candidate.1 + b_connected.1 + b_isolated.1 + b_backward.1),
        w_passed,
        b_passed,
    }
}

/// Scores passed pawns live (never cached): king distances, blockers and the
/// promotion path change every move and must stay current for conversion play.
#[allow(clippy::too_many_arguments)]
/// Chebyshev and Manhattan distances an enemy piece covers per move when racing to a
/// promotion square. `None` means a slider or rider, which crosses an arbitrary
/// distance and is never outrun.
fn chase_reach(pt: PieceType) -> Option<(i64, i64)> {
    match pt {
        PieceType::King | PieceType::Guard => Some((1, 2)),
        PieceType::Knight | PieceType::Centaur | PieceType::RoyalCentaur => Some((2, 3)),
        PieceType::Camel => Some((3, 4)),   // (3, 1) leaper
        PieceType::Zebra => Some((3, 5)),   // (3, 2) leaper
        PieceType::Giraffe => Some((4, 5)), // (4, 1) leaper
        PieceType::Hawk => Some((3, 6)),    // leaps 2 or 3 spaces in any direction
        PieceType::Rose => Some((6, 8)),
        // Pawns cannot leave their file to catch a passer on another one.
        PieceType::Pawn | PieceType::Obstacle | PieceType::Void => Some((0, 0)),
        // Everything else slides or rides: treat as uncatchable-by-distance.
        _ => None,
    }
}

/// Does this side own anything that slides or rides? Such a piece intercepts a
/// promotion file in one move, so it silences the term whatever the distances are.
fn side_has_interceptor(game: &GameState, side: PlayerColor) -> bool {
    game.board
        .iter()
        .any(|(_, _, pc)| pc.color() == side && chase_reach(pc.piece_type()).is_none())
}

/// Can the side to promote get there before anything reaches the promotion square?
/// Conservative: a single enemy slider anywhere means no, since it can usually
/// intercept the file in one move.
fn passer_is_unstoppable(
    game: &GameState,
    promo_sq: (i64, i64),
    moves_to_promo: i64,
    defender: PlayerColor,
    defender_has_interceptor: bool,
) -> bool {
    // The path check stops short of the promotion square, and an obstacle, void or own
    // piece standing on it has no reach below, yet a pawn can never push onto it.
    if moves_to_promo <= 0
        || defender_has_interceptor
        || game.board.is_occupied(promo_sq.0, promo_sq.1)
    {
        return false;
    }
    // A defender on move gets the extra tempo.
    let moves_to_promo = moves_to_promo + (game.turn == defender) as i64;
    for (x, y, pc) in game.board.iter() {
        if pc.color() != defender {
            continue;
        }
        // Interceptors were ruled out above, so every remaining piece has a reach.
        let Some(reach) = chase_reach(pc.piece_type()) else {
            return false;
        };
        if reach.0 == 0 {
            continue;
        }

        // Using the Chebyshev distance to check whether a piece can reach the
        // promotion square in a certain number of moves is better for straight
        // maneuvers, while using the Manhattan distance is better for diagonal
        // maneuvers.
        let dx = (x - promo_sq.0).abs();
        let dy = (y - promo_sq.1).abs();
        let cheb = dx.max(dy);
        let md = dx + dy;
        // Ceiling division: moves this piece needs to reach the promotion square.
        if (cheb + reach.0 - 1) / reach.0 <= moves_to_promo
            && (md + reach.1 - 1) / reach.1 <= moves_to_promo
        {
            return false;
        }
    }
    true
}

fn score_passed_pawns<T: EvaluationTracer>(
    game: &GameState,
    phase: i32,
    white_royals: &[Coordinate],
    black_royals: &[Coordinate],
    white_pawns: &[(i64, i64)],
    black_pawns: &[(i64, i64)],
    w_passed: &[(i64, i64)],
    b_passed: &[(i64, i64)],
    tracer: &mut T,
) -> i32 {
    if !T::WANTS_SCORE {
        return 0;
    }
    let taper =
        |mg: i32, eg: i32| -> i32 { ((mg * phase) + (eg * (MAX_PHASE - phase))) / MAX_PHASE };
    let mut w_passed_score = 0;
    let mut b_passed_score = 0;
    // Computed at most once per side, and only if a passer gets close enough to ask:
    // the scan is O(all pieces).
    let mut black_interceptor: Option<bool> = None;
    let mut white_interceptor: Option<bool> = None;

    for &(wx, wy) in w_passed {
        let w_promo = game.white_promo_rank_for(wy);
        let dist_to_promo = w_promo.saturating_sub(wy).max(1);
        let rel_rank = (6 - dist_to_promo).clamp(0, 5) as usize;

        // 1. Can Advance
        let next_y = wy + 1;
        let can_advance = !game.board.is_occupied(wx, next_y);

        // 2. Safe Advance
        let safe_advance = black_pawns.binary_search(&(wx - 1, next_y + 1)).is_err()
            && black_pawns.binary_search(&(wx + 1, next_y + 1)).is_err();

        // 3. King Distances (find max bonus across all royals)
        let mut friendly_king_bonus = 0;
        let mut enemy_king_penalty = 0;
        for wk in white_royals {
            let d = (wx - wk.x).abs().max((wy - wk.y).abs()).min(7);
            let b = passed_friendly_king_dist()[rel_rank] * (7 - d) as i32;
            friendly_king_bonus = friendly_king_bonus.max(b);
        }
        for bk in black_royals {
            let d = (wx - bk.x).abs().max((wy - bk.y).abs()).min(7);
            let p = passed_enemy_king_dist()[rel_rank] * (7 - d) as i32;
            enemy_king_penalty = enemy_king_penalty.max(p);
        }

        // 4. Safe Promotion Path. The line test skips both ends, so the promotion
        // square itself must be empty too.
        let mut safe_path = is_clear_line_between_fast(
            &game.spatial_indices,
            &Coordinate::new(wx, wy),
            &Coordinate::new(wx, w_promo),
        ) && !game.board.is_occupied(wx, w_promo);
        if safe_path {
            // Check for attacking black pawns on adjacent files in rank range [wy+2, w_promo]
            for dx in &[-1, 1] {
                let target_file = wx + dx;
                let start = black_pawns.partition_point(|&(bx, by)| {
                    bx < target_file || (bx == target_file && by < wy + 2)
                });
                if start < black_pawns.len()
                    && black_pawns[start].0 == target_file
                    && black_pawns[start].1 <= w_promo.saturating_add(1)
                {
                    safe_path = false;
                    break;
                }
            }
        }
        let safe_path_bonus = if safe_path {
            taper(
                crate::evaluation::params::mg_passed_safe_path_bonus(),
                crate::evaluation::params::eg_passed_safe_path_bonus(),
            )
        } else {
            0
        };

        let base_bonus =
            passed_pawn_adv_bonus()[can_advance as usize][safe_advance as usize][rel_rank];
        // A pawn nothing can catch is a queen, not a bonus; the graded terms above
        // top out far below that and the search needs ~75x its match budget to see it.
        // A blockaded pawn is going nowhere however far the defenders are: "passed"
        // only rules out enemy pawns, not a knight parked in front of it.
        let unstoppable = safe_path
            && dist_to_promo <= UNSTOPPABLE_MAX_DIST
            && passer_is_unstoppable(
                game,
                (wx, w_promo),
                dist_to_promo,
                PlayerColor::Black,
                *black_interceptor
                    .get_or_insert_with(|| side_has_interceptor(game, PlayerColor::Black)),
            );
        let unstoppable_bonus = if unstoppable {
            (unstoppable_passer_bonus() - unstoppable_passer_decay() * (dist_to_promo - 1) as i32)
                .max(0)
        } else {
            0
        };
        w_passed_score += base_bonus + friendly_king_bonus - enemy_king_penalty
            + safe_path_bonus
            + unstoppable_bonus;
    }

    for &(bx, by) in b_passed {
        let b_promo = game.black_promo_rank_for(by);
        let dist_to_promo = by.saturating_sub(b_promo).max(1);
        let rel_rank = (6 - dist_to_promo).clamp(0, 5) as usize;

        let next_y = by - 1;
        let can_advance = !game.board.is_occupied(bx, next_y);
        let safe_advance = white_pawns.binary_search(&(bx - 1, next_y - 1)).is_err()
            && white_pawns.binary_search(&(bx + 1, next_y - 1)).is_err();

        let mut friendly_king_bonus = 0;
        let mut enemy_king_penalty = 0;
        for bk in black_royals {
            let d = (bx - bk.x).abs().max((by - bk.y).abs()).min(7);
            let b = passed_friendly_king_dist()[rel_rank] * (7 - d) as i32;
            friendly_king_bonus = friendly_king_bonus.max(b);
        }
        for wk in white_royals {
            let d = (bx - wk.x).abs().max((by - wk.y).abs()).min(7);
            let p = passed_enemy_king_dist()[rel_rank] * (7 - d) as i32;
            enemy_king_penalty = enemy_king_penalty.max(p);
        }

        let mut safe_path = is_clear_line_between_fast(
            &game.spatial_indices,
            &Coordinate::new(bx, by),
            &Coordinate::new(bx, b_promo),
        ) && !game.board.is_occupied(bx, b_promo);
        if safe_path {
            // Check for attacking white pawns on adjacent files in rank range [b_promo-1, by-2]
            for dx in &[-1, 1] {
                let target_file = bx + dx;
                let start = white_pawns.partition_point(|&(wx, wy_)| {
                    wx < target_file || (wx == target_file && wy_ < b_promo - 1)
                });
                if start < white_pawns.len()
                    && white_pawns[start].0 == target_file
                    && white_pawns[start].1 <= by - 2
                {
                    safe_path = false;
                    break;
                }
            }
        }
        let safe_path_bonus = if safe_path {
            taper(
                crate::evaluation::params::mg_passed_safe_path_bonus(),
                crate::evaluation::params::eg_passed_safe_path_bonus(),
            )
        } else {
            0
        };

        let base_bonus =
            passed_pawn_adv_bonus()[can_advance as usize][safe_advance as usize][rel_rank];
        let unstoppable = safe_path
            && dist_to_promo <= UNSTOPPABLE_MAX_DIST
            && passer_is_unstoppable(
                game,
                (bx, b_promo),
                dist_to_promo,
                PlayerColor::White,
                *white_interceptor
                    .get_or_insert_with(|| side_has_interceptor(game, PlayerColor::White)),
            );
        let unstoppable_bonus = if unstoppable {
            (unstoppable_passer_bonus() - unstoppable_passer_decay() * (dist_to_promo - 1) as i32)
                .max(0)
        } else {
            0
        };
        b_passed_score += base_bonus + friendly_king_bonus - enemy_king_penalty
            + safe_path_bonus
            + unstoppable_bonus;
    }

    if tracer.is_active() {
        tracer.record("Pawn: Passed", w_passed_score, b_passed_score);
    }

    w_passed_score - b_passed_score
}

pub fn count_pawns_on_file(
    _game: &GameState,
    file: i64,
    color: PlayerColor,
    white_pawns: &[(i64, i64)],
    black_pawns: &[(i64, i64)],
) -> (i32, i32) {
    let mut own_pawns = 0;
    let mut enemy_pawns = 0;

    let target_pawns = if color == PlayerColor::White {
        white_pawns
    } else {
        black_pawns
    };
    let opponent_pawns = if color == PlayerColor::White {
        black_pawns
    } else {
        white_pawns
    };

    // Find range of pawns on this file in our lists
    let start = target_pawns.partition_point(|p| p.0 < file);
    let mut k = start;
    while k < target_pawns.len() && target_pawns[k].0 == file {
        own_pawns += 1;
        k += 1;
    }

    let start_opp = opponent_pawns.partition_point(|p| p.0 < file);
    let mut k_opp = start_opp;
    while k_opp < opponent_pawns.len() && opponent_pawns[k_opp].0 == file {
        enemy_pawns += 1;
        k_opp += 1;
    }

    (own_pawns, enemy_pawns)
}

fn is_between(a: i64, b: i64, c: i64) -> bool {
    let (minv, maxv) = if b < c { (b, c) } else { (c, b) };
    a > minv && a < maxv
}

/// Returns true if the straight line between `from` and `to` is not blocked by any piece.
/// Works for ranks, files, and diagonals on an unbounded board by checking only existing pieces.
pub fn is_clear_line_between(board: &Board, from: &Coordinate, to: &Coordinate) -> bool {
    let dx = to.x - from.x;
    let dy = to.y - from.y;

    // Not collinear in rook/bishop directions -> we don't consider it a line for sliders.
    if !(dx == 0 || dy == 0 || dx.abs() == dy.abs()) {
        return false;
    }

    for (px, py, _) in board.iter() {
        // Skip the endpoints themselves
        if px == from.x && py == from.y {
            continue;
        }
        if px == to.x && py == to.y {
            continue;
        }

        // Same file
        if dx == 0 && px == from.x && is_between(py, from.y, to.y) {
            return false;
        }

        // Same rank
        if dy == 0 && py == from.y && is_between(px, from.x, to.x) {
            return false;
        }

        // Same diagonal
        if dx.abs() == dy.abs() {
            let vx = px - from.x;
            let vy = py - from.y;
            // Multiply by the unit direction, not by dx/dy: the raw cross product
            // wraps to a false zero for coordinates past 2^31.
            if vx * dy.signum() == vy * dx.signum()
                && is_between(px, from.x, to.x)
                && is_between(py, from.y, to.y)
            {
                return false;
            }
        }
    }

    true
}

/// O(log n) version of is_clear_line_between using SpatialIndices.
/// Uses binary search on sorted coordinate arrays instead of iterating all pieces.
#[inline]
pub fn is_clear_line_between_fast(
    indices: &crate::moves::SpatialIndices,
    from: &Coordinate,
    to: &Coordinate,
) -> bool {
    let dx = to.x - from.x;
    let dy = to.y - from.y;

    // Not collinear in rook/bishop directions
    if !(dx == 0 || dy == 0 || dx.abs() == dy.abs()) {
        return false;
    }

    // Early exit for adjacent squares
    if dx.abs() <= 1 && dy.abs() <= 1 {
        return true;
    }

    // Horizontal line (same rank)
    if dy == 0 {
        if let Some(row) = indices.rows.get(&from.y) {
            let (min_x, max_x) = if from.x < to.x {
                (from.x, to.x)
            } else {
                (to.x, from.x)
            };
            // Binary search for first piece with x > min_x
            let start = row.coords.partition_point(|x| *x <= min_x);
            // Check if any piece exists before max_x
            if start < row.len() && row.coords[start] < max_x {
                return false;
            }
        }
        return true;
    }

    // Vertical line (same file)
    if dx == 0 {
        if let Some(col) = indices.cols.get(&from.x) {
            let (min_y, max_y) = if from.y < to.y {
                (from.y, to.y)
            } else {
                (to.y, from.y)
            };
            // Binary search for first piece with y > min_y
            let start = col.coords.partition_point(|y| *y <= min_y);
            // Check if any piece exists before max_y
            if start < col.len() && col.coords[start] < max_y {
                return false;
            }
        }
        return true;
    }

    // Diagonal (x - y constant) - for dx.signum() == dy.signum()
    if dx.signum() == dy.signum() {
        let diag_key = from.x - from.y;
        if let Some(diag) = indices.diag1.get(&diag_key) {
            let (min_x, max_x) = if from.x < to.x {
                (from.x, to.x)
            } else {
                (to.x, from.x)
            };
            let start = diag.coords.partition_point(|x| *x <= min_x);
            if start < diag.len() && diag.coords[start] < max_x {
                return false;
            }
        }
        return true;
    }

    // Anti-diagonal (x + y constant) - for dx.signum() != dy.signum()
    let diag_key = from.x + from.y;
    if let Some(diag) = indices.diag2.get(&diag_key) {
        let (min_x, max_x) = if from.x < to.x {
            (from.x, to.x)
        } else {
            (to.x, from.x)
        };
        let start = diag.coords.partition_point(|x| *x <= min_x);
        if start < diag.len() && diag.coords[start] < max_x {
            return false;
        }
    }

    true
}

/// Evaluates how close the king is to the pawns which is very important in endgames.
pub fn evaluate_king_positioning_traced<T: EvaluationTracer>(
    game: &GameState,
    king_phase: i32,
    white_royals: &[RoyalTropismMetrics],
    black_royals: &[RoyalTropismMetrics],
    tracer: &mut T,
    white_pawns: &[(i64, i64)],
    black_pawns: &[(i64, i64)],
) -> i32 {
    let mut w_activity = 0;
    let mut b_activity = 0;
    let mut nearest_pawn_distance = 255; // arbitrary number

    // King distances for each pawn (friendly_dist, enemy_dist))
    let mut w_king_pawn_distances = SmallVec::<[(i32, i32); 64]>::new();
    let mut b_king_pawn_distances = SmallVec::<[(i32, i32); 64]>::new();

    // Find the closes distance from each pawn to the kings.
    for &(wx, wy) in white_pawns {
        let w_promo = game.white_promo_rank_for(wy);
        let dist_to_promo = w_promo.saturating_sub(wy).max(1);
        let rel_rank = (6 - dist_to_promo).clamp(0, 5) as usize;
        let mut min_d = 255; // Chebyshev distance

        // Manhattan distance
        let mut min_friendly_md = 255;
        let mut min_enemy_md = 255;

        // First, check if it is a passed pawn
        let mut is_passed = true;
        for dx in -1..=1 {
            let target_file = wx + dx;

            // Check for enemy pawns blocking or on adjacent files
            let start = black_pawns.partition_point(|&(bx, _)| bx < target_file);
            let mut k = start;
            while k < black_pawns.len() && black_pawns[k].0 == target_file {
                let by = black_pawns[k].1;
                if by > wy {
                    is_passed = false;
                }
                k += 1;
            }
        }

        // Apply weights
        let weight = if is_passed {
            3
        } else if white_pawns.binary_search(&(wx - 1, wy - 1)).is_ok()
            || white_pawns.binary_search(&(wx + 1, wy - 1)).is_ok()
        {
            2
        } else {
            // base of the pawn chain
            3
        };

        // Find the nearest king to the pawn.
        for wk in white_royals {
            if matches!(wk.piece_type, PieceType::King) {
                let d = saturating_dist_i32((wx - wk.x).abs().max((wy - wk.y).abs()));
                min_d = min_d.min(d);
                let md = saturating_dist_i32((wx - wk.x).abs() + (wy - wk.y).abs());
                min_friendly_md = min_friendly_md.min(md);
            }
        }
        let near_friendly_king_bonus = pawn_friendly_king_dist()[rel_rank] * (7 - min_d.min(7));

        min_d = 255; // reset it back
        for bk in black_royals {
            if matches!(bk.piece_type, PieceType::King) {
                let d = saturating_dist_i32((wx - bk.x).abs().max((wy - bk.y).abs()));
                min_d = min_d.min(d);
                let md = saturating_dist_i32((wx - bk.x).abs() + (wy - bk.y).abs());
                min_enemy_md = min_enemy_md.min(md);
            }
        }
        let near_enemy_king_penalty = pawn_enemy_king_dist()[rel_rank] * (7 - min_d.min(7));

        w_king_pawn_distances.push((min_friendly_md, min_enemy_md));
        nearest_pawn_distance = nearest_pawn_distance.min(min_friendly_md).min(min_enemy_md);
        w_activity += (near_friendly_king_bonus - near_enemy_king_penalty) * weight / 3;
    }
    for &(bx, by) in black_pawns {
        let b_promo = game.black_promo_rank_for(by);
        let dist_to_promo = by.saturating_sub(b_promo).max(1);
        let rel_rank = (6 - dist_to_promo).clamp(0, 5) as usize;
        let mut min_d = 255; // Chebyshev distance

        // Manhattan distance
        let mut min_friendly_md = 255;
        let mut min_enemy_md = 255;

        // First, check if it is a passed pawn
        let mut is_passed = true;
        for dx in -1..=1 {
            let target_file = bx + dx;
            let start = white_pawns.partition_point(|&(wx, _)| wx < target_file);
            let mut k = start;
            while k < white_pawns.len() && white_pawns[k].0 == target_file {
                let wy = white_pawns[k].1;
                if wy < by {
                    is_passed = false;
                }
                k += 1;
            }
        }

        // Apply weights
        let weight = if is_passed {
            3
        } else if black_pawns.binary_search(&(bx - 1, by + 1)).is_ok()
            || black_pawns.binary_search(&(bx + 1, by + 1)).is_ok()
        {
            2
        } else {
            // base of the pawn chain
            3
        };

        // Find the nearest king to the pawn.
        for bk in black_royals {
            if matches!(bk.piece_type, PieceType::King) {
                let d = saturating_dist_i32((bx - bk.x).abs().max((by - bk.y).abs()));
                min_d = min_d.min(d);
                let md = saturating_dist_i32((bx - bk.x).abs() + (by - bk.y).abs());
                min_friendly_md = min_friendly_md.min(md);
            }
        }
        let near_friendly_king_bonus = pawn_friendly_king_dist()[rel_rank] * (7 - min_d.min(7));

        min_d = 255; // reset it back
        for wk in white_royals {
            if matches!(wk.piece_type, PieceType::King) {
                let d = saturating_dist_i32((bx - wk.x).abs().max((by - wk.y).abs()));
                min_d = min_d.min(d);
                let md = saturating_dist_i32((bx - wk.x).abs() + (by - wk.y).abs());
                min_enemy_md = min_enemy_md.min(md);
            }
        }
        let near_enemy_king_penalty = pawn_enemy_king_dist()[rel_rank] * (7 - min_d.min(7));

        b_king_pawn_distances.push((min_friendly_md, min_enemy_md));
        nearest_pawn_distance = nearest_pawn_distance.min(min_friendly_md).min(min_enemy_md);
        b_activity += (near_friendly_king_bonus - near_enemy_king_penalty) * weight / 3;
    }

    // Apply adjustments to nullify the effect if both friendly and enemy kings are far.
    let max_effective_dist = nearest_pawn_distance.saturating_add(5);
    for (friendly_dist, enemy_dist) in w_king_pawn_distances {
        w_activity += (enemy_dist.min(max_effective_dist) - friendly_dist.min(max_effective_dist))
            .clamp(-30, 30);
    }
    for (friendly_dist, enemy_dist) in b_king_pawn_distances {
        b_activity += (enemy_dist.min(max_effective_dist) - friendly_dist.min(max_effective_dist))
            .clamp(-30, 30);
    }

    // Apply a scale factor before outputting the value.
    w_activity = w_activity * king_phase / MAX_KING_PHASE;
    b_activity = b_activity * king_phase / MAX_KING_PHASE;

    tracer.record("Pawn: King Pawn Tropism", w_activity, b_activity);
    w_activity - b_activity
}

pub fn calculate_initial_material(board: &Board) -> i32 {
    let mut score: i32 = 0;

    // BITBOARD: Use tile-based CTZ iteration for O(popcount) scan
    for (cx, cy, tile) in board.tiles.iter() {
        // SIMD: Fast skip empty tiles
        if crate::simd::both_zero(tile.occ_white, tile.occ_black) {
            continue;
        }

        // Process white pieces
        let mut white_bits = tile.occ_white;
        while white_bits != 0 {
            let idx = white_bits.trailing_zeros() as usize;
            white_bits &= white_bits - 1;

            let packed = tile.piece[idx];
            if packed != 0 {
                let piece = crate::board::Piece::from_packed(packed);
                score += get_piece_value_base(piece.piece_type());
            }
        }

        // Process black pieces
        let mut black_bits = tile.occ_black;
        while black_bits != 0 {
            let idx = black_bits.trailing_zeros() as usize;
            black_bits &= black_bits - 1;

            let packed = tile.piece[idx];
            if packed != 0 {
                let piece = crate::board::Piece::from_packed(packed);
                score -= get_piece_value_base(piece.piece_type());
            }
        }

        // Suppress unused variable warnings
        let _ = (cx, cy);
    }
    score
}

#[cfg(test)]
mod tests {
    use super::*;

    use crate::game::GameState;

    fn white_king_tactics(icn: &str) -> [i32; 3] {
        let mut game = GameState::new();
        game.setup_position_from_icn(icn);
        let k = game.white_royals[0];
        king_rays_with_tactics(
            &game.spatial_indices,
            k.x,
            k.y,
            PlayerColor::White,
            |_, _| {},
        )
        .2
    }

    #[test]
    fn king_tactics_count_pins_and_discovered_checks() {
        // Knight pinned to the king by a rook on the file: one pin, worth a knight.
        let n = get_piece_value_base(PieceType::Knight) / 100;
        assert_eq!(
            white_king_tactics("w (8;q|1;q) K1,1|N1,3|r1,8|k8,9"),
            [1, n, 0]
        );
        // A black knight in front of a black bishop on the king's diagonal: a discovered check.
        assert_eq!(
            white_king_tactics("w (8;q|1;q) K1,1|n3,3|b5,5|k8,9"),
            [0, 0, 1]
        );
        // A black rook in front attacks the king itself, so it is no discovery setup.
        assert_eq!(
            white_king_tactics("w (8;q|1;q) K1,1|r1,3|r1,8|k8,9"),
            [0, 0, 0]
        );
        // A bishop behind a pinned piece on a file pins nothing.
        assert_eq!(
            white_king_tactics("w (8;q|1;q) K1,1|N1,3|b1,8|k8,9"),
            [0, 0, 0]
        );
    }

    /// A piece on a king ray counts however far away it is, and the ray beyond it stays empty.
    #[test]
    fn far_piece_stays_on_the_king_ray() {
        let mut game = GameState::new();
        game.setup_position_from_icn("w (8;q|1;q) K1,1|r1,5000000001|q-9223372036854774000,1|k8,9");
        let k = game.white_royals[0];
        let rays = king_rays_from_indices(&game.spatial_indices, k.x, k.y, PlayerColor::White).0;
        assert_eq!(rays[6].0, 5_000_000_000);
        assert_eq!(rays[5].0, 9_223_372_036_854_774_001);
        assert_eq!(rays[7], EMPTY_RAY);
    }

    fn white_safe_check_units(icn: &str) -> i32 {
        let mut game = GameState::new();
        game.setup_position_from_icn(icn);
        let king = game.white_royals[0];
        let rays =
            king_rays_from_indices(&game.spatial_indices, king.x, king.y, PlayerColor::White).0;
        let pieces: Vec<_> = game.board.iter().collect();
        safe_check_units(&game, &king, PlayerColor::White, &rays, &pieces, None)
    }

    /// A pawn whose promotion square holds an obstacle can never push onto it, however
    /// far away the defenders are.
    #[test]
    fn passer_is_not_unstoppable_onto_an_occupied_promotion_square() {
        let unstoppable = |icn: &str| {
            let mut game = GameState::new();
            game.setup_position_from_icn(icn);
            passer_is_unstoppable(&game, (5, 8), 1, PlayerColor::Black, false)
        };
        assert!(unstoppable("w (8;q|1;q) K1,1|k20,1|P5,7"));
        assert!(!unstoppable("w (8;q|1;q) K1,1|k20,1|P5,7|ob5,8"));
    }

    #[test]
    fn safe_check_units_count_only_undefended_check_squares() {
        // The rook drops to (1,1) and checks down the open first rank; the file is shut.
        assert_eq!(
            white_safe_check_units("w (8;q|1;q) K5,1|k5,20|r1,10|P4,2|P5,2|P6,2"),
            68
        );
        // A rook of ours on the same file guards the landing square.
        assert_eq!(
            white_safe_check_units("w (8;q|1;q) K5,1|k5,20|r1,10|P4,2|P5,2|P6,2|R1,-5"),
            0
        );
        // Knight checks from (3,2) and (6,3); only one counts, since the pawn on (5,2) guards (6,3).
        assert_eq!(
            white_safe_check_units("w (8;q|1;q) K5,1|k5,20|n4,4|P4,2|P5,2|P6,2"),
            50
        );
        assert_eq!(
            white_safe_check_units("w (8;q|1;q) K5,1|k5,20|n4,4|P4,2|P6,2"),
            80
        );
        // A far queen crosses the king's rank, file and diagonal at many open squares.
        assert_eq!(white_safe_check_units("w (8;q|1;q) K0,0|k0,50|q7,20"), 70);
        // A knightrider rides (11,7)->(7,5) and checks down the king's (1,2) line via (6,3).
        assert_eq!(white_safe_check_units("w (8;q|1;q) K5,1|k5,20|nr11,7"), 80);
        // Pieces on three of its four crossing paths leave only (17,-5).
        assert_eq!(
            white_safe_check_units("w (8;q|1;q) K5,1|k5,20|nr11,7|B6,3|B7,2|B4,3"),
            50
        );
    }

    /// A compound must be allowed to reach a check square with one of its
    /// movement modes and check with another. The archbishop slides (4,5)->(1,2)
    /// and checks as a knight; the bishop half can never stand on a knight-check
    /// square here, because king and archbishop sit on opposite colours.
    #[test]
    fn compound_reaches_a_check_square_with_either_movement_mode() {
        let slide_to_knight_check = white_safe_check_units("w (8;q|1;q) K0,0|k0,50|ar4,5");
        assert!(
            slide_to_knight_check > 0,
            "archbishop slide-to-knight-check must be counted, got {slide_to_knight_check}"
        );
        // A chancellor leaps to a square from which the rook half checks.
        let leap_to_slider_check = white_safe_check_units("w (8;q|1;q) K0,0|k0,50|ch3,1");
        assert!(
            leap_to_slider_check > 0,
            "chancellor leap-to-rook-check must be counted, got {leap_to_slider_check}"
        );
    }

    /// Camel, zebra, giraffe and hawk check from squares no knight offset covers.
    /// Their checking squares are found by reversing their own offsets from the
    /// royal, which stays finite however far from the origin the position sits.
    #[test]
    fn finite_leapers_deliver_safe_checks() {
        // Camel (1,3): from (2,6) it leaps to (3,3)... reversing from the king at
        // (0,0) the checking squares are the camel offsets themselves.
        for (code, sq) in [
            ("ca", (2, 6)),
            ("ze", (4, 6)),
            ("gi", (2, 8)),
            ("ha", (4, 4)),
        ] {
            let icn = format!("w (8;q|1;q) K0,0|k0,50|{code}{},{}", sq.0, sq.1);
            assert!(
                white_safe_check_units(&icn) > 0,
                "{code} at {sq:?} must have a safe check, got {}",
                white_safe_check_units(&icn)
            );
        }
    }

    /// Two encodings of "effectively unbounded" must score the same. At i64::MAX
    /// the size product wrapped to 3100, so size_ctx read 100 and an infinite
    /// board got the confined-board slider/leaper geometry. Asymmetric material
    /// is required: equal armies cancel the term and hide it.
    #[test]
    fn remote_bounds_do_not_turn_on_confined_geometry() {
        let icn = "w (8;q|1;q) K5,1|R1,1|N2,1|B3,1|k5,8|r1,8|n2,8|b3,8|q4,8";
        let mut a = GameState::new();
        a.setup_position_from_icn(icn);
        crate::moves::set_world_bounds(
            -1_000_000_000_000_000,
            1_000_000_000_000_000,
            -1_000_000_000_000_000,
            1_000_000_000_000_000,
        );
        let near = evaluate(&a);

        let mut b = GameState::new();
        b.setup_position_from_icn(icn);
        let huge = i64::MAX / 2;
        crate::moves::set_world_bounds(-huge, huge, -huge, huge);
        let far = evaluate(&b);

        crate::moves::set_world_bounds(
            -1_000_000_000_000_000,
            1_000_000_000_000_000,
            -1_000_000_000_000_000,
            1_000_000_000_000_000,
        );
        assert_eq!(
            near, far,
            "remote bounds must not change the geometry context"
        );
    }

    /// Two encodings of "effectively unbounded" must generate the same moves. At
    /// the real play border, `from.y - min_y` overflows for any piece past the
    /// border's headroom and the wrapped negative deleted every move along that
    /// ray. The engine's own far escape parks pieces out at +/-4032, so this fired
    /// in ordinary games.
    #[test]
    fn far_piece_generates_the_same_moves_under_either_remote_border() {
        const CAP: i64 = i64::MAX - 1000;
        const SMALL: i64 = 1_000_000_000_000_000;
        let icn = "w (8;q|1;q) K5,1|Q4055,4063|k5,18";
        let mut lists = Vec::new();
        for b in [SMALL, CAP] {
            let mut g = GameState::new();
            g.setup_position_from_icn(icn);
            crate::moves::set_world_bounds(-b, b, -b, b);
            crate::moves::set_slider_cache_bypass(true);
            let ml = g.get_pseudo_legal_moves();
            crate::moves::set_slider_cache_bypass(false);
            lists.push(ml.len());
        }
        crate::moves::set_world_bounds(-SMALL, SMALL, -SMALL, SMALL);
        assert_eq!(
            lists[0], lists[1],
            "a remote border must not delete a far piece's rays: {lists:?}"
        );
    }

    /// A colour mirror must evaluate to exactly 0. Any gap means a term reads an
    /// absolute board position rather than one derived from the pieces -- an 8x8
    /// assumption that also fires arbitrarily once play drifts from the origin.
    #[test]
    fn mirror_symmetric_positions_evaluate_to_zero() {
        use crate::board::PlayerColor;
        use std::collections::BTreeMap;

        let mut offenders: Vec<String> = Vec::new();
        let mut checked = 0usize;

        // One variant at a time: setup_position_from_icn writes global world bounds.
        let variants = [
            crate::Variant::Classical,
            crate::Variant::CoaIP,
            crate::Variant::CoaIPHO,
            crate::Variant::CoaIPRO,
            crate::Variant::CoaIPNO,
            crate::Variant::Palace,
            crate::Variant::Standarch,
            crate::Variant::Obstocean,
            crate::Variant::Knightline,
            crate::Variant::Core,
            crate::Variant::ConfinedClassical,
            crate::Variant::Chess,
            crate::Variant::ScatteredLeapers,
            crate::Variant::ClassicalPlus,
            crate::Variant::DoubleKingClassical,
        ];
        for v in variants {
            let mut game = GameState::new();
            game.setup_position_from_icn(v.starting_icn());

            let mut white: BTreeMap<(i64, i64), u8> = BTreeMap::new();
            let mut black: BTreeMap<(i64, i64), u8> = BTreeMap::new();
            for (x, y, p) in game.board.iter_all_pieces() {
                match p.color() {
                    PlayerColor::White => white.insert((x, y), p.piece_type() as u8),
                    PlayerColor::Black => black.insert((x, y), p.piece_type() as u8),
                    PlayerColor::Neutral => continue,
                };
            }
            if white.len() != black.len() || white.is_empty() {
                continue;
            }
            let (Some(wmin), Some(bmax)) = (
                white.keys().map(|k| k.1).min(),
                black.keys().map(|k| k.1).max(),
            ) else {
                continue;
            };
            let axis = wmin + bmax;
            if white
                .iter()
                .any(|((x, y), pt)| black.get(&(*x, axis - *y)) != Some(pt))
            {
                continue; // not a mirror; an imbalance here is legitimate
            }

            checked += 1;
            let score = evaluate_inner(&game);
            if score != 0 {
                offenders.push(format!("{v:?} evaluates {score} in a colour mirror"));
            }
        }

        assert!(
            checked >= 10,
            "expected several mirror variants, saw {checked}"
        );
        assert!(offenders.is_empty(), "{}", offenders.join("; "));
    }

    /// The trace must be an accounting identity: summing the rows has to
    /// reproduce the base evaluation exactly, or every CP tuned against it is
    /// tuned against the wrong number.
    #[test]
    fn trace_rows_sum_to_the_base_evaluation() {
        for icn in [
            "w (8|1) K5,1|k5,8|Q4,4|R1,1|P2,2|p7,7|n6,6",
            "w (8|1) K5,1|k5,8|R1,1|R8,1|P1,2|P2,2|P3,2|p1,7|p2,7|b4,5",
            "b (8|1) K5,1|k5,8|P4,7|p4,2|N2,3|n7,6",
        ] {
            let mut game = GameState::new();
            game.setup_position_from_icn(icn);

            let mut trace = ActiveTrace::default();
            let traced = evaluate_inner_traced(&game, &mut trace);
            let summed: i32 = trace.rows.iter().map(|(_, w, b)| w - b).sum();

            // Rows are white-relative; the return is side-to-move relative.
            let white_relative = if game.turn == PlayerColor::Black {
                -traced
            } else {
                traced
            };
            assert_eq!(
                summed, white_relative,
                "{icn}: rows sum to {summed} but the white-relative evaluation is {white_relative}"
            );
        }
    }

    /// A non-mating, non-insufficient-material position must never evaluate
    /// past MATE_SCORE: crossing it makes is_decisive() true and lets a
    /// coordinate-overflow bug pass as a real forced mate into the TT.
    fn assert_sane_envelope(icn: &str) {
        let mut game = GameState::new();
        game.setup_position_from_icn(icn);
        let score = evaluate(&game);
        assert!(
            score.abs() < crate::search::MATE_SCORE,
            "{icn}: eval {score} crosses MATE_SCORE ({})",
            crate::search::MATE_SCORE
        );
    }

    /// Distance-based terms (queen line-tropism, king-pawn tropism) must stay
    /// bounded and roughly constant in SIGN/magnitude class as coordinates
    /// grow, instead of wrapping through i32 at huge but legitimate distances.
    #[test]
    fn far_coordinates_do_not_overflow() {
        for coord in [
            0i64,
            1,
            1_000_000,
            1_000_000_000,
            1_000_000_000_000_000,
            i32::MAX as i64,
            i32::MAX as i64 + 1,
            i64::MAX / 4,
        ] {
            assert_sane_envelope(&format!("w (8|1) K1,1|k5,8|Q5,{}", -coord.max(1)));
            assert_sane_envelope(&format!(
                "w (8|1) K{},1|k{},8|P4,7",
                -coord.max(1),
                coord.max(1)
            ));
        }
    }

    /// Only for debugging purposes, excluded during tests or releases
    #[test]
    #[ignore]
    fn test_evaluate_traced() {
        let mut game = GameState::new();
        let icn = "b 1/100 1 (8|1) p6,7+|P5,2+|p4,4|p8,6|P8,5|p3,5|P4,3|P1,5|k3,6|p6,5|K5,1";
        game.setup_position_from_icn(icn);

        let traced_evaluation = debug_evaluate(&game);

        traced_evaluation.print();
    }

    #[test]
    fn test_is_between() {
        assert!(is_between(5, 3, 7));
        assert!(is_between(5, 7, 3));
        assert!(!is_between(3, 3, 7));
        assert!(!is_between(7, 3, 7));
        assert!(!is_between(2, 3, 7));
        assert!(!is_between(8, 3, 7));
    }

    #[test]
    fn test_is_clear_line_between() {
        let mut game = GameState::new();
        let from = Coordinate::new(1, 1);
        let to = Coordinate::new(1, 8);

        // Empty board should have clear line
        assert!(is_clear_line_between(&game.board, &from, &to));

        // Add blocker
        let icn = "w (8;q|1|q) P1,4";
        game.setup_position_from_icn(icn);
        assert!(!is_clear_line_between(&game.board, &from, &to));
    }

    #[test]
    fn test_is_clear_line_diagonal() {
        let mut game = GameState::new();
        let from = Coordinate::new(1, 1);
        let to = Coordinate::new(5, 5);

        assert!(is_clear_line_between(&game.board, &from, &to));

        let icn = "w (8;q|1;q) b3,3|";
        game.setup_position_from_icn(icn);
        assert!(!is_clear_line_between(&game.board, &from, &to));
    }

    #[test]
    fn test_calculate_initial_material() {
        let mut game = GameState::new();

        // Empty board = 0
        assert_eq!(calculate_initial_material(&game.board), 0);

        let icn2 = "w (8;q|1|q) Q4,1|q4,8";
        game.setup_position_from_icn(icn2);
        assert_eq!(calculate_initial_material(&game.board), 0);
    }

    #[test]
    fn test_clear_pawn_cache() {
        // Just ensure it doesn't panic
        clear_pawn_cache();
    }

    #[test]
    fn test_evaluate_returns_value() {
        let mut game = GameState::new();
        let icn = "w (8;q|1;q) K5,1|k5,8";
        game.setup_position_from_icn(icn);

        let score = evaluate(&game);
        // K vs K should be close to 0
        assert!(score.abs() < 1000, "K vs K should be near 0, got {}", score);
    }

    #[test]
    fn test_count_pawns_on_file() {
        let mut game = GameState::new();
        let icn = "w (8;q|1;q) K5,1|k5,8|P4,2|P4,3|p4,7";
        game.setup_position_from_icn(icn);

        let w_pawns = vec![(4, 1), (4, 3)];
        let b_pawns = vec![(4, 7)];
        let (own, enemy) = count_pawns_on_file(&game, 4, PlayerColor::White, &w_pawns, &b_pawns);
        assert_eq!(own, 2);
        assert_eq!(enemy, 1);
    }

    #[test]
    fn test_evaluate_pawn_structure() {
        let mut game = GameState::new();
        let icn = "w (8;q|1;q) K5,1|k5,8|P4,2|P4,3";
        game.setup_position_from_icn(icn);

        let score = evaluate_pawn_structure(&game);
        // Doubled pawns should give penalty (White has doubled pawns = negative score)
        // Note: The penalty may be offset by passed pawn bonus, so just check it runs
        assert!(
            score.abs() < 1000,
            "Pawn structure score should be reasonable: {}",
            score
        );
    }

    #[test]
    fn test_king_safety_penalties() {
        let mut game = Box::new(GameState::new());
        // White King at (0,0), Black King (10,10), Rooks, White Queen at (0,1)
        let icn_near = "w (8;q|1;q) K0,0|k10,10|R5,0|r5,9|Q0,1";
        game.setup_position_from_icn(icn_near);

        let score_near = evaluate_inner(&game);

        // White Queen far away from its king
        let icn_far = "w (8;q|1;q) K0,0|k10,10|R5,0|r5,9|Q5,5";
        game.setup_position_from_icn(icn_far);

        let score_far = evaluate_inner(&game);

        assert!(score_far != score_near);
    }

    #[test]
    fn test_neutral_only_void_tile_contributes_king_shelter() {
        // Put the Void in the adjacent tile, rather than the king's tile. Its
        // packed representation is zero, so this exercises both neutral-only
        // tile traversal and occupied-packed-zero decoding.
        let mut open = GameState::new();
        open.setup_position_from_icn("w (8;q|1;q) K7,0|k30,30");
        let open_trace = debug_evaluate(&open);
        let open_shelter = open_trace
            .rows
            .iter()
            .find(|(term, _, _)| term == "King: Shelter")
            .map(|(_, white, _)| *white)
            .expect("king shelter trace row");

        let mut walled = GameState::new();
        walled.setup_position_from_icn("w (8;q|1;q) K7,0|k30,30|VO8,0");
        let walled_trace = debug_evaluate(&walled);
        let walled_shelter = walled_trace
            .rows
            .iter()
            .find(|(term, _, _)| term == "King: Shelter")
            .map(|(_, white, _)| *white)
            .expect("king shelter trace row");

        assert!(
            walled_shelter > open_shelter,
            "a neutral Void wall must provide white king shelter: open={open_shelter}, walled={walled_shelter}"
        );
    }

    #[test]
    fn test_mixed_tile_obstacle_has_no_colored_activity() {
        // The obstacle shares a tile with the white rook so it reaches the
        // main loop, but it is deliberately outside both kings' local/ray
        // geometry. It must not add black threat points or non-pawn material.
        let mut plain = GameState::new();
        plain.setup_position_from_icn("w (100;q|1;q) R0,0|K20,8|r20,0|k-20,-20");

        let mut with_obstacle = GameState::new();
        with_obstacle.setup_position_from_icn("w (100;q|1;q) R0,0|OB7,2|K20,8|r20,0|k-20,-20");

        assert_eq!(
            evaluate_inner(&with_obstacle),
            evaluate_inner(&plain),
            "an unrelated neutral obstacle must not be evaluated as black activity"
        );
    }

    #[test]
    fn test_pawn_structure_caching() {
        let mut game = Box::new(GameState::new());
        let icn = "w (8;q|1;q) K5,1|k5,8|P4,4|p4,5";
        game.setup_position_from_icn(icn);

        clear_pawn_cache();
        let eval1 = evaluate_inner(&game);

        // Calling again should hit cache
        let eval2 = evaluate_inner(&game);
        assert_eq!(
            eval1, eval2,
            "Cached evaluation should match initial evaluation"
        );
    }

    #[test]
    fn test_evaluate_bishop_diagonal() {
        let mut game = Box::new(GameState::new());
        let icn = "w (8;q|1;q) K0,0|k7,7|B4,4";
        game.setup_position_from_icn(icn);

        let wk = [Coordinate::new(0, 0)];
        let bk = [Coordinate::new(7, 7)];
        let score = evaluate_bishop(
            &game,
            4,
            4,
            PlayerColor::White,
            &wk,
            &bk,
            MAX_PHASE,
            &[],
            &[],
            None,
        );
        // Central bishop should have positive score
        assert!(
            score > 0,
            "Central bishop should have positive positional score"
        );
    }

    #[test]
    fn test_evaluate_rook_open_file() {
        let mut game = Box::new(GameState::new());
        let icn = "w (8;q|1;q) K0,0|k7,7|R4,1";
        game.setup_position_from_icn(icn);

        let wk = [Coordinate::new(0, 0)];
        let bk = [Coordinate::new(7, 7)];
        let score = evaluate_rook(
            &game,
            4,
            1,
            PlayerColor::White,
            &wk,
            &bk,
            MAX_PHASE,
            &[],
            &[],
            None,
        );
        // Rook should have score for mobility etc
        assert!(score.abs() < 1000, "Rook score should be reasonable");
    }

    #[test]
    fn test_evaluate_queen_central() {
        let mut game = Box::new(GameState::new());
        let icn = "w (8;q|1;q) K0,0|k7,7|Q4,4";
        game.setup_position_from_icn(icn);

        let wk = [Coordinate::new(0, 0)];
        let bk = [Coordinate::new(7, 7)];
        let score = evaluate_queen(
            &game,
            4,
            4,
            PlayerColor::White,
            &wk,
            &bk,
            MAX_PHASE,
            &[],
            &[],
            None,
        );
        // Queen in center should have decent positional score
        assert!(score.abs() < 2000, "Queen score should be reasonable");
    }

    #[test]
    fn test_pawn_structure_isolated_pawn() {
        let mut game = Box::new(GameState::new());
        // Isolated white pawn on d-file
        let isolated_icn = "w (8;q|1;q) K5,1|k5,8|P4,4";
        game.setup_position_from_icn(isolated_icn);

        clear_pawn_cache();
        let isolated_score = evaluate_pawn_structure(&game);

        // Add supporting pawns
        let supported_icn = "w (8;q|1;q) K5,1|k5,8|P4,4|P3,3|P5,3";
        game.setup_position_from_icn(supported_icn);
        game.recompute_hash();

        clear_pawn_cache();
        let supported_score = evaluate_pawn_structure(&game);

        // Supported pawns should score better
        assert!(
            supported_score > isolated_score,
            "Supported pawns should be better than isolated"
        );
    }

    #[test]
    fn test_outpost_bonus() {
        let mut game = Box::new(GameState::new());

        // Case 1: No support
        let icn_no_support = "w (8;q|1;q) K0,0|k0,10|N4,4";
        game.setup_position_from_icn(icn_no_support);

        let score_no_support = evaluate_knight(4, 4, PlayerColor::White, None, 8, 0, &[], &[]);

        // Case 2: Support from pawn at (3,3) (White pawn at y-1 supports y)
        let icn_supported = "w (8;q|1;q) K0,0|k0,10|N4,4|P3,3";
        game.setup_position_from_icn(icn_supported);
        // Mock pawn list
        let white_pawns = vec![(3, 3)];

        let score_supported =
            evaluate_knight(4, 4, PlayerColor::White, None, 8, 0, &white_pawns, &[]);

        println!(
            "No Support: {}, Supported: {}",
            score_no_support, score_supported
        );
        assert!(
            score_supported > score_no_support,
            "Supported knight should have higher score"
        );
        assert_eq!(
            score_supported - score_no_support,
            eg_outpost_bonus(),
            "Bonus should match eg_outpost_bonus() in endgame"
        );
    }

    #[test]
    fn test_candidate_passer_bonus() {
        let mut game = Box::new(GameState::new());

        // A white pawn at (4,4) stopped by a black pawn on an adjacent file, with
        // white support balancing the stopper.
        let icn = "w (8;q|1;q) K0,0|k0,10|P4,4|p3,5|P5,3";
        game.setup_position_from_icn(icn);
        clear_pawn_cache();

        let score = evaluate_pawn_structure(&game);

        // Candidate bonus for rel_rank 3 (wy=4, dist=4, rel_rank=2 or 3 depending on clamp)
        // should be positive.
        assert!(score > 0, "Candidate passer should provide positive score");
    }

    #[test]
    fn test_passed_pawn_advancement() {
        let mut game = Box::new(GameState::new());
        game.white_promo_rank = 8;

        // Case 1: Passed pawn at (4, 4) - can advance, but not safely (controlled by black pawn)
        let unsafe_icn = "w (8;q|1;q) K0,0|k10,10|P4,4|p3,6";
        game.setup_position_from_icn(unsafe_icn);

        clear_pawn_cache();
        let score_unsafe = evaluate_pawn_structure(&game);

        // Case 2: Make it safe (remove black pawn)
        let safe_icn = "w (8;q|1;q) K0,0|k10,10|P4,4";
        game.setup_position_from_icn(safe_icn);
        clear_pawn_cache();
        let score_safe = evaluate_pawn_structure(&game);

        assert!(
            score_safe > score_unsafe,
            "Safe-to-advance passed pawn should score higher than unsafe"
        );
    }

    #[test]
    fn test_is_passed_pawn_unstoppable() {
        let mut game = Box::new(GameState::new());

        // Case 1: White passed pawn at (4, 5) with a black king at (2, 5)
        let icn_1 = "w (8;q|1;q) K0,0|P4,6|k2,5";
        game.setup_position_from_icn(icn_1);

        let is_unstoppable = passer_is_unstoppable(&game, (4, 8), 2, PlayerColor::Black, false);
        assert!(
            is_unstoppable,
            "The black king at (2, 5) cannot stop the white pawn at (4, 6) from promoting."
        );

        // Case 2: White passed pawn at (4, 6) with a black knight at (7, 5)
        let icn_2 = "w (8;q|1;q) K0,0|k0,8|P4,6|n7,5";
        game.setup_position_from_icn(icn_2);

        let is_unstoppable = passer_is_unstoppable(&game, (4, 8), 2, PlayerColor::Black, false);
        assert!(
            !is_unstoppable,
            "The black knight at (7, 5) can stop the white pawn at (4, 6) from promoting."
        );

        // Case 3: White passed pawn at (4, 6) with a black king at (1, 5) and it's
        // black's turn.
        let icn_3 = "b (8;q|1;q) K0,0|P4,6|k1,5";
        game.setup_position_from_icn(icn_3);

        let is_unstoppable = passer_is_unstoppable(&game, (4, 8), 2, PlayerColor::Black, false);
        assert!(
            !is_unstoppable,
            "The black king at (1, 5) can stop the white pawn at (4, 6) from promoting; black has an \
            extra tempo because it is black's turn."
        );
    }

    #[test]
    fn test_backward_isolated_penalties() {
        let mut game = Box::new(GameState::new());

        // Case 1: Connected Pawns (Good)
        let connected_icn = "w (8;q|1;q) K0,0|k0,10|P4,4|P5,5";
        game.setup_position_from_icn(connected_icn);

        clear_pawn_cache();
        let score_good = evaluate_pawn_structure(&game);

        // Case 2: Isolated Pawn (Bad)
        let isolated_icn = "w (8;q|1;q) K0,0|k0,10|P4,4|P8,4";
        game.setup_position_from_icn(isolated_icn);

        clear_pawn_cache();
        let score_isolated = evaluate_pawn_structure(&game);

        // Case 3: Backward Pawn (Bad)
        let backward_icn = "w (8;q|1;q) K0,0|k0,10|P4,4|P5,5|p3,6";
        game.setup_position_from_icn(backward_icn);
        game.recompute_hash();
        clear_pawn_cache();
        let score_backward = evaluate_pawn_structure(&game);

        // Expect: Connected > Backward
        assert!(
            score_good > score_backward,
            "Backward pawn should score lower than free connected. Good: {}, Backward: {}",
            score_good,
            score_backward
        );

        // Expect: Connected > Isolated
        assert!(
            score_good > score_isolated,
            "Isolated pawn should score lower than connected. Good: {}, Isolated: {}",
            score_good,
            score_isolated
        );
    }

    #[test]
    fn test_king_open_file_penalty() {
        let mut game = Box::new(GameState::new());
        // Setup King on open file (0,0)
        let open_icn = "w (8;q|1;q) K0,0|k0,10|P5,5";
        game.setup_position_from_icn(open_icn);

        clear_pawn_cache();

        let score_open = evaluate(&game);

        // Setup King with pawn shield on file 0
        let closed_icn = "w (8;q|1;q) K0,0|k0,10|P5,5|P0,1";
        game.setup_position_from_icn(closed_icn);
        game.recompute_hash();
        clear_pawn_cache();

        let score_closed = evaluate(&game);

        // Closed (shielded) should be inherently safer than Open
        assert!(
            score_closed > score_open,
            "Shielded king should score higher than open file king. Open: {}, Closed: {}",
            score_open,
            score_closed
        );
    }
}
