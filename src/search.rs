use crate::board::{PieceType, PlayerColor};
use crate::evaluation::evaluate;
use crate::game::{GameState, WinCondition};
use crate::moves::{Move, MoveGenContext, MoveList, get_quiescence_captures};
use crate::search::params::{
    aspiration_fail_mult, aspiration_max_window, aspiration_window, delta_margin,
    history_bonus_base, history_bonus_cap, history_bonus_sub, hlp_history_leaf, hlp_history_reduce,
    hlp_max_depth, hlp_min_moves, iir_min_depth, lmp_base, lmp_depth_mult, lmr_cutoff_thresh,
    lmr_divisor, lmr_min_depth, lmr_min_moves, lmr_tt_history_thresh, low_depth_probcut_margin,
    nmp_base, nmp_depth_mult, nmp_min_depth, nmp_reduction_base, nmp_reduction_div,
    pawn_history_bonus_scale, pawn_history_malus_scale, probcut_depth_sub, probcut_divisor,
    probcut_improving, probcut_margin, probcut_min_depth, razoring_quad, rfp_improving_mult,
    rfp_max_depth, rfp_mult_no_tt, rfp_mult_tt, rfp_worsening_mult, see_capture_hist_div,
    see_capture_linear, see_quiet_quad,
};
#[cfg(all(target_arch = "wasm32", not(target_os = "wasi")))]
// For web WASM (browser), use js_sys::Date for timing
#[cfg(all(target_arch = "wasm32", not(target_os = "wasi")))]
use js_sys::Date;
use std::cell::RefCell;
// For native builds and WASI, use std::time::Instant
#[cfg(any(not(target_arch = "wasm32"), target_os = "wasi"))]
use std::time::Instant;

pub struct ProbeContext {
    pub hash: u64,
    pub alpha: i32,
    pub beta: i32,
    pub depth: usize,
    pub ply: usize,
    pub rule50_count: u32,
    pub rule_limit: i32,
}

pub struct StoreContext {
    pub hash: u64,
    pub depth: usize,
    pub flag: TTFlag,
    pub score: i32,
    pub static_eval: i32,
    pub is_pv: bool,
    pub best_move: Option<Move>,
    pub ply: usize,
}

pub struct NegamaxContext<'a> {
    pub searcher: &'a mut Searcher,
    pub game: &'a mut GameState,
    pub depth: usize,
    pub ply: usize,
    pub alpha: i32,
    pub beta: i32,
    pub allow_null: bool,
    pub node_type: NodeType,
    pub was_null_move: bool,
    pub excluded_move: Option<Move>,
}

/// Snapshot of the per-ply node-context fields, restored by `pop_move_context`.
/// `Copy` so the main loop can hold one across the singular-extension re-make.
#[derive(Clone, Copy)]
struct MoveContextBackup {
    prev_move: (usize, usize),
    move_hist: Option<Move>,
    piece: u8,
    in_check: bool,
    capture: bool,
}

#[cfg(all(target_arch = "wasm32", not(target_os = "wasi")))]
fn now_ms() -> f64 {
    Date::now()
}

/// Fast deterministic seedable PRNG for search noise and strength limiting.
/// Uses a custom Xorshift-like algorithm for speed and predictability.
#[derive(Clone, Debug)]
pub struct Prng {
    state: u64,
}

impl Prng {
    pub fn new(seed: u64) -> Self {
        let mut p = Prng { state: seed };
        // Advance once to avoid problems with 0 seed if necessary
        if p.state == 0 {
            p.state = 0x123456789ABCDEF0;
        }
        for _ in 0..4 {
            p.next_u64();
        }
        p
    }

    #[inline(always)]
    pub fn next_u64(&mut self) -> u64 {
        self.state ^= self.state << 13;
        self.state ^= self.state >> 7;
        self.state ^= self.state << 17;
        self.state
    }

    #[inline(always)]
    pub fn next_f64(&mut self) -> f64 {
        (self.next_u64() as f64) / (u64::MAX as f64)
    }
}

/// Generate deterministic noise for a given position and seed.
#[inline(always)]
fn get_noise(seed: u64, hash: u64, amp: i32) -> i32 {
    if amp == 0 {
        return 0;
    }
    // High-quality SplitMix64 hash stage for mixing position and seed
    let mut x = seed.wrapping_add(hash);
    x = (x ^ (x >> 30)).wrapping_mul(0xbf58476d1ce4e5b9);
    x = (x ^ (x >> 27)).wrapping_mul(0x94d049bb133111eb);
    x = x ^ (x >> 31);
    (x % (2 * amp as u64)) as i32 - amp
}

pub const MAX_PLY: usize = 64;
pub const MAX_QSEARCH_DEPTH: usize = 16;
/// Qsearch ply from which a non-recapture must win material (SEE > 0) to be searched.
const QS_EVEN_TRADE_PLY: usize = 4;

/// Set by the engine's time manager to the most of the clock one move may use; read
/// once per search into `SearcherHot::clock_cap_ms`. `u64::MAX` = no clock.
static CLOCK_CAP_MS: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(u64::MAX);

/// Publish the clock cap for the next search (`u64::MAX` when it is not clock-driven).
pub fn set_clock_cap_ms(ms: u64) {
    CLOCK_CAP_MS.store(ms, std::sync::atomic::Ordering::Relaxed);
}

pub const INFINITY: i32 = 1_000_000;

/// Far quiet slider pruning: distance at which a quiet slider move counts as
/// "far", the history score below which it is dropped, and the depth ceiling.
const FAR_SLIDER_PRUNE_DIST: i64 = 4;
const FAR_SLIDER_PRUNE_HIST: i32 = 0;
const FAR_SLIDER_PRUNE_MAX_DEPTH: usize = 6;
/// Bounded-board cutoff, matching the threshold used by eval/mop-up.
const FAR_SLIDER_PRUNE_MAX_WORLD: i64 = 200;
/// LMP is tuned for open-plane branching; scale the count down when bounded.
const LMP_BOUNDED_WORLD: i64 = 200;
const LMP_BOUNDED_NUM: usize = 1;
const LMP_BOUNDED_DEN: usize = 4;
pub const MATE_VALUE: i32 = 900_000;
pub const MATE_SCORE: i32 = 800_000;
pub const THINK_TIME_MS: u128 = 3000; // 3 seconds per move (default, may be overridden by caller)

#[inline(always)]
pub const fn mate_in(ply: usize) -> i32 {
    MATE_VALUE - ply as i32
}

#[inline(always)]
pub const fn mated_in(ply: usize) -> i32 {
    -MATE_VALUE + ply as i32
}

#[inline(always)]
fn opponent_win_condition_for_side(game: &GameState, color: PlayerColor) -> WinCondition {
    match color {
        PlayerColor::White => game.game_rules.black_win_condition,
        PlayerColor::Black => game.game_rules.white_win_condition,
        PlayerColor::Neutral => WinCondition::Checkmate,
    }
}

/// Whether capturing one of `victim`'s royals ends the game: always under RoyalCapture,
/// and under AllRoyalsCaptured once only one is left.
#[inline(always)]
fn royal_capture_decides(game: &GameState, victim: PlayerColor) -> bool {
    match opponent_win_condition_for_side(game, victim) {
        WinCondition::RoyalCapture => true,
        WinCondition::AllRoyalsCaptured => match victim {
            PlayerColor::White => game.white_royals.len() == 1,
            PlayerColor::Black => game.black_royals.len() == 1,
            PlayerColor::Neutral => false,
        },
        _ => false,
    }
}

#[inline(always)]
pub const fn is_win(value: i32) -> bool {
    value > MATE_SCORE
}

#[inline(always)]
pub const fn is_loss(value: i32) -> bool {
    value < -MATE_SCORE
}

use std::sync::OnceLock;
use std::sync::atomic::{AtomicBool, AtomicUsize};

/// Global stop flag for all search threads.
/// Also written externally (via [`crate::stop_flag_ptr`]) to abort an analysis mid-search
/// when the wasm memory is shared, so `check_time` polls it every node batch.
pub(crate) static GLOBAL_STOP: AtomicBool = AtomicBool::new(false);

/// Node budget of each search thread (`u64::MAX` = none). Only searches with no time limit
/// honor it, except in data_gen builds, where every search does.
static NODE_LIMIT: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(u64::MAX);

/// Sets [`NODE_LIMIT`]; 0 means none. It persists until set again.
pub fn set_node_limit(nodes: u64) {
    let limit = if nodes == 0 { u64::MAX } else { nodes };
    NODE_LIMIT.store(limit, std::sync::atomic::Ordering::Relaxed);
}

/// Per-thread node counter for aggregated NPS. Each slot is cache-line aligned so
/// threads publishing their own counts never bounce a shared line.
#[cfg(feature = "multithreading")]
#[repr(align(64))]
pub(crate) struct NodeSlot(std::sync::atomic::AtomicU64);

/// No thread cap exists (the page sizes the pool to the core count), so this only has
/// to exceed any real core count; past it, threads share slots and NPS undercounts.
#[cfg(feature = "multithreading")]
pub(crate) const SEARCH_NODE_SLOTS: usize = 256;
#[cfg(feature = "multithreading")]
pub(crate) static SEARCH_THREAD_NODES: [NodeSlot; SEARCH_NODE_SLOTS] =
    [const { NodeSlot(std::sync::atomic::AtomicU64::new(0)) }; SEARCH_NODE_SLOTS];

/// Publishes `nodes` to thread `id`'s slot (wraps if id exceeds the slot count).
#[cfg(feature = "multithreading")]
#[inline(always)]
pub(crate) fn publish_thread_nodes(id: usize, nodes: u64) {
    SEARCH_THREAD_NODES[id & (SEARCH_NODE_SLOTS - 1)]
        .0
        .store(nodes, std::sync::atomic::Ordering::Relaxed);
}

/// Zeroes every thread's node slot; called at analysis start so retired helpers don't linger.
#[cfg(feature = "multithreading")]
pub(crate) fn reset_search_nodes() {
    for slot in SEARCH_THREAD_NODES.iter() {
        slot.0.store(0, std::sync::atomic::Ordering::Relaxed);
    }
}

/// Total nodes searched across all threads this search.
#[cfg(feature = "multithreading")]
pub(crate) fn aggregate_search_nodes() -> u64 {
    SEARCH_THREAD_NODES
        .iter()
        .map(|s| s.0.load(std::sync::atomic::Ordering::Relaxed))
        .sum()
}

/// Transposition table size in MB used when (re)creating searchers and the shared TT.
pub(crate) static TT_SIZE_MB: AtomicUsize = AtomicUsize::new(16);

/// Helper threads route every probe and store to the shared table, so their own
/// table is pure waste: 16 wasm threads held 1 GB of it at the 64 MB wasm cap.
#[inline]
fn local_tt_size_mb() -> usize {
    #[cfg(feature = "multithreading")]
    if USE_SHARED_TT.load(std::sync::atomic::Ordering::Relaxed) {
        return 1;
    }
    TT_SIZE_MB.load(std::sync::atomic::Ordering::Relaxed)
}

/// Sets the TT size for future searcher/shared-TT creations, and resizes the
/// current thread's persistent searcher's local TT immediately if one exists.
/// An already-initialized shared TT cannot be resized; respawn the worker for that.
pub fn set_tt_size_mb(mb: usize) {
    // wasm is capped to 64 inside LocalTranspositionTable::new, so this ceiling
    // only bounds native builds, where a GUI may legitimately ask for more.
    TT_SIZE_MB.store(mb.clamp(1, 4096), std::sync::atomic::Ordering::Relaxed);
    GLOBAL_SEARCHER.with(|cell| {
        if let Some(searcher) = cell.borrow_mut().as_mut() {
            searcher.tt = LocalTranspositionTable::new(local_tt_size_mb());
        }
    });
}

#[inline(always)]
pub const fn is_decisive(value: i32) -> bool {
    value.abs() > MATE_SCORE
}

pub const VALUE_DRAW: i32 = 0;
#[inline(always)]
pub fn value_draw(nodes: u64) -> i32 {
    // VALUE_DRAW is 0, so this gives -1 or +1
    -1 + ((nodes & 0x2) as i32)
}

/// Draw aversion. Scores are side-to-move relative and the root side moves at
/// even ply, so the sign flips with parity to make a draw cost us either way.
const CONTEMPT: i32 = 15;
/// Node-count mask between slider-cache clears (every 16k nodes).
const SLIDER_CACHE_CLEAR_MASK: u64 = 0x3FFF;
#[inline(always)]
fn draw_contempt(contempt: i32, ply: usize) -> i32 {
    if ply.is_multiple_of(2) {
        -contempt
    } else {
        contempt
    }
}

// Correction History constants (adapted for Infinite Chess)
// Size of correction history tables (power of 2 for fast masking)
pub const CORRHIST_SIZE: usize = 16384; // 16K entries per color (for piece/material hashes)
pub const CORRHIST_MASK: u64 = (CORRHIST_SIZE - 1) as u64;
// Last move correction uses smaller table indexed by move from-to hash
pub const LASTMOVE_CORRHIST_SIZE: usize = 4096; // 4K entries
pub const LASTMOVE_CORRHIST_MASK: usize = LASTMOVE_CORRHIST_SIZE - 1;
pub const CORRHIST_GRAIN: i32 = 256; // Scaling factor for correction values
pub const CORRHIST_LIMIT: i32 = 1024 * 32; // Max absolute correction value
pub const CORRHIST_WEIGHT_SCALE: i32 = 256; // Weight scaling for updates

// Low Ply History constants:
// Tracks which moves were successful at low plies (near root)
pub const LOW_PLY_HISTORY_SIZE: usize = 4; // Only track first 4 plies
pub const LOW_PLY_HISTORY_ENTRIES: usize = 4096; // Move hash entries per ply
pub const LOW_PLY_HISTORY_MASK: usize = LOW_PLY_HISTORY_ENTRIES - 1;

// Pawn History constants:
// Tracks successful moves under specific pawn structures.
pub const PAWN_HISTORY_SIZE: usize = 1024;
pub const PAWN_HISTORY_MASK: u64 = (PAWN_HISTORY_SIZE - 1) as u64;

/// [pawn_hash % SIZE][piece_type][to_hash] -> history score.
/// `[side of the reply][previous from bucket][previous to bucket]` -> (piece, to x, to y).
pub type CounterMoveTable = [[[(u8, i32, i32); 256]; 256]; 2];

pub type PawnHistTable = [[[i16; 256]; 32]; PAWN_HISTORY_SIZE];

/// Allocates a Box<T> with all-zero bytes without a memset (calloc: pages fault in on use).
fn zeroed_box<T>() -> Box<T> {
    unsafe {
        let layout = std::alloc::Layout::new::<T>();
        let ptr = std::alloc::alloc_zeroed(layout) as *mut T;
        if ptr.is_null() {
            std::alloc::handle_alloc_error(layout);
        }
        Box::from_raw(ptr)
    }
}

/// One pawn-history table shared by every search thread. Concurrent i16 gravity
/// updates race benignly, like the shared TT.
#[cfg(feature = "multithreading")]
mod shared_hist {
    pub struct Shared<T>(pub std::cell::UnsafeCell<T>);
    unsafe impl<T> Sync for Shared<T> {}

    static PAWN: std::sync::OnceLock<Box<Shared<super::PawnHistTable>>> =
        std::sync::OnceLock::new();

    pub fn pawn_table() -> *mut super::PawnHistTable {
        PAWN.get_or_init(super::zeroed_box).0.get()
    }
}

/// Node type for alpha-beta search, letting expected cut-nodes prune harder.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum NodeType {
    /// Principal Variation node - full window search, no aggressive pruning
    PV,
    /// Cut node - expected to fail high (opponent will have a refutation)
    Cut,
    /// All node - expected to fail low (we'll search all moves)
    All,
}

pub mod params;
pub mod tt_defs;
pub use tt_defs::{TTFlag, TTProbeParams, TTProbeResult, TTStoreParams};

mod tt;
pub use tt::LocalTranspositionTable;

#[cfg(feature = "multithreading")]
mod shared_tt;
#[cfg(feature = "multithreading")]
use shared_tt::SharedTranspositionTable;

mod ordering;
use ordering::{hash_coord_16, hash_move_dest, hash_move_from, sort_captures, sort_moves_root};

pub mod movegen;
use movegen::{Discoverers, StagedMoveGen};

mod see;
pub(crate) use see::see_ge;

pub mod zobrist;
pub use zobrist::{
    SIDE_KEY, castling_rights_key, castling_rights_key_from_bitfield, en_passant_key, material_key,
    pawn_key, pawn_special_right_key, piece_key,
};

mod report;
mod skill;
pub use report::{report_cp, win_half_eval};
pub(crate) use skill::get_best_move_limited;
pub use skill::{MAX_PV_COUNT, MAX_SITE_SKILL, WIN_CHANCE_K, score_to_win_chance_permille};
use skill::{deep_tactic_reference_depth, is_far_move, is_unfamiliar_move};

// TT Probe/Store (Dispatch wrapper)

#[cfg(feature = "multithreading")]
static SHARED_TT: OnceLock<SharedTranspositionTable> = OnceLock::new();

/// Ensures the shared TT exists (sized by [`TT_SIZE_MB`] on first init).
/// Required before any multithreaded search that sets [`USE_SHARED_TT`].
#[cfg(feature = "multithreading")]
pub(crate) fn init_shared_tt() {
    SHARED_TT.get_or_init(|| {
        SharedTranspositionTable::new(TT_SIZE_MB.load(std::sync::atomic::Ordering::Relaxed))
    });
}

/// Precomputed LMR table to avoid ln() calls at runtime.
/// Indexed by [depth][moves_searched].
static LMR_TABLE: OnceLock<[[i32; 256]; MAX_PLY]> = OnceLock::new();

/// Low-ply history key: destination and piece. The first plies revisit nearly the same
/// positions, so the generalising aliasing deeper tables want only costs precision here.
#[inline(always)]
pub(crate) fn low_ply_key(m: &Move) -> usize {
    (hash_move_dest(m) | ((m.piece.piece_type() as usize & 15) << 8)) & LOW_PLY_HISTORY_MASK
}

/// Side index for the quiet-history tables. PlayerColor is Neutral=0/White=1/Black=2
/// and a mover is never Neutral, so this maps White->0 and Black->1.
#[inline(always)]
fn hist_color(color: crate::board::PlayerColor) -> usize {
    (color as usize).saturating_sub(1)
}

#[inline]
fn get_lmr(depth: usize, moves: usize) -> i32 {
    let table = LMR_TABLE.get_or_init(|| {
        let mut table = [[0; 256]; MAX_PLY];
        let divisor = lmr_divisor() as f32;
        for (d, row) in table.iter_mut().enumerate() {
            for (m, entry) in row.iter_mut().enumerate() {
                if d == 0 || m == 0 {
                    *entry = 0;
                    continue;
                }

                let reduction = 1.0 + (m as f32).ln() * (d as f32).ln() / divisor;
                *entry = reduction as i32;
            }
        }
        table
    });

    // Fall back to calculation for values outside the table range
    if moves >= 256 {
        let divisor = lmr_divisor() as f32;
        let reduction = 1.0 + (moves as f32).ln() * (depth as f32).ln() / divisor;
        return reduction as i32;
    }

    // depth can exceed MAX_PLY-1 after post-cap `depth += 1` bumps (hindsight
    // extension, singularity); clamp to the last table row to avoid a panic.
    let depth = depth.min(MAX_PLY - 1);
    table[depth][moves]
}

/// Flag to enable shared TT usage.
/// Set to true when parallel search is active.
#[cfg(feature = "multithreading")]
pub(crate) static USE_SHARED_TT: AtomicBool = AtomicBool::new(false);

/// Shallowest node whose moves threads split between them.
#[cfg(feature = "multithreading")]
const SPLIT_MIN_DEPTH: usize = 4;

/// Work splitting between threads (after Kerrigan's simplified ABDADA). Late moves being
/// searched are marked here; a thread coming to one leaves it to the end of its list and
/// then takes the other's result instead of repeating its work.
#[cfg(feature = "multithreading")]
mod split {
    use std::sync::atomic::{AtomicU64, Ordering::Relaxed};
    const BITS: u32 = 15;
    static BUSY: [AtomicU64; 1 << BITS] = [const { AtomicU64::new(0) }; 1 << BITS];

    /// Whether this search shares its work with other threads.
    #[inline]
    pub fn on() -> bool {
        super::USE_SHARED_TT.load(Relaxed)
    }

    pub fn key(hash: u64, m: &super::Move, depth: usize) -> u64 {
        const K: u64 = 0x9E37_79B9_7F4A_7C15;
        let mut h = hash ^ depth as u64;
        for v in [m.from.x, m.from.y, m.to.x, m.to.y, m.promotion.map_or(0, |p| p as i64)] {
            h = (h.rotate_left(23) ^ v as u64).wrapping_mul(K);
        }
        h | 1
    }

    #[inline]
    fn slot(key: u64) -> &'static AtomicU64 {
        &BUSY[(key >> (64 - BITS)) as usize]
    }

    pub fn is_busy(key: u64) -> bool {
        slot(key).load(Relaxed) == key
    }

    pub fn start(key: u64) {
        slot(key).store(key, Relaxed);
    }

    const RESULT_BITS: u32 = 17;
    /// Moves that failed low: key xor data, and data = score, thread and search counter.
    static RESULTS: [[AtomicU64; 2]; 1 << RESULT_BITS] =
        [const { [const { AtomicU64::new(0) }; 2] }; 1 << RESULT_BITS];
    static SEARCH: AtomicU64 = AtomicU64::new(0);

    /// Forgets the results of earlier searches.
    pub fn new_search() {
        SEARCH.fetch_add(1, Relaxed);
    }

    fn tag(thread: usize) -> u64 {
        (SEARCH.load(Relaxed) << 16 | thread as u64 & 0xFFFF) << 32
    }

    /// Ends the search of a move by `thread`, which scored `score` against `alpha`.
    pub fn finish(key: u64, thread: usize, score: i32, alpha: i32, stopped: bool) {
        if is_busy(key) {
            slot(key).store(0, Relaxed);
        }
        if !stopped && score <= alpha && !super::is_decisive(score) {
            let data = tag(thread) | score as u32 as u64;
            let e = &RESULTS[(key >> (64 - RESULT_BITS)) as usize];
            e[0].store(key ^ data, Relaxed);
            e[1].store(data, Relaxed);
        }
    }

    /// The score a move failed low with in another thread, if that is at most `alpha`.
    /// The TT cannot stand in: internal reductions store a child shallower than asked for.
    pub fn failed_low(key: u64, thread: usize, alpha: i32) -> Option<i32> {
        let e = &RESULTS[(key >> (64 - RESULT_BITS)) as usize];
        let data = e[1].load(Relaxed);
        let (score, tag, own) = (data as u32 as i32, data >> 32, tag(thread) >> 32);
        (e[0].load(Relaxed) ^ data == key && tag >> 16 == own >> 16 && tag != own && score <= alpha)
            .then_some(score)
    }
}

/// Routes a single-threaded search through the shared table, so the wasm harness
/// can time the per-thread cost of the build the site runs with helper threads.
#[cfg(all(feature = "multithreading", feature = "bench_positions"))]
pub fn bench_use_shared_tt(on: bool) {
    if on {
        init_shared_tt();
    }
    USE_SHARED_TT.store(on, std::sync::atomic::Ordering::Relaxed);
}

/// Helper struct to satisfy closure syntax in get_or_init
pub struct TranspositionTable;
impl TranspositionTable {
    pub fn new(_: usize) -> Self {
        Self
    }
}

/// Enum to hold reference to the active TT implementation
pub enum TranspositionTableRef<'a> {
    #[cfg(feature = "multithreading")]
    Shared(&'a SharedTranspositionTable),
    #[cfg(not(feature = "multithreading"))]
    #[allow(dead_code)]
    _Phantom(std::marker::PhantomData<&'a ()>),
}

impl<'a> TranspositionTableRef<'a> {
    #[inline]
    pub fn probe(&self, _params: &TTProbeParams) -> Option<TTProbeResult> {
        match self {
            #[cfg(feature = "multithreading")]
            Self::Shared(tt) => tt.probe(_params),
            #[allow(unreachable_patterns)]
            _ => None,
        }
    }

    #[inline]
    pub fn probe_move(&self, _hash: u64) -> Option<Move> {
        match self {
            #[cfg(feature = "multithreading")]
            Self::Shared(tt) => tt.probe_move(_hash),
            #[allow(unreachable_patterns)]
            _ => None,
        }
    }

    #[inline]
    pub fn penalize(&self, _hash: u64, _penalty: u8) {
        match self {
            #[cfg(feature = "multithreading")]
            Self::Shared(tt) => tt.penalize(_hash, _penalty),
            #[allow(unreachable_patterns)]
            _ => {}
        }
    }

    #[inline]
    pub fn store(&self, _params: &TTStoreParams) {
        match self {
            #[cfg(feature = "multithreading")]
            Self::Shared(tt) => tt.store(_params),
            #[allow(unreachable_patterns)]
            _ => {}
        }
    }

    #[inline]
    pub fn capacity(&self) -> usize {
        match self {
            #[cfg(feature = "multithreading")]
            Self::Shared(tt) => tt.capacity(),
            #[allow(unreachable_patterns)]
            _ => 0,
        }
    }

    #[inline]
    pub fn used_entries(&self) -> usize {
        match self {
            #[cfg(feature = "multithreading")]
            Self::Shared(tt) => tt.used_entries(),
            #[allow(unreachable_patterns)]
            _ => 0,
        }
    }

    #[inline]
    pub fn fill_permille(&self) -> u32 {
        match self {
            #[cfg(feature = "multithreading")]
            Self::Shared(tt) => tt.fill_permille(),
            #[allow(unreachable_patterns)]
            _ => 0,
        }
    }

    #[inline]
    #[cfg(all(target_arch = "x86_64", not(target_arch = "wasm32")))]
    pub fn prefetch_entry(&self, _hash: u64) {
        match self {
            #[cfg(feature = "multithreading")]
            Self::Shared(tt) => tt.prefetch_entry(_hash),
            #[allow(unreachable_patterns)]
            _ => {}
        }
    }

    #[inline]
    pub fn increment_age(&self) {
        match self {
            #[cfg(feature = "multithreading")]
            Self::Shared(tt) => tt.increment_age(),
            #[allow(unreachable_patterns)]
            _ => {}
        }
    }

    #[inline]
    pub fn clear(&self) {
        match self {
            #[cfg(feature = "multithreading")]
            Self::Shared(tt) => tt.clear(),
            #[allow(unreachable_patterns)]
            _ => {}
        }
    }
}

/// Probe the TT. Dispatch based on thread configuration.
#[inline(always)]
pub fn probe_tt_with_shared(searcher: &Searcher, ctx: &ProbeContext) -> Option<TTProbeResult> {
    #[cfg(feature = "multithreading")]
    if USE_SHARED_TT.load(std::sync::atomic::Ordering::Relaxed)
        && let Some(tt) = SHARED_TT.get()
    {
        return tt.probe(&crate::search::tt_defs::TTProbeParams {
            hash: ctx.hash,
            alpha: ctx.alpha,
            beta: ctx.beta,
            depth: ctx.depth,
            ply: ctx.ply,
            rule50_count: ctx.rule50_count,
            rule_limit: ctx.rule_limit,
        });
    }
    searcher.tt.probe(&crate::search::tt_defs::TTProbeParams {
        hash: ctx.hash,
        alpha: ctx.alpha,
        beta: ctx.beta,
        depth: ctx.depth,
        ply: ctx.ply,
        rule50_count: ctx.rule50_count,
        rule_limit: ctx.rule_limit,
    })
}

/// Penalize a TT entry. Dispatch based on thread configuration.
#[inline(always)]
pub fn penalize_tt_with_shared(searcher: &Searcher, hash: u64, penalty: u8) {
    #[cfg(feature = "multithreading")]
    if USE_SHARED_TT.load(std::sync::atomic::Ordering::Relaxed)
        && let Some(tt) = SHARED_TT.get()
    {
        tt.penalize(hash, penalty);
        return;
    }
    searcher.tt.penalize(hash, penalty);
}

/// Store to the TT. Dispatch based on thread configuration.
#[inline(always)]
pub fn store_tt_with_shared(searcher: &mut Searcher, ctx: &StoreContext) {
    #[cfg(feature = "multithreading")]
    if USE_SHARED_TT.load(std::sync::atomic::Ordering::Relaxed)
        && let Some(tt) = SHARED_TT.get()
    {
        tt.store(&crate::search::tt_defs::TTStoreParams {
            hash: ctx.hash,
            depth: ctx.depth,
            flag: ctx.flag,
            score: ctx.score,
            static_eval: ctx.static_eval,
            is_pv: ctx.is_pv,
            best_move: ctx.best_move,
            ply: ctx.ply,
        });
        return;
    }
    searcher.tt.store(&crate::search::tt_defs::TTStoreParams {
        hash: ctx.hash,
        depth: ctx.depth,
        flag: ctx.flag,
        score: ctx.score,
        static_eval: ctx.static_eval,
        is_pv: ctx.is_pv,
        best_move: ctx.best_move,
        ply: ctx.ply,
    });
}

/// Timer abstraction to handle platform differences
#[derive(Clone)]
pub struct Timer {
    #[cfg(all(target_arch = "wasm32", not(target_os = "wasi")))]
    start: f64,
    #[cfg(any(not(target_arch = "wasm32"), target_os = "wasi"))]
    start: Instant,
}

/// Hot data struct - grouped together for cache efficiency.
/// These fields are accessed every node or very frequently during search.
pub struct SearcherHot {
    pub nodes: u64,
    pub qnodes: u64,
    pub timer: Timer,
    pub time_limit_ms: u128,
    pub stopped: bool,
    pub seldepth: usize,
    /// Depth of the current root iteration, for capping stacked extensions.
    pub root_depth: usize,
    /// Tracks the minimum depth that must be completed before time stops are allowed.
    /// Set to 1 at search start, cleared to 0 after depth 1 completes.
    pub min_depth_required: usize,
    /// Most of the clock this move may burn before flagging (`CLOCK_CAP_MS` at search
    /// start); `u128::MAX` when the search is not clock-driven.
    pub clock_cap_ms: u128,
    /// Optimum time to use for this search (soft limit)
    pub optimum_time_ms: u128,
    /// Maximum time to use for this search (hard limit)
    pub maximum_time_ms: u128,
    /// Total best move changes (instability) persisted across iterations
    pub tot_best_move_changes: f64,
    /// Best move changes in the current iteration
    pub best_move_changes: f64,
    /// Nodes spent on the current best move (first root move) in the current iteration
    pub best_move_nodes: u64,
    /// Running average score smoothed across iterations
    pub best_previous_average_score: i32,
    /// The previous search's root score, which seeds the falling-eval reference.
    pub last_root_score: i32,
    /// Root is deep enough and the score decisive enough that mate hunting is on:
    /// static shortcuts stop being trustworthy.
    /// Score of the root move searched first, re-read as the best once a root pass ends:
    /// Stockfish's rootMoves[0].score, which its seekMate tests live.
    pub root_score: i32,
    /// seekMate threshold for the current root depth.
    pub seek_mate_min: i32,
    /// Running scores for falling eval (circular buffer of last 4 iterations)
    pub iter_values: [i32; 4],
    /// Index into iter_values circular buffer
    pub iter_idx: usize,
    /// Previous time reduction factor (for smoothing across iterations)
    pub prev_time_reduction: f64,
    /// Depth at which best move was last changed
    pub last_best_move_depth: usize,
    /// Whether this is a "soft" time limit (suggested time, can exceed up to max)
    /// vs a hard limit (must stop at maximum time). For untimed games with a
    /// suggested per-move limit, this allows the engine to use more time when beneficial.
    pub is_soft_limit: bool,
    /// Calculated total time budget for this move, including dynamic factors.
    /// Used by check_time for mid-depth stops.
    pub total_time_ms: f64,
    /// Time (ms) when the current iterative deepening depth started.
    pub iter_start_ms: f64,
}

impl Default for Timer {
    fn default() -> Self {
        Self::new()
    }
}

impl Timer {
    pub fn new() -> Self {
        #[cfg(all(target_arch = "wasm32", not(target_os = "wasi")))]
        let start = now_ms();
        #[cfg(any(not(target_arch = "wasm32"), target_os = "wasi"))]
        let start = Instant::now();
        Timer { start }
    }

    pub fn reset(&mut self) {
        #[cfg(all(target_arch = "wasm32", not(target_os = "wasi")))]
        {
            self.start = now_ms();
        }
        #[cfg(any(not(target_arch = "wasm32"), target_os = "wasi"))]
        {
            self.start = Instant::now();
        }
    }

    pub fn elapsed_ms(&self) -> u128 {
        #[cfg(all(target_arch = "wasm32", not(target_os = "wasi")))]
        {
            (now_ms() - self.start) as u128
        }
        #[cfg(any(not(target_arch = "wasm32"), target_os = "wasi"))]
        {
            self.start.elapsed().as_millis()
        }
    }
}

impl SearcherHot {
    /// Stockfish's seekMate: the root is won or lost by enough that pruning which hides
    /// long mating lines is eased.
    #[inline(always)]
    pub fn seek_mate(&self) -> bool {
        self.root_score != -INFINITY && self.root_score.abs() >= self.seek_mate_min
    }

    /// Calculate optimum and maximum time. A soft limit cannot flag, so optimum sits
    /// near the full budget; a hard limit stays conservative and leaves headroom for
    /// the dynamic factors, which multiply optimum and are capped at maximum.
    pub fn set_time_limits(&mut self, opt_ms: u128, max_ms: u128, is_soft: bool) {
        let cap = CLOCK_CAP_MS.load(std::sync::atomic::Ordering::Relaxed);
        self.clock_cap_ms = if cap == u64::MAX {
            u128::MAX
        } else {
            cap as u128
        };
        self.optimum_time_ms = opt_ms;
        self.maximum_time_ms = max_ms;
        self.is_soft_limit = is_soft;
        self.time_limit_ms = max_ms; // Used by check_time()
    }
}

/// Lightweight statistics about the transposition table after a search.
#[derive(Clone, Debug)]
pub struct SearchStats {
    pub nodes: u64,
    pub tt_capacity: usize,
    pub tt_used: usize,
    pub tt_fill_permille: u32,
}

/// Where an analysis call left its root: a resume of the same position continues from it.
pub struct AnalysisResume {
    hash: u64,
    order: Vec<Move>,
    lines: Vec<PVLine>,
}

/// A single PV line with its score and depth.
#[derive(Clone, Debug)]
pub struct PVLine {
    pub mv: Move,
    pub score: i32,
    pub depth: usize,
    pub pv: Vec<Move>,
}

/// Result of a MultiPV search.
#[derive(Clone, Debug)]
pub struct MultiPVResult {
    pub lines: Vec<PVLine>,
    pub stats: SearchStats,
    /// Whether depth 2's best move differs from the final completed depth's best move.
    pub shallow_best_changed: bool,
    /// Root moves ordered by the completed depth-2 search. Humans usually choose
    /// from a small set of moves that look sensible before calculating deeply.
    pub shallow_order: Vec<Move>,
    /// Each root move's score at the halfway-to-max_depth reference point, for
    /// the skill picker's deep-tactic detector (scales with the search's own depth).
    pub deep_ref_scores: Vec<(Move, i32)>,
}

/// Snapshot of the search state after a completed iterative-deepening depth,
/// streamed to the analysis UI via the depth callback.
pub struct DepthInfo<'a> {
    pub depth: usize,
    pub seldepth: usize,
    pub nodes: u64,
    pub qnodes: u64,
    pub nps: u128,
    pub time_ms: u128,
    pub hashfull: u32,
    pub lines: &'a [PVLine],
}

/// Callback invoked after each completed iterative-deepening depth.
pub type DepthCallback<'a> = &'a mut dyn FnMut(&DepthInfo);

/// One thread's search result, weighted for Lazy SMP voting by
/// `(score - minScore + 14) * completedDepth` so deeper, better searches count more.
#[cfg(feature = "multithreading")]
#[derive(Clone, Debug)]
pub struct ThreadResult {
    /// Best move found by this thread
    pub best_move: Move,
    /// Score of the best move (from side-to-move perspective)
    pub score: i32,
    /// Highest completed depth
    pub completed_depth: usize,
    /// Length of the PV (longer PVs are more trustworthy)
    pub pv_length: usize,
    /// Total nodes searched
    pub nodes: u64,
    /// Thread index (for debugging)
    pub thread_id: usize,
}

/// Picks the winning thread's result by weighted voting: each move accrues
/// `(score - minScore + 14) * completedDepth`. Decisive scores win outright and a
/// proven loss is never switched to.
#[cfg(feature = "multithreading")]
fn select_best_thread(all_results: &[ThreadResult]) -> usize {
    // A thread stopped inside its first iteration has no score of its own (its move is
    // a fallback), so it must not vote; as the minimum it would also swamp the scores.
    let finished = |r: &ThreadResult| r.score != -INFINITY && r.completed_depth > 0;
    let min_score = all_results
        .iter()
        .filter(|r| finished(r))
        .map(|r| r.score)
        .min()
        .unwrap_or(0);

    let move_key = |m: &Move| {
        (
            m.from.x,
            m.from.y,
            m.to.x,
            m.to.y,
            m.promotion.map_or(0u8, |pt| pt as u8),
        )
    };

    let mut votes: rustc_hash::FxHashMap<(i64, i64, i64, i64, u8), i64> =
        rustc_hash::FxHashMap::default();
    for r in all_results.iter().filter(|r| finished(r)) {
        let vote_value = (r.score - min_score + 14) as i64 * r.completed_depth as i64;
        *votes.entry(move_key(&r.best_move)).or_insert(0) += vote_value;
    }

    let thread_voting_value =
        |r: &ThreadResult| -> i64 { (r.score - min_score + 14) as i64 * r.completed_depth as i64 };

    // With no finished thread at all, the main thread's fallback move stands.
    let mut best_idx = all_results
        .iter()
        .position(|r| r.thread_id == 0)
        .unwrap_or(0);
    for (i, r) in all_results.iter().enumerate() {
        let best = &all_results[best_idx];
        if !finished(r) {
            continue;
        }
        if !finished(best) {
            best_idx = i;
            continue;
        }

        let best_vote = votes.get(&move_key(&best.best_move)).copied().unwrap_or(0);
        let new_vote = votes.get(&move_key(&r.best_move)).copied().unwrap_or(0);

        let best_in_proven_win = is_win(best.score);
        let new_in_proven_win = is_win(r.score);
        let best_in_proven_loss = best.score != -INFINITY && is_loss(best.score);

        // Prefer threads with a non-truncated PV on exact vote ties.
        let better_voting_with_pv = thread_voting_value(r) * (if r.pv_length > 2 { 1 } else { 0 })
            > thread_voting_value(best) * (if best.pv_length > 2 { 1 } else { 0 });

        if best_in_proven_win || best_in_proven_loss {
            if r.score > best.score {
                best_idx = i;
            }
        } else if new_in_proven_win
            || (!is_loss(r.score)
                && (new_vote > best_vote || (new_vote == best_vote && better_voting_with_pv)))
        {
            best_idx = i;
        }
    }

    best_idx
}

thread_local! {
    pub(crate) static GLOBAL_SEARCHER: RefCell<Option<Searcher>> = const { RefCell::new(None) };
}

fn build_search_stats(searcher: &Searcher) -> SearchStats {
    #[cfg(feature = "multithreading")]
    let (cap, used, fill): (usize, usize, u32) = if let Some(tt) = SHARED_TT.get() {
        (tt.capacity(), tt.used_entries(), tt.fill_permille())
    } else {
        (
            searcher.tt.capacity(),
            searcher.tt.used_entries(),
            searcher.tt.fill_permille(),
        )
    };

    #[cfg(not(feature = "multithreading"))]
    let (cap, used, fill): (usize, usize, u32) = (
        searcher.tt.capacity(),
        searcher.tt.used_entries(),
        searcher.tt.fill_permille(),
    );

    SearchStats {
        nodes: searcher.hot.nodes,
        tt_capacity: cap,
        tt_used: used,
        tt_fill_permille: fill,
    }
}

/// Return current TT statistics from the persistent global searcher, if any.
/// When no global searcher exists yet, initializes one with default size to report capacity.
pub fn get_current_tt_stats() -> SearchStats {
    // Read only: creating the searcher here would allocate a full local TT before a
    // multithreaded search switches to the shared one, and keep it unused.
    GLOBAL_SEARCHER.with(|cell| {
        cell.borrow().as_ref().map_or(
            SearchStats {
                nodes: 0,
                tt_capacity: 0,
                tt_used: 0,
                tt_fill_permille: 0,
            },
            build_search_stats,
        )
    })
}

/// Return the completed depth from the last search, or 0 if no search has run yet.
pub fn get_completed_depth() -> usize {
    GLOBAL_SEARCHER.with(|cell| cell.borrow().as_ref().map_or(0, |s| s.completed_depth))
}

/// Bumped by every reset. Each pool thread keeps its own searcher, which a reset on the
/// calling thread cannot reach, so a helper drops a searcher from an older generation.
static RESET_GEN: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);

/// A pool thread's searcher, rebuilt if a reset happened since it was made.
fn current_searcher(opt: &mut Option<Searcher>, time_limit_ms: u128) -> &mut Searcher {
    let generation = RESET_GEN.load(std::sync::atomic::Ordering::Relaxed);
    if opt.as_ref().is_some_and(|s| s.reset_gen != generation) {
        *opt = None;
    }
    opt.get_or_insert_with(|| Searcher::new(time_limit_ms))
}

/// Reset the global search state.
/// Call this when starting a brand new game so old entries don't carry over.
pub fn reset_search_state() {
    RESET_GEN.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
    GLOBAL_SEARCHER.with(|cell| {
        *cell.borrow_mut() = None;
    });

    // Clear pawn structure cache for new game
    crate::evaluation::base::clear_pawn_cache();

    crate::evaluation::insufficient_material::clear_material_cache();

    // Clear transposition table
    #[cfg(feature = "multithreading")]
    if let Some(tt) = SHARED_TT.get() {
        tt.clear()
    }

    // Pawn history is process-global, so without this a new game keeps ordering
    // bias from unrelated positions while every other table starts empty.
    #[cfg(feature = "multithreading")]
    unsafe {
        std::ptr::write_bytes(shared_hist::pawn_table(), 0, 1);
    }
}

/// Search state that persists across the search
pub struct Searcher {
    /// Hot data - grouped for cache efficiency
    pub hot: SearcherHot,

    // Triangular PV table: flat array indexed by pv_table[ply * MAX_PLY + offset]
    // Using Box to avoid stack overflow with 64*64 = 4096 Move entries
    /// The PV of the last completed iteration, and whether this node is still
    /// walking it. Nodes on it are exempt from in-move pruning at PV nodes.
    pub prev_iteration_pv: Vec<Move>,
    /// The last analysis call's root, for a resume of the same position.
    pub analysis_resume: Option<AnalysisResume>,
    /// Exact move played at ply 0. The root keeps only hashed coords in
    /// prev_move_stack, and move_history is written by the interior loop.
    pub root_played: Option<Move>,
    pub follow_pv: Vec<bool>,
    pub pv_table: Box<[Option<Move>; MAX_PLY * MAX_PLY]>,
    pub pv_length: [usize; MAX_PLY],

    // Killer moves (2 per ply)
    pub killers: Vec<[Option<Move>; 2]>,

    // History heuristic [piece_type][to_square_hash]
    pub history: Box<[[[i32; 256]; 32]; 2]>,

    // Capture history [moving_piece_type][captured_piece_type], ordering captures
    // beyond pure MVV-LVA.
    pub capture_history: Box<[[i32; 32]; 32]>,

    // Countermove heuristic [prev_from_hash][prev_to_hash] -> (piece_type, to_x, to_y)
    // Stores the move that refuted the previous move (for quiet beta cutoffs).
    /// `[side of the reply][previous from bucket][previous to bucket]`.
    pub countermoves: Box<CounterMoveTable>,

    // Previous move info for countermove heuristic (from_hash, to_hash)
    pub prev_move_stack: Vec<(usize, usize)>,

    // Static eval stack for "improving" heuristic
    // Stores eval at each ply to detect if position is improving
    pub eval_stack: Vec<i32>,

    // Best move from previous iteration
    pub best_move_root: Option<Move>,
    /// A mate kept over a later depth's result, searched first at the next depth.
    pub root_front: Option<Move>,

    // Previous iteration score for aspiration windows
    pub prev_score: i32,

    // Search noise parameters, used to decorrelate paired SPRT games.
    pub noise_amp: i32,
    pub seed: u64,
    pub rng: Prng,

    // Depth fully completed in the current search
    pub completed_depth: usize,
    /// Evaluator family the cached scores and histories were produced under.
    pub last_eval_kind: Option<crate::evaluation::eval_kind::EvalKind>,
    /// Skill levels scale the eval and reduce far moves, so their cached scores must
    /// not reach a search at another style or reduction (and vice versa).
    pub last_eval_style: Option<(
        crate::evaluation::EvalStyle,
        i32,
        Option<usize>,
        i32,
        Option<[i64; 4]>,
    )>,
    /// Extra plies a strength level loses calculating a move longer than any on an
    /// 8x8 board, capture or not. Zero at full strength.
    pub skill_far_reduction: i32,
    /// Captures a strength level reads into an exchange before it stops and takes
    /// the position as it stands; `Some(0)` does not look at the reply at all.
    /// `None` at full strength.
    pub skill_qs_limit: Option<usize>,
    /// Percent of what a capture from across the board wins that a strength level
    /// registers inside its search. 100 at full strength.
    pub skill_far_sight: i32,
    /// The board an 8x8 player knows for this search (min x, max x, min y, max y): a
    /// move into or out of it counts as unfamiliar like a long one. `None` at full
    /// strength.
    pub skill_area: Option<[i64; 4]>,

    // Silent mode - no info output
    pub silent: bool,

    // Thread ID for Lazy SMP - helper threads (id > 0) skip first N moves
    // This distributes work across threads naturally
    pub thread_id: usize,

    /// The detached-helper epoch this searcher belongs to (0 = not a detached helper).
    /// check_time stops the search when the global epoch moves past it.
    pub helper_epoch: u64,
    /// The `RESET_GEN` this searcher was built under; an older one is from a past game.
    reset_gen: u64,

    // Per-ply reusable move buffers using Stack/Heap-allocated MoveList (SmallVec)
    /// Boxed so qsearch can take one out with an 8-byte move; swapping the
    /// 8 KB inline SmallVec cost four memcpys on half the nodes.
    pub move_buffers: Vec<Option<Box<MoveList>>>,

    // Move history stack for continuation history (move at each ply)
    pub move_history: Vec<Option<Move>>,

    // Moved piece history stack (piece type that moved at each ply)
    pub moved_piece_history: Vec<u8>,

    #[allow(clippy::type_complexity)]
    // Continuation history, keyed by ply offset (1, 2 and 4 plies ago) then capture,
    // check, previous piece and the from/to hashes. The gravity update self-bounds to
    // 16384, so i16 is lossless and the search's hottest table stays at 25MB.
    /// Indexed `[ply slot + 3 * side of the move being scored]`: as with main history,
    /// White's and Black's moves get separate tables.
    pub cont_history: Box<[[[[[[[i16; 16]; 16]; 16]; 32]; 2]; 2]; 6]>,

    // MultiPV: moves to exclude from root search (for finding 2nd, 3rd, etc. best moves)
    // Stored as (from_x, from_y, to_x, to_y) tuples for fast comparison without cloning
    pub excluded_moves: Vec<(i64, i64, i64, i64)>,

    /// Correction History: [color][nonpawn_hash % SIZE] -> correction value.
    /// One style for every position; nothing here keys on the variant.
    pub nonpawn_corrhist: Box<[[i32; CORRHIST_SIZE]; 2]>,

    /// Correction History: [color][minor_hash % SIZE] -> correction value
    /// Tracks eval error for specific minor piece positions (Knights+Bishops).
    pub minor_corrhist: Box<[[i32; CORRHIST_SIZE]; 2]>,

    pub material_corrhist: Box<[[i32; CORRHIST_SIZE]; 2]>,
    pub lastmove_corrhist: Box<[[i32; LASTMOVE_CORRHIST_SIZE]; 2]>,

    // Stacks to track node state for history updates
    pub in_check_history: Vec<bool>,
    pub capture_history_stack: Vec<bool>,
    /// Victim type of the capture made at each ply; read only where that ply's
    /// capture flag is set.
    pub captured_type_stack: Vec<u8>,
    pub tt_pv_stack: Vec<bool>,
    pub stat_score_stack: Vec<i32>,

    /// TT Move History: tracks reliability of TT moves.
    /// Positive values = TT moves tend to be best moves.
    /// Negative values = TT moves often fail.
    pub tt_move_history: i32,

    /// Per-ply reduction applied, so a child can adjust depth in hindsight.
    pub reduction_stack: Vec<i32>,
    /// 1-based index of the move searched at each ply, for early-move history rules.
    pub move_count_stack: Vec<u16>,

    /// Cutoffs per ply, raising LMR when the next ply fails high often.
    pub cutoff_cnt: Vec<u8>,

    /// Dynamic move rule limit (e.g. 100 for 50-move rule)
    pub move_rule_limit: i32,
    /// Draw aversion in centipawns. Zero for analysis, so review scores stay
    /// objective rather than inheriting play's preference for keeping games alive.
    pub contempt: i32,

    /// `[ply][move_hash] -> score` for the first 4 plies from the root, boosting the
    /// ordering of moves that worked near the root.
    pub low_ply_history: Box<[[i32; LOW_PLY_HISTORY_ENTRIES]; LOW_PLY_HISTORY_SIZE]>,

    /// Pawn History: [pawn_hash % SIZE][piece_type][to_hash]
    /// Tracks successful moves under specific pawn structure hashes.
    /// MT builds use the process-wide shared table instead (see `shared_hist`).
    #[cfg(not(feature = "multithreading"))]
    pub pawn_history: Box<PawnHistTable>,

    pub plies_from_null: Box<[u8; MAX_PLY]>,
    pub tt: LocalTranspositionTable,
}

impl Searcher {
    pub fn new(time_limit_ms: u128) -> Self {
        // Triangular PV table
        let pv_table = Box::new([None; MAX_PLY * MAX_PLY]);

        let mut killers = Vec::with_capacity(MAX_PLY);
        for _ in 0..MAX_PLY {
            killers.push([None, None]);
        }

        let mut move_buffers: Vec<Option<Box<MoveList>>> = Vec::with_capacity(MAX_PLY);
        for _ in 0..MAX_PLY {
            move_buffers.push(Some(Box::new(MoveList::new())));
        }

        Searcher {
            hot: SearcherHot {
                nodes: 0,
                qnodes: 0,
                timer: Timer::new(),
                time_limit_ms,
                stopped: false,
                seldepth: 0,
                root_depth: 0,
                min_depth_required: 1, // Must complete at least depth 1
                clock_cap_ms: u128::MAX,
                optimum_time_ms: 0,
                maximum_time_ms: 0,
                tot_best_move_changes: 0.0,
                best_move_changes: 0.0,
                best_move_nodes: 0,
                best_previous_average_score: 0,
                last_root_score: 0,
                root_score: -INFINITY,
                seek_mate_min: i32::MAX,
                iter_values: [0; 4],
                iter_idx: 0,
                prev_time_reduction: 1.0,
                last_best_move_depth: 0,
                is_soft_limit: false,
                total_time_ms: 0.0,
                iter_start_ms: 0.0,
            },
            prev_iteration_pv: Vec::with_capacity(MAX_PLY),
            analysis_resume: None,
            root_played: None,
            follow_pv: vec![false; MAX_PLY + 2],
            pv_table,
            pv_length: [0; MAX_PLY],
            killers,
            history: unsafe {
                Box::from_raw(Box::into_raw(vec![0i32; 2 * 32 * 256].into_boxed_slice())
                    as *mut [[[i32; 256]; 32]; 2])
            },
            capture_history: unsafe {
                Box::from_raw(
                    Box::into_raw(vec![0i32; 32 * 32].into_boxed_slice()) as *mut [[i32; 32]; 32]
                )
            },
            countermoves: unsafe {
                Box::from_raw(Box::into_raw(
                    vec![(0u8, 0i32, 0i32); 2 * 256 * 256].into_boxed_slice(),
                ) as *mut CounterMoveTable)
            },
            in_check_history: vec![false; MAX_PLY],
            capture_history_stack: vec![false; MAX_PLY],
            captured_type_stack: vec![u8::MAX; MAX_PLY],
            tt_pv_stack: vec![false; MAX_PLY],
            prev_move_stack: vec![(0, 0); MAX_PLY],
            eval_stack: vec![0; MAX_PLY],
            stat_score_stack: vec![0; MAX_PLY],
            best_move_root: None,
            prev_score: 0,
            noise_amp: 0,
            seed: 0,
            rng: Prng::new(0),
            completed_depth: 0,
            root_front: None,
            last_eval_kind: None,
            last_eval_style: None,
            skill_far_reduction: 0,
            skill_qs_limit: None,
            skill_far_sight: 100,
            skill_area: None,
            silent: false,
            thread_id: 0,
            helper_epoch: 0,
            reset_gen: RESET_GEN.load(std::sync::atomic::Ordering::Relaxed),
            move_buffers,
            move_history: vec![None; MAX_PLY],
            moved_piece_history: vec![0; MAX_PLY],
            cont_history: unsafe {
                Box::from_raw(Box::into_raw(
                    vec![0i16; 6 * 2 * 2 * 32 * 16 * 16 * 16].into_boxed_slice(),
                )
                    as *mut [[[[[[[i16; 16]; 16]; 16]; 32]; 2]; 2]; 6])
            },
            excluded_moves: Vec::new(),
            nonpawn_corrhist: unsafe {
                Box::from_raw(
                    Box::into_raw(vec![0i32; 2 * CORRHIST_SIZE].into_boxed_slice())
                        as *mut [[i32; CORRHIST_SIZE]; 2],
                )
            },
            minor_corrhist: unsafe {
                Box::from_raw(
                    Box::into_raw(vec![0i32; 2 * CORRHIST_SIZE].into_boxed_slice())
                        as *mut [[i32; CORRHIST_SIZE]; 2],
                )
            },
            material_corrhist: unsafe {
                Box::from_raw(
                    Box::into_raw(vec![0i32; 2 * CORRHIST_SIZE].into_boxed_slice())
                        as *mut [[i32; CORRHIST_SIZE]; 2],
                )
            },
            lastmove_corrhist: Box::new([[0; LASTMOVE_CORRHIST_SIZE]; 2]),
            tt_move_history: 0,
            reduction_stack: vec![0; MAX_PLY],
            move_count_stack: vec![0; MAX_PLY],
            cutoff_cnt: vec![0; MAX_PLY + 2], // +2 for (ply+2) access pattern
            move_rule_limit: 100,             // Default, will be updated from GameState
            contempt: CONTEMPT,
            low_ply_history: unsafe {
                Box::from_raw(Box::into_raw(
                    vec![0i32; LOW_PLY_HISTORY_ENTRIES * LOW_PLY_HISTORY_SIZE].into_boxed_slice(),
                )
                    as *mut [[i32; LOW_PLY_HISTORY_ENTRIES]; LOW_PLY_HISTORY_SIZE])
            },
            plies_from_null: unsafe {
                Box::from_raw(
                    Box::into_raw(vec![255u8; MAX_PLY].into_boxed_slice()) as *mut [u8; MAX_PLY]
                )
            },
            #[cfg(not(feature = "multithreading"))]
            pawn_history: zeroed_box(),
            tt: LocalTranspositionTable::new(local_tt_size_mb()),
        }
    }

    pub fn reset_for_iteration(&mut self) {
        self.hot.stopped = false;
        self.hot.seldepth = 0;

        // Reset PV lengths only - much faster than clearing entire array
        // The PV entries will be overwritten as needed during search
        self.pv_length = [0; MAX_PLY];
    }

    /// Detects shuffling sequences to prevent search explosions in closed positions.
    pub fn is_shuffling(&self, game: &GameState, m: &Move, ply: usize, is_capture: bool) -> bool {
        // Capture flag comes from the caller: both call sites run after make_move,
        // where probing the destination would always see the mover sitting there.
        if m.piece.piece_type() == PieceType::Pawn || is_capture || game.halfmove_clock < 10 {
            return false;
        }

        // 2. Depth/Ply guards
        let plies_from_null = self.plies_from_null[ply];
        if plies_from_null <= 6 || ply < 20 {
            return false;
        }

        // Geometric shuffle: this move A->B repeats the ply-4 move, with the ply-2
        // move undoing it.
        if let Some(ref m2) = self.move_history[ply - 2]
            && let Some(ref m4) = self.move_history[ply - 4]
        {
            return m.from == m2.to && m2.from == m4.to;
        }

        false
    }

    /// Start a new search: reset per-search state and increment TT age (or clear if requested).
    pub fn new_search(&mut self) {
        // Only the coordinating thread (thread_id 0) bumps the shared generation.
        #[cfg(feature = "multithreading")]
        if self.thread_id == 0
            && let Some(tt) = SHARED_TT.get()
        {
            tt.increment_age();
            split::new_search();
        }
        self.tt.increment_age();

        // Reset cumulative counters
        self.hot.nodes = 0;
        self.hot.qnodes = 0;
        self.hot.seldepth = 0;
        self.hot.stopped = false;

        // Reset search control
        self.hot.min_depth_required = 1;
        // A search stopped before its first root move completes must not hand back the
        // previous position's best move, which may be illegal here.
        self.pv_table[0] = None;
        self.pv_length[0] = 0;

        // Reset time management variables
        self.hot.tot_best_move_changes = 0.0;
        self.hot.best_move_changes = 0.0;
        self.hot.best_move_nodes = 0;
        self.hot.best_previous_average_score = self.hot.last_root_score;
        self.hot.root_score = -INFINITY;
        self.hot.iter_values.fill(self.hot.last_root_score);
        self.hot.iter_idx = 0;
        self.hot.prev_time_reduction = 1.0;
        self.hot.last_best_move_depth = 0;
        self.hot.total_time_ms = 0.0;
        self.hot.iter_start_ms = 0.0;

        // Reset iterative deepening state
        self.prev_score = 0;
        self.prev_iteration_pv.clear();
        self.completed_depth = 0;
        self.root_front = None;
        self.best_move_root = None;

        // Reset killers - they are position-dependent and should be fresh for a new search
        for k in self.killers.iter_mut() {
            k[0] = None;
            k[1] = None;
        }

        // Hits against the cleared TT carry no information.
        self.tt_move_history = 0;

        // Reset StatScore stack
        self.stat_score_stack.fill(0);

        // Age history between searches, or credit earned in the opening still
        // counts at full weight hundreds of plies later.
        for side in self.history.iter_mut() {
            for piece in side.iter_mut() {
                for v in piece.iter_mut() {
                    *v = *v * 729 / 1024;
                }
            }
        }

        // Capture history has the same staleness problem and is only 4 KB, so the
        // pass is free next to the 64 KB main table above.
        for victim in self.capture_history.iter_mut() {
            for v in victim.iter_mut() {
                *v = *v * 729 / 1024;
            }
        }

        // Fill lowPlyHistory with 97 at the start of iterative deepening
        // (not 0, to give a small positive bias to moves that haven't been seen)
        for row in self.low_ply_history.iter_mut() {
            row.fill(97);
        }
    }

    /// Cached scores are only meaningful under the evaluator that produced them,
    /// so a kind change between searches (a custom position, or a mid-game
    /// re-detection) resets the table and histories instead of reusing them.
    pub fn adopt_eval_kind(&mut self, kind: crate::evaluation::eval_kind::EvalKind) {
        let style = (
            crate::evaluation::base::eval_style(),
            self.skill_far_reduction,
            self.skill_qs_limit,
            self.skill_far_sight,
            self.skill_area,
        );
        if (self.last_eval_kind.is_some() && self.last_eval_kind != Some(kind))
            || (self.last_eval_style.is_some() && self.last_eval_style != Some(style))
        {
            self.clear();
        }
        self.last_eval_kind = Some(kind);
        self.last_eval_style = Some(style);
    }

    /// Clears TT and resets all history tables to neutral values.
    pub fn clear(&mut self) {
        self.hot.last_root_score = 0;
        // Shared tables belong to the main thread: a helper clearing them would wipe
        // entries the others are already searching with.
        #[cfg(feature = "multithreading")]
        if self.thread_id == 0
            && let Some(tt) = SHARED_TT.get()
        {
            tt.clear();
        }
        self.tt.clear();

        // Reset main history
        for side in self.history.iter_mut() {
            for row in side.iter_mut() {
                for val in row.iter_mut() {
                    *val = 0;
                }
            }
        }

        for row in self.capture_history.iter_mut() {
            for val in row.iter_mut() {
                *val = 0;
            }
        }

        // Reset continuation history
        for idx in 0..6 {
            for c in 0..2 {
                for ic in 0..2 {
                    for p in 0..32 {
                        for t in 0..16 {
                            for f in 0..16 {
                                self.cont_history[idx][c][ic][p][t][f].fill(0);
                            }
                        }
                    }
                }
            }
        }

        // Reset correction histories
        for row in self.nonpawn_corrhist.iter_mut() {
            row.fill(0);
        }
        for row in self.minor_corrhist.iter_mut() {
            row.fill(0);
        }
        for row in self.material_corrhist.iter_mut() {
            row.fill(0);
        }
        for row in self.lastmove_corrhist.iter_mut() {
            row.fill(0);
        }

        for row in self.low_ply_history.iter_mut() {
            row.fill(0);
        }

        // Reset pawn history (shared in MT builds, so main thread only, as above)
        #[cfg(feature = "multithreading")]
        if self.thread_id == 0 {
            unsafe {
                std::ptr::write_bytes(shared_hist::pawn_table(), 0, 1);
            }
        }
        #[cfg(not(feature = "multithreading"))]
        for table in self.pawn_history.iter_mut() {
            for row in table.iter_mut() {
                row.fill(0);
            }
        }

        // Reset killers
        for k in self.killers.iter_mut() {
            k[0] = None;
            k[1] = None;
        }

        // Reset countermoves
        for row in self.countermoves.iter_mut().flatten() {
            for val in row.iter_mut() {
                *val = (0, 0, 0);
            }
        }

        self.tt_move_history = 0;
    }

    /// Install the per-ply node context that child searches and continuation-history
    /// offsets read at `ply`. Returns a backup to restore with
    /// [`Self::pop_move_context`] once the child returns.
    #[inline]
    fn push_move_context(
        &mut self,
        ply: usize,
        m: &Move,
        in_check: bool,
        is_capture: bool,
    ) -> MoveContextBackup {
        let backup = MoveContextBackup {
            prev_move: self.prev_move_stack[ply],
            move_hist: self.move_history[ply],
            piece: self.moved_piece_history[ply],
            in_check: self.in_check_history[ply],
            capture: self.capture_history_stack[ply],
        };
        self.prev_move_stack[ply] = (hash_move_from(m), hash_move_dest(m));
        self.move_history[ply] = Some(*m);
        self.moved_piece_history[ply] = m.piece.piece_type() as u8;
        self.in_check_history[ply] = in_check;
        self.capture_history_stack[ply] = is_capture;
        backup
    }

    /// Install a null-move context. `move_history[ply] = None` disables the
    /// continuation-history lookups keyed on this ply (a null move has no
    /// piece/from/to), and the other fields are reset to neutral values.
    #[inline]
    fn push_null_context(&mut self, ply: usize) -> MoveContextBackup {
        let backup = MoveContextBackup {
            prev_move: self.prev_move_stack[ply],
            move_hist: self.move_history[ply],
            piece: self.moved_piece_history[ply],
            in_check: self.in_check_history[ply],
            capture: self.capture_history_stack[ply],
        };
        self.prev_move_stack[ply] = (0, 0);
        self.move_history[ply] = None;
        self.moved_piece_history[ply] = 0;
        self.in_check_history[ply] = false;
        self.capture_history_stack[ply] = false;
        backup
    }

    /// Restore the per-ply node context saved by [`Self::push_move_context`] /
    /// [`Self::push_null_context`].
    #[inline]
    fn pop_move_context(&mut self, ply: usize, backup: MoveContextBackup) {
        self.prev_move_stack[ply] = backup.prev_move;
        self.move_history[ply] = backup.move_hist;
        self.moved_piece_history[ply] = backup.piece;
        self.in_check_history[ply] = backup.in_check;
        self.capture_history_stack[ply] = backup.capture;
    }

    /// Adds `delta` to the continuation-history entries of the move played at
    /// `ply - 1`, keyed on its ancestors 1, 2 and 4 plies further back.
    pub fn update_prior_cont_history(&mut self, ply: usize, delta: i32) {
        let Some(prev_move) = self.move_history[ply - 1] else {
            return;
        };
        if self.moved_piece_history[ply - 1] as usize >= 32 {
            return;
        }
        let max_h = params::history_max_gravity();
        let from_h = hash_coord_16(prev_move.from.x, prev_move.from.y);
        let to_h = hash_coord_16(prev_move.to.x, prev_move.to.y);
        const CONT_WEIGHTS: [i32; 3] = [1024, 712, 410];
        let prior_in_check = self.in_check_history[ply - 1];
        for (idx, &plies_ago) in [1usize, 2, 4].iter().enumerate() {
            if prior_in_check && plies_ago > 2 {
                break;
            }
            let Some(tp) = (ply - 1).checked_sub(plies_ago) else {
                continue;
            };
            let Some(anc) = self.move_history[tp] else {
                continue;
            };
            let anc_piece = self.moved_piece_history[tp] as usize;
            if anc_piece >= 32 {
                continue;
            }
            let anc_to = hash_coord_16(anc.to.x, anc.to.y);
            let anc_ic = self.in_check_history[tp] as usize;
            let anc_cap = self.capture_history_stack[tp] as usize;
            let adj = (delta.clamp(-max_h, max_h) * CONT_WEIGHTS[idx]) / 1024;
            let slot = idx + 3 * hist_color(prev_move.piece.color());
            let entry =
                &mut self.cont_history[slot][anc_cap][anc_ic][anc_piece][anc_to][from_h][to_h];
            let cur = *entry as i32;
            *entry = (cur + adj - ((cur * adj.abs()) >> 14)) as i16;
        }
    }

    /// Gravity-style history update: scales updates based on current value and clamps to [-MAX_HISTORY, MAX_HISTORY].
    #[inline]
    pub fn update_history(
        &mut self,
        color: crate::board::PlayerColor,
        piece: PieceType,
        idx: usize,
        bonus: i32,
    ) {
        let max_h = params::history_max_gravity();
        let clamped = bonus.clamp(-max_h, max_h);

        let entry = &mut self.history[hist_color(color)][piece as usize][idx];
        *entry += clamped - ((*entry * clamped.abs()) >> 14);
    }

    /// Gravity-style capture-history update (mirrors `update_history`), clamped to
    /// [-history_max_gravity, history_max_gravity]. Indexed by mover and victim type.
    #[inline]
    pub fn update_capture_history(&mut self, piece: PieceType, victim: PieceType, bonus: i32) {
        let max_h = params::history_max_gravity();
        let clamped = bonus.clamp(-max_h, max_h);
        let entry = &mut self.capture_history[piece as usize][victim as usize];
        *entry += clamped - ((*entry * clamped.abs()) >> 14);
    }

    /// Reads a pawn-history cell (shared table in MT builds, local otherwise).
    #[inline(always)]
    pub fn pawn_hist(&self, ph_idx: usize, pt_idx: usize, to_idx: usize) -> i32 {
        #[cfg(feature = "multithreading")]
        unsafe {
            (*shared_hist::pawn_table())[ph_idx][pt_idx][to_idx] as i32
        }
        #[cfg(not(feature = "multithreading"))]
        {
            self.pawn_history[ph_idx][pt_idx][to_idx] as i32
        }
    }

    /// Applies a (pre-clamped) gravity adjustment to a pawn-history cell.
    #[inline(always)]
    pub fn pawn_hist_apply(&mut self, ph_idx: usize, pt_idx: usize, to_idx: usize, adj: i32) {
        #[cfg(feature = "multithreading")]
        let entry = unsafe { &mut (*shared_hist::pawn_table())[ph_idx][pt_idx][to_idx] };
        #[cfg(not(feature = "multithreading"))]
        let entry = &mut self.pawn_history[ph_idx][pt_idx][to_idx];
        let cur = *entry as i32;
        *entry = (cur + adj - ((cur * adj.abs()) >> 14)) as i16;
    }

    /// Update pawn history for moves that caused beta cutoff.
    #[inline]
    pub fn update_pawn_history(
        &mut self,
        pawn_hash: u64,
        piece: PieceType,
        to_hash: usize,
        bonus: i32,
    ) {
        let max_h = params::history_max_gravity();
        let clamped = bonus.clamp(-max_h, max_h);
        let ph_idx = (pawn_hash & PAWN_HISTORY_MASK) as usize;
        self.pawn_hist_apply(ph_idx, piece as usize, to_hash, clamped);
    }

    /// Update low ply history for moves that caused beta cutoff at low plies.
    /// Only updates for ply < LOW_PLY_HISTORY_SIZE (first 4 plies from root).
    #[inline]
    pub fn update_low_ply_history(&mut self, ply: usize, move_hash: usize, bonus: i32) {
        if ply < LOW_PLY_HISTORY_SIZE {
            let max_h = params::history_max_gravity();
            let clamped = bonus.clamp(-max_h, max_h);
            let idx = move_hash & LOW_PLY_HISTORY_MASK;
            let entry = &mut self.low_ply_history[ply][idx];
            *entry += clamped - ((*entry * clamped.abs()) >> 14);
        }
    }

    #[inline]
    pub fn check_time(&mut self) -> bool {
        // External stop request, polled even with no time limit so unlimited searches
        // stay stoppable. The main thread waits for every helper to see it before it moves.
        if self.hot.nodes & 1023 == 0 && GLOBAL_STOP.load(std::sync::atomic::Ordering::Relaxed) {
            self.hot.stopped = true;
            return true;
        }
        // Detached helpers also retire once their epoch is superseded.
        if self.hot.nodes & 4095 == 0 {
            // Publish this thread's node count for thread-aggregated NPS.
            #[cfg(feature = "multithreading")]
            publish_thread_nodes(self.thread_id, self.hot.nodes);

            #[cfg(feature = "data_gen")]
            if self.hot.nodes >= NODE_LIMIT.load(std::sync::atomic::Ordering::Relaxed) {
                self.hot.stopped = true;
                return true;
            }
            #[cfg(feature = "multithreading")]
            if self.helper_epoch != 0
                && HELPER_EPOCH.load(std::sync::atomic::Ordering::Relaxed) != self.helper_epoch
            {
                self.hot.stopped = true;
                return true;
            }
        }

        // Fast-path: no time limit (unlimited or node-limited analysis, offline test/perft
        // helpers). Timed searches never get here, so the node budget costs them nothing.
        if self.hot.time_limit_ms == u128::MAX {
            #[cfg(not(feature = "data_gen"))] // data_gen already checks it above, for every search.
            if self.hot.nodes & 4095 == 0
                && self.hot.nodes >= NODE_LIMIT.load(std::sync::atomic::Ordering::Relaxed)
            {
                self.hot.stopped = true;
                return true;
            }
            return false;
        }

        // Don't stop until we've completed at least depth 1, unless the clock itself is
        // at stake: a capture melee can blow up one depth-1 qsearch past the whole budget,
        // and a flag loses outright where the best move so far would not.
        if self.hot.min_depth_required > 0 {
            if self.hot.nodes & 4095 == 0 {
                // The clock's own cap, not the move's budget: at low clock the budget
                // shrinks to a fraction of the increment, and cutting depth 1 there
                // plays a half-searched move with time still on the clock.
                let hard_limit = if self.hot.clock_cap_ms != u128::MAX {
                    self.hot.clock_cap_ms
                } else if self.hot.maximum_time_ms > 0 {
                    self.hot.maximum_time_ms
                } else {
                    self.hot.time_limit_ms
                };
                if self.hot.timer.elapsed_ms() >= hard_limit {
                    self.hot.stopped = true;
                    return true;
                }
            }
            return false;
        }

        if self.hot.nodes & 4095 == 0 {
            let elapsed = self.hot.timer.elapsed_ms() as f64;
            let hard_limit = if self.hot.maximum_time_ms > 0 {
                self.hot.maximum_time_ms as f64
            } else {
                self.hot.time_limit_ms as f64
            };

            // 1. Hard stop at maximum time - this is absolute safety.
            if elapsed >= hard_limit {
                self.hot.stopped = true;
                return true;
            }

            // Proactive Safety Stop:
            // Only trigger if we're very close to the limit and NPS is slow.
            // This is a last-resort safety, not a regular termination condition.
            if self.hot.nodes > 4096 {
                let time_to_next_check = (4096.0 * elapsed) / self.hot.nodes as f64;
                // Only stop if we literally cannot reach the next check in time.
                if (elapsed + time_to_next_check) > hard_limit {
                    self.hot.stopped = true;
                    return true;
                }
            }
        }
        self.hot.stopped
    }

    /// Apply correction history to raw static evaluation.
    /// Uses variant-specific mode set at search start for zero overhead.
    #[inline]
    fn get_minor_index(&self, game: &GameState) -> usize {
        let king_pos = if game.turn == PlayerColor::White {
            game.white_royals.first().copied()
        } else {
            game.black_royals.first().copied()
        };

        let mut h = game.minor_hash;
        if let Some(kp) = king_pos {
            // Incorporate king position to provide positional context for minor pieces.
            h ^= (kp.x as u64).wrapping_mul(0x517cc1b727220a95);
            h ^= (kp.y as u64).wrapping_mul(0x9136a9a9f9065e33);
        }

        (h & CORRHIST_MASK) as usize
    }

    #[inline]
    pub fn adjusted_eval(&self, game: &GameState, raw_eval: i32, prev_move_idx: usize) -> i32 {
        // PlayerColor is Neutral=0/White=1/Black=2. Map White->0, Black->1 so the
        // `color_idx == 0` branch below correctly selects white_nonpawn_hash for White.
        let color_idx = (game.turn as usize).saturating_sub(1);

        let total_correction = {
            // Non-pawn + Minor (with king context) + Material + Last-move.
            let nonpawn_hash = if color_idx == 0 {
                game.white_nonpawn_hash
            } else {
                game.black_nonpawn_hash
            };
            let nonpawn_idx = (nonpawn_hash & CORRHIST_MASK) as usize;
            let nonpawn_corr = self.nonpawn_corrhist[color_idx][nonpawn_idx];

            let minor_idx = self.get_minor_index(game);
            let minor_corr = self.minor_corrhist[color_idx][minor_idx];

            let mat_idx = (game.material_hash & CORRHIST_MASK) as usize;
            let mat_corr = self.material_corrhist[color_idx][mat_idx];

            let lastmove_idx = prev_move_idx & LASTMOVE_CORRHIST_MASK;
            let lastmove_corr = self.lastmove_corrhist[color_idx][lastmove_idx];

            // The opponent's non-pawn structure is separate information, and its
            // slot already holds corrections learned with that side to move, so it
            // is negated to reach this mover's perspective.
            let opp_hash = if color_idx == 0 {
                game.black_nonpawn_hash
            } else {
                game.white_nonpawn_hash
            };
            let opp_corr =
                -self.nonpawn_corrhist[1 - color_idx][(opp_hash & CORRHIST_MASK) as usize];

            (nonpawn_corr * 34
                + opp_corr * 8
                + minor_corr * 23
                + mat_corr * 17
                + lastmove_corr * 18)
                / (CORRHIST_GRAIN * 77)
        };

        let corrected = raw_eval + total_correction;
        corrected.clamp(-MATE_SCORE + 1, MATE_SCORE - 1)
    }

    /// Update correction history based on search result.
    /// Feeds every correction table the same search-minus-static difference.
    #[inline]
    #[allow(clippy::too_many_arguments)]
    pub fn update_correction_history(
        &mut self,
        game: &GameState,
        depth: usize,
        static_eval: i32,
        search_score: i32,
        best_move_is_quiet: bool,
        in_check: bool,
        prev_move_idx: usize,
    ) {
        // A mate score is no correction to a static eval: one would pin every shared
        // entry at the limit. Past the limit a target only saturates the average.
        if in_check || !best_move_is_quiet || is_decisive(search_score) {
            return;
        }

        let diff = (search_score - static_eval).clamp(
            -CORRHIST_LIMIT / CORRHIST_GRAIN,
            CORRHIST_LIMIT / CORRHIST_GRAIN,
        );
        // PlayerColor is Neutral=0/White=1/Black=2. Map White->0, Black->1 so the
        // `color_idx == 0` branch below correctly selects white_nonpawn_hash for White.
        let color_idx = (game.turn as usize).saturating_sub(1);
        let weight = ((depth * depth + 2 * depth + 1) as i32).clamp(1, 128);
        let scaled_diff = diff * CORRHIST_GRAIN;

        // Update non-pawn + material + minor + last-move.
        let nonpawn_hash = if color_idx == 0 {
            game.white_nonpawn_hash
        } else {
            game.black_nonpawn_hash
        };
        let nonpawn_idx = (nonpawn_hash & CORRHIST_MASK) as usize;
        let nonpawn_entry = &mut self.nonpawn_corrhist[color_idx][nonpawn_idx];
        *nonpawn_entry = ((*nonpawn_entry as i64 * (CORRHIST_WEIGHT_SCALE - weight) as i64
            + scaled_diff as i64 * weight as i64)
            / CORRHIST_WEIGHT_SCALE as i64) as i32;
        *nonpawn_entry = (*nonpawn_entry).clamp(-CORRHIST_LIMIT, CORRHIST_LIMIT);

        let mat_idx = (game.material_hash & CORRHIST_MASK) as usize;
        let mat_entry = &mut self.material_corrhist[color_idx][mat_idx];
        *mat_entry = ((*mat_entry as i64 * (CORRHIST_WEIGHT_SCALE - weight) as i64
            + scaled_diff as i64 * weight as i64)
            / CORRHIST_WEIGHT_SCALE as i64) as i32;
        *mat_entry = (*mat_entry).clamp(-CORRHIST_LIMIT, CORRHIST_LIMIT);

        let minor_idx = self.get_minor_index(game);
        let minor_entry = &mut self.minor_corrhist[color_idx][minor_idx];
        *minor_entry = ((*minor_entry as i64 * (CORRHIST_WEIGHT_SCALE - weight) as i64
            + scaled_diff as i64 * weight as i64)
            / CORRHIST_WEIGHT_SCALE as i64) as i32;
        *minor_entry = (*minor_entry).clamp(-CORRHIST_LIMIT, CORRHIST_LIMIT);

        let lastmove_idx = prev_move_idx & LASTMOVE_CORRHIST_MASK;
        let lm_weight = weight.min(64);
        let lm_entry = &mut self.lastmove_corrhist[color_idx][lastmove_idx];
        *lm_entry = ((*lm_entry as i64 * (CORRHIST_WEIGHT_SCALE - lm_weight) as i64
            + scaled_diff as i64 * lm_weight as i64)
            / CORRHIST_WEIGHT_SCALE as i64) as i32;
        *lm_entry = (*lm_entry).clamp(-CORRHIST_LIMIT, CORRHIST_LIMIT);
    }

    /// Format a score (cp or mate) as a string
    fn format_score(&self, score: i32) -> String {
        if score > MATE_SCORE {
            let mate_in = (MATE_VALUE - score + 1) / 2;
            format!("mate {}", mate_in)
        } else if score < -MATE_SCORE {
            let mate_in = (MATE_VALUE + score + 1) / 2;
            format!("mate -{}", mate_in)
        } else {
            format!("cp {}", score)
        }
    }

    /// Format a single PV line (Vec<Move>) as a string
    fn format_pv_line(&self, pv: &[Move]) -> String {
        pv.iter()
            .map(|m| {
                let promo = m.promotion.map_or("", |p| p.to_site_code());
                format!("{},{}->{},{}{}", m.from.x, m.from.y, m.to.x, m.to.y, promo)
            })
            .collect::<Vec<_>>()
            .join(" ")
    }

    /// Extract PV by following TT moves (for display only)
    /// Uses a cloned GameState to avoid corrupting the original board
    pub fn extract_pv_from_tt(&self, game: &mut GameState, max_len: usize) -> Vec<Move> {
        let mut pv = Vec::with_capacity(max_len);
        let mut temp_game = game.clone();
        let mut seen_hashes = Vec::with_capacity(max_len);

        for _ in 0..max_len {
            let hash = temp_game.hash;
            if seen_hashes.contains(&hash) {
                break;
            }
            seen_hashes.push(hash);

            let tt_move = if let Some(m) = self.tt.probe_move(hash) {
                Some(m)
            } else {
                #[cfg(feature = "multithreading")]
                {
                    SHARED_TT.get().and_then(|tt| tt.probe_move(hash))
                }
                #[cfg(not(feature = "multithreading"))]
                None
            };

            if let Some(m) = tt_move {
                // Validate that the move is still valid on the current board position
                let piece_at_from = temp_game.board.get_piece(m.from.x, m.from.y);
                if piece_at_from.is_none() || piece_at_from != Some(m.piece) {
                    break;
                }

                temp_game.make_move(&m);
                if temp_game.is_move_illegal() {
                    break;
                }
                pv.push(m);
            } else {
                break;
            }
        }
        pv
    }

    /// Extract the PV line (for internal use by MultiPV single-line path)
    pub fn extract_pv_only(&self, game: &mut GameState, depth: usize) -> Vec<Move> {
        // Just extract moves from pv_table without making them on the board
        // This is safe because we're only reading, not modifying game state
        let mut pv = Vec::with_capacity(self.pv_length[0].min(depth));
        for i in 0..self.pv_length[0].min(depth) {
            if let Some(m) = self.pv_table[i] {
                pv.push(m);
            } else {
                break;
            }
        }

        // Only extend with TT moves if we have room and the PV is short
        if pv.len() < depth {
            // Clone game state for TT probing to avoid corrupting the original
            let mut temp_game = game.clone();

            // First, advance temp_game to the end of the current PV
            // Validate each move before making it
            for m in &pv {
                let piece_at_from = temp_game.board.get_piece(m.from.x, m.from.y);
                if piece_at_from.is_none() || piece_at_from != Some(m.piece) {
                    // PV is invalid, return what we have so far (empty safe)
                    return pv;
                }
                temp_game.make_move(m);
            }

            // Now probe TT to extend
            let mut seen_hashes = Vec::with_capacity(depth);
            for _ in pv.len()..depth {
                let hash = temp_game.hash;
                if seen_hashes.contains(&hash) {
                    break;
                }
                seen_hashes.push(hash);

                let tt_move = if let Some(m) = self.tt.probe_move(hash) {
                    Some(m)
                } else {
                    #[cfg(feature = "multithreading")]
                    {
                        SHARED_TT.get().and_then(|tt| tt.probe_move(hash))
                    }
                    #[cfg(not(feature = "multithreading"))]
                    None
                };

                if let Some(m) = tt_move {
                    // Validate that the move is still valid on the current board position
                    let piece_at_from = temp_game.board.get_piece(m.from.x, m.from.y);
                    if piece_at_from.is_none() || piece_at_from != Some(m.piece) {
                        break;
                    }

                    temp_game.make_move(&m);
                    if temp_game.is_move_illegal() {
                        // Don't add illegal moves to PV
                        break;
                    }
                    pv.push(m);
                } else {
                    break;
                }
            }
        }
        pv
    }

    /// Extends a root PV line in place to `target_len` moves by walking TT moves from
    /// its end position, validating each and guarding against TT cycles.
    pub fn extend_pv_with_tt(&self, game: &GameState, pv: &mut Vec<Move>, target_len: usize) {
        if pv.len() >= target_len {
            return;
        }

        let mut temp_game = game.clone();
        let mut seen_hashes = Vec::with_capacity(target_len);

        // Advance to the end of the existing line, validating each move.
        for m in pv.iter() {
            let piece_at_from = temp_game.board.get_piece(m.from.x, m.from.y);
            if piece_at_from.is_none() || piece_at_from != Some(m.piece) {
                return; // Line no longer replayable; leave it as-is.
            }
            seen_hashes.push(temp_game.hash);
            temp_game.make_move(m);
        }

        // Walk TT moves from here.
        while pv.len() < target_len {
            let hash = temp_game.hash;
            if seen_hashes.contains(&hash) {
                break;
            }
            seen_hashes.push(hash);

            let tt_move = if let Some(m) = self.tt.probe_move(hash) {
                Some(m)
            } else {
                #[cfg(feature = "multithreading")]
                {
                    SHARED_TT.get().and_then(|tt| tt.probe_move(hash))
                }
                #[cfg(not(feature = "multithreading"))]
                None
            };

            let Some(m) = tt_move else { break };
            let piece_at_from = temp_game.board.get_piece(m.from.x, m.from.y);
            if piece_at_from.is_none() || piece_at_from != Some(m.piece) {
                break;
            }
            temp_game.make_move(&m);
            if temp_game.is_move_illegal() {
                break;
            }
            pv.push(m);
        }
    }

    /// Format current searcher's PV as string
    pub fn format_pv(&self, game: &mut GameState, depth: usize) -> String {
        let pv = self.extract_pv_only(game, depth);
        self.format_pv_line(&pv)
    }

    /// Print UCI-style info string with optional MultiPV index
    pub fn print_info(&self, game: &mut GameState, depth: usize, score: i32) {
        self.print_info_multipv(game, depth, score, 1);
    }

    /// Print UCI-style info string with MultiPV index
    pub fn print_info_multipv(
        &self,
        game: &mut GameState,
        depth: usize,
        score: i32,
        multipv: usize,
    ) {
        let time_ms = self.hot.timer.elapsed_ms();
        let nps = if time_ms > 0 {
            (self.hot.nodes as u128 * 1000) / time_ms
        } else {
            0
        };
        #[cfg(feature = "multithreading")]
        let tt_fill = if let Some(tt) = SHARED_TT.get() {
            tt.fill_permille()
        } else {
            self.tt.fill_permille()
        };
        #[cfg(not(feature = "multithreading"))]
        let tt_fill = self.tt.fill_permille();
        let score_str = self.format_score(score);
        let pv = self.format_pv(game, depth);

        #[cfg(all(target_arch = "wasm32", not(target_os = "wasi")))]
        {
            use crate::log;
            if multipv > 1 {
                log(&format!(
                    "info depth {} seldepth {} multipv {} score {} nodes {} qnodes {} nps {} time {} hashfull {} pv {}",
                    depth,
                    self.hot.seldepth,
                    multipv,
                    score_str,
                    self.hot.nodes,
                    self.hot.qnodes,
                    nps,
                    time_ms,
                    tt_fill,
                    pv
                ));
            } else {
                log(&format!(
                    "info depth {} seldepth {} score {} nodes {} qnodes {} nps {} time {} hashfull {} pv {}",
                    depth,
                    self.hot.seldepth,
                    score_str,
                    self.hot.nodes,
                    self.hot.qnodes,
                    nps,
                    time_ms,
                    tt_fill,
                    pv
                ));
            }
        }
        #[cfg(any(not(target_arch = "wasm32"), target_os = "wasi"))]
        {
            if !self.silent {
                if multipv > 1 {
                    eprintln!(
                        "info depth {} seldepth {} multipv {} score {} nodes {} qnodes {} nps {} time {} hashfull {} pv {}",
                        depth,
                        self.hot.seldepth,
                        multipv,
                        score_str,
                        self.hot.nodes,
                        self.hot.qnodes,
                        nps,
                        time_ms,
                        tt_fill,
                        pv
                    );
                } else {
                    eprintln!(
                        "info depth {} seldepth {} score {} nodes {} qnodes {} nps {} time {} hashfull {} pv {}",
                        depth,
                        self.hot.seldepth,
                        score_str,
                        self.hot.nodes,
                        self.hot.qnodes,
                        nps,
                        time_ms,
                        tt_fill,
                        pv
                    );
                }
            }
        }
    }

    /// Aggregate all PV lines for a depth and print them as a single grouped update
    pub fn print_multi_pv_depth(&self, depth: usize, lines: &[PVLine]) {
        if lines.is_empty() {
            return;
        }

        let time_ms = self.hot.timer.elapsed_ms();
        let nps = if time_ms > 0 {
            (self.hot.nodes as u128 * 1000) / time_ms
        } else {
            0
        };
        #[cfg(feature = "multithreading")]
        let tt_fill = if let Some(tt) = SHARED_TT.get() {
            tt.fill_permille()
        } else {
            self.tt.fill_permille()
        };
        #[cfg(not(feature = "multithreading"))]
        let tt_fill = self.tt.fill_permille();

        #[cfg(all(target_arch = "wasm32", not(target_os = "wasi")))]
        {
            use crate::{group, groupEnd, log};
            group(&format!(
                "Depth {} (time {}ms, nodes {}, nps {}, hashfull {}‰)",
                depth, time_ms, self.hot.nodes, nps, tt_fill
            ));

            for (idx, line) in lines.iter().enumerate() {
                let score_str = self.format_score(line.score);
                let pv_str = self.format_pv_line(&line.pv);
                log(&format!("#{} {} pv {}", idx + 1, score_str, pv_str));
            }
            groupEnd();
        }

        #[cfg(any(not(target_arch = "wasm32"), target_os = "wasi"))]
        {
            if !self.silent {
                eprintln!(
                    "Depth {} (time {}ms, nodes {}, nps {}, hashfull {}‰)",
                    depth, time_ms, self.hot.nodes, nps, tt_fill
                );
                for (idx, line) in lines.iter().enumerate() {
                    let score_str = self.format_score(line.score);
                    let pv_str = self.format_pv_line(&line.pv);
                    eprintln!("#{} {} pv {}", idx + 1, score_str, pv_str);
                }
            }
        }
    }
}

/// TT depth an exact entry needs before a forced move skips its capped search.
const FORCED_MOVE_TT_DEPTH: u8 = 5;

/// Score for a root with one legal move, from the TT (the previous search usually stored
/// this position or its only child). `exact_only` demands a deep exact entry; otherwise
/// any bound is taken, and a miss falls back to static eval.
fn forced_move_score(
    searcher: &mut Searcher,
    game: &mut GameState,
    m: &Move,
    exact_only: bool,
) -> Option<i32> {
    let probe = |searcher: &Searcher, game: &GameState, ply: usize| {
        probe_tt_with_shared(
            searcher,
            &ProbeContext {
                hash: game.hash,
                alpha: -INFINITY,
                beta: INFINITY,
                depth: 0,
                ply,
                rule50_count: game.halfmove_clock,
                rule_limit: searcher.move_rule_limit,
            },
        )
        .filter(|r| {
            r.tt_score != INFINITY + 1
                && r.flag != TTFlag::None
                && (!exact_only || (r.flag == TTFlag::Exact && r.depth >= FORCED_MOVE_TT_DEPTH))
        })
        .map(|r| (r.depth, r.tt_score))
    };
    let root = probe(searcher, game, 0);
    let undo = game.make_move(m);
    let child = probe(searcher, game, 1).map(|(d, s)| (d, -s));
    game.undo_move(m, undo);
    // max_by_key keeps the last maximum, so a depth tie goes to the child.
    let best = root
        .into_iter()
        .chain(child)
        .max_by_key(|&(d, _)| d)
        .map(|(_, s)| s);
    if best.is_some() || exact_only {
        return best;
    }
    Some(searcher.adjusted_eval(game, evaluate(game), 0))
}

/// A forced move still searches for an honest score, but on a fraction of the budget.
fn cap_forced_move_time(searcher: &mut Searcher) {
    let hot = &mut searcher.hot;
    let max = (hot.optimum_time_ms / 4).min(hot.maximum_time_ms);
    hot.optimum_time_ms = (hot.optimum_time_ms / 8).min(max);
    hot.maximum_time_ms = max;
    hot.time_limit_ms = max;
}

/// Core timed search implementation using a provided searcher.
fn search_with_searcher(
    searcher: &mut Searcher,
    game: &mut GameState,
    max_depth: usize,
) -> Option<(Move, i32)> {
    game.recenter_windows();

    // Before the root list: its wall-target moves exist only while this flag is set.
    set_conversion_wall_targets(game);

    // Root must bypass the slider candidate cache: it is never invalidated, so a
    // persistent GameState accumulates staleness and the root list both loses legal
    // moves and gains impossible ones (measured 84% of positions after 120 plies).
    let mut moves = MoveList::new();
    game.get_pseudo_legal_moves_into(&mut moves);
    if moves.is_empty() {
        return None;
    }

    // Filter fully legal moves upfront.
    // This allows negamax_root to skip legality checks and allows us to reuse the move list
    // (and its sorting) across iterative deepening depths.
    let mut legal_moves: MoveList = MoveList::new();
    let mut fallback_move: Option<Move> = None;

    for m in moves {
        let undo = game.make_move(&m);
        let legal = !game.is_move_illegal();
        game.undo_move(&m, undo);

        if legal {
            if fallback_move.is_none() {
                fallback_move = Some(m);
            }
            legal_moves.push(m);
        }
    }

    if legal_moves.is_empty() {
        return None;
    }

    if legal_moves.len() == 1 {
        let single = legal_moves[0];
        let timed = searcher.hot.time_limit_ms != u128::MAX;
        if let Some(score) = forced_move_score(searcher, game, &single, timed) {
            searcher.hot.last_root_score = if is_decisive(score) { 0 } else { score };
            return Some((single, score));
        }
        cap_forced_move_time(searcher);
    }

    let mut best_move: Option<Move> = fallback_move; // Already cloned above
    let mut best_score = -INFINITY;
    let mut prev_root_move_coords: Option<(i64, i64, i64, i64)> = None;

    // Iterative deepening with aspiration windows
    for depth in 1..=max_depth {
        searcher.reset_for_iteration();
        searcher.hot.iter_start_ms = searcher.hot.timer.elapsed_ms() as f64;

        // Age out PV variability metric at START of each iteration
        // Note: Decay the PERSISTED tot, not the per-iteration changes.
        searcher.hot.tot_best_move_changes /= 2.0;

        // Time check at start of each iteration - but always complete depth 1.
        if searcher.hot.min_depth_required == 0 && searcher.hot.time_limit_ms != u128::MAX {
            let elapsed = searcher.hot.timer.elapsed_ms() as f64;

            // 1. Hard stop if we've exceeded the maximum time.
            if elapsed >= searcher.hot.maximum_time_ms as f64 {
                searcher.hot.stopped = true;
                break;
            }

            // Proactive stop: don't start next depth if most budget spent
            // For hard limits (timed games), we are more conservative (50%).
            // For soft limits (fixed time), we push much closer (90%) to use all time.
            let proactive_threshold = if searcher.hot.is_soft_limit {
                0.90
            } else {
                0.50
            };
            if searcher.hot.total_time_ms > 0.0
                && elapsed > searcher.hot.total_time_ms * proactive_threshold
            {
                break;
            }
        }

        let score = if depth == 1 {
            // First iteration: full window
            negamax_root(searcher, game, depth, -INFINITY, INFINITY, &mut legal_moves)
        } else {
            let asp_win = aspiration_window();
            let mut alpha = searcher.prev_score - asp_win;
            let mut beta = searcher.prev_score + asp_win;
            let mut window_size = asp_win;
            let mut result;
            let mut retries = 0;

            loop {
                result = negamax_root(searcher, game, depth, alpha, beta, &mut legal_moves);
                retries += 1;

                if searcher.hot.stopped {
                    break;
                }

                if result <= alpha {
                    // Failed low - widen alpha
                    window_size *= aspiration_fail_mult();
                    alpha = searcher.prev_score - window_size;
                } else if result >= beta {
                    // Failed high - widen beta
                    window_size *= aspiration_fail_mult();
                    beta = searcher.prev_score + window_size;
                } else {
                    // Score within window
                    break;
                }

                // Fallback to full window if window gets too large or too many retries
                if window_size > aspiration_max_window() || retries >= 4 {
                    result =
                        negamax_root(searcher, game, depth, -INFINITY, INFINITY, &mut legal_moves);
                    break;
                }
            }
            result
        };

        // After first completed depth, allow time stops for subsequent depths
        if depth == 1 {
            searcher.hot.min_depth_required = 0;
        }

        // Only take the score when the iteration finished: an interrupted search can
        // return -INFINITY or a raw aspiration bound, so a stop keeps the previous
        // completed depth's score instead.
        // A mate we proved survives a depth that is interrupted or comes back longer or not
        // mating, and an interrupted depth's loss is not trusted; the kept move goes first
        // next. -INFINITY is no loss: it means no root move finished, as after a fail high.
        let rollback = searcher.completed_depth > 0
            && ((is_win(best_score) && (searcher.hot.stopped || score.abs() < best_score.abs()))
                || (searcher.hot.stopped && score != -INFINITY && is_loss(score)));
        searcher.root_front = if rollback { best_move } else { None };
        if let Some(pv_move) = searcher.pv_table[0].filter(|_| !rollback) {
            // Always update the best_move to the latest PV move (even if stopped,
            // the move itself is valid from a previous iteration)
            best_move = Some(pv_move);
            searcher.best_move_root = Some(pv_move);

            // ONLY update score if search was not interrupted
            if !searcher.hot.stopped {
                best_score = score;
                searcher.prev_score = score;
                searcher.completed_depth = depth;

                searcher.prev_iteration_pv.clear();
                let n = searcher.pv_length[0].min(MAX_PLY);
                for i in 0..n {
                    match searcher.pv_table[i] {
                        Some(m) => searcher.prev_iteration_pv.push(m),
                        None => break,
                    }
                }
            }

            let coords = (pv_move.from.x, pv_move.from.y, pv_move.to.x, pv_move.to.y);
            if let Some(prev_coords) = prev_root_move_coords {
                // Track best move changes for instability calculation
                if prev_coords != coords {
                    searcher.hot.best_move_changes += 1.0;
                    searcher.hot.last_best_move_depth = depth;
                }
            }
            prev_root_move_coords = Some(coords);
        }

        if !searcher.hot.stopped && !searcher.silent {
            searcher.print_info(game, depth, score);
        }

        // Check global stop flag (for helper threads)
        if GLOBAL_STOP.load(std::sync::atomic::Ordering::Relaxed) {
            searcher.hot.stopped = true;
        }

        // A bare mate score is no stop condition, since a deeper search may find a
        // shorter mate. Only the time-managed main thread bails, and only at mate-in-3
        // or worse.
        let mate_shortcut = searcher.thread_id == 0
            && searcher.hot.time_limit_ms != u128::MAX
            && (best_score >= mate_in(3) || best_score == mated_in(2));
        if searcher.hot.stopped || mate_shortcut {
            break;
        }

        // Dynamic Time Management Check
        if searcher.hot.time_limit_ms != u128::MAX {
            let elapsed = searcher.hot.timer.elapsed_ms() as f64;

            // Effort tracking: fraction of nodes spent on the best move
            let nodes_effort = if searcher.hot.nodes > 0 {
                (searcher.hot.best_move_nodes as f64 * 100000.0) / (searcher.hot.nodes as f64)
            } else {
                0.0
            };
            // Root LMR leaves the other root moves cheap, which raises the best move's
            // share everywhere, so the early stop needs a higher bar than before.
            let high_best_move_effort = if nodes_effort >= 96000.0 { 0.76 } else { 1.0 };

            // Accumulate instability changes from this iteration
            searcher.hot.tot_best_move_changes += searcher.hot.best_move_changes;
            searcher.hot.best_move_changes = 0.0;

            // fallingEval: spend more time when score is dropping
            let iter_val = searcher.hot.iter_values[searcher.hot.iter_idx];
            let prev_avg = searcher.hot.best_previous_average_score;
            let falling_eval = (11.85
                + 2.24 * (prev_avg - best_score) as f64
                + 0.93 * (iter_val - best_score) as f64)
                / 100.0;
            let falling_eval = falling_eval.clamp(0.57, 1.70);

            // timeReduction: spend less time when best move is stable
            let k = 0.51;
            let center = (searcher.hot.last_best_move_depth as f64) + 12.15;
            let time_reduction = 0.66 + 0.85 / (0.98 + (-k * (depth as f64 - center)).exp());

            let reduction = (1.43 + searcher.hot.prev_time_reduction) / (2.28 * time_reduction);

            // bestMoveInstability: spend more time when best move keeps changing
            let instability = (1.02 + 2.14 * searcher.hot.tot_best_move_changes).min(2.5);

            // Calculate totalTime with all factors
            let mut total_factors =
                (falling_eval * reduction * instability * high_best_move_effort).clamp(0.5, 2.5);

            // If it's a soft limit (like fixed time per move), we want to use
            // nearly all of the time, not stop early to save time.
            if searcher.hot.is_soft_limit {
                total_factors = total_factors.max(0.98);
            }

            let total_time = searcher.hot.optimum_time_ms as f64 * total_factors;

            let hard_limit = searcher.hot.maximum_time_ms as f64;

            // A search stop is triggered if the elapsed time exceeds the dynamic
            // limit (calculated from optimum time and stability factors) or the
            // hard maximum limit.
            let effective_limit = total_time.min(hard_limit);
            searcher.hot.total_time_ms = effective_limit; // Store for proactive checks

            if elapsed > effective_limit {
                searcher.hot.stopped = true;
                break;
            }

            // Update iteration tracking AFTER the time check
            searcher.hot.iter_values[searcher.hot.iter_idx] = best_score;
            searcher.hot.iter_idx = (searcher.hot.iter_idx + 1) & 3;

            // Update running average score
            if searcher.hot.best_previous_average_score == 0 {
                searcher.hot.best_previous_average_score = best_score;
            } else {
                searcher.hot.best_previous_average_score =
                    (best_score + searcher.hot.best_previous_average_score) / 2;
            }

            searcher.hot.prev_time_reduction = time_reduction;
        }
    }

    // An iteration that never finished has no score; -INFINITY would read as a loss.
    let best_score = if best_score == -INFINITY {
        0
    } else {
        best_score
    };
    searcher.hot.last_root_score = if is_decisive(best_score) {
        0
    } else {
        best_score
    };
    // A stop inside depth 1 may leave no searched root move; the first ordered legal
    // move still beats returning nothing.
    best_move
        .or_else(|| legal_moves.first().copied())
        .map(|m| (m, best_score))
}

/// Time-limited search that returns the best move, its evaluation (cp from side-to-move's
/// perspective), and simple TT statistics. This is the main public search entry point.
pub fn get_best_move(
    game: &mut GameState,
    max_depth: usize,
    time_limit_ms: u128,
    silent: bool,
    is_soft_limit: bool,
) -> Option<(Move, i32, SearchStats)> {
    get_best_move_parallel(
        game,
        max_depth,
        time_limit_ms,
        time_limit_ms, // Use input as both opt and max for basic convenience wrapper
        silent,
        is_soft_limit,
    )
}

#[cfg(feature = "multithreading")]
pub fn get_best_move_parallel(
    game: &mut GameState,
    max_depth: usize,
    opt_time_ms: u128,
    max_time_ms: u128,
    silent: bool,
    is_soft_limit: bool,
) -> Option<(Move, i32, SearchStats)> {
    use std::sync::{Arc, Mutex};

    // Clear global stop flag
    GLOBAL_STOP.store(false, std::sync::atomic::Ordering::Relaxed);

    // Lazy SMP runs only where a thread pool was explicitly provisioned. Native
    // builds stay single-threaded unless APEIRON_THREADS asks otherwise (SMP
    // matches): parallelism there belongs to the caller, which must not share the
    // global stop and TT coordination.
    #[cfg(target_arch = "wasm32")]
    let num_threads = wasm_search_threads();
    #[cfg(not(target_arch = "wasm32"))]
    let num_threads = {
        static NATIVE_THREADS: std::sync::OnceLock<usize> = std::sync::OnceLock::new();
        *NATIVE_THREADS.get_or_init(|| {
            std::env::var("APEIRON_THREADS")
                .ok()
                .and_then(|v| v.parse::<usize>().ok())
                .map_or(1, |n| n.max(1))
        })
    };

    USE_SHARED_TT.store(num_threads > 1, std::sync::atomic::Ordering::Relaxed);

    if num_threads == 1 {
        // Local TT is already initialized in Searcher::new (via get_best_move_threaded)
        return get_best_move_threaded(
            game,
            max_depth,
            opt_time_ms,
            max_time_ms,
            silent,
            0,
            is_soft_limit,
        );
    }

    // Initialize Shared TT for multithreaded search (sized by set_hash_size, like the local TTs).
    init_shared_tt();
    adopt_main_eval_kind(game, max_time_ms);

    // Shared storage for thread results - all threads contribute to voting
    let results: Arc<Mutex<Vec<ThreadResult>>> =
        Arc::new(Mutex::new(Vec::with_capacity(num_threads)));

    // in_place_scope, NOT scope: from outside the pool, `scope` migrates this closure onto a
    // pool thread, so the "main" search would run on a random rayon worker (scattering the
    // persistent thread-local searcher across threads move-to-move). in_place keeps it here.
    rayon::in_place_scope(|s| {
        for i in 1..num_threads {
            let results_clone = Arc::clone(&results);
            let mut game_clone = game.clone();

            // Helpers keep no clock of their own: they search until the main thread stops.
            s.spawn(move |_| {
                if let Some((best_move, score, stats)) = get_best_move_threaded(
                    &mut game_clone,
                    max_depth,
                    u128::MAX,
                    u128::MAX,
                    true, // Helpers are always silent
                    i,
                    is_soft_limit,
                ) {
                    // Get PV length from thread-local searcher
                    let pv_len = GLOBAL_SEARCHER
                        .with(|cell| cell.borrow().as_ref().map_or(1, |s| s.pv_length[0].max(1)));
                    let completed_depth = GLOBAL_SEARCHER
                        .with(|cell| cell.borrow().as_ref().map_or(0, |s| s.completed_depth));

                    let result = ThreadResult {
                        best_move,
                        score,
                        completed_depth,
                        pv_length: pv_len,
                        nodes: stats.nodes,
                        thread_id: i,
                    };
                    if let Ok(mut results) = results_clone.lock() {
                        results.push(result);
                    }
                }
            });
        }

        // Run main search on thread 0 (this thread)
        if let Some((best_move, score, stats)) = get_best_move_threaded(
            game,
            max_depth,
            opt_time_ms,
            max_time_ms,
            silent, // Main thread respects silent flag
            0,
            is_soft_limit,
        ) {
            let pv_len = GLOBAL_SEARCHER
                .with(|cell| cell.borrow().as_ref().map_or(1, |s| s.pv_length[0].max(1)));
            let completed_depth = GLOBAL_SEARCHER
                .with(|cell| cell.borrow().as_ref().map_or(0, |s| s.completed_depth));

            let result = ThreadResult {
                best_move,
                score,
                completed_depth,
                pv_length: pv_len,
                nodes: stats.nodes,
                thread_id: 0,
            };
            if let Ok(mut results) = results.lock() {
                results.push(result);
            }
        }

        // Signal all helper threads to stop
        GLOBAL_STOP.store(true, std::sync::atomic::Ordering::Relaxed);
    });

    // All threads have finished - now apply thread voting to select best move
    let all_results = Arc::try_unwrap(results)
        .ok()
        .and_then(|m| m.into_inner().ok())
        .unwrap_or_default();

    if all_results.is_empty() {
        return None;
    }

    // Select the winning thread by weighted voting.
    let best_idx = select_best_thread(&all_results);
    let best_result = &all_results[best_idx];

    // Aggregate total nodes from all threads for accurate NPS reporting
    let total_nodes: u64 = all_results.iter().map(|r| r.nodes).sum();

    // Build stats from aggregated data
    let (cap, used, fill) = if let Some(tt) = SHARED_TT.get() {
        (tt.capacity(), tt.used_entries(), tt.fill_permille())
    } else {
        GLOBAL_SEARCHER.with(|cell| {
            cell.borrow().as_ref().map_or((0, 0, 0), |s| {
                (s.tt.capacity(), s.tt.used_entries(), s.tt.fill_permille())
            })
        })
    };
    let stats = SearchStats {
        nodes: total_nodes,
        tt_capacity: cap,
        tt_used: used,
        tt_fill_permille: fill,
    };

    Some((best_result.best_move, best_result.score, stats))
}

#[cfg(not(feature = "multithreading"))]
pub fn get_best_move_parallel(
    game: &mut GameState,
    max_depth: usize,
    opt_time_ms: u128,
    max_time_ms: u128,
    silent: bool,
    is_soft_limit: bool,
) -> Option<(Move, i32, SearchStats)> {
    // Local TT is already initialized in Searcher::new (via get_best_move_threaded)
    get_best_move_threaded(
        game,
        max_depth,
        opt_time_ms,
        max_time_ms,
        silent,
        0,
        is_soft_limit,
    )
}

/// Each search thread takes ~18 MiB (its tables and 2 MiB stack) of the 512 MiB wasm heap
/// (`--max-memory`); with a 64 MiB TT, 20 threads leave about a tenth of it spare.
#[cfg(all(target_arch = "wasm32", feature = "multithreading"))]
const MAX_WASM_SEARCH_THREADS: usize = 20;

/// Search threads to use from the page's pool, kept within the wasm memory budget.
#[cfg(all(target_arch = "wasm32", feature = "multithreading"))]
pub(crate) fn wasm_search_threads() -> usize {
    rayon::current_num_threads().clamp(1, MAX_WASM_SEARCH_THREADS)
}

/// Analysis-helper lifecycle epoch. Bumping it (new position or stop) makes every
/// running detached helper exit at its next slice boundary.
#[cfg(feature = "multithreading")]
pub(crate) static HELPER_EPOCH: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
/// Number of detached helpers currently searching, so a resumed analysis knows
/// whether it must spawn a fresh batch.
#[cfg(feature = "multithreading")]
#[cfg_attr(not(target_arch = "wasm32"), allow(dead_code))]
pub(crate) static HELPERS_LIVE: std::sync::atomic::AtomicUsize =
    std::sync::atomic::AtomicUsize::new(0);
/// The (max depth, MultiPV) the live helper batch was launched with: a helper stops at
/// its own max depth, so a resume with other settings needs a fresh batch.
#[cfg(feature = "multithreading")]
#[cfg_attr(not(target_arch = "wasm32"), allow(dead_code))]
pub(crate) static HELPER_SETTINGS: std::sync::Mutex<(usize, usize)> = std::sync::Mutex::new((0, 0));

/// Stops all detached analysis helpers (and any in-flight search) immediately.
#[cfg(feature = "multithreading")]
pub fn stop_analysis_helpers() {
    HELPER_EPOCH.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
    GLOBAL_STOP.store(true, std::sync::atomic::Ordering::Relaxed);
}

/// Each analysis helper's latest completed lines, tagged with its epoch, so a slice's
/// result can be voted across threads the way Stockfish reports its best thread.
#[cfg(feature = "multithreading")]
static HELPER_LINES: std::sync::Mutex<Vec<(u64, Vec<PVLine>)>> = std::sync::Mutex::new(Vec::new());

/// Detached Lazy SMP analysis helper: the main thread's MultiPV search, unbounded, on a
/// rayon thread, sharing the TT and publishing its lines for the vote. It retires within
/// a node batch once `check_time` sees its epoch superseded.
#[cfg(feature = "multithreading")]
#[cfg_attr(not(target_arch = "wasm32"), allow(dead_code))]
pub(crate) fn helper_run(
    mut game: GameState,
    epoch: u64,
    thread_id: usize,
    max_depth: usize,
    multi_pv: usize,
) {
    if HELPER_EPOCH.load(std::sync::atomic::Ordering::Relaxed) != epoch {
        return; // Superseded while queued behind the previous batch.
    }
    HELPERS_LIVE.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
    game.recompute_piece_counts();
    game.recompute_correction_hashes();

    // Pawn/material caches key on a hash with no rules component, so a pooled helper
    // reused across a variant switch would keep serving stale-rules values otherwise.
    crate::evaluation::base::clear_pawn_cache();
    crate::evaluation::insufficient_material::clear_material_cache();

    GLOBAL_SEARCHER.with(|cell| {
        let mut opt = cell.borrow_mut();
        let searcher = current_searcher(&mut opt, u128::MAX);

        // Unique RNG per helper for search diversity (mirrors get_best_move_threaded).
        let base_seed = searcher.seed;
        searcher.rng = Prng::new(base_seed.wrapping_add(thread_id as u64));
        // Before the eval-kind clear and the new search: as thread 0 a fresh helper would
        // wipe the shared TT and pawn history and age the TT once more.
        searcher.thread_id = thread_id;
        searcher.adopt_eval_kind(game.eval_kind);
        searcher.new_search();

        searcher.helper_epoch = epoch;
        // No time limit: only GLOBAL_STOP or an epoch bump ends this search.
        searcher.hot.set_time_limits(u128::MAX, u128::MAX, true);
        searcher.silent = true;
        searcher.hot.timer.reset();
        searcher.move_rule_limit = game
            .game_rules
            .move_rule_limit
            .map_or(i32::MAX, |v| v as i32);
        // Same search as the main analysis thread (contempt 0, every MultiPV line),
        // so a helper's lines can stand in for the main thread's when it wins the vote.
        searcher.contempt = 0;
        let mut publish = |info: &DepthInfo| {
            if let Ok(mut slots) = HELPER_LINES.lock() {
                if slots.len() <= thread_id {
                    slots.resize(thread_id + 1, (0, Vec::new()));
                }
                slots[thread_id] = (epoch, info.lines.to_vec());
            }
        };
        let _ = get_best_moves_multipv_impl(
            searcher,
            &mut game,
            max_depth,
            multi_pv.max(1),
            true,
            None,
            Some(&mut publish),
        );
        searcher.helper_epoch = 0;
    });
    HELPERS_LIVE.fetch_sub(1, std::sync::atomic::Ordering::Relaxed);
}

/// The main thread's eval-kind adoption, run before helpers start so that a kind change
/// clears the shared tables while nothing is searching them.
#[cfg(feature = "multithreading")]
pub(crate) fn adopt_main_eval_kind(game: &GameState, time_limit_ms: u128) {
    GLOBAL_SEARCHER.with(|cell| {
        let mut opt = cell.borrow_mut();
        let searcher = opt.get_or_insert_with(|| Searcher::new(time_limit_ms));
        searcher.thread_id = 0;
        searcher.adopt_eval_kind(game.eval_kind);
    });
}

pub(crate) fn get_best_move_threaded(
    game: &mut GameState,
    max_depth: usize,
    opt_time_ms: u128,
    max_time_ms: u128,
    silent: bool,
    thread_id: usize,
    is_soft_limit: bool,
) -> Option<(Move, i32, SearchStats)> {
    // Ensure fast per-color piece counts are in sync with the board
    game.recompute_piece_counts();
    // Initialize correction history hashes
    game.recompute_correction_hashes();

    GLOBAL_SEARCHER.with(|cell| {
        let mut opt = cell.borrow_mut();

        // Get or create the persistent searcher
        let searcher = current_searcher(&mut opt, max_time_ms);

        // If this is a helper thread, ensure it has a unique RNG state based on global seed
        if thread_id > 0 {
            // Helpers don't mutate global seed, but use it to seed their local RNG
            // We use wrapping_add to ensure deterministic variation per thread
            let base_seed = searcher.seed;
            searcher.rng = Prng::new(base_seed.wrapping_add(thread_id as u64));
        }

        searcher.thread_id = thread_id;

        searcher.adopt_eval_kind(game.eval_kind);
        searcher.new_search();

        // Update search parameters for this search
        searcher
            .hot
            .set_time_limits(opt_time_ms, max_time_ms, is_soft_limit);
        searcher.silent = silent;
        searcher.hot.timer.reset();

        // Set correction mode based on variant (zero overhead during search)
        searcher.move_rule_limit = game
            .game_rules
            .move_rule_limit
            .map_or(i32::MAX, |v| v as i32);
        searcher.contempt = CONTEMPT;

        let result = search_with_searcher(searcher, game, max_depth);
        let stats = build_search_stats(searcher);
        result.map(|(m, eval)| (m, eval, stats))
    })
}

/// Returns up to `multi_pv` best moves with their evaluations. At 1 this is
/// equivalent to `get_best_move`; above it, every root move is searched at each depth
/// and the top N kept.
pub fn get_best_moves_multipv(
    game: &mut GameState,
    max_depth: usize,
    opt_time_ms: u128,
    max_time_ms: u128,
    multi_pv: usize,
    silent: bool,
    is_soft_limit: bool,
) -> MultiPVResult {
    // Clear any stale stop request (check_time polls GLOBAL_STOP).
    GLOBAL_STOP.store(false, std::sync::atomic::Ordering::Relaxed);

    // Ensure fast per-color piece counts are in sync with the board
    game.recompute_piece_counts();
    // Initialize correction history hashes
    game.recompute_correction_hashes();

    let multi_pv = multi_pv.max(1);

    // Use persistent global searcher pattern:
    GLOBAL_SEARCHER.with(|cell| {
        let mut opt = cell.borrow_mut();

        // Get or create the persistent searcher
        let searcher = opt.get_or_insert_with(|| Searcher::new(max_time_ms));

        searcher.adopt_eval_kind(game.eval_kind);
        searcher.new_search();

        // Update search parameters for this search
        searcher
            .hot
            .set_time_limits(opt_time_ms, max_time_ms, is_soft_limit);
        searcher.silent = silent;
        searcher.hot.timer.reset();
        searcher.move_rule_limit = game
            .game_rules
            .move_rule_limit
            .map_or(i32::MAX, |v| v as i32);
        searcher.contempt = 0;

        // MultiPV = 1: Zero overhead path - just do normal search
        if multi_pv == 1 {
            let mut lines: Vec<PVLine> = Vec::with_capacity(1);
            if let Some((best_move, score)) = search_with_searcher(searcher, game, max_depth) {
                let pv = searcher.extract_pv_only(game, max_depth);
                // The last fully searched depth: seldepth is a different measure, and a
                // time stop leaves it at the interrupted iteration's reset value.
                let depth = searcher.completed_depth.clamp(1, max_depth.max(1));
                lines.push(PVLine {
                    mv: best_move,
                    score,
                    depth,
                    pv,
                });
            }
            let stats = build_search_stats(searcher);
            return MultiPVResult {
                lines,
                stats,
                shallow_best_changed: false,
                shallow_order: Vec::new(),
                deep_ref_scores: Vec::new(),
            };
        }

        // MultiPV > 1: Search with special root handling to collect multiple best moves
        get_best_moves_multipv_impl(searcher, game, max_depth, multi_pv, silent, None, None)
    })
}

/// Time-sliced MultiPV search, streaming a [`DepthInfo`] after every completed depth.
/// `slice_ms` is a hard time limit (0 = run to `max_depth`).
/// Call it repeatedly, passing `start_depth = last_reached + 1` so each slice resumes
/// rather than re-walking. The first iteration always completes, so a slice gains one.
pub fn analyse_position(
    game: &mut GameState,
    max_depth: usize,
    start_depth: usize,
    slice_ms: u128,
    multi_pv: usize,
    on_depth: DepthCallback,
) -> MultiPVResult {
    // Clear any stale stop request (a stop may have been written externally).
    GLOBAL_STOP.store(false, std::sync::atomic::Ordering::Relaxed);

    game.recompute_piece_counts();
    game.recompute_correction_hashes();

    let multi_pv = multi_pv.max(1);

    // Anything past the first slice resumes the same position, so the accumulated
    // heuristics are kept: a cold new_search() at a high depth would explode the
    // node count.
    let fresh = start_depth <= 1;

    GLOBAL_SEARCHER.with(|cell| {
        let mut opt = cell.borrow_mut();
        let searcher = opt.get_or_insert_with(|| Searcher::new(slice_ms));

        if fresh {
            searcher.adopt_eval_kind(game.eval_kind);
            searcher.new_search();
        } else {
            // Light per-slice reset: clear only the counters/flags that are scoped to a
            // single blocking call, preserving the search heuristics built up so far.
            searcher.hot.nodes = 0;
            searcher.hot.qnodes = 0;
            searcher.hot.seldepth = 0;
            searcher.hot.stopped = false;
            searcher.hot.min_depth_required = 1;
            searcher.hot.iter_start_ms = 0.0;
            searcher.hot.total_time_ms = 0.0;
        }
        // `check_time` cuts the search off mid-depth once the slice is used up. That never
        // varies a result: an interrupted depth is discarded, never streamed.
        let limit_ms = if slice_ms == 0 { u128::MAX } else { slice_ms };
        searcher.hot.set_time_limits(limit_ms, limit_ms, true);
        searcher.silent = true;
        searcher.thread_id = 0; // Main analysis thread owns node slot 0; helpers use 1..N.
        searcher.hot.timer.reset();
        searcher.move_rule_limit = game
            .game_rules
            .move_rule_limit
            .map_or(i32::MAX, |v| v as i32);
        searcher.contempt = 0;

        get_best_moves_multipv_impl(
            searcher,
            game,
            max_depth,
            multi_pv,
            true,
            Some(start_depth),
            Some(on_depth),
        )
    })
}

/// Swaps in a helper's lines when it wins the thread vote over the main analysis thread,
/// as Stockfish outputs its best thread's PV once a search ends.
#[cfg(feature = "multithreading")]
pub fn vote_analysis_lines(result: &mut MultiPVResult) {
    if let Some(lines) = voted_analysis_lines(&result.lines) {
        result.lines = lines;
    }
}

/// The winning helper's lines when one beats the main thread's `lines` in the thread
/// vote. Streamed depths go through it too: otherwise each depth shows the main thread
/// and each slice end the vote winner, and a shorter mate a helper proved flickers.
#[cfg(feature = "multithreading")]
pub fn voted_analysis_lines(lines: &[PVLine]) -> Option<Vec<PVLine>> {
    let epoch = HELPER_EPOCH.load(std::sync::atomic::Ordering::Relaxed);
    let main = lines.first()?;
    let as_vote = |line: &PVLine, thread_id: usize| ThreadResult {
        best_move: line.mv,
        score: line.score,
        completed_depth: line.depth,
        pv_length: line.pv.len(),
        nodes: 0,
        thread_id,
    };
    let slots = HELPER_LINES.lock().ok()?;
    let mut voters = vec![as_vote(main, 0)];
    let mut sources = vec![None];
    for (i, (e, helper)) in slots.iter().enumerate() {
        if *e == epoch
            && helper.len() == lines.len()
            && let Some(top) = helper.first()
        {
            voters.push(as_vote(top, i));
            sources.push(Some(helper));
        }
    }
    sources[select_best_thread(&voters)].cloned()
}

/// Sets the global seed and re-initializes the PRNG.
/// This affects subsequent calls to functions that use GLOBAL_SEARCHER.
pub fn set_global_params(seed: u64, noise_amp: Option<i32>) {
    GLOBAL_SEARCHER.with(|cell| {
        let mut opt = cell.borrow_mut();
        // Get or create the persistent searcher.
        // If not initialized, we use a default max_time (e.g. 1000) which will be updated later.
        let searcher = opt.get_or_insert_with(|| Searcher::new(1000));

        searcher.seed = seed;
        searcher.rng = Prng::new(seed);
        searcher.noise_amp = noise_amp.unwrap_or(0);
    });
}

/// Wall-target generation for lone-king conversions: without it the square that
/// builds a wall is not in the move list at all past sixteen squares, because only
/// checks escape the slider distance filter. Set per search, since the flag persists.
fn set_conversion_wall_targets(game: &GameState) {
    let bare_conversion = crate::evaluation::mop_up::active_mop_up(game).is_some_and(|(w, _)| {
        let defender = if w == PlayerColor::White {
            game.black_piece_count
        } else {
            game.white_piece_count
        };
        defender == 1
    });
    crate::moves::set_wall_targets(bare_conversion, &game.spatial_indices);
}

pub(crate) fn get_best_moves_multipv_impl(
    searcher: &mut Searcher,
    game: &mut GameState,
    max_depth: usize,
    multi_pv: usize,
    silent: bool,
    // When `Some`, resume iterative deepening at this depth instead of starting from 1
    // (relies on a warm TT from a previous slice of the same position). Used by analysis.
    resume_from_depth: Option<usize>,
    mut on_depth: Option<DepthCallback>,
) -> MultiPVResult {
    // Analysis start (streaming callback present): reset the per-thread node counters so the
    // aggregated NPS counts only this position's search, not retired helpers from the last one.
    #[cfg(feature = "multithreading")]
    if on_depth.is_some() && searcher.thread_id == 0 {
        reset_search_nodes();
    }

    game.recenter_windows();
    set_conversion_wall_targets(game);

    // Get all legal moves upfront (exact: bypasses the stale slider cache)
    let mut moves = MoveList::new();
    game.get_pseudo_legal_moves_into(&mut moves);
    if moves.is_empty() {
        let stats = build_search_stats(searcher);
        return MultiPVResult {
            lines: Vec::new(),
            stats,
            shallow_best_changed: false,
            shallow_order: Vec::new(),
            deep_ref_scores: Vec::new(),
        };
    }

    // Find legal moves only (filter pseudo-legal)
    let mut legal_root_moves: MoveList = MoveList::new();
    let mut fallback_move: Option<Move> = None;
    for m in moves {
        let undo = game.make_move(&m);
        let legal = !game.is_move_illegal();
        game.undo_move(&m, undo);
        if legal {
            if fallback_move.is_none() {
                fallback_move = Some(m);
            }
            legal_root_moves.push(m);
        }
    }

    if legal_root_moves.is_empty() {
        let stats = build_search_stats(searcher);
        return MultiPVResult {
            lines: Vec::new(),
            stats,
            shallow_best_changed: false,
            shallow_order: Vec::new(),
            deep_ref_scores: Vec::new(),
        };
    }

    // Analysis mode (the streaming `on_depth` callback) searches a forced move to full
    // depth; gameplay takes a deep exact TT score, else searches on a capped budget.
    if legal_root_moves.len() == 1 && on_depth.is_none() {
        let single = legal_root_moves[0];
        let timed = searcher.hot.time_limit_ms != u128::MAX;
        if let Some(score) = forced_move_score(searcher, game, &single, timed) {
            searcher.hot.last_root_score = if is_decisive(score) { 0 } else { score };
            let stats = build_search_stats(searcher);
            return MultiPVResult {
                lines: vec![PVLine {
                    mv: single,
                    score,
                    depth: 0,
                    pv: vec![single],
                }],
                stats,
                shallow_best_changed: false,
                shallow_order: vec![single],
                deep_ref_scores: Vec::new(),
            };
        }
        cap_forced_move_time(searcher);
    }

    // The mid-iteration stop and the no-new-depth rule read total_time_ms, which only
    // the single-PV loop set, so timed multi-PV ran to its hard maximum.
    if searcher.hot.total_time_ms == 0.0 && searcher.hot.optimum_time_ms < u128::MAX {
        searcher.hot.total_time_ms = searcher.hot.optimum_time_ms as f64;
    }

    let multi_pv = multi_pv.min(legal_root_moves.len());

    // Store (move, score, pv) for each root move at current depth
    let mut root_scores: Vec<(Move, i32, Vec<Move>)> = Vec::with_capacity(legal_root_moves.len());
    let mut best_lines: Vec<PVLine> = Vec::with_capacity(multi_pv);
    let mut shallow_best: Option<Move> = None;
    let mut shallow_order: Vec<Move> = Vec::new();
    let deep_ref_depth = deep_tactic_reference_depth(max_depth);
    let mut deep_ref_scores: Vec<(Move, i32)> = Vec::new();

    // A resumed analysis ("go deeper") takes the root order and lines its previous call
    // ended with, so the next depth starts ordered and aspirated as if it never stopped.
    if resume_from_depth.is_some_and(|d| d > 1)
        && let Some(saved) = searcher
            .analysis_resume
            .as_ref()
            .filter(|r| r.hash == game.hash)
    {
        let rank = |m: &Move| {
            saved
                .order
                .iter()
                .position(|o| o == m)
                .unwrap_or(usize::MAX)
        };
        legal_root_moves.sort_by_key(rank);
        best_lines = saved.lines.iter().take(multi_pv).cloned().collect();
    }

    // Resume point (analysis) takes precedence; otherwise Lazy SMP helper threads
    // start at staggered depths for search diversity.
    let start_depth = if let Some(resume) = resume_from_depth {
        resume.clamp(1, max_depth)
    } else if searcher.thread_id > 0 && searcher.thread_id % 2 == 1 {
        2.min(max_depth)
    } else {
        1
    };

    // Gameplay time management, which declines depths it likely can't finish. Analysis
    // (the streaming `on_depth` callback) spends its whole time, left to `check_time`.
    let time_managed = searcher.hot.time_limit_ms != u128::MAX && on_depth.is_none();

    // Iterative deepening
    for base_depth in start_depth..=max_depth {
        let depth = if searcher.thread_id > 0 && searcher.thread_id % 2 == 1 {
            (base_depth + 1).min(max_depth)
        } else {
            base_depth
        };

        searcher.reset_for_iteration();
        searcher.hot.iter_start_ms = searcher.hot.timer.elapsed_ms() as f64;
        searcher.hot.tot_best_move_changes /= 2.0;

        // Time check at start of each iteration - but always complete depth 1
        if searcher.hot.min_depth_required == 0 && time_managed {
            let elapsed = searcher.hot.timer.elapsed_ms() as f64;

            // Hard stop at maximum time
            if elapsed >= searcher.hot.maximum_time_ms as f64 {
                searcher.hot.stopped = true;
                break;
            }

            // Proactive stop: don't start a new iteration if we've used most of our time.
            // Use a threshold based on soft/hard limit (more conservative for hard limits).
            let proactive_threshold = if searcher.hot.is_soft_limit {
                0.76 // Stop at 76% of total_time for soft limits
            } else {
                0.60 // Stop at 60% for hard limits (leave some buffer)
            };

            if searcher.hot.total_time_ms > 0.0
                && elapsed > searcher.hot.total_time_ms * proactive_threshold
            {
                break;
            }
        }

        root_scores.clear();
        let root_in_check = enter_root_node(searcher, game, depth);

        // Track the MultiPV alpha threshold
        let mut multipv_alpha = -INFINITY;

        // Aspiration window logic
        let mut alpha = -INFINITY;
        let mut beta = INFINITY;

        // Only use aspiration if we have a previous best score and sufficient depth
        if depth >= 5 && !best_lines.is_empty() {
            let prev_score = best_lines[0].score;
            let window = aspiration_window();
            alpha = (prev_score - window).max(-INFINITY);
            beta = (prev_score + window).min(INFINITY);
        }

        // Search each root move (ordered by previous iteration's scores)
        for (move_idx, m) in legal_root_moves.iter().enumerate() {
            // Strict time check *before* searching each root move
            if searcher.hot.stopped {
                break;
            }

            let elapsed = searcher.hot.timer.elapsed_ms() as f64;

            // Hard stop at maximum time
            if searcher.hot.maximum_time_ms > 0 && elapsed > searcher.hot.maximum_time_ms as f64 {
                searcher.hot.stopped = true;
                break;
            }

            // Proactive stop at total_time - don't start new moves if time budget is exhausted
            if searcher.hot.total_time_ms > 0.0 && elapsed > searcher.hot.total_time_ms {
                searcher.hot.stopped = true;
                break;
            }

            let is_capture = game.is_en_passant(m)
                || game
                    .board
                    .get_piece(m.to.x, m.to.y)
                    .is_some_and(|p| !p.piece_type().is_neutral_type());
            // A level's own candidates keep full depth, so the reply that refutes a long
            // move is still seen; the reduction applies to long moves deeper in the tree.
            let child_depth = depth - 1;
            let victim = captured_type_at(game, m);
            let undo = game.make_move(m);
            let slots =
                enter_root_move(searcher, m, root_in_check, is_capture, victim, move_idx + 1);

            // For MultiPV, we need to search all moves to get their scores.
            // First move gets aspiration window (or full), others use PVS logic.
            let mut score;
            // Whether `score` is exact (came from a PV/full-window search).
            let exact;

            if move_idx == 0 {
                // first move: try aspiration window
                exact = true;
                score = -negamax(&mut NegamaxContext {
                    searcher,
                    game,
                    depth: child_depth,
                    ply: 1,
                    alpha: -beta,
                    beta: -alpha,
                    allow_null: true,
                    node_type: NodeType::PV,
                    was_null_move: false,
                    excluded_move: None,
                });

                // Fail Low or High -> Re-search with full window
                if (score <= alpha || score >= beta) && !searcher.hot.stopped {
                    score = -negamax(&mut NegamaxContext {
                        searcher,
                        game,
                        depth: child_depth,
                        ply: 1,
                        alpha: -INFINITY,
                        beta: INFINITY,
                        allow_null: true,
                        node_type: NodeType::PV,
                        was_null_move: false,
                        excluded_move: None,
                    });
                }
            } else if multipv_alpha == -INFINITY {
                // No K-th best score yet, so a scout window of -INFINITY
                // always "beats" it and forces the re-search anyway.
                score = -negamax(&mut NegamaxContext {
                    searcher,
                    game,
                    depth: child_depth,
                    ply: 1,
                    alpha: -INFINITY,
                    beta: INFINITY,
                    allow_null: true,
                    node_type: NodeType::PV,
                    was_null_move: false,
                    excluded_move: None,
                });
                exact = !searcher.hot.stopped;
            } else {
                // Use PVS for efficiency with MultiPV-aware alpha bound
                let target_alpha = multipv_alpha;

                score = -negamax(&mut NegamaxContext {
                    searcher,
                    game,
                    depth: child_depth,
                    ply: 1,
                    alpha: -target_alpha - 1,
                    beta: -target_alpha,
                    allow_null: true,
                    node_type: NodeType::Cut,
                    was_null_move: false,
                    excluded_move: None,
                });

                exact = score > target_alpha && !searcher.hot.stopped;
                if exact {
                    // Re-search with full window to get accurate score
                    score = -negamax(&mut NegamaxContext {
                        searcher,
                        game,
                        depth: child_depth,
                        ply: 1,
                        alpha: -INFINITY,
                        beta: INFINITY,
                        allow_null: true,
                        node_type: NodeType::PV,
                        was_null_move: false,
                        excluded_move: None,
                    });
                } else if target_alpha != -INFINITY {
                    // The move failed to beat the K-th best: `score` is only an upper bound.
                    // Clamp it below target_alpha so it can never tie with an exactly-searched top-K move.
                    score = score.min(target_alpha - 1);
                }
            };

            game.undo_move(m, undo);
            leave_root_move(searcher, slots);

            if !searcher.hot.stopped {
                let mut pv = Vec::with_capacity(searcher.pv_length[1] + 1);
                pv.push(*m);
                if exact {
                    // Only valid right after a PV search; otherwise ply 1's triangular
                    // row still belongs to an earlier root move and would attach a
                    // garbage continuation.
                    let child_base = MAX_PLY; // ply 1 base offset
                    for i in 0..searcher.pv_length[1] {
                        if let Some(pv_move) = searcher.pv_table[child_base + i] {
                            pv.push(pv_move);
                        }
                    }
                }
                root_scores.push((*m, score, pv));
                if root_scores.len() == 1 {
                    searcher.hot.root_score = score;
                }

                // Update multipv_alpha: The threshold to beat is the K-th best score found so far.
                if root_scores.len() >= multi_pv {
                    let mut sorted_scores: Vec<i32> =
                        root_scores.iter().map(|(_, s, _)| *s).collect();
                    sorted_scores.sort_unstable_by(|a, b| b.cmp(a)); // Descending
                    if let Some(&kth_best) = sorted_scores.get(multi_pv - 1) {
                        multipv_alpha = kth_best;
                    }
                }
            }
        }

        if searcher.hot.stopped && root_scores.is_empty() {
            break;
        }
        if let Some(top) = root_scores.iter().map(|r| r.1).max() {
            searcher.hot.root_score = top;
        }

        // A depth interrupted mid-way only scored some root moves, and committing
        // those would shrink the MultiPV set, so the previous complete depth's lines
        // are kept instead. The very first results are the one exception.
        let depth_completed = !searcher.hot.stopped;

        if depth_completed || best_lines.is_empty() {
            root_scores.sort_unstable_by(|a, b| b.1.cmp(&a.1));
            if depth == 2 {
                shallow_best = root_scores.first().map(|entry| entry.0);
                shallow_order.clear();
                shallow_order.extend(root_scores.iter().map(|entry| entry.0));
            }
            if depth == deep_ref_depth {
                deep_ref_scores.clear();
                deep_ref_scores.extend(root_scores.iter().map(|entry| (entry.0, entry.1)));
            }

            // A mate we proved at an earlier depth is kept over this depth's longer or
            // non-mating result, and its move is searched first next.
            let forgotten_mate = best_lines.first().is_some_and(|b| {
                is_win(b.score)
                    && root_scores
                        .first()
                        .is_none_or(|r| r.1.abs() < b.score.abs())
            });

            // Reorder legal_root_moves by this iteration's scores for better PVS efficiency
            // at the next depth - the previous best move will be searched first
            legal_root_moves.clear();
            for (mv, _, _) in &root_scores {
                legal_root_moves.push(*mv);
            }
            if forgotten_mate
                && let Some(kept) = best_lines.first().map(|b| b.mv)
                && let Some(i) = legal_root_moves.iter().position(|m| *m == kept)
            {
                legal_root_moves[..=i].rotate_right(1);
            }

            // Update best_lines with results from this depth. Triangular-table PVs
            // are often truncated by TT cutoffs, so extend each displayed line by
            // walking TT moves toward the full search depth.
            // The best line is the PV the next iteration's PV nodes follow.
            searcher.prev_iteration_pv.clear();
            if forgotten_mate {
                let kept = &best_lines[0].pv;
                searcher
                    .prev_iteration_pv
                    .extend(kept.iter().take(MAX_PLY).copied());
            } else if let Some((_, _, pv)) = root_scores.first() {
                searcher
                    .prev_iteration_pv
                    .extend(pv.iter().take(MAX_PLY).copied());
            }

            if !forgotten_mate {
                best_lines.clear();
            }
            for (mv, score, pv) in root_scores
                .iter()
                .take(multi_pv)
                .filter(|_| !forgotten_mate)
            {
                let mut pv = pv.clone();
                searcher.extend_pv_with_tt(game, &mut pv, depth);
                best_lines.push(PVLine {
                    mv: *mv,
                    score: *score,
                    depth: depth.min(searcher.hot.seldepth.max(1)),
                    pv,
                });
            }

            if !silent {
                searcher.print_multi_pv_depth(depth, &best_lines);
            }
            if depth_completed && on_depth.is_some() {
                searcher.analysis_resume = Some(AnalysisResume {
                    hash: game.hash,
                    order: legal_root_moves.to_vec(),
                    lines: best_lines.clone(),
                });
            }

            // Only stream a completed depth to the analysis UI (a partial first depth
            // is committed above for correctness but not emitted, to avoid a flicker).
            if depth_completed && let Some(cb) = on_depth.as_deref_mut() {
                let time_ms = searcher.hot.timer.elapsed_ms();
                #[cfg(feature = "multithreading")]
                let hashfull = if let Some(tt) = SHARED_TT.get() {
                    tt.fill_permille()
                } else {
                    searcher.tt.fill_permille()
                };
                #[cfg(not(feature = "multithreading"))]
                let hashfull = searcher.tt.fill_permille();

                // Publish this thread's latest count first, then sum every slot.
                #[cfg(feature = "multithreading")]
                let report_nodes = {
                    publish_thread_nodes(searcher.thread_id, searcher.hot.nodes);
                    aggregate_search_nodes()
                };
                #[cfg(not(feature = "multithreading"))]
                let report_nodes = searcher.hot.nodes;

                cb(&DepthInfo {
                    depth,
                    seldepth: searcher.hot.seldepth,
                    nodes: report_nodes,
                    qnodes: searcher.hot.qnodes,
                    nps: if time_ms > 0 {
                        (report_nodes as u128 * 1000) / time_ms
                    } else {
                        0
                    },
                    time_ms,
                    hashfull,
                    lines: &best_lines,
                });
            }

            searcher.prev_score = if !root_scores.is_empty() {
                root_scores[0].1
            } else {
                -INFINITY
            };
        }
        searcher.hot.min_depth_required = 0;

        // A mate score is no stop condition, since a deeper search may find a shorter
        // mate. Only bail once every shown line mates within 3 plies, and only under
        // time management.
        let mate_resolved = time_managed && !best_lines.is_empty() && {
            let worst = best_lines.last().unwrap().score;
            let best = best_lines[0].score;
            worst >= mate_in(3) || best == mated_in(2)
        };
        if mate_resolved {
            break;
        }

        // Soft time limit check - don't start next iteration if past 50%
        if time_managed {
            let elapsed = searcher.hot.timer.elapsed_ms();
            if elapsed >= searcher.hot.time_limit_ms / 2 {
                break;
            }
        }
    }

    // A forced move's capped budget can run out before depth 1 commits a line; a
    // position with a legal move must still answer with one.
    if best_lines.is_empty()
        && let Some(m) = fallback_move
    {
        let score = forced_move_score(searcher, game, &m, false).unwrap_or(0);
        best_lines.push(PVLine {
            mv: m,
            score,
            depth: 0,
            pv: vec![m],
        });
    }

    // Update PV table with best move for stats
    if !best_lines.is_empty() {
        searcher.pv_table[0] = Some(best_lines[0].mv);
        searcher.pv_length[0] = 1;
    }

    let stats = build_search_stats(searcher);
    let shallow_best_changed = shallow_best
        .zip(best_lines.first().map(|line| line.mv))
        .is_some_and(|(shallow, final_best)| shallow != final_best);
    MultiPVResult {
        lines: best_lines,
        stats,
        shallow_best_changed,
        shallow_order,
        deep_ref_scores,
    }
}

pub fn negamax_node_count_for_depth(game: &mut GameState, depth: usize) -> u64 {
    // Ensure fast per-color piece counts are in sync with the board
    game.recompute_piece_counts();
    // Initialize correction history hashes
    game.recompute_correction_hashes();

    let mut searcher = Searcher::new(u128::MAX);
    searcher.reset_for_iteration();
    searcher.tt.clear();

    // Generate and filter legal moves (exact: bypasses the stale slider cache)
    let mut moves = MoveList::new();
    game.get_pseudo_legal_moves_into(&mut moves);
    let mut legal_moves: MoveList = MoveList::new();
    for m in moves {
        let undo = game.make_move(&m);
        let legal = !game.is_move_illegal();
        game.undo_move(&m, undo);
        if legal {
            legal_moves.push(m);
        }
    }

    let _ = negamax_root(
        &mut searcher,
        game,
        depth,
        -INFINITY,
        INFINITY,
        &mut legal_moves,
    );
    searcher.hot.nodes
}

/// Root negamax - special handling for root node
/// Ply-0 slots a root move fills for its children, saved to restore once it returns.
struct RootMoveSlots {
    prev_move: (usize, usize),
    mv: Option<Move>,
    piece: u8,
    in_check: bool,
    capture: bool,
}

/// Slot 0's context, exactly as the interior loop fills its own ply. Without it every
/// reply to a root move is ordered and reduced with no continuation history, the
/// fail-low credit never reaches the root move, and qsearch sees no recapture.
fn enter_root_move(
    searcher: &mut Searcher,
    m: &Move,
    in_check: bool,
    is_capture: bool,
    victim: u8,
    count: usize,
) -> RootMoveSlots {
    let slots = RootMoveSlots {
        prev_move: searcher.prev_move_stack[0],
        mv: searcher.move_history[0].take(),
        piece: searcher.moved_piece_history[0],
        in_check: searcher.in_check_history[0],
        capture: searcher.capture_history_stack[0],
    };
    searcher.prev_move_stack[0] = (hash_move_from(m), hash_move_dest(m));
    searcher.root_played = Some(*m);
    searcher.move_history[0] = Some(*m);
    searcher.moved_piece_history[0] = m.piece.piece_type() as u8;
    searcher.in_check_history[0] = in_check;
    searcher.capture_history_stack[0] = is_capture;
    searcher.captured_type_stack[0] = victim;
    searcher.move_count_stack[0] = count.min(u16::MAX as usize) as u16;
    // Read by the reply for evaluation smoothing and its hindsight depth adjustment.
    let (side, pt) = (hist_color(m.piece.color()), m.piece.piece_type() as usize);
    searcher.stat_score_stack[0] = searcher.history[side][pt][hash_move_dest(m)];
    searcher.reduction_stack[0] = 0;
    slots
}

fn leave_root_move(searcher: &mut Searcher, slots: RootMoveSlots) {
    searcher.prev_move_stack[0] = slots.prev_move;
    searcher.move_history[0] = slots.mv;
    searcher.moved_piece_history[0] = slots.piece;
    searcher.in_check_history[0] = slots.in_check;
    searcher.capture_history_stack[0] = slots.capture;
}

/// The per-iteration root state a ply-0 negamax node would set: PV following, the
/// ttPv flag, the grandchild slots it would clear, and the root static eval. Returns
/// whether the root is in check.
fn enter_root_node(searcher: &mut Searcher, game: &GameState, depth: usize) -> bool {
    searcher.pv_length[0] = 0;
    searcher.follow_pv[0] = true;
    searcher.tt_pv_stack[0] = true;
    searcher.hot.root_depth = depth;
    // Stockfish's seekMate bar 750 + 220000/d^2 (depth term rescaled to our 100 pawn),
    // its base raised to 3000 so ordinary winning positions keep their full search.
    let d = depth.max(1) as i32;
    searcher.hot.seek_mate_min = 3000 + 105_770 / (d * d);
    searcher.cutoff_cnt[2] = 0;
    searcher.stat_score_stack[2] = 0;
    searcher.stat_score_stack[4] = 0;
    let in_check = game.is_in_check();
    // negamax never runs at ply 0, so without this the ply-1 worsening and ply-2
    // improving tests compare against a zero root eval, i.e. against the score's sign.
    searcher.eval_stack[0] = if in_check {
        0
    } else {
        let root_raw = evaluate(game);
        searcher.adjusted_eval(game, root_raw, 0)
    };
    in_check
}

fn negamax_root(
    searcher: &mut Searcher,
    game: &mut GameState,
    depth: usize,
    mut alpha: i32,
    beta: i32,
    moves: &mut MoveList,
) -> i32 {
    // Save original alpha for TT flag determination
    let alpha_orig = alpha;

    let in_check = enter_root_node(searcher, game, depth);

    let hash = game.hash;
    let mut tt_move: Option<Move> = None;

    // Probe TT for best move from previous search (uses shared TT if configured)
    // Pass half-move clock directly for score adjustment:
    let rule50_count = game.halfmove_clock;
    if let Some(res) = probe_tt_with_shared(
        searcher,
        &ProbeContext {
            hash,
            alpha,
            beta,
            depth,
            ply: 0,
            rule50_count,
            rule_limit: searcher.move_rule_limit,
        },
    ) {
        tt_move = res.best_move;
    }
    // A mate kept over a later depth's result is searched first, as Stockfish moves it
    // to the front of rootMoves.
    if let Some(front) = searcher.root_front.filter(|f| moves.contains(f)) {
        tt_move = Some(front);
    }

    // Reorders `moves` in place, TT move first then by score, so the next iteration
    // inherits the ordering.
    sort_moves_root(searcher, game, moves, &tt_move);

    let mut best_score = -INFINITY;
    let mut best_move: Option<Move> = None;
    let mut legal_moves = 0;

    // As in `negamax`: moves another thread is searching come last.
    let mut order: std::collections::VecDeque<(usize, usize)> =
        (0..moves.len()).map(|i| (i, 0)).collect();
    while let Some((move_idx, put_no)) = order.pop_front() {
        let m = &moves[move_idx];
        // Skip excluded moves (for MultiPV subsequent passes)
        if !searcher.excluded_moves.is_empty() {
            let coords = (m.from.x, m.from.y, m.to.x, m.to.y);
            if searcher.excluded_moves.contains(&coords) {
                continue;
            }
        }

        #[cfg(feature = "multithreading")]
        let split_key = (legal_moves > 0 && split::on()).then(|| split::key(hash, m, depth));
        #[cfg(feature = "multithreading")]
        if put_no == 0 && split_key.is_some_and(split::is_busy) {
            legal_moves += 1;
            order.push_back((move_idx, legal_moves));
            continue;
        }
        #[cfg(feature = "multithreading")]
        if let Some(v) = split_key.and_then(|k| split::failed_low(k, searcher.thread_id, alpha)) {
            if put_no == 0 {
                legal_moves += 1;
            }
            if v > best_score {
                best_score = v;
                best_move = Some(*m);
            }
            continue;
        }

        let nodes_before_move = searcher.hot.nodes;

        let root_is_capture = game.is_en_passant(m)
            || game
                .board
                .get_piece(m.to.x, m.to.y)
                .is_some_and(|p| !p.piece_type().is_neutral_type());
        let root_piece = m.piece.piece_type();
        // Read before the move: making it changes the pawn hash the history is keyed by.
        let root_hist = {
            let idx = hash_move_dest(m);
            let ph = (game.pawn_hash & PAWN_HISTORY_MASK) as usize;
            searcher.history[hist_color(m.piece.color())][root_piece as usize][idx]
                + searcher.pawn_hist(ph, root_piece as usize, idx)
        };

        let victim = captured_type_at(game, m);
        let undo = game.make_move(m);
        if put_no == 0 {
            legal_moves += 1;
        }
        let move_no = if put_no > 0 { put_no } else { legal_moves };
        let slots = enter_root_move(searcher, m, in_check, root_is_capture, victim, move_no);

        let score;
        if legal_moves == 1 {
            // Full window search for first legal move
            score = -negamax(&mut NegamaxContext {
                searcher,
                game,
                depth: depth - 1,
                ply: 1,
                alpha: -beta,
                beta: -alpha,
                allow_null: true,
                node_type: NodeType::PV,
                was_null_move: false,
                excluded_move: None,
            });
        } else {
            // Late quiet root moves are reduced, never pruned: one that beats alpha is
            // re-searched at full depth, so the root cannot lose its best move to it.
            // 8x8 Chess and Pawn Horde have few root moves and their own tuned
            // evaluators; they keep full depth.
            let root_r = if depth >= 3
                && !matches!(
                    game.eval_kind,
                    crate::evaluation::eval_kind::EvalKind::Chess
                        | crate::evaluation::eval_kind::EvalKind::PawnHorde
                )
                && move_no >= 4
                && !in_check
                && !root_is_capture
                && m.promotion.is_none()
                && !game.is_in_check()
            {
                // History moves it as in the interior: a move that keeps producing
                // cutoffs is reduced less, a known failure more.
                (get_lmr(depth, move_no) - 1 - root_hist / 4096).clamp(0, depth as i32 - 2)
                    as usize
            } else {
                0
            };
            #[cfg(feature = "multithreading")]
            if let Some(k) = split_key {
                split::start(k);
            }
            // PVS: Null window first, then re-search if it improves alpha
            searcher.reduction_stack[0] = root_r as i32;
            let mut s = -negamax(&mut NegamaxContext {
                searcher,
                game,
                depth: depth - 1 - root_r,
                ply: 1,
                alpha: -alpha - 1,
                beta: -alpha,
                allow_null: true,
                node_type: NodeType::Cut,
                was_null_move: false,
                excluded_move: None,
            });
            searcher.reduction_stack[0] = 0;
            if root_r > 0 && s > alpha {
                s = -negamax(&mut NegamaxContext {
                    searcher,
                    game,
                    depth: depth - 1,
                    ply: 1,
                    alpha: -alpha - 1,
                    beta: -alpha,
                    allow_null: true,
                    node_type: NodeType::Cut,
                    was_null_move: false,
                    excluded_move: None,
                });
            }
            if s > alpha && s < beta {
                s = -negamax(&mut NegamaxContext {
                    searcher,
                    game,
                    depth: depth - 1,
                    ply: 1,
                    alpha: -beta,
                    beta: -alpha,
                    allow_null: true,
                    node_type: NodeType::PV,
                    was_null_move: false,
                    excluded_move: None,
                });
            }
            score = s;
            #[cfg(feature = "multithreading")]
            if let Some(k) = split_key {
                split::finish(k, searcher.thread_id, s, alpha, searcher.hot.stopped);
            }
        }

        game.undo_move(m, undo);
        leave_root_move(searcher, slots);

        if searcher.hot.stopped {
            return best_score;
        }
        if legal_moves == 1 {
            searcher.hot.root_score = score;
        }

        if score > best_score {
            best_score = score;
            best_move = Some(*m);
        }

        if legal_moves == 1 || score > alpha {
            searcher.best_move_root = Some(*m);
            searcher.pv_table[0] = Some(*m);
            let child_len = searcher.pv_length[1];
            let child_base = MAX_PLY;
            for j in 0..child_len {
                searcher.pv_table[1 + j] = searcher.pv_table[child_base + j];
            }
            searcher.pv_length[0] = child_len + 1;

            if score > alpha {
                alpha = score;
            }
        }

        // Accumulated across iterations so it is comparable to the cumulative node
        // count it divides; a single iteration never reaches the effort threshold.
        // Recorded before the cutoff so a move-0 fail-high still counts.
        if move_idx == 0 {
            searcher.hot.best_move_nodes += searcher.hot.nodes - nodes_before_move;
        }

        if alpha >= beta {
            break;
        }
    }

    // Checkmate, stalemate, or loss by capture-based variants
    if legal_moves == 0 {
        // Determine if this is a loss:
        // 1. In check AND must escape check (our win condition is checkmate) → checkmate
        // 2. No pieces left (relevant for allpiecescaptured variants) → loss
        let checkmate = in_check && game.must_escape_check();
        let no_pieces = !game.has_pieces(game.turn);
        return if checkmate || no_pieces {
            -MATE_VALUE
        } else {
            0 // Stalemate
        };
    }

    // Store in TT with correct flag based on original alpha
    let tt_data_bound = if best_score <= alpha_orig {
        TTFlag::UpperBound
    } else if best_score >= beta {
        TTFlag::LowerBound
    } else {
        TTFlag::Exact
    };
    let tt_best_move = searcher.pv_table[0].or(best_move);
    store_tt_with_shared(
        searcher,
        &StoreContext {
            hash,
            depth,
            flag: tt_data_bound,
            score: best_score,
            static_eval: INFINITY + 1, // Not computed at root normally, or already stored
            is_pv: true,
            best_move: tt_best_move,
            ply: 0,
        },
    );

    // Stockfish re-sorts rootMoves after each root search, so its rootMoves[0].score
    // becomes the best move's score.
    searcher.hot.root_score = best_score;
    best_score
}

/// Main negamax with alpha-beta pruning
/// Whether another allowed promotion piece moves everywhere `pt` does (queen over rook
/// and bishop, amazon over every Q/R/B/N compound): same squares, so never worse.
fn promotion_dominated(pt: PieceType, allowed: u32) -> bool {
    use PieceType::*;
    let has = |a: PieceType| allowed & (1 << a as u32) != 0;
    match pt {
        Rook | Bishop => {
            has(Queen)
                || has(Amazon)
                || (pt == Rook && has(Chancellor))
                || (pt == Bishop && has(Archbishop))
        }
        Knight => has(Amazon) || has(Chancellor) || has(Archbishop),
        Queen | Chancellor | Archbishop => has(Amazon),
        _ => false,
    }
}

/// Credits a best quiet in the history tables and penalizes the other quiets tried.
#[allow(clippy::too_many_arguments)]
fn update_quiet_best_stats(
    searcher: &mut Searcher,
    pawn_hash: u64,
    m: &Move,
    quiets_searched: &[Move],
    ply: usize,
    depth: usize,
    in_check: bool,
) {
    // Credit the quiet that cut off, and penalize the quiets tried before it.
    let idx = hash_move_dest(m);
    let bonus =
        (history_bonus_base() * depth as i32 - history_bonus_sub()).min(history_bonus_cap());

    searcher.update_history(m.piece.color(), m.piece.piece_type(), idx, bonus);
    searcher.update_pawn_history(
        pawn_hash,
        m.piece.piece_type(),
        idx,
        bonus * pawn_history_bonus_scale(),
    );

    searcher.update_low_ply_history(ply, low_ply_key(m), bonus);

    // The quiets a cutoff beat are pushed down harder than it is pushed up.
    let malus = bonus * 5 / 4;

    for quiet in quiets_searched {
        let qidx = hash_move_dest(quiet);
        if quiet.piece.piece_type() == m.piece.piece_type() && qidx == idx {
            continue;
        }
        searcher.update_history(quiet.piece.color(), quiet.piece.piece_type(), qidx, -malus);
        searcher.update_pawn_history(
            pawn_hash,
            quiet.piece.piece_type(),
            qidx,
            -malus * pawn_history_malus_scale(),
        );
        // A quiet sharing the cutoff move's key would cancel its bonus.
        let qkey = low_ply_key(quiet);
        if qkey != low_ply_key(m) {
            searcher.update_low_ply_history(ply, qkey, -malus);
        }
    }

    // Killer move heuristic (for non-captures).
    // Skip when the move is already killer[0], so a repeated cutoff
    // move doesn't shift a duplicate into killer[1] and kill that slot.
    // A quiet promotion is never tried as a killer, so it would only evict one.
    let already_killer0 = searcher.killers[ply][0]
        .is_some_and(|k| k.from == m.from && k.to == m.to && k.promotion == m.promotion);
    // An evasion is no killer for a sibling that is not in check.
    if !already_killer0 && m.promotion.is_none() && !in_check {
        searcher.killers[ply][1] = searcher.killers[ply][0];
        searcher.killers[ply][0] = Some(*m);
    }

    // Countermove heuristic. The destination is truncated to i32 here and
    // at the read site alike, so a false match needs a 2^32 coordinate gap,
    // which the far-escape shell (+/-4063) keeps out of reach.
    if ply > 0 && searcher.plies_from_null[ply] != 1 && m.promotion.is_none() {
        let (prev_from_hash, prev_to_hash) = searcher.prev_move_stack[ply - 1];
        if prev_from_hash < 256 && prev_to_hash < 256 {
            searcher.countermoves[hist_color(m.piece.color())][prev_from_hash][prev_to_hash] =
                (m.piece.piece_type() as u8, m.to.x as i32, m.to.y as i32);
        }
    }

    // Continuation history update
    // Only update offsets 1, 2, 4
    let offsets = [1usize, 2, 4];
    const CONT_WEIGHTS: [i32; 3] = [1024, 712, 410];

    for (idx, &plies_ago) in offsets.iter().enumerate() {
        if in_check && plies_ago > 2 {
            break;
        }
        if ply >= plies_ago
            && let Some(ref prev_move) = searcher.move_history[ply - plies_ago]
        {
            let prev_piece = searcher.moved_piece_history[ply - plies_ago] as usize;
            if prev_piece < 32 {
                let prev_to_hash = hash_coord_16(prev_move.to.x, prev_move.to.y);
                let prev_ic = searcher.in_check_history[ply - plies_ago] as usize;
                let prev_cap = searcher.capture_history_stack[ply - plies_ago] as usize;

                // Update all searched quiets (best with bonus, others with malus)
                for quiet in quiets_searched {
                    let q_from_hash = hash_coord_16(quiet.from.x, quiet.from.y);
                    let q_to_hash = hash_coord_16(quiet.to.x, quiet.to.y);
                    let is_best = quiet.from == m.from && quiet.to == m.to;

                    let slot = idx + 3 * hist_color(quiet.piece.color());
                    let entry = &mut searcher.cont_history[slot][prev_cap][prev_ic][prev_piece]
                        [prev_to_hash][q_from_hash][q_to_hash];

                    let adj = if is_best {
                        bonus.min(history_bonus_cap())
                    } else {
                        -malus
                    };
                    let weighted_adj = (adj * CONT_WEIGHTS[idx]) / 1024;

                    // Use gravity-based update
                    let cur = *entry as i32;
                    *entry = (cur + weighted_adj - ((cur * weighted_adj.abs()) >> 14)) as i16;
                }
            }
        }
    }
}

/// The type a move captures, read before it is made; u8::MAX when it captures nothing.
fn captured_type_at(game: &GameState, m: &Move) -> u8 {
    if game.is_en_passant(m) {
        return PieceType::Pawn as u8;
    }
    game.board
        .get_piece(m.to.x, m.to.y)
        .map_or(u8::MAX, |p| p.piece_type() as u8)
}

/// A deep TT cutoff is taken only if the TT move's own entry agrees which side of beta
/// the line lands on; a disagreement means one of them is stale (Stockfish).
fn tt_cut_refuted_by_child(
    searcher: &Searcher,
    game: &mut GameState,
    tt_move: Option<Move>,
    tt_s: i32,
    beta: i32,
    depth: usize,
    ply: usize,
) -> bool {
    let Some(m) = tt_move else {
        return false;
    };
    if depth < 8 || is_decisive(tt_s) || !StagedMoveGen::is_pseudo_legal(game, &m) {
        return false;
    }
    let undo = game.make_move(&m);
    let child = if game.is_move_illegal() {
        None
    } else {
        probe_tt_with_shared(
            searcher,
            &ProbeContext {
                hash: game.hash,
                alpha: -beta,
                beta: -beta + 1,
                depth: 0,
                ply: ply + 1,
                rule50_count: game.halfmove_clock,
                rule_limit: searcher.move_rule_limit,
            },
        )
    };
    game.undo_move(&m, undo);
    match child {
        Some(res) if res.tt_score != INFINITY + 1 && res.flag != TTFlag::None => {
            (tt_s >= beta) != (-res.tt_score >= beta)
        }
        _ => false,
    }
}

fn negamax(ctx: &mut NegamaxContext) -> i32 {
    let searcher = &mut *ctx.searcher;
    let game = &mut *ctx.game;
    let depth = ctx.depth;
    let ply = ctx.ply;
    let mut alpha = ctx.alpha;
    let mut beta = ctx.beta;
    let allow_null = ctx.allow_null;
    let node_type = ctx.node_type;

    // Node type classification for search behavior
    let is_pv = node_type == NodeType::PV;
    let cut_node = node_type == NodeType::Cut;
    let all_node = !is_pv && !cut_node;

    // Claim this ply's triangular row before any early return. Quiescence never
    // writes the table, so a leaf that returned with a stale row here used to hand
    // its parent an earlier sibling's continuation to copy onto the real PV.
    searcher.pv_length[ply] = 0;

    // Leaf node: transition to quiescence search
    if depth == 0 {
        return quiescence(searcher, game, ply, 0, alpha, beta, node_type);
    }

    // Cap depth to prevent overflow
    let mut depth = depth.min(MAX_PLY - 1);

    // Safety check
    if ply >= MAX_PLY - 1 {
        let prev_move_idx = if ply > 0 {
            let (from_hash, to_hash) = searcher.prev_move_stack[ply - 1];
            (from_hash << 4) ^ to_hash
        } else {
            0
        };
        return searcher.adjusted_eval(game, evaluate(game), prev_move_idx);
    }

    // Check if we have an upcoming move that draws by repetition
    let draw_val = value_draw(searcher.hot.nodes) + draw_contempt(searcher.contempt, ply);
    if ply > 0 && alpha < draw_val && game.upcoming_repetition(ply) {
        if draw_val >= beta {
            return draw_val;
        }
        alpha = alpha.max(draw_val);
    }

    // Initialize node state
    let in_check = game.is_in_check();
    searcher.hot.nodes += 1;
    // The slider candidate cache is never invalidated per move; a periodic clear
    // bounds how long a list built for a vanished position can hide a defence.
    if searcher.hot.nodes & SLIDER_CACHE_CLEAR_MASK == 0 {
        game.spatial_indices.slider_cache.borrow_mut().clear();
    }
    // Initialize cutoff count for grandchild ply
    if ply + 2 < MAX_PLY {
        searcher.cutoff_cnt[ply + 2] = 0;
        searcher.stat_score_stack[ply + 2] = 0;
    }
    if ply + 4 < MAX_PLY {
        searcher.stat_score_stack[ply + 4] = 0;
    }

    // Update plies_from_null stack (for is_shuffling detection)
    // If previous move was null, reset count to 0. Otherwise increment.
    let prev_plies = if ctx.was_null_move {
        0
    } else if ply > 0 {
        searcher.plies_from_null[ply - 1]
    } else {
        255 // Root assumption (no recent null move)
    };
    searcher.plies_from_null[ply] = prev_plies.saturating_add(1);

    // Time management and selective depth tracking
    if searcher.check_time() {
        return 0;
    }
    if is_pv && ply > searcher.hot.seldepth {
        searcher.hot.seldepth = ply;
    }

    // Non-root node: check for draws and mate distance pruning
    if ply > 0 {
        // Draw by fifty-move rule or repetition
        if game.is_draw(ply, in_check) {
            return value_draw(searcher.hot.nodes) + draw_contempt(searcher.contempt, ply);
        }

        // Royal capture loss: if our king was just captured (RoyalCapture/AllRoyalsCaptured variants)
        if game.has_lost_by_royal_capture() {
            return -MATE_VALUE + ply as i32;
        }

        // Mate distance pruning: if we already found a faster mate, prune
        alpha = alpha.max(mated_in(ply));
        beta = beta.min(mate_in(ply + 1));
        if alpha >= beta {
            return alpha;
        }
    }

    // Save original bounds for TT flag determination
    let alpha_orig = alpha;
    let beta_orig = beta;

    // Track reduction from parent ply for hindsight adjustment
    let prior_reduction = if ply > 0 {
        let r = searcher.reduction_stack[ply - 1];
        searcher.reduction_stack[ply - 1] = 0;
        r
    } else {
        0
    };

    // Transposition table probe for hash move and potential cutoff
    let hash = game.hash;
    let rule50_count = game.halfmove_clock;
    let tt_probe = probe_tt_with_shared(
        searcher,
        &ProbeContext {
            hash,
            alpha,
            beta,
            depth,
            ply,
            rule50_count,
            rule_limit: searcher.move_rule_limit,
        },
    );

    let (tt_hit_node, tt_move, tt_value, tt_data_static_eval, tt_data_depth, tt_pv, tt_data_bound) =
        if let Some(res) = tt_probe {
            (
                true,
                res.best_move,
                // An eval-only entry stores score 0 under TTFlag::None. Every other
                // consumer masks it away against a bound bit, but ProbCut's gate reads
                // the bare value and would treat that 0 as a real "below beta" bound.
                if res.tt_score == INFINITY + 1 || res.flag == TTFlag::None {
                    None
                } else {
                    Some(res.tt_score)
                },
                res.eval,
                res.depth,
                res.is_pv,
                res.flag,
            )
        } else {
            (false, None, None, INFINITY + 1, 0, false, TTFlag::None)
        };

    // Check if TT move is a capture (for RFP and Singular Extensions)
    let tt_capture = if let Some(m) = tt_move {
        game.board.is_occupied(m.to.x, m.to.y)
            || (game
                .en_passant
                .is_some_and(|ep| ep.square == m.to && m.piece.piece_type() == PieceType::Pawn))
    } else {
        false
    };

    // A position no checkmate can ever come from is scored like a tablebase draw:
    // exact, stored deep, before any static eval or correction can touch it.
    if ply > 0
        && ctx.excluded_move.is_none()
        && crate::evaluation::insufficient_material::is_dead_draw(game)
    {
        store_tt_with_shared(
            searcher,
            &StoreContext {
                hash,
                depth: (depth + 6).min(MAX_PLY - 1),
                flag: TTFlag::Exact,
                score: 0,
                static_eval: INFINITY + 1,
                is_pv: tt_pv,
                best_move: None,
                ply,
            },
        );
        return 0;
    }

    // Static evaluation for pruning decisions
    let prev_move_idx = if ply > 0 {
        let (from_hash, to_hash) = searcher.prev_move_stack[ply - 1];
        (from_hash << 4) ^ to_hash
    } else {
        0
    };

    let (mut static_eval, raw_eval) = if in_check {
        // When in check, use previous ply's evaluation
        let prev_eval = if ply >= 2 {
            searcher.eval_stack[ply - 2]
        } else {
            0
        };
        (prev_eval, prev_eval)
    } else {
        // Use stored TT evaluation if available, otherwise compute it
        let mut raw = tt_data_static_eval;
        if raw == INFINITY + 1 {
            raw = evaluate(game);

            // Store the computed evaluation in TT immediately
            store_tt_with_shared(
                searcher,
                &StoreContext {
                    hash,
                    depth: 0,
                    flag: TTFlag::None,
                    score: 0,
                    static_eval: raw,
                    is_pv: tt_pv,
                    best_move: tt_move,
                    ply,
                },
            );
        }

        let adjusted = searcher.adjusted_eval(game, raw, prev_move_idx);
        (adjusted, raw)
    };
    // The corrected eval before smoothing and noise: what correction history is judged by.
    let corrected_eval = static_eval;

    // Apply StatScore bonus from parent move success (Evaluation Smoothing)
    if ply > 0 {
        let history_bonus = -searcher.stat_score_stack[ply - 1] / 512;
        static_eval += history_bonus;
    }

    // Apply deterministic search noise if provided
    if searcher.noise_amp > 0 {
        static_eval += get_noise(searcher.seed, hash, searcher.noise_amp);
    }
    searcher.eval_stack[ply] = static_eval;

    // The opponent's quiet move earns history by how much it improved their eval
    // (Stockfish's static-eval-difference bonus). Kept zero-mean and small: the tuned
    // history thresholds in LMR and leaf pruning shift if the whole table drifts.
    if !in_check
        && depth >= 3
        && ply > 0
        && ctx.excluded_move.is_none()
        && !searcher.in_check_history[ply - 1]
        && !searcher.capture_history_stack[ply - 1]
        && let Some(prev) = searcher.move_history[ply - 1]
        && (searcher.moved_piece_history[ply - 1] as usize) < 32
    {
        let bonus = (-2 * (searcher.eval_stack[ply - 1] + static_eval)).clamp(-300, 300);
        let pt = searcher.moved_piece_history[ply - 1] as usize;
        let max_h = params::history_max_gravity();
        let adj = bonus.clamp(-max_h, max_h);
        let entry =
            &mut searcher.history[hist_color(prev.piece.color())][pt][hash_move_dest(&prev)];
        *entry += adj - ((*entry * adj.abs()) >> 14);
    }

    // Compare eval to 2 plies ago. In check there is no honest static eval to
    // compare against, and late-move pruning is not gated on check.
    let mut improving = if in_check {
        false
    } else if ply >= 2 {
        static_eval > searcher.eval_stack[ply - 2]
    } else {
        true
    };

    // Opponent worsening: their last move made our position better
    let opponent_worsening = if ply >= 1 && !in_check {
        static_eval > -searcher.eval_stack[ply - 1]
    } else {
        false
    };
    // Use TT value to improve position evaluation
    let excluded_move = ctx.excluded_move;
    let mut eval = static_eval;
    if excluded_move.is_none()
        && tt_hit_node
        && let Some(tt_s) = tt_value
    {
        let tt_better = if tt_s > eval {
            (tt_data_bound as u8 & TTFlag::LowerBound as u8) != 0
        } else {
            (tt_data_bound as u8 & TTFlag::UpperBound as u8) != 0
        };
        if tt_better {
            eval = tt_s;
        }
    }

    // Hindsight depth adjustment based on prior search behavior
    if !in_check && ply > 0 {
        let prev_eval = searcher.eval_stack[ply - 1];
        if prior_reduction >= 3 && !opponent_worsening {
            depth += 1;
        }
        if prior_reduction >= 2 && depth >= 2 && static_eval + prev_eval > 173 {
            depth = depth.saturating_sub(1);
        }
    }

    // TT Cutoff
    if !is_pv
        && excluded_move.is_none()
        && tt_hit_node
        && let Some(tt_s) = tt_value
    {
        // Check TT depth vs adjusted depth
        let depth_threshold = if tt_s <= beta {
            depth.saturating_sub(1)
        } else {
            depth
        };

        let tt_data_depth_ok = (tt_data_depth as usize) > depth_threshold;

        // Bound check
        let fails_high = tt_s >= beta;
        let bound_matches = if fails_high {
            (tt_data_bound as u8 & TTFlag::LowerBound as u8) != 0
        } else {
            (tt_data_bound as u8 & TTFlag::UpperBound as u8) != 0
        };

        let node_type_matches = (cut_node == fails_high) || depth > 5;

        // Graph history interaction workaround: don't cutoff at high rule50
        let rule50_threshold = (searcher.move_rule_limit as u32).saturating_sub(4);
        let rule50_ok = game.halfmove_clock < rule50_threshold;

        // No repetition test: `is_draw` above already returned on one, and both it
        // and `is_repetition` report false inside a null subtree.
        if tt_data_depth_ok && bound_matches && node_type_matches && rule50_ok {
            // An early quiet reply that a TT cutoff refutes was ordered too high
            // (Stockfish's prior-move penalty on a TT cutoff).
            if fails_high
                && ply > 0
                && !searcher.capture_history_stack[ply - 1]
                && searcher.move_count_stack[ply - 1] <= 3
            {
                searcher.update_prior_cont_history(ply, -history_bonus_cap());
            }
            // A quiet TT move behind a fail-low cutoff did not hold: push it down in the
            // main history (Stockfish Classic).
            if !fails_high
                && let Some(tm) = tt_move
                && !game.board.is_occupied(tm.to.x, tm.to.y)
                && tm.promotion.is_none()
            {
                let malus = (history_bonus_base() * depth as i32 - history_bonus_sub())
                    .min(history_bonus_cap());
                searcher.update_history(
                    tm.piece.color(),
                    tm.piece.piece_type(),
                    hash_move_dest(&tm),
                    -malus,
                );
            }
            if !tt_cut_refuted_by_child(searcher, game, tt_move, tt_s, beta, depth, ply) {
                return tt_s;
            }
        }

        // An upper bound one ply short but far under alpha almost never re-searches
        // above it, so it cuts too (Ethereal's TT research margin). Deeper entries drift
        // more between depths, so the margin grows with depth.
        if !fails_high
            && rule50_ok
            && (tt_data_depth as usize) + 1 >= depth
            && (tt_data_bound as u8 & TTFlag::UpperBound as u8) != 0
            && !is_decisive(tt_s)
            && tt_s + 100 + 15 * depth as i32 <= alpha
        {
            return alpha;
        }
        // Likewise a lower bound one ply short far above beta almost never falls below it.
        if fails_high
            && rule50_ok
            && (tt_data_depth as usize) + 1 >= depth
            && (tt_data_bound as u8 & TTFlag::LowerBound as u8) != 0
            && !is_decisive(tt_s)
            && tt_s - 100 - 15 * depth as i32 >= beta
        {
            return beta;
        }

        // Deep enough and on the right side of the window, but holding the opposite
        // bound, so it can never cut here. Shave a ply so a real search replaces it.
        let opposite_bound = if fails_high {
            (tt_data_bound as u8 & TTFlag::UpperBound as u8) != 0
        } else {
            (tt_data_bound as u8 & TTFlag::LowerBound as u8) != 0
        };
        if depth > 5 && tt_data_depth_ok && tt_data_bound != TTFlag::Exact && opposite_bound {
            penalize_tt_with_shared(searcher, hash, 1);
        }
    }

    let mut tt_pv = is_pv || (tt_hit_node && tt_pv);
    searcher.tt_pv_stack[ply] = tt_pv;

    // Still walking the previous iteration's PV? Only true while every move from
    // the root has matched it, so the flag dies the moment the line diverges.
    // Exact move identity at every ply: a hashed comparison can keep the flag alive
    // one ply past a real divergence.
    searcher.follow_pv[ply] =
        ply > 0 && searcher.follow_pv[ply - 1] && ply - 1 < searcher.prev_iteration_pv.len() && {
            let p = searcher.prev_iteration_pv[ply - 1];
            let played = if ply == 1 {
                searcher.root_played
            } else {
                searcher.move_history[ply - 1]
            };
            played.is_some_and(|m| m.from == p.from && m.to == p.to && m.promotion == p.promotion)
        };

    // When in check, skip all pruning - we need to search all evasions
    if !in_check {
        // Pre-move pruning techniques

        // Razoring: if eval is really low, drop to qsearch. The margin is linear so
        // it stays reachable at depth; seek_mate guards mate-finding instead of a cap.
        // Not under exclusion: qsearch would return the parent's own TT bound on the singular move.
        if !is_pv
            && !searcher.hot.seek_mate()
            && excluded_move.is_none()
            && eval < alpha - razoring_quad() * depth as i32
        {
            return quiescence(searcher, game, ply, 0, alpha, beta, node_type);
        }

        // Reverse Futility Pruning (RFP)
        let rfp_depth_cap = if searcher.hot.seek_mate() {
            6
        } else {
            rfp_max_depth()
        };
        if !tt_pv && depth < rfp_depth_cap && !is_loss(beta) && !is_win(eval) {
            let futility_mult = if tt_hit_node {
                rfp_mult_tt()
            } else {
                rfp_mult_no_tt()
            };

            let mut bonus = 0;
            if improving {
                bonus += rfp_improving_mult() * futility_mult / 1024;
            }
            if opponent_worsening {
                bonus += rfp_worsening_mult() * futility_mult / 1024;
            }

            let futility_margin = futility_mult * depth as i32 - bonus;

            // Use refined eval for margin check and return value
            if eval - futility_margin >= beta && eval >= beta {
                return (2 * beta + eval) / 3;
            }
        }

        // Null move pruning: give opponent an extra move, if still >= beta, prune
        // At every non-PV node with non-pawn material (avoid zugzwang)
        if !is_pv && allow_null && depth >= nmp_min_depth() && !is_loss(beta) {
            // An improving side gets the null try more easily, as in Stockfish.
            let nmp_margin = static_eval - (nmp_depth_mult() * depth as i32)
                + nmp_base()
                + 47 * improving as i32;
            if nmp_margin >= beta && game.has_non_pawn_material(game.turn) {
                let saved_ep = game.en_passant;
                let saved_plies_from_null = game.plies_from_null;
                let saved_repetition = game.repetition;
                // Install a null context so the child sees "no previous move"
                // (disabling continuation-history lookups keyed on this ply)
                // instead of a stale real move from an earlier sibling.
                let ctx_backup = searcher.push_null_context(ply);
                searcher.reduction_stack[ply] = 0;
                searcher.stat_score_stack[ply] = 0;

                game.make_null_move();

                let r = nmp_reduction_base() + depth / nmp_reduction_div();
                let null_score = -negamax(&mut NegamaxContext {
                    searcher,
                    game,
                    depth: depth.saturating_sub(r),
                    ply: ply + 1,
                    alpha: -beta,
                    beta: -beta + 1,
                    allow_null: false,
                    node_type: NodeType::Cut,
                    was_null_move: true,
                    excluded_move: None,
                });

                game.unmake_null_move();
                game.en_passant = saved_ep;
                game.plies_from_null = saved_plies_from_null;
                game.repetition = saved_repetition;

                searcher.pop_move_context(ply, ctx_backup);

                if searcher.hot.stopped {
                    return 0;
                }

                // An unproven mate from a null search is not returnable as-is,
                // but the fail-high itself is real: clamp to beta and cut.
                let null_score = if is_win(null_score) { beta } else { null_score };
                if null_score >= beta {
                    // At high depths, we verify the NMP cutoff by running a reduced-depth
                    // search without the null move permission. This helps identify zugzwang
                    // positions or cases where NMP was too optimistic.
                    if depth >= 16 {
                        // Verification re-search at the current ply (no move was made).
                        let verify_score = negamax(&mut NegamaxContext {
                            searcher,
                            game,
                            depth: depth.saturating_sub(r as usize),
                            ply, // Search at current ply (re-search)
                            alpha: beta - 1,
                            beta,
                            allow_null: false, // Disable NMP for verification
                            node_type: NodeType::All,
                            was_null_move: false,
                            excluded_move: None,
                        });

                        if verify_score >= beta {
                            return null_score;
                        }
                    } else {
                        return null_score;
                    }
                }
            }
        }

        // Update improving flag based on static eval vs beta
        improving = improving || static_eval >= beta;

        // Internal iterative reductions (IIR): without a TT move, reduce depth to find one faster.
        // An all-node is expected to fail low anyway, so it takes the deeper cut.
        if depth >= iir_min_depth() && tt_move.is_none() {
            depth -= if all_node && depth >= 4 { 3 } else { 2 };
        }
    }

    // ProbCut
    // If we have a good enough capture and a reduced search returns a value
    // much above beta, we can prune.
    let prob_cut_beta = beta + probcut_margin() - if improving { probcut_improving() } else { 0 };
    // Guard: don't ProbCut when beta is a mate score
    if !is_pv
        && !in_check
        && depth >= probcut_min_depth()
        && !is_decisive(beta)
        && tt_value.is_none_or(|v| v >= prob_cut_beta)
    {
        // Chess measured best one ply shallower than the other variants.
        let depth_sub = probcut_depth_sub() as i32
            + (game.eval_kind == crate::evaluation::eval_kind::EvalKind::Chess) as i32;
        let mut prob_cut_depth =
            (depth as i32 - depth_sub - (static_eval - beta) / probcut_divisor()).max(0) as usize;
        if prob_cut_depth > depth {
            prob_cut_depth = depth;
        }

        // Use StagedMoveGen for ProbCut (captures with SEE >= threshold)
        let threshold = prob_cut_beta - static_eval;
        let mut probcut_gen = StagedMoveGen::new_probcut(tt_move, threshold, searcher, game);

        while let Some(m) = probcut_gen.next(game, searcher) {
            // The singular search must not consult the move it is excluding.
            if excluded_move
                .as_ref()
                .is_some_and(|ex| ex.from == m.from && ex.to == m.to && ex.promotion == m.promotion)
            {
                continue;
            }
            // Fast legality check (skips is_move_illegal for non-pinned pieces)
            let fast_legal = game.is_legal_fast(&m, in_check);

            // Install this node's context for the child search, matching the main
            // loop. Without it a sibling's stale context corrupts continuation and
            // correction history across the ProbCut subtree.
            let pc_is_capture = game.is_en_passant(&m)
                || game
                    .board
                    .get_piece(m.to.x, m.to.y)
                    .is_some_and(|p| !p.piece_type().is_neutral_type());
            let pc_ctx = searcher.push_move_context(ply, &m, in_check, pc_is_capture);
            searcher.captured_type_stack[ply] = captured_type_at(game, &m);
            searcher.reduction_stack[ply] = 0;
            searcher.stat_score_stack[ply] = searcher.history[hist_color(m.piece.color())]
                [m.piece.piece_type() as usize][hash_move_dest(&m)];

            let undo = game.make_move(&m);

            if !fast_legal && game.is_move_illegal() {
                game.undo_move(&m, undo);
                searcher.pop_move_context(ply, pc_ctx);
                continue;
            }

            // Preliminary qsearch to verify
            let mut val = -quiescence(
                searcher,
                game,
                ply + 1,
                0,
                -prob_cut_beta,
                -prob_cut_beta + 1,
                NodeType::Cut,
            );

            // If qsearch held, perform regular search at reduced depth
            if val >= prob_cut_beta {
                val = -negamax(&mut NegamaxContext {
                    searcher,
                    game,
                    depth: prob_cut_depth,
                    ply: ply + 1,
                    alpha: -prob_cut_beta,
                    beta: -prob_cut_beta + 1,
                    allow_null: true,
                    node_type: NodeType::Cut, // Expected cut node
                    was_null_move: false,
                    excluded_move: None,
                });
            }

            game.undo_move(&m, undo);
            searcher.pop_move_context(ply, pc_ctx);

            if searcher.hot.stopped {
                return 0;
            }

            if val >= prob_cut_beta {
                store_tt_with_shared(
                    searcher,
                    &StoreContext {
                        hash,
                        depth: prob_cut_depth + 1,
                        flag: TTFlag::LowerBound,
                        score: val,
                        static_eval: raw_eval,
                        is_pv: tt_pv,
                        best_move: Some(m),
                        ply,
                    },
                );

                // Only return if not decisive, adjust value
                if !is_decisive(val) {
                    return val - (prob_cut_beta - beta);
                }
            }
        }
    }

    // Small ProbCut: if TT entry has a lower bound >= beta + margin, return early
    // This avoids searching positions where we already know there's a good move
    {
        let small_prob_cut_beta = beta + low_depth_probcut_margin();
        if tt_hit_node
            && (tt_data_bound == TTFlag::LowerBound || tt_data_bound == TTFlag::Exact)
            && tt_data_depth as usize >= depth.saturating_sub(4)
            && let Some(tt_v) = tt_value
            && tt_v >= small_prob_cut_beta
            && !is_decisive(beta)
            && !is_decisive(tt_v)
        {
            return small_prob_cut_beta;
        }
    }

    // Staged Move Generation - generate moves in stages for better efficiency
    let mut movegen =
        StagedMoveGen::new_with_check(tt_move, ply, depth as i32, searcher, game, in_check);
    let mut discoverers: Option<Discoverers> = None;

    let mut best_score = -INFINITY;
    let mut best_move: Option<Move> = None;
    // What the table actually gets. A fail-low node's `best_move` is the least-bad of
    // a set of null-window bounds, and storing it evicts a move a real search learned.
    // Kept separate because `best_move` also feeds the futility margin and tt history.
    let mut tt_best_move: Option<Move> = None;
    // Four atomic loads, constant for the node: both pruning gates read it per move.
    let world_size = crate::moves::get_world_size();
    let mut legal_moves = 0;
    let mut quiets_searched: MoveList = MoveList::new();
    let mut best_is_quiet = false;

    // Singular extension conditions (checked when we reach the TT move in the loop)
    // We cache the TT probe result here to avoid re-probing
    let se_conditions = if depth >= 6 && !in_check && tt_move.is_some() && !searcher.hot.seek_mate()
    {
        if tt_hit_node
            && (tt_data_bound == TTFlag::LowerBound || tt_data_bound == TTFlag::Exact)
            && tt_data_depth as usize >= depth.saturating_sub(4)
            && let Some(tt_v) = tt_value
            && !is_decisive(tt_v)
        {
            Some((tt_v, (depth - 1) / 2)) // (singular_beta_base, singular_depth)
        } else {
            None
        }
    } else {
        None
    };

    // New depth for child nodes
    let new_depth = depth.saturating_sub(1);

    // Allowed promotion pieces as a bitmask (the generator defaults to Q, R, B, N).
    let promo_mask: u32 = match game.game_rules.promotion_types.as_deref() {
        Some(ts) => ts.iter().fold(0, |acc, &t| acc | 1 << t as u32),
        None => [
            PieceType::Queen,
            PieceType::Rook,
            PieceType::Bishop,
            PieceType::Knight,
        ]
        .iter()
        .fold(0, |acc, &t| acc | 1 << t as u32),
    };

    // With several threads: late moves another one is searching, put off to the end with
    // the move number each had (see `split`).
    #[cfg(feature = "multithreading")]
    let split_depth =
        (depth >= SPLIT_MIN_DEPTH && split::on() && searcher.skill_far_sight >= 100).then_some(depth);
    let mut put_off: Vec<(Move, usize)> = Vec::new();
    let mut last_moves = false;

    // Main move loop - iterate through staged moves
    loop {
        let (m, put_no) = if last_moves {
            let Some(p) = put_off.pop() else { break };
            p
        } else if let Some(m) = movegen.next(game, searcher) {
            (m, 0)
        } else {
            last_moves = true;
            put_off.reverse();
            continue;
        };
        let move_no = if put_no > 0 { put_no } else { legal_moves + 1 };

        // Skip excluded move (for singular extension recursive search)
        if let Some(excl) = excluded_move
            && m.from == excl.from
            && m.to == excl.to
            && m.promotion == excl.promotion
        {
            continue;
        }

        // BITBOARD: Fast capture detection (en passant captures a pawn on an
        // adjacent square, so m.to is empty and must be detected separately).
        let captured_piece = game.board.get_piece(m.to.x, m.to.y);
        let is_ep = game.is_en_passant(&m);
        let is_capture = is_ep || captured_piece.is_some_and(|p| !p.piece_type().is_neutral_type());
        let captured_type = if is_ep {
            Some(PieceType::Pawn)
        } else {
            captured_piece.map(|p| p.piece_type())
        };
        let is_promotion = m.promotion.is_some();
        if let Some(pt) = m.promotion
            && promotion_dominated(pt, promo_mask)
        {
            continue;
        }
        let p_type = m.piece.piece_type();
        let is_royal_capture_win = captured_type.is_some_and(|pt| pt.is_royal())
            && royal_capture_decides(game, game.turn.opponent());

        // Obstocean breakout: pawn-takes-neutral-obstacle opens the variant's key line
        // but scores as quiet since the victim is neutral. Treated as tactical for
        // pruning/reduction only (SEE still gates it); keyed on eval_kind not the tag.
        let is_obstocean_breakout = game.eval_kind
            == crate::evaluation::eval_kind::EvalKind::Obstocean
            && p_type == PieceType::Pawn
            && captured_type == Some(PieceType::Obstacle);

        // Check if this move gives check to enemy king (O(1) for knights/pawns)
        let gives_check = movegen
            .cached_gives_check()
            .unwrap_or_else(|| StagedMoveGen::move_gives_check_fast(game, &m))
            || discoverers
                .get_or_insert_with(|| Discoverers::new(game))
                .gives_check(&m);

        // In-move pruning at shallow depths. A PV node is prunable once it has left
        // the previous iteration's PV; only the believed line is protected.
        if (!is_pv || !searcher.follow_pv[ply])
            && game.has_non_pawn_material(game.turn)
            && !is_loss(best_score)
        {
            // Late move pruning: skip quiet moves after seeing enough
            let improving_div = if improving { 1 } else { 2 };
            // Bounded boards branch ~29 wide vs ~101 open-plane, so a count tuned for
            // the latter lets too many quiets through. Excludes Obstocean: its main
            // tactic IS a quiet pawn-takes-obstacle, so pruning sooner discards it.
            let mut lmp_count = (lmp_base() + depth * depth * lmp_depth_mult()) / improving_div;
            if world_size <= LMP_BOUNDED_WORLD
                && game.eval_kind != crate::evaluation::eval_kind::EvalKind::Obstocean
            {
                lmp_count = (lmp_count * LMP_BOUNDED_NUM / LMP_BOUNDED_DEN).max(1);
            } else {
                // Open planes: short slider rays list every square, so the lists hold more
                // real moves; Obstocean: its breakouts are quiet moves. Both search more.
                lmp_count = lmp_count * 4 / 3;
            }

            // Signal movegen to skip quiet generation entirely (truly lazy)
            if legal_moves >= lmp_count {
                movegen.skip_quiet_moves();
            }

            // Futility and SEE margins judge the depth the move would actually be searched at.
            let lmr_depth = (new_depth as i32 - get_lmr(depth, move_no)).max(0);

            // A quiet promotion is tactical: quiet futility prices it at the pre-move eval,
            // a full piece short, so only SEE may prune it.
            if is_capture || gives_check || is_promotion {
                // Capture/check pruning
                if !is_capture
                    && !gives_check
                    && !see_ge(game, &m, -see_capture_linear() * depth as i32)
                {
                    continue;
                }
                if let Some(cap_type) = captured_type.filter(|_| !is_royal_capture_win) {
                    let capt_hist = searcher.capture_history[p_type as usize][cap_type as usize];

                    // SEE pruning for captures: skip losing captures
                    // Exempt moves that give check (they have tactical significance)
                    if !gives_check {
                        let see_margin = (see_capture_linear() * depth as i32
                            + capt_hist / see_capture_hist_div())
                        .max(0);
                        if !see_ge(game, &m, -see_margin) {
                            continue;
                        }
                    }
                }
            } else {
                // Quiet move pruning. Pools the same four tables ordering and the LMR
                // reduction use, so a move that follows well is not pruned as a stranger.
                let hist_idx = hash_move_dest(&m);
                let main_hist =
                    searcher.history[hist_color(m.piece.color())][p_type as usize][hist_idx];
                let ph_idx = (game.pawn_hash & PAWN_HISTORY_MASK) as usize;
                let pawn_h = searcher.pawn_hist(ph_idx, p_type as usize, hist_idx);
                let mut cont_h = 0i32;
                {
                    let cf = hash_coord_16(m.from.x, m.from.y);
                    let ct = hash_coord_16(m.to.x, m.to.y);
                    let side = 3 * hist_color(m.piece.color());
                    for &(ci, pc, pi, pp, pt_h) in movegen.cont_history_indices.iter() {
                        if ci < 2 {
                            cont_h +=
                                searcher.cont_history[ci + side][pc][pi][pp][pt_h][cf][ct] as i32;
                        }
                    }
                }
                let history = main_hist + pawn_h + cont_h;

                // History-based pruning: skip moves with very bad history
                if history < -4083 * depth as i32 && !is_obstocean_breakout {
                    continue;
                }

                // Bounded boards only: with an edge to work against, a far quiet
                // slider aim is usually junk; on an open plane it is manoeuvring.
                if !is_obstocean_breakout
                    && world_size <= FAR_SLIDER_PRUNE_MAX_WORLD
                    && depth <= FAR_SLIDER_PRUNE_MAX_DEPTH
                    && history < FAR_SLIDER_PRUNE_HIST
                    && (crate::attacks::is_ortho_slider(p_type)
                        || crate::attacks::is_diag_slider(p_type))
                    && (m.to.x - m.from.x).abs().max((m.to.y - m.from.y).abs())
                        >= FAR_SLIDER_PRUNE_DIST
                {
                    continue;
                }

                let adj_lmr_depth = (lmr_depth + history / 3208).max(0);

                // Quiet futility: skip moves that can't raise alpha
                if !in_check && adj_lmr_depth < 13 && !is_obstocean_breakout {
                    let no_best = if best_move.is_none() { 161 } else { 0 };
                    // Obstocean wants more quiets searched (its LMP count is larger too).
                    let per_depth =
                        if game.eval_kind == crate::evaluation::eval_kind::EvalKind::Obstocean {
                            160
                        } else {
                            127
                        };
                    let futility_value = static_eval + 42 + no_best + per_depth * adj_lmr_depth;
                    // Hopeless even with two plies of history credit: the later quiets
                    // are ordered worse and searched shallower, so stop generating them.
                    if static_eval + 42 + no_best + 127 * (lmr_depth + 2) <= alpha {
                        movegen.skip_quiet_moves();
                    }
                    if futility_value <= alpha {
                        // Guard: don't overwrite mate scores with futility value
                        if best_score <= futility_value && !is_decisive(best_score) {
                            best_score = futility_value;
                        }
                        continue;
                    }
                }

                // SEE pruning for quiets: skip moves with bad SEE
                // Threshold: -25 * adj_lmr_depth²
                let see_threshold = -see_quiet_quad() * adj_lmr_depth * adj_lmr_depth;
                if !see_ge(game, &m, see_threshold) {
                    continue;
                }
            }
        }

        #[cfg(feature = "multithreading")]
        let split_key = split_depth
            .filter(|_| legal_moves > 0)
            .map(|d| split::key(hash, &m, d));
        #[cfg(feature = "multithreading")]
        if let Some(v) = split_key.and_then(|k| split::failed_low(k, searcher.thread_id, alpha)) {
            if put_no == 0 {
                legal_moves += 1;
            }
            if !is_capture && !is_promotion {
                quiets_searched.push(m);
            }
            if v > best_score {
                best_score = v;
                best_move = Some(m);
            }
            continue;
        }

        // Check legality BEFORE make_move (Pin Detection).
        // True proves the move legal; false only means "unproven", never "illegal".
        let fast_legal = game.is_legal_fast(&m, in_check);

        // Prefetch the child's TT entry before making the move, so the probe in
        // the recursive call is already warm.
        #[cfg(all(target_arch = "x86_64", not(target_arch = "wasm32")))]
        {
            let p_color = m.piece.color();
            let from_type = m.piece.piece_type();
            let to_type = m.promotion.unwrap_or(from_type);
            let mut child_hash = game.hash
                ^ SIDE_KEY
                ^ piece_key(from_type, p_color, m.from.x, m.from.y)
                ^ piece_key(to_type, p_color, m.to.x, m.to.y);
            if let Some(cap) = captured_piece {
                child_hash ^= piece_key(cap.piece_type(), cap.color(), m.to.x, m.to.y);
            }
            // The child always clears the parent's en-passant square, so without
            // this the prefetch walks to an unrelated bucket on those nodes.
            if let Some(ep) = game.en_passant
                && ep.hashed
            {
                child_hash ^= crate::search::zobrist::en_passant_key(ep.square.x, ep.square.y);
            }
            #[cfg(feature = "multithreading")]
            if let Some(tt) = SHARED_TT.get() {
                tt.prefetch_entry(child_hash);
            }
            searcher.tt.prefetch_entry(child_hash);
        }

        // Pawn history is keyed on the position where the move is chosen (the
        // parent). Capture it before make_move so the LMR/HLP reductions read
        // the same slot the cutoff updates write, instead of the child's hash.
        let parent_pawn_hash = game.pawn_hash;

        let mut undo = game.make_move(&m);

        // Check if move is illegal (leaves our king in check)
        // Only check if fast check was inconclusive (Err)
        if !fast_legal && game.is_move_illegal() {
            game.undo_move(&m, undo);
            continue;
        }

        #[cfg(feature = "multithreading")]
        if put_no == 0 && split_key.is_some_and(split::is_busy) {
            game.undo_move(&m, undo);
            legal_moves += 1;
            put_off.push((m, legal_moves));
            continue;
        }

        // Record quiet moves searched at this node for history maluses
        if !is_capture && !is_promotion {
            quiets_searched.push(m);
        }

        // For this node at `ply`, this move becomes the previous move for child
        // ply + 1, stored as (from_hash, to_hash).
        let prev_entry_backup = searcher.prev_move_stack[ply];
        let from_hash = hash_move_from(&m);
        let to_hash = hash_move_dest(&m);
        searcher.prev_move_stack[ply] = (from_hash, to_hash);

        // Store move, piece and state info for continuation history
        let move_history_backup = searcher.move_history[ply].take();
        let piece_history_backup = searcher.moved_piece_history[ply];
        let in_check_backup = searcher.in_check_history[ply];
        let capture_backup = searcher.capture_history_stack[ply];

        searcher.move_history[ply] = Some(m);
        searcher.moved_piece_history[ply] = p_type as u8;
        searcher.in_check_history[ply] = in_check;
        searcher.capture_history_stack[ply] = is_capture;
        searcher.captured_type_stack[ply] = captured_type.map_or(u8::MAX, |pt| pt as u8);

        if put_no == 0 {
            legal_moves += 1;
        }
        searcher.move_count_stack[ply] = move_no.min(u16::MAX as usize) as u16;

        // Calculate per-move extension (can be negative for negative extensions).
        let mut extension: i32 = 0;

        let is_tt_move = tt_move
            .filter(|tt_m| m.from == tt_m.from && m.to == tt_m.to && m.promotion == tt_m.promotion)
            .is_some();
        // A PV's TT move backed by a real search never drops straight into qsearch, as
        // in Stockfish: the PV tail keeps a ply of search instead of a stand-pat.
        let pv_tt_move_deep = is_tt_move
            && tt_value.is_some_and(|v| (is_decisive(v) && tt_data_depth > 0) || tt_data_depth > 1);

        if let Some((tt_s_base, singular_depth)) = se_conditions.filter(|_| {
            is_tt_move
                && !is_pv
                && excluded_move.is_none()
                && depth >= 6 + (tt_pv as usize)
                && !searcher.is_shuffling(game, &m, ply, is_capture)
        }) {
            // Singular extension margin with TT Move History adjustment.
            let tt_history_adj = searcher.tt_move_history / 150;
            let singular_beta = tt_s_base - (depth as i32) * 4 + tt_history_adj;

            // Undo the TT move so we can search from the current position
            game.undo_move(&m, undo);

            // Temporarily restore searcher state at this ply for the recursive search
            searcher.prev_move_stack[ply] = prev_entry_backup;
            searcher.move_history[ply] = move_history_backup;
            searcher.moved_piece_history[ply] = piece_history_backup;
            searcher.in_check_history[ply] = in_check_backup;
            searcher.capture_history_stack[ply] = capture_backup;

            // Search every move but the TT move at reduced depth: if none comes near
            // the TT score, the TT move is singular.
            let se_value = negamax(&mut NegamaxContext {
                searcher,
                game,
                depth: singular_depth,
                ply,
                alpha: singular_beta - 1,
                beta: singular_beta,
                allow_null: false,
                node_type: if cut_node {
                    NodeType::Cut
                } else {
                    NodeType::All
                },
                was_null_move: ctx.was_null_move,
                excluded_move: Some(m),
            });

            // Re-make the TT move and restore state for child search; the exclusion
            // search ran at this ply and left its own move count in the slot.
            undo = game.make_move(&m);
            searcher.prev_move_stack[ply] = (from_hash, to_hash);
            searcher.move_history[ply] = Some(m);
            searcher.moved_piece_history[ply] = p_type as u8;
            searcher.in_check_history[ply] = in_check;
            searcher.capture_history_stack[ply] = is_capture;
            searcher.captured_type_stack[ply] = captured_type.map_or(u8::MAX, |pt| pt as u8);
            searcher.move_count_stack[ply] = legal_moves.min(u16::MAX as usize) as u16;

            if searcher.hot.stopped {
                game.undo_move(&m, undo);
                searcher.prev_move_stack[ply] = prev_entry_backup;
                searcher.move_history[ply] = move_history_backup;
                searcher.moved_piece_history[ply] = piece_history_backup;
                searcher.in_check_history[ply] = in_check_backup;
                searcher.capture_history_stack[ply] = capture_backup;
                return 0;
            }

            if se_value < singular_beta {
                // TT move is singular - calculate extension level
                let double_margin = (depth as i32) * 2 - (tt_capture as i32 * 5);
                let triple_margin = (depth as i32) * 4 - (tt_capture as i32 * 10);

                extension = 1;
                if se_value < singular_beta - double_margin {
                    extension = 2;
                }
                if se_value < singular_beta - triple_margin {
                    extension = 3;
                }

                // Depth++ after detecting singularity
                depth += 1;
            } else if se_value >= beta && !is_decisive(se_value) {
                // Multi-cut: alternatives also beat beta, prune the whole subtree
                let penalty = (-400 - 100 * depth as i32).max(-4000);
                searcher.tt_move_history +=
                    penalty - ((searcher.tt_move_history * penalty.abs()) >> 13);

                game.undo_move(&m, undo);
                searcher.prev_move_stack[ply] = prev_entry_backup;
                searcher.move_history[ply] = move_history_backup;
                searcher.moved_piece_history[ply] = piece_history_backup;
                searcher.in_check_history[ply] = in_check_backup;
                searcher.capture_history_stack[ply] = capture_backup;
                return se_value;
            } else if tt_value.is_some_and(|v| v >= beta) {
                // Negative extension: TT move is assumed to fail high but wasn't singular
                extension = -3;
            } else if cut_node {
                // On cut nodes, if TT move isn't assumed to fail high, reduce it
                extension = -1;
            }
        }

        // A check near the horizon would otherwise be resolved by the qsearch
        // boundary instead of a real reply; give it one more ply. Gated on !in_check
        // so a forced sequence of replying checks can't chain extensions forever.
        if extension == 0 && depth <= 3 && gives_check && !in_check {
            extension = 1;
        }

        // Past twice the root depth, extensions have already stacked up a long forced
        // line; stop growing it so one branch cannot eat the whole iteration.
        let root_depth = searcher.hot.root_depth;
        if extension > 0 && root_depth > 0 && ply >= 2 * root_depth {
            extension = 0;
        }

        if searcher.skill_far_reduction > 0
            && !is_promotion
            && is_unfamiliar_move(&m, searcher.skill_area)
        {
            extension -= searcher.skill_far_reduction;
        }

        // The child reads this for evaluation smoothing. Set for every move, not only
        // on a beta cutoff, or it reflects a prior sibling's subtree instead.
        searcher.stat_score_stack[ply] =
            searcher.history[hist_color(m.piece.color())][p_type as usize][hash_move_dest(&m)];

        let score;
        if legal_moves == 1 {
            // Child type depends on current node type:
            // PV → PV for first child, Cut → All, All → Cut
            let child_type = if is_pv {
                NodeType::PV
            } else if cut_node {
                NodeType::All
            } else {
                NodeType::Cut
            };

            // Full window search for the first legal move. It is unreduced, and a
            // depth-0 child dropping straight to qsearch never clears the slot, so
            // clear it here or it stays stale from an earlier node at this ply.
            searcher.reduction_stack[ply] = 0;
            let mut new_depth = ((depth as i32) - 1 + extension).max(0) as usize;
            if is_pv && pv_tt_move_deep {
                new_depth = new_depth.max(1);
            }
            score = -negamax(&mut NegamaxContext {
                searcher,
                game,
                depth: new_depth,
                ply: ply + 1,
                alpha: -beta,
                beta: -alpha,
                allow_null: true,
                node_type: child_type,
                was_null_move: false,
                excluded_move: None,
            });
        } else {
            // Late Move Reductions
            let mut reduction: i32 = 0;
            if depth >= lmr_min_depth()
                && move_no >= lmr_min_moves()
                && !in_check
                && !is_capture
            {
                reduction = get_lmr(depth, move_no);

                // Reduce more when position is not improving
                if !improving {
                    reduction += 1;
                }

                // A capturing TT move means these quiets are competing against a
                // tactical refutation, so they earn more reduction.
                if tt_capture {
                    reduction += 1;
                }

                // A cut node is expected to fail high on an early move, so the moves
                // after it are far likelier to be refutations than real candidates.
                if cut_node {
                    reduction += 1;
                }

                // Obstocean's breakouts are quiet moves (it also gets a larger LMP count).
                if game.eval_kind == crate::evaluation::eval_kind::EvalKind::Obstocean {
                    reduction -= 2;
                }

                // History-adjusted LMR
                let hist_idx = hash_move_dest(&m);
                let ph_idx = (parent_pawn_hash & PAWN_HISTORY_MASK) as usize;
                let hist_score =
                    searcher.history[hist_color(m.piece.color())][p_type as usize][hist_idx];
                let pawn_score = searcher.pawn_hist(ph_idx, p_type as usize, hist_idx);
                // Continuation history steers ordering, so the reduction stat reads it
                // too: a move following well after the previous two plies reduces less.
                let mut cont_score = 0i32;
                {
                    let cf = hash_coord_16(m.from.x, m.from.y);
                    let ct = hash_coord_16(m.to.x, m.to.y);
                    let side = 3 * hist_color(m.piece.color());
                    for &(ci, pc, pi, pp, pt_h) in movegen.cont_history_indices.iter() {
                        if ci < 2 {
                            cont_score +=
                                searcher.cont_history[ci + side][pc][pi][pp][pt_h][cf][ct] as i32;
                        }
                    }
                }
                reduction -= (hist_score + pawn_score) / 4096 + cont_score / 6144;

                // Correction history adjustment: the correction alone, without the
                // smoothing and noise terms static_eval also carries.
                let correction = (corrected_eval - raw_eval) * CORRHIST_GRAIN;
                reduction -= (correction.abs() / 15185).clamp(0, 2);

                // Shuffle penalty
                if searcher.is_shuffling(game, &m, ply, is_capture) {
                    reduction += 1;
                }

                // Increase reduction if next ply has a lot of fail highs
                if ply + 1 < MAX_PLY && searcher.cutoff_cnt[ply + 1] > lmr_cutoff_thresh() {
                    reduction += 1;
                    if all_node {
                        reduction += 1;
                    }
                }

                // If TT moves have been unreliable (low tt_move_history), reduce less
                // since the move ordering from TT may not be trustworthy.
                if searcher.tt_move_history < lmr_tt_history_thresh() && reduction > 0 {
                    reduction -= 1;
                }

                // A move history favours, answering one it disfavours, is searched deeper;
                // the reverse shallower (Stockfish Classic's statScore comparison).
                if ply > 0 {
                    let (cur, parent) = (
                        searcher.stat_score_stack[ply],
                        searcher.stat_score_stack[ply - 1],
                    );
                    if cur >= -100 && parent < -112 {
                        reduction -= 1;
                    } else if parent >= -125 && cur < -138 {
                        reduction += 1;
                    }
                }

                // Search the variant's defining line-opening tactic a ply deeper.
                if is_obstocean_breakout {
                    reduction -= 1;
                }

                // Lost games turn on check sequences against the king 3x as often as calm
                // positions, so a checking move is searched a ply deeper.
                if gives_check {
                    reduction -= 1;
                }

                // Ensure reduction stays in valid range [0, depth-2]. The upper
                // bound needs flooring: lmr_min_depth of 1 lets depth 1 through,
                // and clamp panics when min > max.
                // A move the reduction terms strongly favour is searched a ply deeper
                // at PV and cut nodes (Stockfish).
                reduction = reduction.clamp(-((!all_node) as i32), ((depth as i32) - 2).max(0));
            }

            // Base child depth after LMR (with singular extension if applicable)
            let mut new_depth = (depth as i32) - 1 + extension - reduction;

            // History Leaf Pruning
            if !in_check
                && !is_pv
                && !is_capture
                && !is_promotion
                && !gives_check
                && !is_obstocean_breakout
                && depth <= hlp_max_depth()
                && move_no >= hlp_min_moves()
                && !is_loss(best_score)
            {
                let idx = hash_move_dest(&m);
                let ph_idx = (parent_pawn_hash & PAWN_HISTORY_MASK) as usize;
                let mut value = searcher.history[hist_color(m.piece.color())][p_type as usize][idx]
                    + searcher.pawn_hist(ph_idx, p_type as usize, idx);
                // A move that follows the last two plies well is no stranger, as in the
                // quiet pruning and LMR stats.
                let (cf, ct) = (
                    hash_coord_16(m.from.x, m.from.y),
                    hash_coord_16(m.to.x, m.to.y),
                );
                let side = 3 * hist_color(m.piece.color());
                for &(ci, pc, pi, pp, pt_h) in movegen.cont_history_indices.iter() {
                    if ci < 2 {
                        value += searcher.cont_history[ci + side][pc][pi][pp][pt_h][cf][ct] as i32;
                    }
                }

                if value < hlp_history_reduce() {
                    // Extra reduction based on poor history
                    new_depth -= 1;

                    // If depth after reductions would drop to quiescence or below
                    // and history is really bad, prune this move entirely.
                    if new_depth <= 0 && value < hlp_history_leaf() {
                        // Never searched, so it earns no malus at the next cutoff.
                        quiets_searched.pop();
                        game.undo_move(&m, undo);
                        // Restore all five node-context fields before continuing, or
                        // in_check_history and capture_history_stack go stale.
                        searcher.prev_move_stack[ply] = prev_entry_backup;
                        searcher.move_history[ply] = move_history_backup;
                        searcher.moved_piece_history[ply] = piece_history_backup;
                        searcher.in_check_history[ply] = in_check_backup;
                        searcher.capture_history_stack[ply] = capture_backup;
                        continue;
                    }
                }
            }

            // Letting new_depth reach 0 hands the child to quiescence; clamping to 1
            // instead grows very deep "depth 1" trees and huge node counts.
            let search_depth = if new_depth <= 0 {
                0
            } else {
                new_depth as usize
            };

            // Child type for non-first moves: alternate Cut/All
            let child_type = if cut_node {
                NodeType::All
            } else {
                NodeType::Cut
            };

            // Store reduction for hindsight depth adjustment in child nodes; history
            // leaf pruning's extra ply counts as reduction too.
            let base_depth = (depth as i32) - 1 + extension;
            let reduction = reduction.max(base_depth - new_depth);
            searcher.reduction_stack[ply] = reduction.max(0);
            #[cfg(feature = "multithreading")]
            if let Some(k) = split_key {
                split::start(k);
            }

            // The first move of the node already took the full window in the
            // `legal_moves == 1` arm above, so every move reaching here is scouted.
            let mut s = -negamax(&mut NegamaxContext {
                searcher,
                game,
                depth: search_depth,
                ply: ply + 1,
                alpha: -alpha - 1,
                beta: -alpha,
                allow_null: true,
                node_type: child_type,
                was_null_move: false,
                excluded_move: None,
            });
            // A scout that fell into qsearch never consumed the slot, and a re-search
            // child must not read it as its own prior reduction.
            searcher.reduction_stack[ply] = 0;

            // Re-search at full depth if it looks promising
            if s > alpha && (reduction > 0 || s < beta) {
                // Re-search with PV-like search if we're in PV, otherwise same child type
                let research_type = if is_pv { NodeType::PV } else { child_type };

                // LMR deeper/shallower re-search depth adjustment
                // If reduced search returned good value, search deeper
                // If it returned bad value, search shallower
                let do_deeper_search =
                    (search_depth as i32) < base_depth && s > (best_score + 43 + 2 * base_depth);
                let do_shallower_search = s < best_score + 9;
                let adjusted_depth =
                    (base_depth + (do_deeper_search as i32) - (do_shallower_search as i32))
                        .max((is_pv && pv_tt_move_deep) as i32) as usize;

                s = -negamax(&mut NegamaxContext {
                    searcher,
                    game,
                    depth: adjusted_depth,
                    ply: ply + 1,
                    alpha: -beta,
                    beta: -alpha,
                    allow_null: true,
                    node_type: research_type,
                    was_null_move: false,
                    excluded_move: None,
                });

                // A reduced search that forced a re-search proved the quiet move good,
                // so credit it in continuation history. The bonus is depth-proportional
                // but scaled down, since a re-search is weaker evidence than a cutoff.
                if reduction > 0 && !is_capture && !is_promotion {
                    // Capped like a cutoff's credit, which a re-search must not outweigh.
                    let lmr_bonus = (100 * depth as i32).min(history_bonus_cap());
                    let offsets = [1usize, 2, 4];
                    const CONT_WEIGHTS: [i32; 3] = [1024, 712, 410];

                    for (idx, &plies_ago) in offsets.iter().enumerate() {
                        if ply >= plies_ago
                            && let Some(prev_move) = searcher.move_history[ply - plies_ago]
                        {
                            let prev_piece = searcher.moved_piece_history[ply - plies_ago] as usize;
                            if prev_piece < 32 {
                                let prev_to_hash = hash_coord_16(prev_move.to.x, prev_move.to.y);
                                let cf_hash = hash_coord_16(m.from.x, m.from.y);
                                let ct_hash = hash_coord_16(m.to.x, m.to.y);

                                let prev_ic = searcher.in_check_history[ply - plies_ago] as usize;
                                let prev_cap =
                                    searcher.capture_history_stack[ply - plies_ago] as usize;

                                let slot = idx + 3 * hist_color(m.piece.color());
                                let entry = &mut searcher.cont_history[slot][prev_cap][prev_ic]
                                    [prev_piece][prev_to_hash][cf_hash][ct_hash];

                                let adj = (lmr_bonus * CONT_WEIGHTS[idx]) / 1024;
                                let cur = *entry as i32;
                                *entry = (cur + adj - ((cur * adj.abs()) >> 14)) as i16;
                            }
                        }
                    }
                }
            }
            score = s;
            #[cfg(feature = "multithreading")]
            if let Some(k) = split_key {
                split::finish(k, searcher.thread_id, s, alpha, searcher.hot.stopped);
            }
        }

        game.undo_move(&m, undo);
        let score = if searcher.skill_far_sight < 100 {
            let captured_value = captured_piece
                .filter(|p| !p.piece_type().is_neutral_type())
                .map_or(0, |p| game.get_piece_value(p.piece_type(), p.color()));
            skill_far_capture_score(searcher, ply, &m, captured_value, score)
        } else {
            score
        };

        // Restore previous-move stack entry for this ply after child returns.
        searcher.prev_move_stack[ply] = prev_entry_backup;
        searcher.in_check_history[ply] = in_check_backup;
        searcher.capture_history_stack[ply] = capture_backup;
        searcher.move_history[ply] = move_history_backup;
        searcher.moved_piece_history[ply] = piece_history_backup;

        if searcher.hot.stopped {
            return best_score;
        }

        if score > best_score {
            best_score = score;
            best_move = Some(m);

            if score > alpha {
                tt_best_move = Some(m);
                alpha = score;
                best_is_quiet = !is_capture;

                // Update PV using triangular indexing
                // ply stores PV at pv_table[ply * MAX_PLY..], child at pv_table[(ply+1) * MAX_PLY..]
                let ply_base = ply * MAX_PLY;
                let child_base = (ply + 1) * MAX_PLY;

                searcher.pv_table[ply_base] = Some(m); // Head of PV is this move
                let child_len = searcher.pv_length[ply + 1];
                for j in 0..child_len {
                    searcher.pv_table[ply_base + 1 + j] = searcher.pv_table[child_base + j];
                }
                searcher.pv_length[ply] = child_len + 1;
            }
        }

        if alpha >= beta {
            // Increment cutoff count
            // We increment for low-extension cutoffs or PV nodes
            if (extension < 2 || is_pv) && ply < MAX_PLY {
                searcher.cutoff_cnt[ply] = searcher.cutoff_cnt[ply].saturating_add(1);
            }

            // StatScore for this node is now set before each child search above,
            // so children see the actual parent move rather than only a cutoff.

            if !is_capture {
                update_quiet_best_stats(
                    searcher,
                    game.pawn_hash,
                    &m,
                    &quiets_searched,
                    ply,
                    depth,
                    in_check,
                );
            } else if let Some(cap_type) = captured_type {
                // Reward the capture that produced the cutoff.
                let bonus = (history_bonus_base() * depth as i32 - history_bonus_sub())
                    .min(history_bonus_cap());
                searcher.update_capture_history(m.piece.piece_type(), cap_type, bonus);
            }
            break;
        } else if let Some(cap_type) = captured_type {
            // Penalize a capture searched before the cutoff that didn't produce one
            // (symmetric magnitude with the cutoff bonus).
            let malus = (history_bonus_base() * depth as i32 - history_bonus_sub())
                .min(history_bonus_cap());
            searcher.update_capture_history(m.piece.piece_type(), cap_type, -malus * 5 / 4);
        }
    }

    // A PV node whose best quiet raised alpha without a cutoff still found the best
    // move, so it earns a cutoff's credit. The malus reaches only the quiets tried before
    // it, as at a cutoff: a PV node searches every quiet, and penalizing all swamps them.
    if best_is_quiet
        && best_score > alpha_orig
        && best_score < beta
        && let Some(bm) = best_move
    {
        update_quiet_best_stats(
            searcher,
            game.pawn_hash,
            &bm,
            quiets_searched
                .iter()
                .position(|q| q.from == bm.from && q.to == bm.to)
                .map_or(std::slice::from_ref(&bm), |i| &quiets_searched[..=i]),
            ply,
            depth,
            in_check,
        );
    }

    // Checkmate, stalemate, or loss by capture-based variants
    if legal_moves == 0 {
        // An exclusion search with no moves left only proves the excluded move was the
        // only legal one. Scoring that 0 reads as a draw: a negative beta turns it into
        // a multi-cut for the whole node, and 0 < singular_beta into extreme singularity.
        best_score = if excluded_move.is_some() {
            alpha
        } else if (in_check && game.must_escape_check()) || !game.has_pieces(game.turn) {
            -MATE_VALUE + ply as i32
        } else {
            0 // Stalemate
        };
        best_move = None;
        tt_best_move = None;
    }

    // Adjust best value for fail high cases
    // Soften the score to prevent returning inflated values from reduced searches
    if best_score >= beta && !is_decisive(best_score) && !is_decisive(alpha_orig) {
        best_score = (best_score * depth as i32 + beta) / (depth as i32 + 1);
    }

    // ttPv propagation on fail-low: if no move improved alpha and parent was ttPv, mark this as ttPv
    // This improves search stability by guarding future nodes on this path.
    if best_score <= alpha_orig && ply > 0 && searcher.tt_pv_stack[ply - 1] {
        tt_pv = true;
    }

    // The bound flag follows the ORIGINAL window: at or below alpha is an upper
    // bound, at or above beta a lower bound, and anything between them exact.
    let tt_data_bound = if best_score <= alpha_orig {
        TTFlag::UpperBound
    } else if best_score >= beta_orig {
        TTFlag::LowerBound
    } else {
        TTFlag::Exact
    };

    let tt_store_depth = if legal_moves == 0 {
        (depth + 6).min(MAX_PLY - 1)
    } else {
        depth
    };

    // Don't pollute the real TT entry during a singular-exclusion search: its
    // score/bound exclude the best move and its best_move is not the true one.
    // (The probe side is likewise gated on excluded_move.is_none().)
    if excluded_move.is_none() {
        store_tt_with_shared(
            searcher,
            &StoreContext {
                hash,
                depth: tt_store_depth,
                flag: tt_data_bound,
                score: best_score,
                // In check, raw_eval is borrowed from two plies up, not this position's.
                static_eval: if in_check { INFINITY + 1 } else { raw_eval },
                is_pv: tt_pv,
                best_move: tt_best_move,
                ply,
            },
        );
    }

    // Update TT Move History:
    // Tracks how reliable TT moves are: positive = TT moves tend to be best.
    // Only update in non-PV nodes to get clean cutoff/fail statistics. An exclusion
    // search has the TT move barred, so it could only ever record a miss.
    if !is_pv
        && excluded_move.is_none()
        && let Some(ref bm) = best_move
    {
        // Check if best move matches the TT move
        let tt_move_matched = tt_move
            .as_ref()
            .is_some_and(|tm| tm.from == bm.from && tm.to == bm.to);

        // Limit bonus magnitude and scale by depth
        let delta: i32 = if tt_move_matched { 809 } else { -865 };
        searcher.tt_move_history += delta - ((searcher.tt_move_history * delta.abs()) >> 13);
    }

    // No move improved alpha, so the opponent's previous move was good; credit it in
    // the history tables.
    if best_score <= alpha_orig && legal_moves > 0 && ply > 0 {
        let prior_capture = searcher.capture_history_stack[ply - 1];

        // Only reward quiet moves for now
        if !prior_capture && let Some(prev_move) = searcher.move_history[ply - 1] {
            let prev_pt = searcher.moved_piece_history[ply - 1] as usize;
            if prev_pt < 32 {
                let standard_bonus = (history_bonus_base() * depth as i32 - history_bonus_sub())
                    .min(history_bonus_cap());
                let bonus = standard_bonus / 2;
                let max_h = params::history_max_gravity();

                // Update continuation history for opponent's previous move
                // We use the same offsets (1, 2, 4) relative to the opponent's ply (ply - 1).
                let opponent_from_hash = hash_coord_16(prev_move.from.x, prev_move.from.y);
                let opponent_to_hash = hash_coord_16(prev_move.to.x, prev_move.to.y);

                let offsets = [1usize, 2, 4];
                const CONT_WEIGHTS: [i32; 3] = [1024, 712, 410];

                // The opponent moved at ply - 1, so its in-check state gates the depth.
                let prior_in_check = searcher.in_check_history[ply - 1];
                for (idx, &plies_ago) in offsets.iter().enumerate() {
                    if prior_in_check && plies_ago > 2 {
                        break;
                    }
                    // Current node: ply. Opponent move: ply - 1.
                    // Ancestor for opponent move at (ply - 1) is at depth (ply - 1) - plies_ago
                    if let Some(tp) = (ply - 1).checked_sub(plies_ago)
                        && let Some(ref ancestor_move) = searcher.move_history[tp]
                    {
                        let anc_piece = searcher.moved_piece_history[tp] as usize;
                        if anc_piece < 32 {
                            let anc_to = hash_coord_16(ancestor_move.to.x, ancestor_move.to.y);
                            let anc_ic = searcher.in_check_history[tp] as usize;
                            let anc_cap = searcher.capture_history_stack[tp] as usize;

                            let raw_adj = bonus.min(history_bonus_cap());
                            let adj = raw_adj.clamp(-max_h, max_h);
                            let weighted_adj = (adj * CONT_WEIGHTS[idx]) / 1024;

                            let slot = idx + 3 * hist_color(prev_move.piece.color());
                            let entry = &mut searcher.cont_history[slot][anc_cap][anc_ic]
                                [anc_piece][anc_to][opponent_from_hash][opponent_to_hash];
                            let cur = *entry as i32;
                            *entry =
                                (cur + weighted_adj - ((cur * weighted_adj.abs()) >> 14)) as i16;
                        }
                    }
                }

                // Update main history for opponent's previous move
                let prev_idx = hash_move_dest(&prev_move);
                let hist_adj = bonus.clamp(-max_h, max_h);
                let entry =
                    &mut searcher.history[hist_color(prev_move.piece.color())][prev_pt][prev_idx];
                *entry += hist_adj - ((*entry * hist_adj.abs()) >> 14);

                // Update pawn history for non-pawn, non-promotion opponent moves
                if prev_pt != PieceType::Pawn as usize && prev_move.promotion.is_none() {
                    let ph_idx = (game.pawn_hash & PAWN_HISTORY_MASK) as usize;
                    let pawn_adj =
                        (bonus * params::pawn_history_bonus_scale()).clamp(-max_h, max_h);
                    searcher.pawn_hist_apply(ph_idx, prev_pt, prev_idx, pawn_adj);
                }
            }
        } else if prior_capture {
            // A capture this node could not answer was a good capture (Stockfish).
            let mover = searcher.moved_piece_history[ply - 1];
            let victim = searcher.captured_type_stack[ply - 1];
            if mover < 32 && victim < 32 {
                let bonus = (history_bonus_base() * depth as i32 - history_bonus_sub())
                    .min(history_bonus_cap());
                searcher.update_capture_history(
                    PieceType::from_u8(mover),
                    PieceType::from_u8(victim),
                    bonus,
                );
            }
        }
    }

    // Correction history only learns from quiet, out-of-check nodes whose score
    // respects the bound vs static eval. Exclusion searches are barred too: their
    // score deliberately omits the best move, for a reason the keys can't represent.
    if !in_check && excluded_move.is_none() {
        let best_move_is_quiet = match best_move {
            Some(m) => {
                // BITBOARD: Fast capture check (incl. en passant)
                let captured = game.board.get_piece(m.to.x, m.to.y);
                let is_capture = game.is_en_passant(&m)
                    || captured.is_some_and(|p| !p.piece_type().is_neutral_type());
                !is_capture && m.promotion.is_none()
            }
            None => true, // No best move counts as "quiet"
        };

        // A bound only says the correction is off when it lies past the corrected eval:
        // a fail high above it, a fail low below it (Stockfish).
        let should_update = match tt_data_bound {
            TTFlag::LowerBound => best_score >= corrected_eval,
            TTFlag::UpperBound => best_score <= corrected_eval,
            TTFlag::Exact => true,
            TTFlag::None => false, // Should never happen, but be safe
        };

        if best_move_is_quiet && should_update {
            searcher.update_correction_history(
                game,
                depth,
                raw_eval,
                best_score,
                true,
                false,
                prev_move_idx,
            );
        }
    }

    best_score
}

/// Quiescence search - only search captures to avoid horizon effect
/// A strength level registers only part of what a capture from across the board wins,
/// so long-range tactics are hard for it to find; moves it plays itself at the root
/// never pass through here and keep their full value. Taking a piece just put in the
/// way of a check counts in full: any player looks at the checking piece.
#[inline]
fn skill_far_capture_score(
    searcher: &Searcher,
    ply: usize,
    m: &Move,
    captured_value: i32,
    score: i32,
) -> i32 {
    let takes_blocker = ply > 0
        && searcher.in_check_history[ply - 1]
        && searcher.move_history[ply - 1].is_some_and(|prev| prev.to == m.to);
    if searcher.skill_far_sight >= 100
        || captured_value <= 0
        || score.abs() > MATE_SCORE
        || !is_far_move(m)
        || takes_blocker
    {
        score
    } else {
        score - captured_value * (100 - searcher.skill_far_sight) / 100
    }
}

fn quiescence(
    searcher: &mut Searcher,
    game: &mut GameState,
    ply: usize,
    qs_ply: usize,
    mut alpha: i32,
    beta: i32,
    node_type: NodeType,
) -> i32 {
    let is_pv = node_type == NodeType::PV;
    if ply >= MAX_PLY - 1 {
        return evaluate(game);
    }

    // Check if we have an upcoming move that draws by repetition
    let draw_val = value_draw(searcher.hot.nodes) + draw_contempt(searcher.contempt, ply);
    if alpha < draw_val && game.upcoming_repetition(ply) {
        if draw_val >= beta {
            return draw_val;
        }
        alpha = alpha.max(draw_val);
    }

    searcher.hot.nodes += 1;
    searcher.hot.qnodes += 1;
    // Qsearch consumes roughly half of all node counts, so without this check
    // the 16k-node clear in negamax fires only when a boundary lands there.
    if searcher.hot.nodes & SLIDER_CACHE_CLEAR_MASK == 0 {
        game.spatial_indices.slider_cache.borrow_mut().clear();
    }

    // Update seldepth
    if ply > searcher.hot.seldepth {
        searcher.hot.seldepth = ply;
    }

    let in_check = game.is_in_check();

    // Draw by fifty-move rule or repetition
    if game.is_draw(ply, in_check) {
        return VALUE_DRAW + draw_contempt(searcher.contempt, ply);
    }

    // Royal capture loss must be resolved before TT probes.
    if game.has_lost_by_royal_capture() {
        return -MATE_VALUE + ply as i32;
    }

    if searcher.check_time() {
        return 0;
    }

    // TT Probe in QSearch
    let hash = game.hash;
    let alpha_orig = alpha;
    let rule50_count = game.halfmove_clock;

    // QSearch TT probe with depth 0
    let tt_probe = probe_tt_with_shared(
        searcher,
        &ProbeContext {
            hash,
            alpha,
            beta,
            depth: 0,
            ply,
            rule50_count,
            rule_limit: searcher.move_rule_limit,
        },
    );

    let (tt_hit, tt_value, tt_data_static_eval, tt_data_bound, pv_hit, tt_move) =
        if let Some(res) = tt_probe {
            (
                true,
                // An eval-only entry stores score 0 under TTFlag::None. Every other
                // consumer masks it away against a bound bit, but ProbCut's gate reads
                // the bare value and would treat that 0 as a real "below beta" bound.
                if res.tt_score == INFINITY + 1 || res.flag == TTFlag::None {
                    None
                } else {
                    Some(res.tt_score)
                },
                res.eval,
                res.flag,
                res.is_pv,
                res.best_move,
            )
        } else {
            (false, None, INFINITY + 1, TTFlag::None, false, None)
        };

    // TT Cutoff for QSearch, with negamax's guard near the move-rule limit
    if !is_pv
        && tt_hit
        && game.halfmove_clock < (searcher.move_rule_limit as u32).saturating_sub(4)
        && let Some(tt_s) = tt_value
    {
        let fails_high = tt_s >= beta;
        let bound_matches = if fails_high {
            (tt_data_bound as u8 & TTFlag::LowerBound as u8) != 0
        } else {
            (tt_data_bound as u8 & TTFlag::UpperBound as u8) != 0
        };

        if bound_matches {
            return tt_s;
        }
    }

    // Checkmate checks are legal constraints. RoyalCapture checks are not
    // terminal, but qsearch must resolve them with evasion moves; otherwise a
    // side can stand-pat while its royal is captured on the next ply.
    let must_escape = in_check && game.must_escape_check();
    let must_resolve_royal_capture = in_check && royal_capture_decides(game, game.turn);
    let tactical_check = must_escape || must_resolve_royal_capture;

    // Step 4. Static evaluation
    let mut unadjusted_static_eval = INFINITY + 1;
    let mut best_value;
    let mut best_move: Option<Move> = None;

    if tactical_check {
        best_value = -INFINITY;
    } else {
        // Calculate previous move index for correction history
        let prev_move_idx = if ply > 0 {
            let (from_hash, to_hash) = searcher.prev_move_stack[ply - 1];
            (from_hash << 4) ^ to_hash
        } else {
            0
        };

        if tt_hit {
            unadjusted_static_eval = tt_data_static_eval;
            if unadjusted_static_eval == INFINITY + 1 {
                {
                    unadjusted_static_eval = evaluate(game);
                }
            }
            best_value = searcher.adjusted_eval(game, unadjusted_static_eval, prev_move_idx);

            // ttValue can be used as a better position evaluation
            if let Some(tt_s) = tt_value
                && !is_decisive(tt_s)
            {
                let bound_matches = if tt_s > best_value {
                    (tt_data_bound as u8 & TTFlag::LowerBound as u8) != 0
                } else {
                    (tt_data_bound as u8 & TTFlag::UpperBound as u8) != 0
                };

                if bound_matches {
                    best_value = tt_s;
                }
            }
        } else {
            {
                unadjusted_static_eval = evaluate(game);
            }
            best_value = searcher.adjusted_eval(game, unadjusted_static_eval, prev_move_idx);
        }

        // Stand pat logic
        if best_value >= beta {
            if !is_decisive(best_value) {
                best_value = (best_value + beta) / 2;
            }

            // Eval only, as Stockfish: a window-dependent blend must not cut later probes.
            if !tt_hit {
                store_tt_with_shared(
                    searcher,
                    &StoreContext {
                        hash,
                        depth: 0,
                        flag: TTFlag::None,
                        score: 0,
                        static_eval: unadjusted_static_eval,
                        is_pv: false,
                        best_move: None,
                        ply,
                    },
                );
            }
            return best_value;
        }

        if best_value > alpha {
            alpha = best_value;
        }
    }

    if !tactical_check && !tt_hit {
        store_tt_with_shared(
            searcher,
            &StoreContext {
                hash,
                depth: 0,
                flag: TTFlag::None,
                score: 0,
                static_eval: unadjusted_static_eval,
                is_pv: false,
                best_move: None,
                ply,
            },
        );
    }

    if ply >= MAX_PLY - 1 {
        return best_value;
    }

    if let Some(limit) = searcher.skill_qs_limit
        && qs_ply >= limit
        && !tactical_check
    {
        return best_value;
    }

    // Qsearch depth limit: prevents exponential blowup from check/evasion chains.
    // When tactical_check is true, stand-pat is disabled and evasions recurse.
    if qs_ply >= MAX_QSEARCH_DEPTH {
        if tactical_check {
            // In check with stand-pat suppressed: a static eval would call a
            // possibly-mated position fine, so fail low instead.
            return alpha;
        }
        return best_value; // stand-pat
    }

    let mut tactical_moves = searcher.move_buffers[ply].take().unwrap_or_default();
    tactical_moves.clear();

    if tactical_check {
        // In check: checkmate variants require evasions; RoyalCapture qsearch
        // uses the same narrow evasion set to resolve whether capture is forced.
        game.get_evasion_moves_into(&mut tactical_moves);
        // Where check is not binding, taking a deciding enemy royal elsewhere wins
        // outright, and the evasion set never contains it.
        if !must_escape && royal_capture_decides(game, game.turn.opponent()) {
            let pinned = rustc_hash::FxHashMap::default();
            let ctx = MoveGenContext {
                pinned: &pinned,
                special_rights: &game.special_rights,
                en_passant: &game.en_passant,
                game_rules: &game.game_rules,
                indices: &game.spatial_indices,
                enemy_king_pos: game.enemy_king_pos(),
            };
            let mut captures = MoveList::new();
            get_quiescence_captures(&game.board, game.turn, &ctx, &mut captures);
            for m in captures.iter() {
                if game
                    .board
                    .get_piece(m.to.x, m.to.y)
                    .is_some_and(|p| p.piece_type().is_royal())
                    && !tactical_moves
                        .iter()
                        .any(|e| e.from == m.from && e.to == m.to)
                {
                    tactical_moves.push(*m);
                }
            }
        }
    } else {
        // Normal quiescence: generate captures only
        // Only quiet slider generation consults the pin map; every capture
        // generator ignores it, so computing one here is eight wasted ray walks.
        let pinned = rustc_hash::FxHashMap::default();

        let ctx = MoveGenContext {
            pinned: &pinned,
            special_rights: &game.special_rights,
            en_passant: &game.en_passant,
            game_rules: &game.game_rules,
            indices: &game.spatial_indices,
            enemy_king_pos: game.enemy_king_pos(),
        };
        if game.eval_kind == crate::evaluation::eval_kind::EvalKind::Obstocean {
            crate::evaluation::variants::obstocean_search::get_quiescence_captures(
                &game.board,
                game.turn,
                &ctx,
                &mut tactical_moves,
            );
        } else {
            get_quiescence_captures(&game.board, game.turn, &ctx, &mut tactical_moves);
        }
    }

    // Sort captures by MVV-LVA
    sort_captures(searcher, game, &mut tactical_moves);

    // Try the TT move first if it was generated here: it caused a cutoff or was
    // best at this position before, so it is a strong first try. Only hoisted when
    // already present in the list (no legality risk).
    if let Some(tt) = tt_move
        && let Some(idx) = tactical_moves
            .iter()
            .position(|m| m.from == tt.from && m.to == tt.to && m.promotion == tt.promotion)
        && idx > 0
    {
        tactical_moves.swap(0, idx);
    }

    let mut legal_moves = 0;
    let delta_margin = delta_margin();

    let prev_sq = if ply > 0 {
        searcher
            .move_history
            .get(ply - 1)
            .and_then(|m| m.as_ref().map(|mv| mv.to))
    } else {
        None
    };

    // Underpromotions almost never matter at the horizon, and a variant with five
    // promotion pieces multiplies every promoting move by five: try only the best.
    let best_promo = match game.game_rules.promotion_types.as_deref() {
        Some(ts) => ts
            .iter()
            .copied()
            .max_by_key(|&t| crate::evaluation::get_piece_value_base(t)),
        None => Some(PieceType::Queen), // the generator's default set
    };

    for m in tactical_moves.iter() {
        // Compute essential move properties
        let captured = game.board.get_piece(m.to.x, m.to.y);
        if !in_check && m.promotion.is_some() && best_promo.is_some() && m.promotion != best_promo {
            continue;
        }
        let is_capture =
            game.is_en_passant(m) || captured.is_some_and(|p| !p.piece_type().is_neutral_type());

        // Skip remaining quiet moves
        // Exception: Recaptures of the square where the opponent just moved
        let is_recapture = prev_sq.is_some_and(|sq| sq == m.to);

        let captures_royal_for_win = captured.is_some_and(|p| p.piece_type().is_royal())
            && royal_capture_decides(game, game.turn.opponent());

        // A pawn capturing a neutral obstacle is Obstocean's defining line-opening
        // tactic, yet it scores as quiet. Exempt it from the quiet cutoff; the SEE and
        // delta prunes below still bound the node growth.
        let is_obstocean_breakout = game.eval_kind
            == crate::evaluation::eval_kind::EvalKind::Obstocean
            && m.piece.piece_type() == PieceType::Pawn
            && captured.is_some_and(|p| p.piece_type() == PieceType::Obstacle);

        // Taking any other obstacle is a quiet move: without this, checking obstacle
        // captures chained through all 16 qsearch plies (650k nodes at depth 1).
        let is_obstacle_take = !is_capture
            && !is_obstocean_breakout
            && !is_recapture
            && captured.is_some_and(|p| p.piece_type().is_neutral_type());
        if is_obstacle_take && !in_check && qs_ply > 0 {
            continue;
        }

        // move_gives_check_fast is only needed to keep quiet checks; evaluate it
        // last so it is skipped for captures/recaptures and the first few moves.
        if !in_check
            && (legal_moves > 2 || is_obstacle_take)
            && !is_capture
            && !is_recapture
            && !is_obstocean_breakout
            && !StagedMoveGen::move_gives_check_fast(game, m)
        {
            continue;
        }

        // Evasions, as in Stockfish: once one has shown we are not mated, only captures
        // that do not lose material are still searched. Obstocean keeps every evasion.
        // A check that needn't be answered searched ordinary captures, so it gets the
        // ordinary floors below instead.
        if tactical_check
            && game.eval_kind != crate::evaluation::eval_kind::EvalKind::Obstocean
            && !captures_royal_for_win
            && !is_loss(best_value)
            && (!is_capture || !see_ge(game, m, -74))
        {
            continue;
        }

        if !captures_royal_for_win && !tactical_check && !is_loss(best_value) && !is_recapture {
            // A slightly losing capture can still be the point of a combination, so
            // the floor sits below zero rather than at it. Both tests are
            // thresholds, so one see_ge early-outs where a full swap would not.
            // Deep in qsearch an even trade only lengthens the chain: a melee of heavy
            // pieces trades down 16 plies wide. From there on a capture must win.
            let floor = if qs_ply >= QS_EVEN_TRADE_PLY { 1 } else { -37 };
            let need = floor.max(
                alpha
                    .saturating_sub(best_value)
                    .saturating_sub(delta_margin),
            );
            if !see_ge(game, m, need) {
                continue;
            }
        }

        let fast_legal = game.is_legal_fast(m, in_check);

        // Quiescence probes the table at every node and is about half of them, so
        // it wants the same prefetch the main loop already issues.
        // Prefetching only exists on x86_64; everywhere else `prefetch_entry` is an
        // empty body, so the child-hash arithmetic feeding it would be pure waste.
        #[cfg(all(target_arch = "x86_64", not(target_arch = "wasm32")))]
        {
            let p_color = m.piece.color();
            let from_type = m.piece.piece_type();
            let to_type = m.promotion.unwrap_or(from_type);
            let mut child_hash = game.hash
                ^ SIDE_KEY
                ^ piece_key(from_type, p_color, m.from.x, m.from.y)
                ^ piece_key(to_type, p_color, m.to.x, m.to.y);
            if let Some(cap) = captured {
                child_hash ^= piece_key(cap.piece_type(), cap.color(), m.to.x, m.to.y);
            }
            if let Some(ep) = game.en_passant
                && ep.hashed
            {
                child_hash ^= crate::search::zobrist::en_passant_key(ep.square.x, ep.square.y);
            }
            #[cfg(feature = "multithreading")]
            if let Some(tt) = SHARED_TT.get() {
                tt.prefetch_entry(child_hash);
            }
            searcher.tt.prefetch_entry(child_hash);
        }

        let undo = game.make_move(m);

        if !fast_legal && game.is_move_illegal() {
            game.undo_move(m, undo);
            continue;
        }

        legal_moves += 1;

        // Deeper qsearch nodes read the previous move and continuation-history offsets
        // from here, so without the full context they see an earlier sibling's values.
        let qs_ctx = searcher.push_move_context(ply, m, in_check, is_capture);

        let score = -quiescence(
            searcher,
            game,
            ply + 1,
            qs_ply + 1,
            -beta,
            -alpha,
            node_type,
        );

        game.undo_move(m, undo);
        let score = if searcher.skill_far_sight < 100 {
            let captured_value = captured
                .filter(|p| !p.piece_type().is_neutral_type())
                .map_or(0, |p| game.get_piece_value(p.piece_type(), p.color()));
            skill_far_capture_score(searcher, ply, m, captured_value, score)
        } else {
            score
        };

        searcher.pop_move_context(ply, qs_ctx);

        if searcher.hot.stopped {
            searcher.move_buffers[ply] = Some(tactical_moves);
            return best_value;
        }

        if score > best_value {
            best_value = score;

            if score > alpha {
                alpha = score;
                best_move = Some(*m);
            }
        }

        if alpha >= beta {
            break;
        }
    }

    if legal_moves == 0 {
        let checkmate = tactical_check;
        let no_pieces = !game.has_pieces(game.turn);
        if checkmate || no_pieces {
            searcher.move_buffers[ply] = Some(tactical_moves);
            return -MATE_VALUE + ply as i32;
        }
    }

    searcher.move_buffers[ply] = Some(tactical_moves);

    if !is_decisive(best_value) && best_value > beta {
        best_value = (best_value + beta) / 2;
    }

    let tt_flag = if best_value >= beta {
        TTFlag::LowerBound
    } else if best_value <= alpha_orig {
        TTFlag::UpperBound
    } else {
        TTFlag::Exact
    };

    store_tt_with_shared(
        searcher,
        &StoreContext {
            hash,
            depth: 0,
            flag: tt_flag,
            score: best_value,
            static_eval: unadjusted_static_eval,
            is_pv: pv_hit,
            best_move,
            ply,
        },
    );

    // Skips tactical_check (sentinel, no real eval). Only Obstocean learns here:
    // its widened qsearch resolves position so the gap is real signal; elsewhere
    // it's unidentifiable tactical noise (measured mean |diff| 127cp vs 33cp).
    let widened_qsearch = game.eval_kind == crate::evaluation::eval_kind::EvalKind::Obstocean;
    if !tactical_check && widened_qsearch {
        let prev_move_idx = if ply > 0 {
            let (from_hash, to_hash) = searcher.prev_move_stack[ply - 1];
            (from_hash << 4) ^ to_hash
        } else {
            0
        };

        searcher.update_correction_history(
            game,
            0, // depth 0 for QSearch
            unadjusted_static_eval,
            best_value,
            true,  // best_move_is_quiet
            false, // We already checked for check
            prev_move_idx,
        );
    }

    best_value
}

#[cfg(test)]
mod tests;
