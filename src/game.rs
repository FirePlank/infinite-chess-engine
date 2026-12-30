use crate::Variant;

use crate::board::{Board, Coordinate, Piece, PieceType, PlayerColor};
use crate::evaluation::get_piece_phase;
use crate::moves::{
    Move, MoveList, SpatialIndices, get_pseudo_legal_moves, get_pseudo_legal_moves_for_piece_into,
    get_pseudo_legal_moves_into, is_square_attacked,
};
use crate::utils::is_prime_i64;
use arrayvec::ArrayVec;
use rustc_hash::FxHashSet;
use serde::{Deserialize, Serialize};
use smallvec::SmallVec;

/// How a player wins the game.
#[derive(Copy, Clone, Debug, PartialEq, Eq, Serialize, Deserialize, Default)]
pub enum WinCondition {
    #[default]
    Checkmate,
    RoyalCapture,
    AllRoyalsCaptured,
    AllPiecesCaptured,
}

impl std::str::FromStr for WinCondition {
    type Err = ();

    /// Parse a win condition from a string.
    fn from_str(s: &str) -> Result<Self, Self::Err> {
        match s.to_lowercase().as_str() {
            "checkmate" => Ok(WinCondition::Checkmate),
            "royalcapture" => Ok(WinCondition::RoyalCapture),
            "allroyalscaptured" => Ok(WinCondition::AllRoyalsCaptured),
            "allpiecescaptured" => Ok(WinCondition::AllPiecesCaptured),
            _ => Err(()),
        }
    }
}

impl WinCondition {
    /// Select the most appropriate win condition from a list based on priority.
    /// Priority: Checkmate > RoyalCapture > AllRoyalsCaptured > AllPiecesCaptured.
    pub fn select(conditions: &[WinCondition], opponent_has_royal: bool) -> Self {
        if !opponent_has_royal {
            return WinCondition::AllPiecesCaptured;
        }
        if conditions.contains(&WinCondition::Checkmate) {
            WinCondition::Checkmate
        } else if conditions.contains(&WinCondition::RoyalCapture) {
            WinCondition::RoyalCapture
        } else if conditions.contains(&WinCondition::AllRoyalsCaptured) {
            WinCondition::AllRoyalsCaptured
        } else if conditions.contains(&WinCondition::AllPiecesCaptured) {
            WinCondition::AllPiecesCaptured
        } else {
            WinCondition::Checkmate // Default
        }
    }
}

impl WinCondition {
    /// Returns true if this win condition requires the opponent to respond to check.
    /// For Checkmate, checks must be addressed. For capture-based conditions, king can be taken.
    #[inline]
    pub fn requires_check_evasion(&self) -> bool {
        matches!(self, WinCondition::Checkmate)
    }

    /// Returns true if this win condition is based on capturing royal pieces.
    /// Used to gate royal capture checks for zero overhead on standard chess.
    #[inline]
    pub fn is_royal_capture_based(&self) -> bool {
        matches!(
            self,
            WinCondition::RoyalCapture | WinCondition::AllRoyalsCaptured
        )
    }
}

#[derive(Debug, Copy, Clone, Serialize, Deserialize)]
pub struct EnPassantState {
    pub square: Coordinate,
    pub pawn_square: Coordinate,
    /// Only a capturable target enters the hash, so transpositions that differ by a
    /// dead en-passant square still share TT entries and count as repetitions.
    #[serde(default)]
    pub hashed: bool,
}

/// Promotion ranks configuration for a variant
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct PromotionRanks {
    pub white: Vec<i64>,
    pub black: Vec<i64>,
}

impl Default for PromotionRanks {
    fn default() -> Self {
        Self {
            white: vec![8],
            black: vec![1],
        }
    }
}

/// Game rules that can vary between chess variants
#[derive(Debug, Clone, Serialize, Deserialize, Default)]
pub struct GameRules {
    pub promotion_ranks: PromotionRanks,
    #[serde(skip)]
    pub promotion_types: Option<Vec<PieceType>>, // Pre-converted promotion piece types (fast)
    pub promotions_allowed: Option<Vec<String>>, // Piece type codes (only for serialization)
    pub move_rule_limit: Option<u32>,            // 50-move rule limit in halfmoves (default 100)
    /// Win condition for White: what White must do to beat Black.
    /// E.g., "checkmate" means White must checkmate Black to win.
    #[serde(skip)]
    pub white_win_condition: WinCondition,
    /// Win condition for Black: what Black must do to beat White.
    /// E.g., "allpiecescaptured" means Black must capture all of White's pieces to win.
    #[serde(skip)]
    pub black_win_condition: WinCondition,
    /// Game variant used for move generation in specific variants.
    #[serde(skip)]
    pub variant: Option<crate::Variant>,
}

impl GameRules {
    /// Convert promotions_allowed strings to PieceTypes once
    pub fn init_promotion_types(&mut self) {
        if let Some(ref allowed) = self.promotions_allowed {
            self.promotion_types = Some(
                allowed
                    .iter()
                    .filter_map(|s| PieceType::parse_promotion_code(s))
                    .collect(),
            );
        }
    }
}

/// Entry in move history for repetition detection.
/// Stores move details to check if a reversal would repeat a position.
#[derive(Clone, Copy, Debug)]
pub struct MoveHistoryEntry {
    pub from_x: i64,
    pub from_y: i64,
    pub to_x: i64,
    pub to_y: i64,
    pub piece_type: PieceType,
}

/// The board changes of one move (or none, for a null move) and the hashes around it, so
/// the NNUE can update its accumulators instead of rebuilding them.
#[derive(Clone, Copy, Debug)]
pub struct NnueDelta {
    pub before: u64,
    pub after: u64,
    pub n: u8,
    /// (x, y, packed piece, added)
    pub ops: [(i64, i64, u8, bool); 6],
}

impl NnueDelta {
    #[inline]
    fn new(before: u64) -> Self {
        NnueDelta {
            before,
            after: 0,
            n: 0,
            ops: [(0, 0, 0, false); 6],
        }
    }

    #[inline]
    fn push(&mut self, x: i64, y: i64, p: Piece, added: bool) {
        self.ops[self.n as usize] = (x, y, p.packed(), added);
        self.n += 1;
    }
}

#[derive(Clone)]
pub struct UndoMove {
    pub captured_piece: Option<Piece>,
    pub old_en_passant: Option<EnPassantState>,
    pub old_halfmove_clock: u32,
    pub old_hash: u64, // Hash before the move was made
    pub special_rights_removed: ArrayVec<Coordinate, 4>, // Track which special rights were removed (re-insert on undo)
    /// Royal positions before move
    pub old_white_royals: SmallVec<[Coordinate; 1]>,
    pub old_black_royals: SmallVec<[Coordinate; 1]>,
    /// Old repetition value for restoration
    pub old_repetition: i32,
    pub old_plies_since_rights_loss: u32,
    pub old_clock_reset_had_ep: bool,
    /// Piece captured via en passant (could be a promoted piece, not just a pawn)
    pub ep_captured_piece: Option<Piece>,
    /// Incremental castling state for O(1) restoration
    pub old_effective_castling_rights: u8,
    pub old_castling_partner_counts: [u16; 4],
    pub old_total_phase: i32,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct GameState {
    pub board: Board,
    pub turn: PlayerColor,
    /// Special rights for pieces - includes both castling rights (kings/rooks) AND
    /// pawn double-move rights. A piece with its coordinate in this set has its special rights.
    pub special_rights: crate::rights::SpecialRights,
    pub en_passant: Option<EnPassantState>,
    pub halfmove_clock: u32,
    pub fullmove_number: u32,
    pub material_score: i32,   // Positive = White advantage
    pub game_rules: GameRules, // Variant-specific rules
    /// Optional variant identifier (e.g. "Classical", "Pawn_Horde"), used for
    /// variant-specific evaluation and tuning. Not serialized.
    #[serde(skip)]
    pub variant: Option<crate::Variant>,
    /// Evaluator selected from the position's characteristics (board bounds,
    /// piece composition, obstacle density) rather than the variant tag.
    /// Computed once in `finalize_setup` and read on the eval hot path.
    #[serde(skip)]
    pub eval_kind: crate::evaluation::eval_kind::EvalKind,
    #[serde(skip)]
    pub hash: u64, // Incrementally maintained Zobrist hash
    #[serde(skip)]
    pub hash_stack: Vec<u64>, // Position hashes for repetition detection
    #[serde(skip)]
    pub null_moves: u8, // Counter for null moves (for repetition detection)
    #[serde(skip)]
    pub white_piece_count: u16,
    #[serde(skip)]
    pub black_piece_count: u16,
    /// Neutral pieces other than obstacles: voids, which never move or leave.
    #[serde(skip)]
    pub non_obstacle_neutrals: u16,
    #[serde(skip)]
    pub white_royal_bonus: i32,
    #[serde(skip)]
    pub black_royal_bonus: i32,
    #[serde(skip)]
    pub white_pawn_count: u16,
    #[serde(skip)]
    pub black_pawn_count: u16,
    /// Starting piece counts (non-pawn) for game phase calculation
    /// Set once when game is initialized, never changes
    #[serde(skip)]
    pub starting_white_pieces: u16,
    #[serde(skip)]
    pub starting_black_pieces: u16,
    #[serde(skip)]
    pub starting_white_royals: u8,
    #[serde(skip)]
    pub starting_black_royals: u8,
    /// Piece coordinates per color for fast iteration
    #[serde(skip)]
    pub white_pieces: Vec<(i64, i64)>,
    #[serde(skip)]
    pub black_pieces: Vec<(i64, i64)>,
    /// Spatial indices for fast sliding move and attack queries
    #[serde(skip)]
    pub spatial_indices: SpatialIndices,
    /// Cached dynamic back ranks derived from promotion_ranks. These are
    /// computed once when the game is created.
    #[serde(skip)]
    pub white_back_rank: i64,
    #[serde(skip)]
    pub black_back_rank: i64,
    /// Cached effective promotion ranks per color, computed once when the
    /// game is created. Used by pawn evaluation to avoid per-eval scans of
    /// game_rules.promotion_ranks.
    #[serde(skip)]
    pub white_promo_rank: i64,
    #[serde(skip)]
    pub black_promo_rank: i64,
    /// A side has several promotion ranks (custom ICN only), so a pawn's rank depends
    /// on where it stands; see `white_promo_rank_for`.
    #[serde(skip)]
    pub multi_promo_ranks: bool,
    /// Cached royal positions for O(1) lookup. Updated incrementally in make/undo.
    #[serde(skip)]
    pub white_royals: SmallVec<[Coordinate; 1]>,
    #[serde(skip)]
    pub black_royals: SmallVec<[Coordinate; 1]>,

    /// Pawn structure hash for correction history (helps CoaIP variants).
    #[serde(skip)]
    pub pawn_hash: u64,
    /// White non-pawn piece position hash for correction history.
    #[serde(skip)]
    pub white_nonpawn_hash: u64,
    /// Black non-pawn piece position hash for correction history.
    #[serde(skip)]
    pub black_nonpawn_hash: u64,
    /// Material configuration hash for correction history.
    #[serde(skip)]
    pub material_hash: u64,
    /// Incremental game phase tracking.
    #[serde(skip)]
    pub total_phase: i32,
    /// Phase of the game's starting position - the anchor for the relative
    /// taper clock, so each variant ages on its own material scale.
    #[serde(skip)]
    pub initial_phase: i32,
    /// Minor piece position hash for correction history (Knights and Bishops).
    #[serde(skip)]
    pub minor_hash: u64,
    /// Repetition information: distance to previous occurrence of same position.
    /// 0 = no repetition, positive = distance to first occurrence, negative = threefold.
    /// Computed during make_move for O(1) is_repetition check.
    #[serde(skip)]
    pub repetition: i32,
    /// Cached effective castling rights bitfield: 0=WKS, 1=WQS, 2=BKS, 3=BQS
    #[serde(skip)]
    pub effective_castling_rights: u8,
    /// Number of castling partners for each color/direction that still have special rights.
    /// Indexed by: 0=WKS, 1=WQS, 2=BKS, 3=BQS
    #[serde(skip)]
    pub castling_partner_counts: [u16; 4],
    /// Maps a pinned white piece to its pin direction, running from the king through
    /// the piece to the pinner. A pinned piece may only move along that line.
    #[serde(skip)]
    pub pinned_white: rustc_hash::FxHashMap<(i64, i64), (i64, i64)>,
    /// Pinned pieces for black
    #[serde(skip)]
    pub pinned_black: rustc_hash::FxHashMap<(i64, i64), (i64, i64)>,
    /// Move history for repetition detection.
    /// Stores (from, to, piece_type) for each move.
    #[serde(skip)]
    pub move_history: Vec<MoveHistoryEntry>,
    /// One entry per move or null move made since the position was set up.
    #[serde(skip)]
    pub nnue_log: Vec<NnueDelta>,
    /// Search ply distance from last null move.
    #[serde(skip)]
    pub plies_from_null: u32,
    /// Plies since a move removed a special right. As on the site, a lost right is one-way:
    /// no position before it can repeat, even when the right no longer mattered for play.
    #[serde(skip)]
    pub plies_since_rights_loss: u32,
    /// Whether the position the halfmove clock last reset at had an en passant square. The
    /// site counts it, capturable or not, so no later position can repeat that one.
    #[serde(skip)]
    pub clock_reset_had_ep: bool,
}

// For backwards compatibility, keep castling_rights as an alias
impl GameState {
    /// Returns pieces that can castle (kings/royals and any non-pawn partner with special rights)
    pub fn castling_rights(&self) -> FxHashSet<Coordinate> {
        let mut rights = FxHashSet::default();
        for coord in self.special_rights.iter() {
            if let Some(piece) = self.board.get_piece(coord.x, coord.y) {
                // Include royals (kings) and any non-pawn piece as potential castling partners
                // This matches the move generation logic which accepts any non-pawn, non-royal piece
                if piece.piece_type().is_royal() || piece.piece_type() != PieceType::Pawn {
                    rights.insert(coord);
                }
            }
        }
        rights
    }

    /// Check if a piece at the given coordinate has its special rights
    pub fn has_special_right(&self, coord: &Coordinate) -> bool {
        self.special_rights.contains(coord)
    }

    #[inline]
    fn is_castling_partner_piece(piece: Piece) -> bool {
        piece.piece_type() != PieceType::Pawn && !piece.piece_type().is_royal()
    }

    #[inline]
    fn castling_bit_index(color: PlayerColor, royal_x: i64, partner_x: i64) -> Option<usize> {
        match color {
            PlayerColor::White => Some(if partner_x > royal_x { 0 } else { 1 }),
            PlayerColor::Black => Some(if partner_x > royal_x { 2 } else { 3 }),
            PlayerColor::Neutral => None,
        }
    }

    fn recompute_castling_state(&mut self) {
        self.castling_partner_counts = [0; 4];
        self.effective_castling_rights = 0;

        for royal in self.white_royals.iter().chain(self.black_royals.iter()) {
            if !self.special_rights.contains(royal) {
                continue;
            }
            let Some(royal_piece) = self.board.get_piece(royal.x, royal.y) else {
                continue;
            };
            if !royal_piece.piece_type().can_castle() {
                continue;
            }

            for coord in self.special_rights.iter_rank(royal.y) {
                if coord.x == royal.x {
                    continue;
                }
                let Some(partner) = self.board.get_piece(coord.x, coord.y) else {
                    continue;
                };
                if partner.color() != royal_piece.color()
                    || !Self::is_castling_partner_piece(partner)
                {
                    continue;
                }
                if let Some(idx) = Self::castling_bit_index(royal_piece.color(), royal.x, coord.x) {
                    self.castling_partner_counts[idx] =
                        self.castling_partner_counts[idx].saturating_add(1);
                    self.effective_castling_rights |= 1 << idx;
                }
            }
        }
    }

    /// The promotion rank a White pawn on rank `y` is heading for. One rank per side
    /// (every preset) is a single flag test; several pick the next one ahead.
    #[inline(always)]
    pub fn white_promo_rank_for(&self, y: i64) -> i64 {
        if self.multi_promo_ranks {
            self.next_promo_rank(true, y)
        } else {
            self.white_promo_rank
        }
    }

    /// As `white_promo_rank_for`, for a Black pawn on rank `y`.
    #[inline(always)]
    pub fn black_promo_rank_for(&self, y: i64) -> i64 {
        if self.multi_promo_ranks {
            self.next_promo_rank(false, y)
        } else {
            self.black_promo_rank
        }
    }

    /// Nearest promotion rank ahead of a pawn on rank `y`; with none ahead, the side's
    /// first rank, which the pawn is then past.
    #[cold]
    #[inline(never)]
    fn next_promo_rank(&self, white: bool, y: i64) -> i64 {
        let ranks = &self.game_rules.promotion_ranks;
        if white {
            ranks
                .white
                .iter()
                .copied()
                .filter(|&r| r > y)
                .min()
                .unwrap_or(self.white_promo_rank)
        } else {
            ranks
                .black
                .iter()
                .copied()
                .filter(|&r| r < y)
                .max()
                .unwrap_or(self.black_promo_rank)
        }
    }

    fn needs_precise_castling_rights_hash(&self) -> bool {
        self.castling_partner_counts.iter().any(|&count| count > 1)
    }

    #[inline]
    fn castling_hash(&self) -> u64 {
        use crate::search::zobrist::{
            castling_rights_key_from_bitfield, castling_special_right_key,
        };

        let mut h = castling_rights_key_from_bitfield(self.effective_castling_rights);

        if self.needs_precise_castling_rights_hash() {
            for coord in self.special_rights.iter() {
                if let Some(piece) = self.board.get_piece(coord.x, coord.y)
                    && piece.piece_type() != PieceType::Pawn
                {
                    h ^= castling_special_right_key(coord.x, coord.y);
                }
            }
        }

        h
    }
}

/// Midpoint of the `width`-wide interval holding the most of `keys` (sorted in
/// place), for placing a direct-mapped window over the densest cluster.
fn densest_center(keys: &mut [i64], width: i64) -> i64 {
    keys.sort_unstable();
    let (mut best, mut lo, mut hi) = (0, 0, 0);
    let mut j = 0;
    for i in 0..keys.len() {
        while keys[i] as i128 - keys[j] as i128 >= width as i128 {
            j += 1;
        }
        if i - j + 1 > best {
            (best, lo, hi) = (i - j + 1, j, i);
        }
    }
    ((keys[lo] as i128 + keys[hi] as i128) / 2) as i64
}

#[cfg(test)]
thread_local! {
    static EVASION_LEAPER_FAST: std::cell::Cell<bool> = const { std::cell::Cell::new(true) };
}

/// Lets tests compare evasions with and without the leaper fast path.
#[inline(always)]
fn evasion_leaper_fast_path() -> bool {
    #[cfg(test)]
    return EVASION_LEAPER_FAST.with(|c| c.get());
    #[cfg(not(test))]
    true
}

impl Default for GameState {
    fn default() -> Self {
        Self::new()
    }
}

impl GameState {
    pub fn new() -> Self {
        GameState {
            board: Board::new(),
            turn: PlayerColor::White,
            special_rights: crate::rights::SpecialRights::new(),
            en_passant: None,
            halfmove_clock: 0,
            fullmove_number: 1,
            material_score: 0,
            game_rules: GameRules::default(),
            variant: None,
            eval_kind: crate::evaluation::eval_kind::EvalKind::default(),
            hash: 0,
            hash_stack: Vec::with_capacity(128),
            null_moves: 0,
            white_piece_count: 0,
            black_piece_count: 0,
            non_obstacle_neutrals: 0,
            white_pawn_count: 0,
            black_pawn_count: 0,
            starting_white_pieces: 0,
            starting_black_pieces: 0,
            starting_white_royals: 0,
            starting_black_royals: 0,
            white_pieces: Vec::new(),
            black_pieces: Vec::new(),
            spatial_indices: SpatialIndices::default(),
            white_back_rank: 1,
            black_back_rank: 8,
            white_promo_rank: i64::MIN,
            black_promo_rank: i64::MAX,
            multi_promo_ranks: false,
            white_royals: SmallVec::new(),
            black_royals: SmallVec::new(),
            pawn_hash: 0,
            white_nonpawn_hash: 0,
            black_nonpawn_hash: 0,
            material_hash: 0,
            minor_hash: 0,
            repetition: 0,
            effective_castling_rights: 0,
            castling_partner_counts: [0; 4],
            pinned_white: rustc_hash::FxHashMap::default(),
            pinned_black: rustc_hash::FxHashMap::default(),
            move_history: Vec::with_capacity(128),
            nnue_log: Vec::with_capacity(128),
            plies_from_null: 0,
            plies_since_rights_loss: 0,
            clock_reset_had_ep: false,
            total_phase: 0,
            initial_phase: 0,
            white_royal_bonus: 50,
            black_royal_bonus: 50,
        }
    }

    pub fn new_with_rules(game_rules: GameRules) -> Self {
        GameState {
            board: Board::new(),
            turn: PlayerColor::White,
            special_rights: crate::rights::SpecialRights::new(),
            en_passant: None,
            halfmove_clock: 0,
            fullmove_number: 1,
            material_score: 0,
            game_rules,
            variant: None,
            eval_kind: crate::evaluation::eval_kind::EvalKind::default(),
            hash: 0,
            hash_stack: Vec::with_capacity(128),
            null_moves: 0,
            white_piece_count: 0,
            black_piece_count: 0,
            non_obstacle_neutrals: 0,
            white_pawn_count: 0,
            black_pawn_count: 0,
            starting_white_pieces: 0,
            starting_black_pieces: 0,
            starting_white_royals: 0,
            starting_black_royals: 0,
            white_pieces: Vec::new(),
            black_pieces: Vec::new(),
            spatial_indices: SpatialIndices::default(),
            white_back_rank: 1,
            black_back_rank: 8,
            white_promo_rank: 2_000_000_000_000_000,
            black_promo_rank: -2_000_000_000_000_000,
            multi_promo_ranks: false,
            white_royals: SmallVec::new(),
            black_royals: SmallVec::new(),
            pawn_hash: 0,
            white_nonpawn_hash: 0,
            black_nonpawn_hash: 0,
            material_hash: 0,
            minor_hash: 0,
            repetition: 0,
            effective_castling_rights: 0,
            castling_partner_counts: [0; 4],
            pinned_white: rustc_hash::FxHashMap::default(),
            pinned_black: rustc_hash::FxHashMap::default(),
            move_history: Vec::with_capacity(128),
            nnue_log: Vec::with_capacity(128),
            plies_from_null: 0,
            plies_since_rights_loss: 0,
            clock_reset_had_ep: false,
            total_phase: 0,
            initial_phase: 0,
            white_royal_bonus: 50,
            black_royal_bonus: 50,
        }
    }

    pub fn get_piece_value(&self, pt: PieceType, color: PlayerColor) -> i32 {
        let base = crate::evaluation::base::get_piece_value_base(pt);
        if pt.is_royal() {
            match color {
                PlayerColor::White => base + self.white_royal_bonus,
                PlayerColor::Black => base + self.black_royal_bonus,
                _ => base,
            }
        } else {
            base
        }
    }

    /// What the search takes a piece to be worth in an exchange.
    #[inline]
    pub fn exchange_value(&self, pt: PieceType, color: PlayerColor) -> i32 {
        use crate::search::params as p;
        if self.eval_kind != crate::evaluation::eval_kind::EvalKind::Generic {
            return self.get_piece_value(pt, color);
        }
        match pt {
            PieceType::Pawn => p::t_v_pawn(),
            PieceType::Knight => p::t_v_knight(),
            PieceType::Bishop => p::t_v_bishop(),
            PieceType::Rook => p::t_v_rook(),
            PieceType::Queen => p::t_v_queen(),
            PieceType::Guard => p::t_v_guard(),
            PieceType::Archbishop => p::t_v_arch(),
            PieceType::Chancellor => p::t_v_chanc(),
            PieceType::Hawk => p::t_v_hawk(),
            PieceType::Rose => p::t_v_rose(),
            PieceType::Knightrider => p::t_v_rider(),
            PieceType::Huygen => p::t_v_huygen(),
            PieceType::Camel | PieceType::Giraffe | PieceType::Zebra => {
                self.get_piece_value(pt, color) * p::t_v_leap() / 100
            }
            _ => self.get_piece_value(pt, color),
        }
    }

    /// Recompute piece counts, rebuild piece lists, and find king positions from the board
    pub fn recompute_piece_counts(&mut self) {
        let mut white: u16 = 0;
        let mut black: u16 = 0;
        let mut white_pawns: u16 = 0;
        let mut black_pawns: u16 = 0;
        let mut non_obstacle_neutrals: u16 = 0;
        self.total_phase = 0;
        self.white_pieces.clear();
        self.black_pieces.clear();
        self.white_royals.clear();
        self.black_royals.clear();

        // BITBOARD: Use tile-based CTZ iteration for O(popcount) piece enumeration
        for (cx, cy, tile) in self.board.tiles.iter() {
            // A void packs to 0, so it is counted from the neutral plane, not below.
            let mut neutral = tile.occ_void;
            while neutral != 0 {
                let idx = neutral.trailing_zeros() as usize;
                neutral &= neutral - 1;
                let packed = tile.piece[idx];
                non_obstacle_neutrals += (packed == 0
                    || crate::board::Piece::from_packed(packed).piece_type() != PieceType::Obstacle)
                    as u16;
            }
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

                // Track king positions (any royal piece)
                if piece.piece_type().is_royal() {
                    if piece.color() == PlayerColor::White {
                        if !self.white_royals.contains(&Coordinate::new(x, y)) {
                            self.white_royals.push(Coordinate::new(x, y));
                        }
                    } else if piece.color() == PlayerColor::Black
                        && !self.black_royals.contains(&Coordinate::new(x, y))
                    {
                        self.black_royals.push(Coordinate::new(x, y));
                    }
                }
                self.total_phase += get_piece_phase(piece.piece_type());
                match piece.color() {
                    PlayerColor::White => {
                        white = white.saturating_add(1);
                        self.white_pieces.push((x, y));
                        // Track pawns and non-pawn material
                        if piece.piece_type() == PieceType::Pawn {
                            white_pawns += 1;
                        }
                    }
                    PlayerColor::Black => {
                        black = black.saturating_add(1);
                        self.black_pieces.push((x, y));
                        // Track pawns and non-pawn material
                        if piece.piece_type() == PieceType::Pawn {
                            black_pawns += 1;
                        }
                    }
                    PlayerColor::Neutral => {}
                }
            }
        }
        self.non_obstacle_neutrals = non_obstacle_neutrals;
        self.white_piece_count = white;
        self.black_piece_count = black;
        self.white_pawn_count = white_pawns;
        self.black_pawn_count = black_pawns;

        self.spatial_indices.rebuild(&self.board);
        self.recenter_windows();
        self.recompute_castling_state();
        // Recompute check squares for O(1) check detection
        self.recompute_pins();
        self.recompute_correction_hashes();
    }

    /// Compute pinned pieces for a specific king position.
    /// Returns a map of pinned piece coordinate -> pin direction (dx, dy).
    /// Used by move generation to ensure pinned pieces only move along the pin ray.
    pub fn compute_pins(
        &self,
        king_pos: &Coordinate,
        us: PlayerColor,
    ) -> rustc_hash::FxHashMap<Coordinate, (i64, i64)> {
        let mut pinned = rustc_hash::FxHashMap::default();
        let them = us.opponent();

        // 8 directions for slider rays
        const DIRECTIONS: [(i64, i64); 8] = [
            (0, 1),
            (0, -1),
            (1, 0),
            (-1, 0),
            (1, 1),
            (-1, 1),
            (1, -1),
            (-1, -1),
        ];
        use crate::attacks::{is_diag_slider, is_ortho_slider};

        for (dir_idx, (dx, dy)) in DIRECTIONS.iter().enumerate() {
            let is_ortho = dir_idx < 4;

            if let Some((bx, by)) = self.find_first_blocker_on_ray(king_pos.x, king_pos.y, *dx, *dy)
                && self.board.is_occupied_by_color(bx, by, us)
                && let Some((bx2, by2)) = self.find_first_blocker_on_ray(bx, by, *dx, *dy)
                && let Some(p2) = self.board.get_piece(bx2, by2)
                && p2.color() == them
            {
                // Check if it attacks along this ray
                let pt2 = p2.piece_type();
                if (is_ortho && is_ortho_slider(pt2)) || (!is_ortho && is_diag_slider(pt2)) {
                    pinned.insert(Coordinate::new(bx, by), (*dx, *dy));
                }
            }
        }
        pinned
    }

    /// Precompute check squares for both kings.
    /// For each king, stores the (x, y, piece_type) tuples for squares from which
    /// knights and pawns can give check. Also computes slider rays for O(1) slider check.
    #[inline]
    /// Recompute the pin maps consulted by SEE.
    pub fn recompute_pins(&mut self) {
        use crate::attacks::{is_diag_slider, is_ortho_slider};

        const DIRECTIONS: [(i64, i64); 8] = [
            (0, 1),   // N (index 0)
            (0, -1),  // S (index 1)
            (1, 0),   // E (index 2)
            (-1, 0),  // W (index 3)
            (1, 1),   // NE (index 4)
            (-1, 1),  // NW (index 5)
            (1, -1),  // SE (index 6)
            (-1, -1), // SW (index 7)
        ];

        self.pinned_white.clear();
        self.pinned_black.clear();

        if let Some(wk) = self.white_royals.first() {
            let (kx, ky) = (wk.x, wk.y);
            for (dir_idx, (dx, dy)) in DIRECTIONS.iter().enumerate() {
                if let Some((bx, by)) = self.find_first_blocker_on_ray(kx, ky, *dx, *dy) {
                    let p1 = self.board.get_piece(bx, by).unwrap();
                    let is_ortho = dir_idx < 4;
                    if p1.color() != PlayerColor::White {
                        continue; // enemy or neutral: nothing of ours to pin
                    }
                    if let Some((bx2, by2)) = self.find_first_blocker_on_ray(bx, by, *dx, *dy)
                        && let Some(p2) = self.board.get_piece(bx2, by2)
                        && p2.color() == PlayerColor::Black
                    {
                        let pt2 = p2.piece_type();
                        if (is_ortho && is_ortho_slider(pt2)) || (!is_ortho && is_diag_slider(pt2))
                        {
                            self.pinned_white.insert((bx, by), (*dx, *dy));
                        }
                    }
                }
            }
        }

        if let Some(bk) = self.black_royals.first() {
            let (kx, ky) = (bk.x, bk.y);
            for (dir_idx, (dx, dy)) in DIRECTIONS.iter().enumerate() {
                if let Some((bx, by)) = self.find_first_blocker_on_ray(kx, ky, *dx, *dy) {
                    let p1 = self.board.get_piece(bx, by).unwrap();
                    let is_ortho = dir_idx < 4;
                    if p1.color() != PlayerColor::Black {
                        continue;
                    }
                    if let Some((bx2, by2)) = self.find_first_blocker_on_ray(bx, by, *dx, *dy)
                        && let Some(p2) = self.board.get_piece(bx2, by2)
                        && p2.color() == PlayerColor::White
                    {
                        let pt2 = p2.piece_type();
                        if (is_ortho && is_ortho_slider(pt2)) || (!is_ortho && is_diag_slider(pt2))
                        {
                            self.pinned_black.insert((bx, by), (*dx, *dy));
                        }
                    }
                }
            }
        }
    }

    /// Find the first blocker on a ray from (start_x, start_y) in direction (dx, dy).
    /// Uses spatial indices for O(1) lookup per direction.
    /// Returns Some((x, y)) if a blocker exists, None if ray is infinite.
    #[inline]
    fn find_first_blocker_on_ray(
        &self,
        start_x: i64,
        start_y: i64,
        dx: i64,
        dy: i64,
    ) -> Option<(i64, i64)> {
        // SpatialIndices keeps (coord, packed_piece) sorted per line, so the nearest
        // piece in a direction is a binary search rather than a walk.

        if dx == 0 {
            // Vertical ray (N or S) - use cols[start_x] to get all y coords
            if let Some(col_vec) = self.spatial_indices.cols.get(&start_x)
                && let Some((found_y, _packed)) = col_vec.find_nearest(start_y, dy)
            {
                return Some((start_x, found_y));
            }
        } else if dy == 0 {
            // Horizontal ray (E or W) - use rows[start_y] to get all x coords
            if let Some((found_x, _packed)) = self
                .spatial_indices
                .rows
                .get(&start_y)
                .and_then(|row_vec| row_vec.find_nearest(start_x, dx))
            {
                return Some((found_x, start_y));
            }
        } else {
            // Diagonal rays
            let diag_key = start_x - start_y;
            let anti_key = start_x + start_y;

            if dx == dy {
                // Main diagonal (NE or SW: dx == dy) - use diag1
                if let Some(diag_vec) = self.spatial_indices.diag1.get(&diag_key) {
                    // diag1 is indexed by x, so search for x in direction dx
                    if let Some((found_x, _packed)) = diag_vec.find_nearest(start_x, dx) {
                        // Reconstruct y from x: on main diagonal, x - y = diag_key
                        let found_y = found_x - diag_key;
                        return Some((found_x, found_y));
                    }
                }
            } else {
                // Anti-diagonal (NW or SE: dx != dy) - use diag2
                if let Some(anti_vec) = self.spatial_indices.diag2.get(&anti_key) {
                    // diag2 is indexed by x, search in direction dx
                    if let Some((found_x, _packed)) = anti_vec.find_nearest(start_x, dx) {
                        // Reconstruct y from x: on anti-diagonal, x + y = anti_key
                        let found_y = anti_key - found_x;
                        return Some((found_x, found_y));
                    }
                }
            }
        }
        None // Infinite ray
    }

    fn is_on_check_ray(
        &self,
        target: &Coordinate,
        king_sq: &Coordinate,
        step_x: i64,
        step_y: i64,
        check_dist: i64,
        checker_type: PieceType,
    ) -> bool {
        let dx = target.x - king_sq.x;
        let dy = target.y - king_sq.y;

        // For the target to be on the check ray, it must satisfy:
        // target = king + k * (step_x, step_y) for some k in 1..=check_dist
        // This means: dx = k * step_x and dy = k * step_y for the same k

        // Handle horizontal/vertical/diagonal rays
        let k = if step_x != 0 && step_y != 0 {
            // Diagonal: both dx and dy must give the same k
            if dx % step_x != 0 || dy % step_y != 0 {
                return false;
            }
            let kx = dx / step_x;
            let ky = dy / step_y;
            if kx != ky || kx <= 0 {
                return false;
            }
            kx
        } else if step_x != 0 {
            // Horizontal ray (step_y == 0): dy must be 0
            if dy != 0 || dx % step_x != 0 {
                return false;
            }
            let kx = dx / step_x;
            if kx <= 0 {
                return false;
            }
            kx
        } else if step_y != 0 {
            // Vertical ray (step_x == 0): dx must be 0
            if dx != 0 || dy % step_y != 0 {
                return false;
            }
            let ky = dy / step_y;
            if ky <= 0 {
                return false;
            }
            ky
        } else {
            // step_x == 0 && step_y == 0 shouldn't happen (not a valid ray)
            return false;
        };

        if k < 1 || k > check_dist {
            return false;
        }

        if checker_type == PieceType::Huygen {
            // A piece blocks a Huygen only if it lands on a prime distance from it
            let checker = Coordinate::new(
                king_sq.x + check_dist * step_x,
                king_sq.y + check_dist * step_y,
            );
            self.spatial_indices.is_prime_apart(*target, checker)
        } else {
            true
        }
    }

    /// Check if a rook/queen can move from `from` to `to` (orthogonal move).
    /// Uses spatial indices to find the first blocker on the ray.
    #[inline]
    fn is_path_clear_for_rook(&self, from: &Coordinate, to: &Coordinate) -> bool {
        let dx = to.x - from.x;
        let dy = to.y - from.y;
        // Must be orthogonal
        if dx != 0 && dy != 0 {
            return false;
        }
        let step_x = dx.signum();
        let step_y = dy.signum();
        let dist = dx.abs().max(dy.abs());
        if dist <= 1 {
            // Target is adjacent, check if occupied by friendly
            return !self.board.is_occupied_by_color(to.x, to.y, self.turn);
        }
        if let Some((bx, by)) = self.find_first_blocker_on_ray(from.x, from.y, step_x, step_y) {
            let blocker_dist = (bx - from.x).abs().max((by - from.y).abs());
            // Path is clear if blocker is at or beyond target (i.e., blocker_dist >= dist)
            if blocker_dist < dist {
                return false;
            }
            // If blocker is exactly at target, check if it's enemy (capture) or friendly
            if blocker_dist == dist && !self.board.is_occupied_by_color(bx, by, self.turn) {
                return true;
            }
            if blocker_dist == dist {
                return false;
            }
        }
        true
    }

    /// Check if a bishop/queen can move from `from` to `to` (diagonal move).
    /// Uses spatial indices to find the first blocker on the ray.
    #[inline]
    fn is_path_clear_for_bishop(&self, from: &Coordinate, to: &Coordinate) -> bool {
        let dx = to.x - from.x;
        let dy = to.y - from.y;
        // Must be diagonal
        if dx.abs() != dy.abs() || dx == 0 {
            return false;
        }
        let step_x = dx.signum();
        let step_y = dy.signum();
        let dist = dx.abs();
        if dist <= 1 {
            return !self.board.is_occupied_by_color(to.x, to.y, self.turn);
        }
        if let Some((bx, by)) = self.find_first_blocker_on_ray(from.x, from.y, step_x, step_y) {
            let blocker_dist = (bx - from.x).abs();
            if blocker_dist < dist {
                return false;
            }
            if blocker_dist == dist && !self.board.is_occupied_by_color(bx, by, self.turn) {
                return true;
            }
            if blocker_dist == dist {
                return false;
            }
        }
        true
    }

    /// Blocks for an orthogonal slider standing on a Huygen's check line: the squares of
    /// its reachable stretch that lie between king and checker at a prime distance from
    /// the checker. Walking the stretch, not the primes under 128, keeps far blocks.
    fn huygen_line_blocks(
        &self,
        from: Coordinate,
        piece: Piece,
        king: Coordinate,
        checker: Coordinate,
        step: (i64, i64),
        out: &mut MoveList,
    ) {
        // Bounds a stretch with no piece beyond it; a real game never reaches it.
        const MAX_WALK: i64 = 4096;
        let cheb = |a: Coordinate, b: Coordinate| (a.x - b.x).abs().max((a.y - b.y).abs());
        let check_dist = cheb(king, checker);
        for dir in [step, (-step.0, -step.1)] {
            let reach = match self.find_first_blocker_on_ray(from.x, from.y, dir.0, dir.1) {
                Some((bx, by)) => {
                    let b = cheb(from, Coordinate::new(bx, by));
                    if self.board.is_occupied_by_color(bx, by, piece.color()) {
                        b - 1
                    } else {
                        b
                    }
                }
                None => MAX_WALK,
            };
            for t in 1..=reach.min(MAX_WALK) {
                let sq = Coordinate::new(from.x + dir.0 * t, from.y + dir.1 * t);
                let (dk, dc) = (cheb(sq, king), cheb(sq, checker));
                if dk > 0
                    && dc > 0
                    && dk + dc == check_dist
                    && self.spatial_indices.is_prime_apart(sq, checker)
                {
                    out.push(Move::new(from, sq, piece));
                }
            }
        }
    }

    /// Blocking squares for non-linear checkers (Rose). A single unblocked spiral
    /// path can be interrupted anywhere along it, but several paths must all be
    /// blocked at once, so the result is their intersection.
    fn get_nonlinear_blocking_squares(
        &self,
        checker_sq: &Coordinate,
        king_sq: &Coordinate,
        checker_type: PieceType,
    ) -> arrayvec::ArrayVec<Coordinate, 64> {
        use crate::moves::ROSE_SPIRALS;

        let mut result = arrayvec::ArrayVec::<Coordinate, 64>::new();

        if checker_type != PieceType::Rose {
            return result;
        }

        let dx = king_sq.x - checker_sq.x;
        let dy = king_sq.y - checker_sq.y;

        // Collect all unblocked paths with their intermediate squares
        // Each path is a list of (absolute) intermediate coordinates
        let mut valid_paths: arrayvec::ArrayVec<arrayvec::ArrayVec<Coordinate, 8>, 16> =
            arrayvec::ArrayVec::new();

        // Search all 16 spirals (8 start directions × 2 rotations)
        for spiral_dirs in &ROSE_SPIRALS {
            for spiral in spiral_dirs {
                // Find which hop reaches target offset (if any)
                let mut target_hop: Option<usize> = None;
                for (hop_idx, &(cum_dx, cum_dy)) in spiral.iter().enumerate() {
                    if cum_dx == dx && cum_dy == dy {
                        target_hop = Some(hop_idx);
                        break;
                    }
                }

                let target_hop = match target_hop {
                    Some(h) => h,
                    None => continue,
                };

                // Collect intermediate squares and check if path is blocked
                let mut path_blocked = false;
                let mut intermediates = arrayvec::ArrayVec::<Coordinate, 8>::new();

                for &(int_dx, int_dy) in spiral.iter().take(target_hop) {
                    let sq = Coordinate::new(checker_sq.x + int_dx, checker_sq.y + int_dy);

                    // Check if this intermediate square is occupied
                    if self.board.is_occupied(sq.x, sq.y) {
                        path_blocked = true;
                        break;
                    }

                    intermediates.push(sq);
                }

                if !path_blocked {
                    valid_paths.push(intermediates);
                }
            }
        }

        // No unblocked paths - shouldn't happen if we're in check
        if valid_paths.is_empty() {
            return result;
        }

        // Single path: return ALL its intermediate squares
        if valid_paths.len() == 1 {
            for sq in &valid_paths[0] {
                result.push(*sq);
            }
            return result;
        }

        // Multiple paths: return INTERSECTION of all paths
        // Only squares common to all paths can block all attacks
        if let Some((first, rest)) = valid_paths.split_first() {
            for sq in first {
                let on_all_paths = rest
                    .iter()
                    .all(|path| path.iter().any(|p| p.x == sq.x && p.y == sq.y));

                if on_all_paths && result.len() < 64 {
                    result.push(*sq);
                }
            }
        }

        result
    }

    /// Initialize starting piece counts for game phase calculation.
    /// Should be called once when the game is created before move history replay.
    /// Counts non-pawn pieces (since pawns don't contribute to game phase).
    pub fn init_starting_piece_counts(&mut self) {
        let mut white: u16 = 0;
        let mut black: u16 = 0;
        for (_, _, piece) in self.board.iter() {
            if piece.piece_type() != PieceType::Pawn && piece.color() != PlayerColor::Neutral {
                match piece.color() {
                    PlayerColor::White => white += 1,
                    PlayerColor::Black => black += 1,
                    PlayerColor::Neutral => {}
                }
            }
        }
        self.starting_white_pieces = white;
        self.starting_black_pieces = black;
    }

    #[inline]
    pub fn has_pieces(&self, color: PlayerColor) -> bool {
        match color {
            PlayerColor::White => self.white_piece_count > 0,
            PlayerColor::Black => self.black_piece_count > 0,
            PlayerColor::Neutral => false,
        }
    }

    /// O(1) check for non-pawn material (for NMP zugzwang detection).
    /// Derived from the live counters so captures and promotions stay correct.
    #[inline]
    pub fn has_non_pawn_material(&self, color: PlayerColor) -> bool {
        let (pieces, pawns, royals) = match color {
            PlayerColor::White => (
                self.white_piece_count as usize,
                self.white_pawn_count as usize,
                self.white_royals.len(),
            ),
            PlayerColor::Black => (
                self.black_piece_count as usize,
                self.black_pawn_count as usize,
                self.black_royals.len(),
            ),
            PlayerColor::Neutral => return false,
        };
        pieces > pawns + royals
    }

    /// Whether the side-to-move must respond to check. Only checkmate win conditions
    /// require it: under capture-based ones the king may simply be taken. The
    /// opponent's win condition is what decides this, since it is how we can lose.
    #[inline]
    pub fn must_escape_check(&self) -> bool {
        // The OPPONENT's win condition tells us how they beat us
        // If they beat us via checkmate, we must escape check
        let opponent_win_condition = match self.turn {
            PlayerColor::White => self.game_rules.black_win_condition, // How Black beats White
            PlayerColor::Black => self.game_rules.white_win_condition, // How White beats Black
            PlayerColor::Neutral => return true,                       // Safe default
        };
        opponent_win_condition.requires_check_evasion()
    }

    /// Whether this color's king may simply be captured, the per-color inverse of
    /// `must_escape_check`. Decided by the opponent's win condition.
    #[inline]
    pub fn king_capturable(&self, color: PlayerColor) -> bool {
        // The OPPONENT's win condition tells us how they beat this color
        // If they beat via capture (not checkmate), the king can be captured
        let opponent_win_condition = match color {
            PlayerColor::White => self.game_rules.black_win_condition, // How Black beats White
            PlayerColor::Black => self.game_rules.white_win_condition, // How White beats Black
            PlayerColor::Neutral => return false,
        };
        !opponent_win_condition.requires_check_evasion()
    }

    /// Castling relocates the partner, so hashes keyed on piece SQUARES must follow
    /// it. Guard is a minor and is a legal CoaIP castling partner.
    #[cold]
    #[inline(never)]
    fn castling_partner_aux_hashes(
        &mut self,
        partner: Piece,
        from_x: i64,
        from_y: i64,
        to_x: i64,
        to_y: i64,
    ) {
        use crate::search::zobrist::{material_key_at, piece_key};
        let pt = partner.piece_type();
        if pt.is_minor() {
            self.minor_hash ^= piece_key(pt, partner.color(), from_x, from_y);
            self.minor_hash ^= piece_key(pt, partner.color(), to_x, to_y);
        }
        // A bishop or camel partner's material key is square-colour dependent.
        if matches!(pt, PieceType::Bishop | PieceType::Camel) {
            self.material_hash = self.material_hash.wrapping_sub(material_key_at(
                pt,
                partner.color(),
                from_x,
                from_y,
            ));
            self.material_hash =
                self.material_hash
                    .wrapping_add(material_key_at(pt, partner.color(), to_x, to_y));
        }
    }

    /// En passant takes whatever stands on the landing square, which a promoting
    /// double push makes a non-pawn. Both directions live here so they can't drift.
    #[cold]
    #[inline(never)]
    fn ep_victim_bookkeeping(&mut self, victim: Piece, sx: i64, sy: i64, capturing: bool) {
        use crate::search::zobrist::{material_key_at, pawn_key, piece_key};
        let sign = if capturing { -1i32 } else { 1i32 };
        let is_pawn = victim.piece_type() == PieceType::Pawn;

        if is_pawn {
            self.pawn_hash ^= pawn_key(victim.color(), sx, sy);
        } else {
            let key = piece_key(victim.piece_type(), victim.color(), sx, sy);
            if victim.color() == PlayerColor::White {
                self.white_nonpawn_hash ^= key;
            } else {
                self.black_nonpawn_hash ^= key;
            }
            if victim.piece_type().is_minor() {
                self.minor_hash ^= key;
            }
        }
        // Parity-aware: a promoted bishop's or camel's material key depends on square colour.
        let mk = material_key_at(victim.piece_type(), victim.color(), sx, sy);
        self.material_hash = if capturing {
            self.material_hash.wrapping_sub(mk)
        } else {
            self.material_hash.wrapping_add(mk)
        };
        self.total_phase += sign * get_piece_phase(victim.piece_type());

        let value = self.get_piece_value(victim.piece_type(), victim.color());
        let (count, pawns, score_delta) = if victim.color() == PlayerColor::White {
            (
                &mut self.white_piece_count,
                &mut self.white_pawn_count,
                -value,
            )
        } else {
            (
                &mut self.black_piece_count,
                &mut self.black_pawn_count,
                value,
            )
        };
        if capturing {
            self.material_score += score_delta;
            *count = count.saturating_sub(1);
            if is_pawn {
                *pawns = pawns.saturating_sub(1);
            }
        } else {
            self.material_score -= score_delta;
            *count = count.saturating_add(1);
            if is_pawn {
                *pawns = pawns.saturating_add(1);
            }
        }
    }

    /// Whether the side-to-move has lost by royal capture, which only applies under
    /// the RoyalCapture and AllRoyalsCaptured win conditions. Decided by the
    /// opponent's win condition, since it is how we can lose.
    #[inline]
    pub fn has_lost_by_royal_capture(&self) -> bool {
        let (current_count, initial_count) = match self.turn {
            PlayerColor::White => (self.white_royals.len() as u8, self.starting_white_royals),
            PlayerColor::Black => (self.black_royals.len() as u8, self.starting_black_royals),
            PlayerColor::Neutral => return false,
        };

        // The OPPONENT's win condition tells us how they beat us
        let opponent_win_condition = match self.turn {
            PlayerColor::White => self.game_rules.black_win_condition, // How Black beats White
            PlayerColor::Black => self.game_rules.white_win_condition, // How White beats Black
            PlayerColor::Neutral => return false,
        };

        // Losing every royal ends it -- except under AllPiecesCaptured, where the
        // opponent must take EVERY piece and a bare army fights on.
        if current_count == 0
            && initial_count > 0
            && opponent_win_condition != WinCondition::AllPiecesCaptured
        {
            return true;
        }

        // If they beat via specific royal capture count (like capture 1 out of 3)
        if opponent_win_condition == WinCondition::RoyalCapture && current_count < initial_count {
            return true;
        }

        // Under AllPiecesCaptured the last capture ends the game too; caught here so
        // pruning and stand-pat can't score the empty side before its move loop.
        opponent_win_condition == WinCondition::AllPiecesCaptured
            && current_count == 0
            && !self.has_pieces(self.turn)
    }

    /// Whether the position counts as a repetition draw for search. A twofold only
    /// counts when the first occurrence lies inside the search tree; threefold is
    /// stored negative, so it always compares below the ply and always counts.
    #[inline]
    pub fn is_repetition(&self, ply: usize) -> bool {
        // Result is true if a repetition occurred within the current search tree.
        self.repetition != 0 && self.repetition < (ply as i32)
    }

    /// How many plies back a position can still repeat: none before the last pawn move or
    /// capture, special-right loss or null move, nor the clock-reset position if it had an
    /// en passant square (the site's rules, which tell positions apart by both).
    fn repetition_window(&self) -> usize {
        let clock = self.halfmove_clock as usize;
        let end = clock
            .min(self.hash_stack.len())
            .min(self.plies_from_null as usize)
            .min(self.plies_since_rights_loss as usize);
        if end == clock && self.clock_reset_had_ep {
            end.saturating_sub(1)
        } else {
            end
        }
    }

    /// Whether some reversible move by the side to move recreates a position from the
    /// last `end` plies. An unbounded board has no cuckoo table, so the candidates are
    /// the reverses of our own recent moves, checked against the exact hash difference.
    pub fn upcoming_repetition(&self, ply: usize) -> bool {
        use crate::search::zobrist::{SIDE_KEY, piece_key};

        let stack_len = self.hash_stack.len();
        let history_len = self.move_history.len();
        let end = self.repetition_window().min(history_len);
        if end < 3 {
            return false;
        }

        // Our own moves sit at history indices len-2, len-4, and so on. Everything in
        // the window is reversible, since pawn moves and captures reset the clock.
        let mut candidates: ArrayVec<(u64, usize), 32> = ArrayVec::new();
        let mut d = 2;
        while d <= end && !candidates.is_full() {
            let idx = history_len - d;
            let e = &self.move_history[idx];
            let key = piece_key(e.piece_type, self.turn, e.from_x, e.from_y)
                ^ piece_key(e.piece_type, self.turn, e.to_x, e.to_y);
            candidates.push((key, idx));
            d += 2;
        }

        let current_hash = self.hash;

        // Positions an odd number of plies back have the opposite side to
        // move; one move by us can transform the current position into one
        // of them.
        for i in (3..=end).step_by(2) {
            let hash_idx = stack_len - i;
            let target_hash = self.hash_stack[hash_idx];
            let move_key = current_hash ^ target_hash ^ SIDE_KEY;

            for &(key, idx) in &candidates {
                if key != move_key || !self.reverse_move_playable(&self.move_history[idx]) {
                    continue;
                }

                // Repetition falls within the search tree.
                if ply > i {
                    return true;
                }

                // At or below the root: only claim a draw if the target
                // position itself already occurred (same side to move, so
                // matches lie an even number of plies before it).
                let mut j = hash_idx;
                for _ in 0..4 {
                    // Past the repetition window (a lost right, an en passant position)
                    // a matching hash is not the same position on the site.
                    if j < 2 || stack_len - (j - 2) > end {
                        break;
                    }
                    j -= 2;
                    if self.hash_stack[j] == target_hash {
                        return true;
                    }
                }
            }
        }

        false
    }

    /// True if a recorded move can be played in reverse right now. Bent-path riders
    /// are skipped, a conservative false negative, since verifying their paths is
    /// not cheap.
    fn reverse_move_playable(&self, e: &MoveHistoryEntry) -> bool {
        match self.board.get_piece(e.to_x, e.to_y) {
            Some(p) if p.piece_type() == e.piece_type && p.color() == self.turn => {}
            _ => return false,
        }
        if self.board.is_occupied(e.from_x, e.from_y) {
            return false;
        }
        if matches!(
            e.piece_type,
            PieceType::Knightrider | PieceType::Rose | PieceType::Huygen
        ) {
            return false;
        }

        let dx = e.from_x - e.to_x;
        let dy = e.from_y - e.to_y;
        if (dx == 0 || dy == 0 || dx.abs() == dy.abs()) && dx.abs().max(dy.abs()) > 1 {
            return crate::evaluation::base::is_clear_line_between_fast(
                &self.spatial_indices,
                &Coordinate::new(e.to_x, e.to_y),
                &Coordinate::new(e.from_x, e.from_y),
            );
        }
        true
    }

    /// Check if this is a lone king endgame (one side only has a king)
    pub fn is_lone_king_endgame(&self) -> bool {
        use crate::board::{PieceType, PlayerColor};

        let mut white_has_non_king = false;
        let mut black_has_non_king = false;

        for (_, _, piece) in self.board.iter_colored() {
            if piece.piece_type() != PieceType::King {
                if piece.color() == PlayerColor::White {
                    white_has_non_king = true;
                } else if piece.color() == PlayerColor::Black {
                    black_has_non_king = true;
                }
            }
        }

        // One side has only a king (or nothing)
        !white_has_non_king || !black_has_non_king
    }

    /// Returns true if the position is a draw by the 50-move rule or by repetition.
    /// Insufficient material is NOT tested here; the evaluator handles it separately.
    #[inline]
    pub fn is_draw(&mut self, ply: usize, in_check: bool) -> bool {
        // Draw by fifty-move rule: only if we aren't in checkmate
        if let Some(limit) = self.game_rules.move_rule_limit {
            // If not in check, rule50 draw is immediate.
            // If in check, it's only a draw if we have at least one legal move.
            if self.halfmove_clock >= limit && (!in_check || self.has_legal_evasions()) {
                return true;
            }
        }

        self.is_repetition(ply)
    }

    /// Check if the side-to-move has at least one legal move while in check.
    /// Only called when 'in_check' is already known to be true.
    pub fn has_legal_evasions(&mut self) -> bool {
        // Use evasion generator if must escape
        if self.must_escape_check() {
            let mut moves = MoveList::new();
            self.get_evasion_moves_into(&mut moves);

            for m in &moves {
                let undo = self.make_move(m);
                let illegal = self.is_move_illegal();
                self.undo_move(m, undo);
                if !illegal {
                    return true;
                }
            }
            return false;
        }

        // Capture-based variants: assume that if we have pieces, we have moves
        self.has_pieces(self.turn)
    }

    /// Check if position is a draw by 50-move rule (or variant specific limit)
    pub fn is_fifty(&self) -> bool {
        // If no move rule is defined, never trigger a draw
        match self.game_rules.move_rule_limit {
            Some(limit) => self.halfmove_clock >= limit,
            None => false,
        }
    }

    /// Make a null move (just flip turn, for null move pruning)
    pub fn make_null_move(&mut self) {
        use crate::search::zobrist::{SIDE_KEY, en_passant_key};

        // Push hashes and update for null move
        self.hash_stack.push(self.hash);
        let mut delta = NnueDelta::new(self.hash);

        if let Some(ep) = &self.en_passant
            && ep.hashed
        {
            self.hash ^= en_passant_key(ep.square.x, ep.square.y);
        }
        self.en_passant = None;

        self.hash ^= SIDE_KEY;

        // Flip turn
        self.turn = self.turn.opponent();

        self.null_moves += 1;

        // Reset plies from last null move; the caller restores both.
        self.plies_from_null = 0;
        self.repetition = 0;
        delta.after = self.hash;
        self.nnue_log.push(delta);
    }

    /// Unmake a null move
    pub fn unmake_null_move(&mut self) {
        // Restore hashes
        if let Some(old_hash) = self.hash_stack.pop() {
            self.hash = old_hash;
        }

        // Flip turn back
        self.turn = self.turn.opponent();

        self.null_moves -= 1;
        self.nnue_log.pop();
    }

    /// Return the incrementally maintained hash (fast)
    #[inline]
    pub fn generate_hash(&self) -> u64 {
        self.hash
    }

    /// Recompute the hash from scratch (slow, use sparingly)
    pub fn recompute_hash(&mut self) {
        use crate::search::zobrist::{SIDE_KEY, en_passant_key, pawn_special_right_key, piece_key};

        let mut h: u64 = 0;

        // Hash all pieces (excluding obstacles/voids for performance)
        // Every piece, neutrals included: make_move xors a captured obstacle out, so
        // leaving them out here made the two paths disagree after any obstacle capture,
        // and made two boards differing only by an obstacle hash the same.
        for (x, y, piece) in self.board.iter() {
            h ^= piece_key(piece.piece_type(), piece.color(), x, y);
        }

        h ^= self.castling_hash();

        // Hash individual PAWN special rights (double-push rights)
        for coord in self.special_rights.iter() {
            if let Some(piece) = self.board.get_piece(coord.x, coord.y)
                && piece.piece_type() == PieceType::Pawn
            {
                h ^= pawn_special_right_key(coord.x, coord.y);
            }
        }

        // Hash en passant
        if let Some(ep) = &self.en_passant
            && ep.hashed
        {
            h ^= en_passant_key(ep.square.x, ep.square.y);
        }

        // Hash side to move
        if self.turn == PlayerColor::Black {
            h ^= SIDE_KEY;
        }

        self.hash = h;
    }

    /// Recompute pawn_hash, nonpawn_hash, and material_hash from scratch.
    /// These are used by correction history for indexing.
    /// All three are computed for comprehensive variant coverage.
    pub fn recompute_correction_hashes(&mut self) {
        use crate::search::zobrist::{material_key_at, pawn_key, piece_key};

        let mut ph: u64 = 0; // Pawn structure hash
        let mut wnph: u64 = 0; // White non-pawn piece hash
        let mut bnph: u64 = 0; // Black non-pawn piece hash
        let mut mh: u64 = 0; // Material hash
        let mut mih: u64 = 0; // Minor piece hash

        for (x, y, piece) in self.board.iter() {
            if piece.color() == PlayerColor::Neutral {
                continue;
            }

            // Material hash: Additive to distinguish counts (avoid XOR cancellation)
            mh = mh.wrapping_add(material_key_at(piece.piece_type(), piece.color(), x, y));

            if piece.piece_type() == PieceType::Pawn {
                // Pawn hash: only pawns (helps CoaIP variants)
                ph ^= pawn_key(piece.color(), x, y);
            } else {
                // Non-pawn hash: tracked per color
                if piece.color() == PlayerColor::White {
                    wnph ^= piece_key(piece.piece_type(), piece.color(), x, y);
                } else {
                    bnph ^= piece_key(piece.piece_type(), piece.color(), x, y);
                }

                // Minor hash: Knights and Bishops
                if piece.piece_type().is_minor() {
                    mih ^= piece_key(piece.piece_type(), piece.color(), x, y);
                }
            }
        }

        self.pawn_hash = ph;
        self.white_nonpawn_hash = wnph;
        self.black_nonpawn_hash = bnph;
        self.material_hash = mh;
        self.minor_hash = mih;
    }

    #[inline(always)]
    pub fn enemy_king_pos(&self) -> Option<&Coordinate> {
        if self.turn == PlayerColor::White {
            self.black_royals.first()
        } else {
            self.white_royals.first()
        }
    }

    /// Returns pseudo-legal moves. Legality (not leaving king in check)
    /// is checked in the search after making each move.
    /// When in check and must escape, uses the optimized evasion generator.
    pub fn get_pseudo_legal_moves(&self) -> MoveList {
        // Check if we're in check and need to use the optimized evasion generator
        if self.is_in_check() && self.must_escape_check() {
            let mut out = MoveList::new();
            self.get_evasion_moves_into(&mut out);
            return out;
        }

        let king_pos = if self.turn == PlayerColor::White {
            self.white_royals.first().copied()
        } else {
            self.black_royals.first().copied()
        };

        // A king that may be captured pins nothing: moving off the line is legal.
        let pinned = if let Some(kp) = king_pos.filter(|_| !self.king_capturable(self.turn)) {
            self.compute_pins(&kp, self.turn)
        } else {
            rustc_hash::FxHashMap::default()
        };

        let ctx = crate::moves::MoveGenContext {
            pinned: &pinned,
            special_rights: &self.special_rights,
            en_passant: &self.en_passant,
            game_rules: &self.game_rules,
            indices: &self.spatial_indices,
            enemy_king_pos: self.enemy_king_pos(),
        };

        get_pseudo_legal_moves(&self.board, self.turn, &ctx)
    }

    /// Fill a pre-allocated buffer with pseudo-legal moves for the current side.
    /// When in check and must escape (checkmate win condition), uses the optimized
    /// evasion generator that handles long-range blocking moves correctly.
    pub fn get_pseudo_legal_moves_into(&self, out: &mut MoveList) {
        // The slider candidate cache can go stale and omit legal moves, so an exact
        // list must bypass it. The interior search keeps it, where its speed matters
        // more than the occasional miss.
        crate::moves::set_slider_cache_bypass(true);
        self.get_pseudo_legal_moves_into_inner(out);
        crate::moves::set_slider_cache_bypass(false);
    }

    fn get_pseudo_legal_moves_into_inner(&self, out: &mut MoveList) {
        // must_escape_check matters: under AllRoyalsCaptured a check need not be
        // answered, so restricting to evasions would drop most legal moves.
        if self.is_in_check() && self.must_escape_check() {
            self.get_evasion_moves_into(out);
            // Strict legality filtering (pins/leaving king in check)
            let mut i = 0;
            let mut s_mut = self.clone();
            while i < out.len() {
                let m = out[i];
                let undo = s_mut.make_move(&m);
                if s_mut.is_move_illegal() {
                    s_mut.undo_move(&m, undo);
                    out.swap_remove(i);
                } else {
                    s_mut.undo_move(&m, undo);
                    i += 1;
                }
            }
            return;
        }

        let royals = if self.turn == PlayerColor::White {
            &self.white_royals
        } else {
            &self.black_royals
        };

        // For multi-royal positions, we fall back to a slower but safer full scan.
        // This ensures all royals are protected and pins for all royals are respected.
        if royals.len() > 1 {
            let ctx = crate::moves::MoveGenContext {
                pinned: &rustc_hash::FxHashMap::default(),
                special_rights: &self.special_rights,
                en_passant: &self.en_passant,
                game_rules: &self.game_rules,
                indices: &self.spatial_indices,
                enemy_king_pos: self.enemy_king_pos(),
            };
            get_pseudo_legal_moves_into(&self.board, self.turn, &ctx, out);

            let mut i = 0;
            let mut s_mut = self.clone();
            while i < out.len() {
                let m = out[i];
                let undo = s_mut.make_move(&m);
                if s_mut.is_move_illegal() {
                    s_mut.undo_move(&m, undo);
                    out.swap_remove(i);
                } else {
                    s_mut.undo_move(&m, undo);
                    i += 1;
                }
            }
            return;
        }

        let king_pos = royals.first().copied();

        // A king that may be captured pins nothing: moving off the line is legal.
        let pinned = if let Some(kp) = king_pos.filter(|_| !self.king_capturable(self.turn)) {
            self.compute_pins(&kp, self.turn)
        } else {
            rustc_hash::FxHashMap::default()
        };

        let ctx = crate::moves::MoveGenContext {
            pinned: &pinned,
            special_rights: &self.special_rights,
            en_passant: &self.en_passant,
            game_rules: &self.game_rules,
            indices: &self.spatial_indices,
            enemy_king_pos: self.enemy_king_pos(),
        };

        get_pseudo_legal_moves_into(&self.board, self.turn, &ctx, out);

        // Riders pin outside the queen rays, so the pin map cannot clear a move and every
        // non-royal move needs a strict check.
        let them_idx = if self.turn == PlayerColor::White {
            1
        } else {
            0
        };
        let rider_pins_possible = self.spatial_indices.has_knightrider[them_idx]
            || self.spatial_indices.has_huygen[them_idx];

        // A rose pins along a spiral, which no queen-ray test can see. Rather than verify
        // every move, name the only squares that CAN be rose-pinned: an enemy rose standing
        // on our royal reaches exactly the first blocker down each spiral.
        let mut rose_pin_candidates: smallvec::SmallVec<[Coordinate; 8]> =
            smallvec::SmallVec::new();
        if let Some(kp) = king_pos.filter(|_| self.spatial_indices.has_rose[them_idx]) {
            let probe = Piece::new(PieceType::Rose, self.turn.opponent());
            let mut reach = MoveList::new();
            crate::moves::generate_rose_moves_into(
                &self.board,
                &kp,
                &probe,
                crate::moves::MoveGenType::Captures,
                &mut reach,
            );
            for m in reach.iter() {
                if self
                    .board
                    .get_piece(m.to.x, m.to.y)
                    .is_some_and(|p| p.color() == self.turn)
                {
                    rose_pin_candidates.push(m.to);
                }
            }
        }

        // Filter illegal moves (King into check, Pinned pieces leaving ray, EP check reveal)
        // When not in check, only (King, Pinned, EP) moves can be illegal.
        // One scratch state serves every strict verification below: a per-move clone copied
        // the tile table and four spatial-line maps once per legal move in rider variants.
        // Built lazily, so a position that needs no strict check still clones nothing.
        let mut scratch: Option<GameState> = None;
        let mut i = 0;
        while i < out.len() {
            let m = out[i];
            let mut illegal = false;
            let mut strict = false;
            let pt = m.piece.piece_type();

            if pt.is_royal() {
                // King moves: destination must not be attacked, or the mover's win
                // condition must allow its king to be captured
                use crate::moves::is_square_attacked;
                if is_square_attacked(
                    &self.board,
                    &m.to,
                    self.turn.opponent(),
                    &self.spatial_indices,
                ) && !self.king_capturable(self.turn)
                {
                    illegal = true;
                } else if m.partner_x != crate::moves::NO_PARTNER {
                    // The partner still stands on the row it vacates, possibly shielding
                    // the landing square from a rider beyond it: play the castle to see.
                    strict = true;
                }
            } else if rider_pins_possible || rose_pin_candidates.contains(&m.from) {
                strict = true;
            } else if let Some(&(pdx, pdy)) = pinned.get(&m.from) {
                // Pinned piece: must move along the pin ray
                let dx = m.to.x - m.from.x;
                let dy = m.to.y - m.from.y;
                // Cross product check for collinearity
                if dx * pdy != dy * pdx {
                    illegal = true;
                } else if !(crate::attacks::is_ortho_slider(pt)
                    || crate::attacks::is_diag_slider(pt)
                    || pt == PieceType::Pawn)
                {
                    // A collinear jumping piece can still leap past the king or the
                    // pinner along the ray, so verify strictly.
                    strict = true;
                }
            } else if let Some(ep) = &self.en_passant
                && pt == PieceType::Pawn
                && m.to == ep.square
            {
                // En passant: double removal can reveal horizontal check.
                // Strict check for this rare case.
                strict = true;
            }

            if strict {
                let s_mut = scratch.get_or_insert_with(|| self.clone());
                let undo = s_mut.make_move(&m);
                illegal = s_mut.is_move_illegal();
                s_mut.undo_move(&m, undo);
            }

            if illegal {
                out.swap_remove(i);
            } else {
                i += 1;
            }
        }
    }

    pub fn get_evasion_moves_into(&self, out: &mut MoveList) {
        out.clear();

        let our_color = self.turn;
        let their_color = our_color.opponent();

        let royals = match our_color {
            PlayerColor::White => &self.white_royals,
            PlayerColor::Black => &self.black_royals,
            PlayerColor::Neutral => return,
        };

        if royals.is_empty() {
            return;
        }

        let mut kings_in_check = ArrayVec::<Coordinate, 8>::new();

        // Fast path for 1 royal (99.999% of positions)
        if royals.len() == 1 {
            let pos = royals[0];
            if crate::moves::is_square_attacked(
                &self.board,
                &pos,
                their_color,
                &self.spatial_indices,
            ) {
                kings_in_check.push(pos);
            } else {
                return;
            }
        } else {
            for &pos in royals {
                if crate::moves::is_square_attacked(
                    &self.board,
                    &pos,
                    their_color,
                    &self.spatial_indices,
                ) {
                    kings_in_check.push(pos);
                    // Two checked royals already mean the general fallback below; the
                    // fixed-size list must not overflow on positions with more.
                    if kings_in_check.len() > 1 {
                        break;
                    }
                }
            }
            if kings_in_check.is_empty() {
                return;
            }
        }

        if kings_in_check.len() > 1 {
            // Complex case: multiple kings in check. Fallback to generating all pseudo-legal moves
            // and let `is_move_illegal` filter them out naturally.
            let empty_pinned = rustc_hash::FxHashMap::default();
            let ctx = crate::moves::MoveGenContext {
                special_rights: &self.special_rights,
                en_passant: &self.en_passant,
                game_rules: &self.game_rules,
                indices: &self.spatial_indices,
                enemy_king_pos: self.enemy_king_pos(),
                pinned: &empty_pinned,
            };
            crate::moves::get_pseudo_legal_moves_into(&self.board, self.turn, &ctx, out);
            return;
        }

        // Exactly 1 king in check. Proceed with optimized evasion generation.
        let king_sq = kings_in_check[0];
        let king_piece = match self.board.get_piece(king_sq.x, king_sq.y) {
            Some(p) => p,
            None => return,
        };

        // Compute pinned pieces for blocking/capturing moves
        let pinned = self.compute_pins(&king_sq, our_color);

        // Use stack-allocated array for checkers
        let mut checkers: [Coordinate; 16] = [Coordinate::new(0, 0); 16];
        let mut checker_count = 0;

        // COMPREHENSIVE CHECKER DETECTION (Sync with is_square_attacked)
        // Check all enemy pieces to see if they attack our king
        let indices = &self.spatial_indices;
        for (ax, ay, p) in self.board.iter_colored() {
            if p.color() == their_color
                && crate::moves::is_piece_attacking_square(
                    &self.board,
                    &p,
                    &Coordinate::new(ax, ay),
                    &king_sq,
                    indices,
                    &self.game_rules,
                )
                && checker_count < 16
            {
                checkers[checker_count] = Coordinate::new(ax, ay);
                checker_count += 1;
            }
        }

        if checker_count == 0 {
            return; // No checkers found
        }

        // 1. King escapes (Legal regardless of checker count, as long as target not attacked)
        let empty_pins = rustc_hash::FxHashMap::default();
        let ctx = crate::moves::MoveGenContext {
            special_rights: &self.special_rights,
            en_passant: &self.en_passant,
            game_rules: &self.game_rules,
            indices: &self.spatial_indices,
            enemy_king_pos: self.enemy_king_pos(),
            pinned: &empty_pins,
        };
        get_pseudo_legal_moves_for_piece_into(&self.board, &king_piece, &king_sq, &ctx, out);

        // 2. Capture a checker or block it. Two checks share an answer only through a Huygen
        // (composite squares don't block it) or a Rose (it curves off any ray); then the answers
        // to a ray checker suffice, as legality keeps only those that answer every check.
        let checkers = &checkers[..checker_count];
        let crosses_rays = |sq: &Coordinate| {
            self.board
                .get_piece(sq.x, sq.y)
                .is_some_and(|p| matches!(p.piece_type(), PieceType::Huygen | PieceType::Rose))
        };
        let checker_sq = if let [only] = checkers {
            *only
        } else if checkers.iter().any(crosses_rays) {
            *checkers
                .iter()
                .find(|sq| !crosses_rays(sq))
                .unwrap_or(&checkers[0])
        } else {
            return;
        };
        // A checker past any i64 distance takes the exact move list instead: rare, and
        // every evasion is verified after make anyway.
        let far_check = checker_sq.x.checked_sub(king_sq.x).is_none()
            || checker_sq.y.checked_sub(king_sq.y).is_none();
        if far_check {
            for (x, y, p) in self
                .board
                .iter_pieces_by_color(our_color == PlayerColor::White)
            {
                if (x, y) != (king_sq.x, king_sq.y) && p.color() == our_color {
                    let from = Coordinate::new(x, y);
                    get_pseudo_legal_moves_for_piece_into(&self.board, &p, &from, &ctx, out);
                }
            }
            return;
        }
        let dx_check = checker_sq.x - king_sq.x;
        let dy_check = checker_sq.y - king_sq.y;

        // Identify if checker is a slider (Ortho, Diag, or Knightrider)
        use crate::attacks::{DIAG_MASK, KNIGHTRIDER_MASK, ORTHO_MASK, matches_mask};
        let checker_p = self.board.get_piece(checker_sq.x, checker_sq.y).unwrap();
        let checker_type = checker_p.piece_type();
        let is_slider = matches_mask(checker_type, ORTHO_MASK | DIAG_MASK | KNIGHTRIDER_MASK)
            || checker_type == PieceType::Huygen;

        // Identify if checker is a non-linear attacker (Rose, etc.)
        // These pieces have blocking squares but not along a straight line
        let is_nonlinear_checker = checker_type == PieceType::Rose;

        // Identify if checker is a Huygen (prime-distance attacker)
        // Huygen blocking is special: only squares at prime distances FROM THE HUYGEN can block
        let is_huygen_checker = checker_type == PieceType::Huygen;

        // Identify if checker is a Knightrider
        // Knightrider blocking is special: blocking squares are along the knight hop path
        let is_knightrider_checker = checker_type == PieceType::Knightrider;

        // A knightrider checks along repeated knight hops, so recover the hop
        // direction (ndx, ndy) and count n from king to checker; the blocking squares
        // are king + i*(ndx, ndy) for i in 1..n, tested arithmetically at any range.
        let (knightrider_check_ndx, knightrider_check_ndy, knightrider_n) =
            if is_knightrider_checker {
                use crate::attacks::KNIGHTRIDER_DIRS;
                let mut found = (0i64, 0i64, 0i64);
                for &(ndx, ndy) in &KNIGHTRIDER_DIRS {
                    if ndx != 0 && ndy != 0 {
                        let n_x = dx_check / ndx;
                        let n_y = dy_check / ndy;
                        if n_x == n_y && n_x > 0 && dx_check == ndx * n_x && dy_check == ndy * n_y {
                            found = (ndx, ndy, n_x);
                            break;
                        }
                    }
                }
                found
            } else {
                (0, 0, 0)
            };
        // Called only for a knightrider checker, whose hop components are never 0.
        let on_knightrider_path = |tx: i64, ty: i64| -> bool {
            let (Some(ox), Some(oy)) = (tx.checked_sub(king_sq.x), ty.checked_sub(king_sq.y))
            else {
                return false;
            };
            let i = ox / knightrider_check_ndx;
            ox % knightrider_check_ndx == 0
                && i >= 1
                && i < knightrider_n
                && oy == knightrider_check_ndy * i
        };

        // For non-linear checkers, compute blocking squares up front
        let nonlinear_blocking_squares = if is_nonlinear_checker {
            self.get_nonlinear_blocking_squares(&checker_sq, &king_sq, checker_type)
        } else {
            arrayvec::ArrayVec::<Coordinate, 64>::new()
        };

        let check_dist = dx_check.abs().max(dy_check.abs());
        let step_x = dx_check.signum();
        let step_y = dy_check.signum();

        // SPECIAL CASE: Huygen checker. A square blocks at a prime distance from it with no nearer
        // prime-distance piece. Only bounded stretches are searched: a block arbitrarily far out,
        // where several primes align, needs unbounded compute, so missing it is accepted.
        if is_huygen_checker {
            use crate::utils::PRIMES_UNDER_128;

            let is_horizontal = dy_check == 0;
            let checker_coord = if is_horizontal {
                checker_sq.x
            } else {
                checker_sq.y
            };
            let king_coord = if is_horizontal { king_sq.x } else { king_sq.y };
            let line_vec = if is_horizontal {
                self.spatial_indices.rows.get(&checker_sq.y)
            } else {
                self.spatial_indices.cols.get(&checker_sq.x)
            };

            if let Some(vec) = line_vec {
                for i in 0..vec.len() {
                    let coord = vec.coords[i];
                    let packed = vec.pieces[i];
                    let piece = Piece::from_packed(packed);
                    if piece.color() != our_color || piece.piece_type() != PieceType::Huygen {
                        continue;
                    }

                    let our_huygen_coord = coord;
                    let from_sq = if is_horizontal {
                        Coordinate::new(our_huygen_coord, checker_sq.y)
                    } else {
                        Coordinate::new(checker_sq.x, our_huygen_coord)
                    };

                    // Iterate through all primes from the Huygen to find valid blocking squares
                    'outer_huygen_fast: for &p_from_huygen in &PRIMES_UNDER_128 {
                        let block_coord = our_huygen_coord
                            + (if our_huygen_coord < king_coord { 1 } else { -1 }) * p_from_huygen;

                        // Must be between king and checker
                        let block_between = if checker_coord > king_coord {
                            block_coord > king_coord && block_coord < checker_coord
                        } else {
                            block_coord < king_coord && block_coord > checker_coord
                        };
                        if !block_between {
                            continue;
                        }

                        // Check if square is occupied by friendly piece (cannot block there)
                        let bx = if is_horizontal {
                            block_coord
                        } else {
                            checker_sq.x
                        };
                        let by = if is_horizontal {
                            checker_sq.y
                        } else {
                            block_coord
                        };
                        if self.board.is_occupied_by_color(bx, by, our_color) {
                            continue;
                        }

                        // Blocker check: verify no closer prime-distance piece blocks this square
                        let dir_to_block = (block_coord - our_huygen_coord).signum();
                        for j in 0..vec.len() {
                            let other_coord = vec.coords[j];
                            if other_coord == our_huygen_coord {
                                continue;
                            }

                            let other_dir = (other_coord - our_huygen_coord).signum();
                            if other_dir != dir_to_block {
                                continue;
                            }

                            let other_dist = (other_coord - our_huygen_coord).abs();
                            if other_dist >= p_from_huygen {
                                continue;
                            }

                            if is_prime_i64(other_dist) {
                                continue 'outer_huygen_fast;
                            }
                        }

                        let to_sq = Coordinate::new(bx, by);
                        out.push(Move::new(from_sq, to_sq, piece));
                    }
                }
            }
        }

        let process_piece = |s: &GameState, from: Coordinate, piece: &Piece, out: &mut MoveList| {
            if piece.color() != our_color || (from.x == king_sq.x && from.y == king_sq.y) {
                return;
            }

            let pt = piece.piece_type();

            // Import attack utilities
            use crate::attacks::{
                CAMEL_OFFSETS, GIRAFFE_OFFSETS, HAWK_OFFSETS, KING_OFFSETS, KNIGHT_OFFSETS,
                KNIGHTRIDER_DIRS, ZEBRA_OFFSETS, attacks_like_king, attacks_like_knight,
                is_diag_slider, is_ortho_slider,
            };

            let can_ortho = is_ortho_slider(pt);
            let can_diag = is_diag_slider(pt);
            let can_knight = attacks_like_knight(pt);
            let can_king = attacks_like_king(pt);

            // Helper to check if target is valid for blocking (empty or enemy)
            let can_block_at =
                |tx: i64, ty: i64| -> bool { !s.board.is_occupied_by_color(tx, ty, our_color) };

            // Helper to check if a target square is on the check blocking path
            // For knightrider checkers, use the pre-computed knight hop path
            // For other checkers, use the standard check ray logic
            let is_valid_blocking_square = |tx: i64, ty: i64| -> bool {
                if is_knightrider_checker {
                    on_knightrider_path(tx, ty)
                } else {
                    // For other sliders, use standard check ray logic
                    s.is_on_check_ray(
                        &Coordinate::new(tx, ty),
                        &king_sq,
                        step_x,
                        step_y,
                        check_dist,
                        checker_type,
                    )
                }
            };

            // SLIDER BLOCKING (Rook/Bishop/Queen/etc)
            // Direct intersection calculation - O(1), works for infinite distances

            // HUYGEN CHECKER: Special handling for ortho sliders
            // Compute where the slider intersects the check ray and verify it's at prime distance from checker
            if is_huygen_checker && can_ortho {
                // Huygen attacks orthogonally, so check ray is horizontal (dy=0) or vertical (dx=0)
                let is_horizontal_check = dy_check == 0;

                if is_horizontal_check {
                    // Check ray is horizontal at y = king_sq.y = checker_sq.y
                    if from.y != king_sq.y {
                        // Slider is NOT on the check ray - can it move to it?
                        // Destination is (from.x, king_sq.y) if path is clear
                        let tx = from.x;
                        let ty = king_sq.y;

                        let between = if checker_sq.x > king_sq.x {
                            tx > king_sq.x && tx < checker_sq.x
                        } else {
                            tx < king_sq.x && tx > checker_sq.x
                        };

                        // Must be at a prime distance from the checker (Huygen)
                        if between
                            && s.spatial_indices
                                .is_prime_apart(checker_sq, Coordinate::new(tx, ty))
                            && s.is_path_clear_for_rook(&from, &Coordinate::new(tx, ty))
                        {
                            out.push(Move::new(from, Coordinate::new(tx, ty), *piece));
                        }
                    } else {
                        s.huygen_line_blocks(from, *piece, king_sq, checker_sq, (step_x, 0), out);
                    }
                } else {
                    // Check ray is vertical at x = king_sq.x = checker_sq.x
                    if from.x != king_sq.x {
                        // Slider is NOT on the check ray - can it move to it?
                        let tx = king_sq.x;
                        let ty = from.y;

                        let between = if checker_sq.y > king_sq.y {
                            ty > king_sq.y && ty < checker_sq.y
                        } else {
                            ty < king_sq.y && ty > checker_sq.y
                        };

                        if between
                            && s.spatial_indices
                                .is_prime_apart(checker_sq, Coordinate::new(tx, ty))
                            && s.is_path_clear_for_rook(&from, &Coordinate::new(tx, ty))
                        {
                            out.push(Move::new(from, Coordinate::new(tx, ty), *piece));
                        }
                    } else {
                        s.huygen_line_blocks(from, *piece, king_sq, checker_sq, (0, step_y), out);
                    }
                }
            }

            // OPTIMIZED SLIDER BLOCKING FOR ROSE CHECKERS
            // For Rose checks, blocking squares are precomputed.
            // Generate moves to each reachable blocking square.
            if is_nonlinear_checker && (can_ortho || can_diag) {
                for block_sq in &nonlinear_blocking_squares {
                    // Check if this slider can reach the blocking square
                    if can_ortho {
                        // Check same row or column
                        if from.x == block_sq.x && from.y != block_sq.y {
                            // Same column - check path clear
                            if s.is_path_clear_for_rook(&from, block_sq) {
                                out.push(Move::new(from, *block_sq, *piece));
                            }
                        } else if from.y == block_sq.y && from.x != block_sq.x {
                            // Same row - check path clear
                            if s.is_path_clear_for_rook(&from, block_sq) {
                                out.push(Move::new(from, *block_sq, *piece));
                            }
                        }
                    }
                    if can_diag {
                        // Check same diagonal
                        let dx = block_sq.x - from.x;
                        let dy = block_sq.y - from.y;
                        if dx != 0
                            && dx.abs() == dy.abs()
                            && s.is_path_clear_for_bishop(&from, block_sq)
                        {
                            out.push(Move::new(from, *block_sq, *piece));
                        }
                    }
                }
            }

            // Regular slider blocking for non-Huygen, non-Rose, non-Knightrider checkers (linear attack patterns)
            if is_slider
                && can_ortho
                && !is_huygen_checker
                && !is_nonlinear_checker
                && !is_knightrider_checker
            {
                // Horizontal line y=from.y intersects check ray
                if step_y != 0 {
                    let k = (from.y - king_sq.y) / step_y;
                    let rem = (from.y - king_sq.y) % step_y;
                    if rem == 0 && k >= 1 && k <= check_dist {
                        let tx = king_sq.x + k * step_x;
                        let ty = from.y;
                        if tx != from.x && s.is_path_clear_for_rook(&from, &Coordinate::new(tx, ty))
                        {
                            out.push(Move::new(from, Coordinate::new(tx, ty), *piece));
                        }
                    }
                }
                // Vertical line x=from.x intersects check ray
                if step_x != 0 {
                    let k = (from.x - king_sq.x) / step_x;
                    let rem = (from.x - king_sq.x) % step_x;
                    if rem == 0 && k >= 1 && k <= check_dist {
                        let tx = from.x;
                        let ty = king_sq.y + k * step_y;
                        if ty != from.y && s.is_path_clear_for_rook(&from, &Coordinate::new(tx, ty))
                        {
                            out.push(Move::new(from, Coordinate::new(tx, ty), *piece));
                        }
                    }
                }
            }

            // Cross-rays intersect in one square, so blocking is O(1) there; only
            // parallel rays need the O(N) walk.
            if pt == PieceType::Huygen && is_slider {
                // Pre-fetch spatial indices
                let row_pieces = s.spatial_indices.rows.get(&from.y);
                let col_pieces = s.spatial_indices.cols.get(&from.x);

                // Helper: Check and push move to (tx, ty)
                // Returns true if move was valid and pushed
                let mut try_add_move = |tx: i64, ty: i64, verify_checker_dist: bool| {
                    let d_x = tx - from.x;
                    let d_y = ty - from.y;
                    let dist = d_x.abs().max(d_y.abs());

                    // Prime distance check (Huygen constraint)
                    let to = Coordinate::new(tx, ty);
                    if dist == 0 || !s.spatial_indices.is_prime_apart(from, to) {
                        return false;
                    }

                    // For Huygen checker: blocking sq must be prime dist from checker
                    if verify_checker_dist && !s.spatial_indices.is_prime_apart(to, checker_sq) {
                        return false;
                    }

                    // Check blockers
                    let mut blocked = false;
                    if d_y == 0 {
                        // Horizontal move
                        if let Some(vec) = row_pieces {
                            let dir = d_x.signum();
                            for k in 0..vec.len() {
                                let coord = vec.coords[k];
                                let dp = (coord - from.x) * dir;
                                if dp > 0
                                    && dp < dist
                                    && s.spatial_indices
                                        .is_prime_apart(from, Coordinate::new(coord, from.y))
                                {
                                    blocked = true;
                                    break;
                                }
                            }
                        }
                    } else {
                        // Vertical move
                        if let Some(vec) = col_pieces {
                            let dir = d_y.signum();
                            for k in 0..vec.len() {
                                let coord = vec.coords[k];
                                let dp = (coord - from.y) * dir;
                                if dp > 0
                                    && dp < dist
                                    && s.spatial_indices
                                        .is_prime_apart(from, Coordinate::new(from.x, coord))
                                {
                                    blocked = true;
                                    break;
                                }
                            }
                        }
                    }

                    if !blocked {
                        out.push(Move::new(from, Coordinate::new(tx, ty), *piece));
                        return true;
                    }
                    false
                };

                // 1. CAPTURE CHECKER
                // Check if checker is strictly orthogonal to us
                let dx_c = checker_sq.x - from.x;
                let dy_c = checker_sq.y - from.y;
                if (dx_c == 0) != (dy_c == 0) {
                    try_add_move(checker_sq.x, checker_sq.y, false);
                }

                // 2. BLOCKING
                let max_k = check_dist.min(100);

                // A. Check Horizontal Intercepts (Huygen moves Vertically | to block)
                // We want intersection where bx == from.x
                if step_x != 0 {
                    // Check Ray is not vertical, so it crosses x = from.x exactly once
                    let k = (from.x - king_sq.x) / step_x;
                    if k >= 1 && k < check_dist && (from.x - king_sq.x) % step_x == 0 {
                        let by = king_sq.y + k * step_y;
                        if by != from.y && can_block_at(from.x, by) {
                            try_add_move(from.x, by, is_huygen_checker);
                        }
                    }
                } else {
                    // Check Ray is Vertical (step_x == 0).
                    // If from.x == king.x, we are PARALLEL (Huygen on the check line).
                    if from.x == king_sq.x {
                        for k in 1..max_k {
                            let by = king_sq.y + k * step_y;
                            // For parallel vertical, we only care about vertical moves along the ray
                            if by != from.y && can_block_at(from.x, by) {
                                try_add_move(from.x, by, is_huygen_checker);
                            }
                        }
                    }
                }

                // B. Check Vertical Intercepts (Huygen moves Horizontally - to block)
                // We want intersection where by == from.y
                if step_y != 0 {
                    // Check Ray is not horizontal, so it crosses y = from.y exactly once
                    let k = (from.y - king_sq.y) / step_y;
                    if k >= 1 && k < check_dist && (from.y - king_sq.y) % step_y == 0 {
                        let bx = king_sq.x + k * step_x;
                        if bx != from.x && can_block_at(bx, from.y) {
                            try_add_move(bx, from.y, is_huygen_checker);
                        }
                    }
                } else {
                    // Check Ray is Horizontal (step_y == 0).
                    // If from.y == king.y, we are PARALLEL (Huygen on the check line).
                    if from.y == king_sq.y {
                        for k in 1..max_k {
                            let bx = king_sq.x + k * step_x;
                            // For parallel horizontal, we only care about horizontal moves along the ray
                            if bx != from.x && can_block_at(bx, from.y) {
                                try_add_move(bx, from.y, is_huygen_checker);
                            }
                        }
                    }
                }
            }

            if is_slider && can_diag && !is_knightrider_checker {
                // Diagonal x-y=c intersects check ray
                let s_diff = step_x - step_y;
                if s_diff != 0 {
                    let d_diff = (from.x - from.y) - (king_sq.x - king_sq.y);
                    let k = d_diff / s_diff;
                    let rem = d_diff % s_diff;
                    if rem == 0 && k >= 1 && k <= check_dist {
                        let tx = king_sq.x + k * step_x;
                        let ty = king_sq.y + k * step_y;
                        if !(tx == from.x && ty == from.y)
                            && s.is_path_clear_for_bishop(&from, &Coordinate::new(tx, ty))
                            && (!is_huygen_checker
                                || s.spatial_indices
                                    .is_prime_apart(Coordinate::new(tx, ty), checker_sq))
                        {
                            out.push(Move::new(from, Coordinate::new(tx, ty), *piece));
                        }
                    }
                }
                // Anti-diagonal x+y=c intersects check ray
                let s_sum = step_x + step_y;
                if s_sum != 0 {
                    let d_sum = (from.x + from.y) - (king_sq.x + king_sq.y);
                    let k = d_sum / s_sum;
                    let rem = d_sum % s_sum;
                    if rem == 0 && k >= 1 && k <= check_dist {
                        let tx = king_sq.x + k * step_x;
                        let ty = king_sq.y + k * step_y;
                        if !(tx == from.x && ty == from.y)
                            && s.is_path_clear_for_bishop(&from, &Coordinate::new(tx, ty))
                            && (!is_huygen_checker
                                || s.spatial_indices
                                    .is_prime_apart(Coordinate::new(tx, ty), checker_sq))
                        {
                            out.push(Move::new(from, Coordinate::new(tx, ty), *piece));
                        }
                    }
                }
            }

            // ORTHO/DIAG SLIDER BLOCKING AGAINST KNIGHTRIDER CHECKER
            // O(1) per sliding line: solve king + i*(cndx,cndy) = slider's line for i.
            if is_knightrider_checker && (can_ortho || can_diag) {
                let cndx = knightrider_check_ndx;
                let cndy = knightrider_check_ndy;
                let cn = knightrider_n;
                let kx = king_sq.x;
                let ky = king_sq.y;

                // Same column: from.x = kx + cndx*i  =>  i = (from.x - kx) / cndx
                if can_ortho && cndx != 0 {
                    let num = from.x - kx;
                    if num % cndx == 0 {
                        let i = num / cndx;
                        if i >= 1 && i < cn {
                            let ty = ky + cndy * i;
                            if ty != from.y {
                                let tgt = Coordinate::new(from.x, ty);
                                if can_block_at(from.x, ty) && s.is_path_clear_for_rook(&from, &tgt)
                                {
                                    out.push(Move::new(from, tgt, *piece));
                                }
                            }
                        }
                    }
                }

                // Same row: from.y = ky + cndy*i  =>  i = (from.y - ky) / cndy
                if can_ortho && cndy != 0 {
                    let num = from.y - ky;
                    if num % cndy == 0 {
                        let i = num / cndy;
                        if i >= 1 && i < cn {
                            let tx = kx + cndx * i;
                            if tx != from.x {
                                let tgt = Coordinate::new(tx, from.y);
                                if can_block_at(tx, from.y) && s.is_path_clear_for_rook(&from, &tgt)
                                {
                                    out.push(Move::new(from, tgt, *piece));
                                }
                            }
                        }
                    }
                }

                // Main diagonal (x-y = const): i = ((from.x-from.y)-(kx-ky)) / (cndx-cndy)
                if can_diag {
                    let den = cndx - cndy;
                    let num = (from.x - from.y) - (kx - ky);
                    if num % den == 0 {
                        let i = num / den;
                        if i >= 1 && i < cn {
                            let tx = kx + cndx * i;
                            let ty = ky + cndy * i;
                            if tx != from.x {
                                let tgt = Coordinate::new(tx, ty);
                                if can_block_at(tx, ty) && s.is_path_clear_for_bishop(&from, &tgt) {
                                    out.push(Move::new(from, tgt, *piece));
                                }
                            }
                        }
                    }
                }

                // Anti-diagonal (x+y = const): i = ((from.x+from.y)-(kx+ky)) / (cndx+cndy)
                if can_diag {
                    let den = cndx + cndy;
                    let num = (from.x + from.y) - (kx + ky);
                    if num % den == 0 {
                        let i = num / den;
                        if i >= 1 && i < cn {
                            let tx = kx + cndx * i;
                            let ty = ky + cndy * i;
                            if tx != from.x {
                                let tgt = Coordinate::new(tx, ty);
                                if can_block_at(tx, ty) && s.is_path_clear_for_bishop(&from, &tgt) {
                                    out.push(Move::new(from, tgt, *piece));
                                }
                            }
                        }
                    }
                }
            }

            // KNIGHTRIDER BLOCKING
            // Slider along knight directions - intersection calculation
            if is_slider && pt == PieceType::Knightrider {
                if is_knightrider_checker {
                    // Use the real hop direction instead of the sign-only step_x/step_y.
                    // k ranges up to knightrider_n inclusive so capture (k==n) is covered.
                    let cndx = knightrider_check_ndx;
                    let cndy = knightrider_check_ndy;
                    let cn = knightrider_n;
                    for &(ndx, ndy) in &KNIGHTRIDER_DIRS {
                        let det = ndx * cndy - ndy * cndx;
                        if det != 0 {
                            let dx = king_sq.x - from.x;
                            let dy = king_sq.y - from.y;
                            let t_num = dx * cndy - dy * cndx;
                            let k_num = dx * ndy - dy * ndx;
                            if t_num % det == 0 && k_num % det == 0 {
                                let t = t_num / det;
                                let k = k_num / det;
                                if t >= 1 && k >= 1 && k <= cn {
                                    let tx = from.x + t * ndx;
                                    let ty = from.y + t * ndy;
                                    let path_clear = crate::moves::knightrider_path_clear(
                                        &s.board, from.x, from.y, tx, ty,
                                    );
                                    if path_clear && can_block_at(tx, ty) {
                                        out.push(Move::new(from, Coordinate::new(tx, ty), *piece));
                                    }
                                }
                            }
                        }
                    }
                } else {
                    for &(ndx, ndy) in &KNIGHTRIDER_DIRS {
                        // Knightrider line: from + t*(ndx, ndy) for t >= 1
                        // Check ray: king + k*(step_x, step_y) for k in 1..=check_dist
                        // Find t, k such that both equations are satisfied
                        let det = ndx * step_y - ndy * step_x;
                        if det != 0 {
                            let dx = king_sq.x - from.x;
                            let dy = king_sq.y - from.y;
                            let t_num = dx * step_y - dy * step_x;
                            let k_num = dx * ndy - dy * ndx;
                            if t_num % det == 0 && k_num % det == 0 {
                                let t = t_num / det;
                                let k = k_num / det;
                                if t >= 1 && k >= 1 && k <= check_dist {
                                    let tx = from.x + t * ndx;
                                    let ty = from.y + t * ndy;
                                    let path_clear = crate::moves::knightrider_path_clear(
                                        &s.board, from.x, from.y, tx, ty,
                                    );
                                    if path_clear
                                        && can_block_at(tx, ty)
                                        && (!is_huygen_checker
                                            || s.spatial_indices.is_prime_apart(
                                                Coordinate::new(tx, ty),
                                                checker_sq,
                                            ))
                                    {
                                        out.push(Move::new(from, Coordinate::new(tx, ty), *piece));
                                    }
                                }
                            }
                        }
                    }
                }
            }

            // LEAPER BLOCKING (Knight, Camel, Zebra, Giraffe, Guard, Hawk)
            // Enumerate fixed jump patterns - O(jumps)
            if is_slider {
                // Knight-like blocking
                if can_knight {
                    for &(dx, dy) in &KNIGHT_OFFSETS {
                        let tx = from.x + dx;
                        let ty = from.y + dy;
                        if is_valid_blocking_square(tx, ty) && can_block_at(tx, ty) {
                            out.push(Move::new(from, Coordinate::new(tx, ty), *piece));
                        }
                    }
                }

                // King/Guard-like blocking (1-square moves)
                if can_king {
                    for &(dx, dy) in &KING_OFFSETS {
                        let tx = from.x + dx;
                        let ty = from.y + dy;
                        if is_valid_blocking_square(tx, ty) && can_block_at(tx, ty) {
                            out.push(Move::new(from, Coordinate::new(tx, ty), *piece));
                        }
                    }
                }

                // Camel blocking
                if pt == PieceType::Camel {
                    for &(dx, dy) in &CAMEL_OFFSETS {
                        let tx = from.x + dx;
                        let ty = from.y + dy;
                        if is_valid_blocking_square(tx, ty) && can_block_at(tx, ty) {
                            out.push(Move::new(from, Coordinate::new(tx, ty), *piece));
                        }
                    }
                }

                // Zebra blocking
                if pt == PieceType::Zebra {
                    for &(dx, dy) in &ZEBRA_OFFSETS {
                        let tx = from.x + dx;
                        let ty = from.y + dy;
                        if is_valid_blocking_square(tx, ty) && can_block_at(tx, ty) {
                            out.push(Move::new(from, Coordinate::new(tx, ty), *piece));
                        }
                    }
                }

                // Giraffe blocking
                if pt == PieceType::Giraffe {
                    for &(dx, dy) in &GIRAFFE_OFFSETS {
                        let tx = from.x + dx;
                        let ty = from.y + dy;
                        if is_valid_blocking_square(tx, ty) && can_block_at(tx, ty) {
                            out.push(Move::new(from, Coordinate::new(tx, ty), *piece));
                        }
                    }
                }

                // Hawk blocking
                if pt == PieceType::Hawk {
                    for &(dx, dy) in &HAWK_OFFSETS {
                        let tx = from.x + dx;
                        let ty = from.y + dy;
                        if is_valid_blocking_square(tx, ty) && can_block_at(tx, ty) {
                            out.push(Move::new(from, Coordinate::new(tx, ty), *piece));
                        }
                    }
                }
            }

            // DIRECT SLIDER CAPTURE OF CHECKER
            // O(1) checks for infinite-range slider captures - no move gen needed
            if can_ortho {
                // Check if checker is on same row or column
                if from.x == checker_sq.x && from.y != checker_sq.y {
                    // Same column - vertical capture
                    if s.is_path_clear_for_rook(&from, &checker_sq) {
                        out.push(Move::new(from, checker_sq, *piece));
                    }
                } else if from.y == checker_sq.y && from.x != checker_sq.x {
                    // Same row - horizontal capture
                    if s.is_path_clear_for_rook(&from, &checker_sq) {
                        out.push(Move::new(from, checker_sq, *piece));
                    }
                }
            }

            if can_diag {
                // Check if checker is on same diagonal
                let dx = checker_sq.x - from.x;
                let dy = checker_sq.y - from.y;
                if dx != 0 && dx.abs() == dy.abs() {
                    // On a diagonal
                    if s.is_path_clear_for_bishop(&from, &checker_sq) {
                        out.push(Move::new(from, checker_sq, *piece));
                    }
                }
            }

            // HUYGEN CAPTURE OF CHECKER
            // O(n) check for Huygen capturing at prime distance
            if pt == PieceType::Huygen {
                let dx = checker_sq.x - from.x;
                let dy = checker_sq.y - from.y;

                // Must be orthogonal (same row or column)
                if (dx == 0 && dy != 0) || (dy == 0 && dx != 0) {
                    let dist = dx.abs().max(dy.abs());

                    // Must be at prime distance
                    if s.spatial_indices.is_prime_apart(from, checker_sq) {
                        // Check for blockers at closer prime distances
                        let is_horizontal = dy == 0;
                        let line_vec = if is_horizontal {
                            s.spatial_indices.rows.get(&from.y)
                        } else {
                            s.spatial_indices.cols.get(&from.x)
                        };

                        let our_coord = if is_horizontal { from.x } else { from.y };
                        let checker_coord = if is_horizontal {
                            checker_sq.x
                        } else {
                            checker_sq.y
                        };
                        let dir = (checker_coord - our_coord).signum();

                        let mut blocked = false;
                        if let Some(vec) = line_vec {
                            for k in 0..vec.len() {
                                let coord = vec.coords[k];
                                let d = (coord - our_coord) * dir;
                                let square = if is_horizontal {
                                    Coordinate::new(coord, from.y)
                                } else {
                                    Coordinate::new(from.x, coord)
                                };
                                if d > 0
                                    && d < dist
                                    && s.spatial_indices.is_prime_apart(from, square)
                                {
                                    blocked = true;
                                    break;
                                }
                            }
                        }

                        if !blocked {
                            out.push(Move::new(from, checker_sq, *piece));
                        }
                    }
                }
            }

            // Pure leapers and steppers: against a linear or leaper checker the list
            // below yields only their capture of the checker, and their generators
            // have no side effects (no slider cache), so test the offset directly.
            if !is_knightrider_checker && !is_nonlinear_checker && evasion_leaper_fast_path() {
                let (adx, ady) = ((checker_sq.x - from.x).abs(), (checker_sq.y - from.y).abs());
                let step = adx.max(ady) == 1;
                let knight = (adx == 1 && ady == 2) || (adx == 2 && ady == 1);
                let hits = match pt {
                    PieceType::Knight => Some(knight),
                    PieceType::Camel => Some((adx == 1 && ady == 3) || (adx == 3 && ady == 1)),
                    PieceType::Giraffe => Some((adx == 1 && ady == 4) || (adx == 4 && ady == 1)),
                    PieceType::Zebra => Some((adx == 2 && ady == 3) || (adx == 3 && ady == 2)),
                    PieceType::Hawk => Some(
                        (adx.max(ady) == 2 || adx.max(ady) == 3)
                            && (adx == 0 || ady == 0 || adx == ady),
                    ),
                    // Castling lands on a square proven empty, never the checker's.
                    PieceType::King | PieceType::Guard => Some(step),
                    PieceType::Centaur | PieceType::RoyalCentaur => Some(step || knight),
                    _ => None,
                };
                if let Some(hits) = hits {
                    if hits && crate::moves::in_bounds(checker_sq.x, checker_sq.y) {
                        out.push(Move::new(from, checker_sq, *piece));
                    }
                    return;
                }
            }

            // CAPTURE & BLOCKING DETECTION (for remaining pieces)
            // Uses pseudo-legal move generation for captures
            let mut pseudo = MoveList::new();
            let ctx = crate::moves::MoveGenContext {
                special_rights: &s.special_rights,
                en_passant: &s.en_passant,
                game_rules: &s.game_rules,
                indices: &s.spatial_indices,
                enemy_king_pos: s.enemy_king_pos(),
                pinned: &pinned,
            };
            get_pseudo_legal_moves_for_piece_into(&s.board, piece, &from, &ctx, &mut pseudo);

            // Check if this piece has optimized blocking (already handled above)
            let has_optimized_blocking = can_ortho
                || can_diag
                || can_knight
                || can_king
                || pt == PieceType::Camel
                || pt == PieceType::Zebra
                || pt == PieceType::Giraffe
                || pt == PieceType::Hawk
                || pt == PieceType::Knightrider;

            for &m in pseudo.iter() {
                // Capture of checker
                if m.to.x == checker_sq.x && m.to.y == checker_sq.y {
                    out.push(m);
                    continue;
                }
                // Special case: en passant capture removes piece at ep.pawn_square, not m.to
                // If the checker is at ep.pawn_square, the EP move captures it and escapes check
                if m.piece.piece_type() == PieceType::Pawn
                    && let Some(ep) = &s.en_passant
                    && m.to.x == ep.square.x
                    && m.to.y == ep.square.y
                {
                    // This is an EP capture - check if it captures the checker
                    if ep.pawn_square.x == checker_sq.x && ep.pawn_square.y == checker_sq.y {
                        out.push(m);
                        continue;
                    }
                }
                // Blocking moves for sliders (straight line check rays) and knightrider checkers
                if is_slider && !has_optimized_blocking && is_valid_blocking_square(m.to.x, m.to.y)
                {
                    out.push(m);
                    continue;
                }
                // Blocking moves for knightrider checkers (for pieces not covered above)
                if is_knightrider_checker && on_knightrider_path(m.to.x, m.to.y) {
                    out.push(m);
                    continue;
                }
                // Blocking moves for non-linear checkers (Rose spirals, etc.)
                if is_nonlinear_checker
                    && nonlinear_blocking_squares
                        .iter()
                        .any(|sq| sq.x == m.to.x && sq.y == m.to.y)
                {
                    out.push(m);
                    continue;
                }
            }
        };

        for (ax, ay, p) in self.board.iter_colored() {
            process_piece(self, Coordinate::new(ax, ay), &p, out);
        }

        // The blocking and direct-capture sections and the filtered generator can
        // each emit the same capture; keep the first so no move is searched twice.
        let mut kept = 0;
        for i in 0..out.len() {
            let m = out[i];
            if !out[..kept].contains(&m) {
                out[kept] = m;
                kept += 1;
            }
        }
        out.truncate(kept);
    }

    /// Arithmetic-only legality check, with no spatial index lookups. `true` means
    /// definitely legal; `false` means "unproven", so the caller must fall back to
    /// `is_move_illegal`. It never proves a move ILLEGAL, only legal.
    #[inline(always)]
    pub fn is_legal_fast(&self, m: &Move, in_check: bool) -> bool {
        // 1. If currently in check, any move could be illegal or fail to escape check.
        if in_check {
            return false;
        }

        // 2. King moves: always need full check (must check for attacked squares)
        if m.piece.piece_type().is_royal() {
            return false;
        }

        // 3. En Passant: always need full check (rank clearing can expose king behind)
        if m.piece.piece_type() == PieceType::Pawn {
            let dx = (m.to.x - m.from.x).abs();
            let dy = (m.to.y - m.from.y).abs();
            if dx != 0 && dy != 0 && !self.board.is_occupied(m.to.x, m.to.y) {
                return false;
            }
        }

        let royals = if self.turn == PlayerColor::White {
            &self.white_royals
        } else {
            &self.black_royals
        };

        // Multi-royal: the single-royal pin test below reasons about one royal
        // only, so a move clear of that royal's rays can still expose another.
        // Force the full verifier.
        if royals.len() > 1 {
            return false;
        }

        let Some(&king) = royals.first() else {
            // No royal - nothing can be left in check.
            return true;
        };

        let them = if self.turn == PlayerColor::White {
            1
        } else {
            0
        };

        // 5. FAST CHECK: Is piece on a slider ray from king?
        // Only arithmetic - no hash lookups!
        let dx = m.from.x - king.x;
        let dy = m.from.y - king.y;

        // Same square as king (shouldn't happen for non-king piece)
        if dx == 0 && dy == 0 {
            return false;
        }

        // Check if on a slider ray (vertical, horizontal, or diagonal)
        let on_slider_ray = dx == 0  // Vertical (same file)
            || dy == 0               // Horizontal (same rank)  
            || dx.abs() == dy.abs(); // Diagonal

        // A knightrider rides one knight step repeatedly, so it can only pin a piece whose
        // offset from the royal is a whole multiple of (1,2) or (2,1). Huygens pin along
        // orthogonals, which on_slider_ray already covers; rose spirals stay with the exact
        // list, since verifying every move to catch them costs more than it saves.
        let on_rider_ray = self.spatial_indices.has_knightrider[them]
            && (dx.abs() * 2 == dy.abs() || dy.abs() * 2 == dx.abs());

        if on_slider_ray || on_rider_ray {
            // Piece MIGHT be pinned - fall back to full is_move_illegal check
            false
        } else {
            // Piece is NOT on any slider ray from king - CANNOT be pinned!
            // Side is NOT in check (verified above), and it's NOT a king move/EP.
            // Therefore, this move is DEFINITELY LEGAL. Skip is_move_illegal entirely.
            true
        }
    }

    /// Whether the side that just moved left any royal in check, which makes the move
    /// illegal. Call after `make_move`. Under capture-based win conditions this is
    /// legal, since the opponent wins by capturing rather than by mate.
    pub fn is_move_illegal(&self) -> bool {
        // After make_move, self.turn is the opponent (the side that will move next).
        // We need to check if the side that just moved (opponent of current turn) has any royal in check.
        let moved_color = self.turn.opponent();

        // The mover's own win condition says how their opponent beats them; if that is
        // capture-based, leaving the king en prise is legal.
        if self.king_capturable(moved_color) {
            return false; // Leaving king in check is legal in capture-based variants
        }

        let indices = &self.spatial_indices;

        let royals = match moved_color {
            PlayerColor::White => &self.white_royals,
            PlayerColor::Black => &self.black_royals,
            PlayerColor::Neutral => return false,
        };

        if royals.is_empty() {
            return false;
        }

        for &king_pos in royals {
            if is_square_attacked(&self.board, &king_pos, self.turn, indices) {
                return true;
            }
        }

        // The cache is built in full at setup and maintained by make/undo, but make_move
        // stops pushing at 8, so only a list sitting AT the cap can be missing a royal.
        if royals.len() < 8 {
            return false;
        }
        self.is_move_illegal_full_scan(moved_color, indices)
    }

    /// Full board scan for illegal move detection. Used as fallback for variants
    /// with multiple royal pieces or when cached king position is unavailable.
    #[inline(never)]
    fn is_move_illegal_full_scan(
        &self,
        moved_color: PlayerColor,
        indices: &SpatialIndices,
    ) -> bool {
        for (x, y, piece) in self.board.iter_colored() {
            if piece.color() == moved_color && piece.piece_type().is_royal() {
                let pos = Coordinate::new(x, y);
                if is_square_attacked(&self.board, &pos, self.turn, indices) {
                    return true;
                }
            }
        }
        false
    }

    #[inline(always)]
    pub fn is_in_check(&self) -> bool {
        let (royals, attacker_color) = match self.turn {
            PlayerColor::White => (&self.white_royals, PlayerColor::Black),
            PlayerColor::Black => (&self.black_royals, PlayerColor::White),
            PlayerColor::Neutral => return false,
        };

        if royals.is_empty() {
            return false;
        }

        // Hyper-optimized path for 1 royal (standard chess)
        if royals.len() == 1 {
            return is_square_attacked(
                &self.board,
                &royals[0],
                attacker_color,
                &self.spatial_indices,
            );
        }

        // Multiple royals: check each one
        for pos in royals {
            if is_square_attacked(&self.board, pos, attacker_color, &self.spatial_indices) {
                return true;
            }
        }
        false
    }

    /// Full board scan for check detection. Used as fallback for variants with
    /// multiple royal pieces or when cached king position is unavailable.
    #[inline(always)]
    pub fn is_in_check_full_scan(
        &self,
        attacker_color: PlayerColor,
        indices: &SpatialIndices,
    ) -> bool {
        for (x, y, piece) in self.board.iter_colored() {
            if piece.color() == self.turn && piece.piece_type().is_royal() {
                let pos = Coordinate::new(x, y);
                if is_square_attacked(&self.board, &pos, attacker_color, indices) {
                    return true;
                }
            }
        }
        false
    }

    /// Make a move given just from/to coordinates and optional promotion.
    /// We trust the input is valid and execute directly.
    pub fn make_move_coords(
        &mut self,
        from_x: i64,
        from_y: i64,
        to_x: i64,
        to_y: i64,
        promotion: Option<&str>,
    ) {
        let piece = match self.board.get_piece(from_x, from_y) {
            Some(p) => p,
            None => return, // No piece at from - invalid move, just skip
        };

        let mut m = Move {
            from: Coordinate::new(from_x, from_y),
            to: Coordinate::new(to_x, to_y),
            piece,
            promotion: promotion.and_then(PieceType::parse_promotion_code),
            partner_x: crate::moves::NO_PARTNER,
        };

        // Detect if this is a castling move to populate partner_coord
        // Castling works with any non-pawn, non-royal piece that has special rights
        if piece.piece_type().can_castle() {
            let dx = to_x - from_x;
            // Same rank required: a royal that also leaps (centaur) has legal
            // (2,1) moves, and matching on dx alone treated those as castling.
            if dx.abs() == 2 && to_y == from_y {
                // Use spatial indices to find castling partner
                let partner_dir = if dx > 0 { 1i64 } else { -1i64 };
                if let Some(row_pieces) = self.spatial_indices.rows.get(&from_y) {
                    // Find nearest piece past king's destination
                    if let Some((partner_x, packed)) = row_pieces.find_nearest(to_x, partner_dir) {
                        let partner = Piece::from_packed(packed);
                        let partner_coord = Coordinate::new(partner_x, from_y);

                        if partner.color() == piece.color()
                            && partner.piece_type() != PieceType::Pawn
                            && !partner.piece_type().is_royal()
                            && self.special_rights.contains(&partner_coord)
                        {
                            m.partner_x = partner_coord.x;
                        }
                    }
                }
            }
        }

        // Execute the move using the centralized logic
        self.make_move(&m);
    }

    /// True if `m` is an en-passant capture. The captured pawn sits on
    /// `en_passant.pawn_square`, so `m.to` is empty and ordinary capture detection
    /// misses it.
    #[inline]
    pub fn is_en_passant(&self, m: &Move) -> bool {
        m.piece.piece_type() == PieceType::Pawn
            && self
                .en_passant
                .as_ref()
                .is_some_and(|ep| m.to.x == ep.square.x && m.to.y == ep.square.y)
    }

    pub fn make_move(&mut self, m: &Move) -> UndoMove {
        use crate::search::zobrist::{
            SIDE_KEY, en_passant_key, material_key, material_key_at, pawn_key,
            pawn_special_right_key, piece_key,
        };

        // Push hashes before move (for repetition detection)
        self.hash_stack.push(self.hash);

        // Snapshot the castling hash before the mover leaves the board: precise mode
        // skips empty rights-squares, so computing it after removal would never XOR
        // out the mover's own key.
        let old_castle_hash = self.castling_hash();

        let piece = self.board.remove_piece(&m.from.x, &m.from.y).unwrap();
        let mut delta = NnueDelta::new(self.hash);
        delta.push(m.from.x, m.from.y, piece, false);
        // Update spatial indices: remove moving piece from source square
        self.spatial_indices.remove(m.from.x, m.from.y);

        // Remove piece from source
        self.hash ^= piece_key(piece.piece_type(), piece.color(), m.from.x, m.from.y);

        // Update correction hashes incrementally
        if piece.piece_type() == PieceType::Pawn {
            self.pawn_hash ^= pawn_key(piece.color(), m.from.x, m.from.y);
        } else {
            if piece.color() == PlayerColor::White {
                self.white_nonpawn_hash ^=
                    piece_key(piece.piece_type(), piece.color(), m.from.x, m.from.y);
            } else {
                self.black_nonpawn_hash ^=
                    piece_key(piece.piece_type(), piece.color(), m.from.x, m.from.y);
            }
            if piece.piece_type().is_minor() {
                self.minor_hash ^= piece_key(piece.piece_type(), piece.color(), m.from.x, m.from.y);
            }
        }

        let mut undo_info = UndoMove {
            captured_piece: self.board.get_piece(m.to.x, m.to.y),
            old_en_passant: self.en_passant,
            old_halfmove_clock: self.halfmove_clock,
            old_hash: self.hash_stack.last().copied().unwrap_or(0),
            special_rights_removed: ArrayVec::new(),
            old_white_royals: self.white_royals.clone(),
            old_black_royals: self.black_royals.clone(),
            old_repetition: self.repetition,
            old_plies_since_rights_loss: self.plies_since_rights_loss,
            old_clock_reset_had_ep: self.clock_reset_had_ep,
            ep_captured_piece: None,
            old_effective_castling_rights: self.effective_castling_rights,
            old_castling_partner_counts: self.castling_partner_counts,
            old_total_phase: self.total_phase,
        };

        // Track royal position updates. Keyed on the post-promotion type: a pawn
        // promoting to a royal is a royal arriving at m.to, and m.from holds no royal.
        if m.promotion.unwrap_or(piece.piece_type()).is_royal() {
            if piece.color() == PlayerColor::White {
                if let Some(idx) = self.white_royals.iter().position(|&p| p == m.from) {
                    self.white_royals[idx] = m.to;
                } else if self.white_royals.len() < 8 {
                    self.white_royals.push(m.to);
                }
            } else if piece.color() == PlayerColor::Black {
                if let Some(idx) = self.black_royals.iter().position(|&p| p == m.from) {
                    self.black_royals[idx] = m.to;
                } else if self.black_royals.len() < 8 {
                    self.black_royals.push(m.to);
                }
            }
        }

        // Handle captures
        let is_capture = undo_info.captured_piece.is_some();

        if let Some(captured) = &undo_info.captured_piece {
            // Remove captured piece (XOR works for both neutral and non-neutral)
            self.hash ^= piece_key(captured.piece_type(), captured.color(), m.to.x, m.to.y);

            // Update correction hashes incrementally for captured piece
            if captured.piece_type() == PieceType::Pawn {
                self.pawn_hash ^= pawn_key(captured.color(), m.to.x, m.to.y);
            } else {
                if captured.color() == PlayerColor::White {
                    self.white_nonpawn_hash ^=
                        piece_key(captured.piece_type(), captured.color(), m.to.x, m.to.y);
                } else if captured.color() == PlayerColor::Black {
                    self.black_nonpawn_hash ^=
                        piece_key(captured.piece_type(), captured.color(), m.to.x, m.to.y);
                }
                if captured.piece_type().is_minor() {
                    self.minor_hash ^=
                        piece_key(captured.piece_type(), captured.color(), m.to.x, m.to.y);
                }
            }

            // Update spatial indices for captured piece on destination square
            self.spatial_indices.remove(m.to.x, m.to.y);

            // If a royal piece was captured, clear the king position for that side
            // This is critical for has_lost_by_royal_capture() to detect wins
            // If a royal piece was captured, remove from the royals list
            if captured.piece_type().is_royal() {
                if captured.color() == PlayerColor::White {
                    if let Some(idx) = self.white_royals.iter().position(|&p| p == m.to) {
                        self.white_royals.remove(idx);
                    }
                } else if captured.color() == PlayerColor::Black
                    && let Some(idx) = self.black_royals.iter().position(|&p| p == m.to)
                {
                    self.black_royals.remove(idx);
                }
            }

            // Only update material/piece counts for non-neutral pieces
            if captured.color() != PlayerColor::Neutral {
                self.total_phase -= get_piece_phase(captured.piece_type());
                // Update material hash (subtractive)
                self.material_hash = self.material_hash.wrapping_sub(material_key_at(
                    captured.piece_type(),
                    captured.color(),
                    m.to.x,
                    m.to.y,
                ));

                let value = self.get_piece_value(captured.piece_type(), captured.color());
                if captured.color() == PlayerColor::White {
                    self.material_score -= value;
                    self.white_piece_count = self.white_piece_count.saturating_sub(1);
                    if captured.piece_type() == PieceType::Pawn {
                        self.white_pawn_count = self.white_pawn_count.saturating_sub(1);
                    }
                } else {
                    self.material_score += value;
                    self.black_piece_count = self.black_piece_count.saturating_sub(1);
                    if captured.piece_type() == PieceType::Pawn {
                        self.black_pawn_count = self.black_pawn_count.saturating_sub(1);
                    }
                }
            }
        }

        // Handle En Passant capture
        let mut is_ep_capture = false;
        if let Some((ep, captured_pawn)) = self
            .en_passant
            .as_ref()
            .filter(|ep| {
                piece.piece_type() == PieceType::Pawn
                    && m.to.x == ep.square.x
                    && m.to.y == ep.square.y
            })
            .and_then(|ep| {
                self.board
                    .remove_piece(&ep.pawn_square.x, &ep.pawn_square.y)
                    .map(|p| (ep, p))
            })
        {
            is_ep_capture = true;
            delta.push(ep.pawn_square.x, ep.pawn_square.y, captured_pawn, false);
            // Store the actual captured piece for proper undo restoration
            undo_info.ep_captured_piece = Some(captured_pawn);
            // Remove EP captured pawn
            self.hash ^= piece_key(
                captured_pawn.piece_type(),
                captured_pawn.color(),
                ep.pawn_square.x,
                ep.pawn_square.y,
            );
            self.spatial_indices
                .remove(ep.pawn_square.x, ep.pawn_square.y);
            self.ep_victim_bookkeeping(captured_pawn, ep.pawn_square.x, ep.pawn_square.y, true);
        }

        // Handle Promotion material update
        if let Some(promo_type) = m.promotion {
            // Update material hash: remove pawn, add promoted piece
            self.material_hash = self
                .material_hash
                .wrapping_sub(material_key(PieceType::Pawn, piece.color()));
            self.material_hash = self.material_hash.wrapping_add(material_key_at(
                promo_type,
                piece.color(),
                m.to.x,
                m.to.y,
            ));

            let pawn_val = self.get_piece_value(PieceType::Pawn, piece.color());
            let promo_val = self.get_piece_value(promo_type, piece.color());
            if piece.color() == PlayerColor::White {
                self.material_score -= pawn_val;
                self.material_score += promo_val;
                self.white_pawn_count = self.white_pawn_count.saturating_sub(1);
            } else {
                self.material_score += pawn_val;
                self.material_score -= promo_val;
                self.black_pawn_count = self.black_pawn_count.saturating_sub(1);
            }

            self.total_phase += get_piece_phase(promo_type);
            // A promotion can create the side's first rider; these flags gate its attack detection.
            let c = if piece.color() == PlayerColor::White {
                0
            } else {
                1
            };
            match promo_type {
                PieceType::Knightrider => self.spatial_indices.has_knightrider[c] = true,
                PieceType::Huygen => self.spatial_indices.has_huygen[c] = true,
                PieceType::Rose => self.spatial_indices.has_rose[c] = true,
                _ => {}
            }
        }

        // Remove old en passant
        if let Some(ep) = &self.en_passant
            && ep.hashed
        {
            self.hash ^= en_passant_key(ep.square.x, ep.square.y);
        }

        // (old_castle_hash pair snapshotted before the mover was removed)
        self.hash ^= old_castle_hash;
        let mut castling_state_dirty = false;

        // Update rights for the moving piece
        if self.special_rights.remove(&m.from) {
            undo_info.special_rights_removed.push(m.from);

            if piece.piece_type() == PieceType::Pawn {
                self.hash ^= pawn_special_right_key(m.from.x, m.from.y);
            } else {
                castling_state_dirty = true;
            }
        }

        // Update rights for the captured piece
        if is_capture && self.special_rights.remove(&m.to) {
            let captured = undo_info.captured_piece.unwrap();
            undo_info.special_rights_removed.push(m.to);

            if captured.piece_type() == PieceType::Pawn {
                self.hash ^= pawn_special_right_key(m.to.x, m.to.y);
            } else {
                castling_state_dirty = true;
            }
        }

        // Handle Castling Move (royal moves exactly 2 squares along its rank)
        if piece.piece_type().can_castle()
            && (m.to.x - m.from.x).abs() == 2
            && m.to.y == m.from.y
            && m.partner_x != crate::moves::NO_PARTNER
            && let partner_coord = Coordinate::new(m.partner_x, m.from.y)
            && let Some(rook) = self.board.remove_piece(&partner_coord.x, &partner_coord.y)
        {
            let dx = m.to.x - m.from.x;
            let direction = if dx > 0 { 1 } else { -1 };
            let rook_to_x = m.to.x - direction;
            // Move rook in castling
            self.hash ^= piece_key(
                rook.piece_type(),
                rook.color(),
                partner_coord.x,
                partner_coord.y,
            );
            self.hash ^= piece_key(rook.piece_type(), rook.color(), rook_to_x, m.from.y);

            if rook.color() == PlayerColor::White {
                self.white_nonpawn_hash ^= piece_key(
                    rook.piece_type(),
                    rook.color(),
                    partner_coord.x,
                    partner_coord.y,
                );
                self.white_nonpawn_hash ^=
                    piece_key(rook.piece_type(), rook.color(), rook_to_x, m.from.y);
            } else {
                self.black_nonpawn_hash ^= piece_key(
                    rook.piece_type(),
                    rook.color(),
                    partner_coord.x,
                    partner_coord.y,
                );
                self.black_nonpawn_hash ^=
                    piece_key(rook.piece_type(), rook.color(), rook_to_x, m.from.y);
            }

            // Castling moves the PARTNER too, and CoaIP castles with a Guard --
            // a minor -- so minor_hash must follow it like the other hashes do.
            self.castling_partner_aux_hashes(
                rook,
                partner_coord.x,
                partner_coord.y,
                rook_to_x,
                m.from.y,
            );
            self.board.set_piece(rook_to_x, m.from.y, rook);
            delta.push(partner_coord.x, partner_coord.y, rook, false);
            delta.push(rook_to_x, m.from.y, rook, true);
            self.spatial_indices
                .remove(partner_coord.x, partner_coord.y);
            self.spatial_indices.add(rook_to_x, m.from.y, rook.packed());

            if self.special_rights.remove(&partner_coord) {
                undo_info.special_rights_removed.push(partner_coord);
                castling_state_dirty = true;
            }
        }

        // Move piece (handle promotion if needed)
        let final_piece = if let Some(promo_type) = m.promotion {
            Piece::new(promo_type, piece.color())
        } else {
            piece
        };

        // Add piece at destination
        self.hash ^= piece_key(
            final_piece.piece_type(),
            final_piece.color(),
            m.to.x,
            m.to.y,
        );
        if final_piece.piece_type() == PieceType::Pawn {
            self.pawn_hash ^= crate::search::zobrist::pawn_key(final_piece.color(), m.to.x, m.to.y);
        } else {
            if final_piece.color() == PlayerColor::White {
                self.white_nonpawn_hash ^= crate::search::zobrist::piece_key(
                    final_piece.piece_type(),
                    final_piece.color(),
                    m.to.x,
                    m.to.y,
                );
            } else {
                self.black_nonpawn_hash ^= crate::search::zobrist::piece_key(
                    final_piece.piece_type(),
                    final_piece.color(),
                    m.to.x,
                    m.to.y,
                );
            }
            if final_piece.piece_type().is_minor() {
                self.minor_hash ^= crate::search::zobrist::piece_key(
                    final_piece.piece_type(),
                    final_piece.color(),
                    m.to.x,
                    m.to.y,
                );
            }
        }
        if let Some(c) = undo_info.captured_piece {
            delta.push(m.to.x, m.to.y, c, false);
        }
        self.board.set_piece(m.to.x, m.to.y, final_piece);
        delta.push(m.to.x, m.to.y, final_piece, true);
        // Update spatial indices for moved piece on destination square
        self.spatial_indices
            .add(m.to.x, m.to.y, final_piece.packed());

        if castling_state_dirty {
            self.recompute_castling_state();
        }

        let new_castle_hash = self.castling_hash();
        self.hash ^= new_castle_hash;

        // Update En Passant state
        self.en_passant = None;
        if piece.piece_type() == PieceType::Pawn {
            let dy = m.to.y - m.from.y;
            if dy.abs() == 2 {
                let ep_y = m.from.y + (dy / 2);
                let enemy = piece.color().opponent();
                let hashed = [-1, 1].iter().any(|dx| {
                    self.board
                        .get_piece(m.to.x + dx, m.to.y)
                        .is_some_and(|p| p.piece_type() == PieceType::Pawn && p.color() == enemy)
                });
                self.en_passant = Some(EnPassantState {
                    square: Coordinate::new(m.from.x, ep_y),
                    pawn_square: m.to,
                    hashed,
                });
                if hashed {
                    self.hash ^= en_passant_key(m.from.x, ep_y);
                }
            }
        }

        // Update clocks
        if piece.piece_type() == PieceType::Pawn || is_capture || is_ep_capture {
            self.halfmove_clock = 0;
        } else {
            self.halfmove_clock += 1;
        }

        if self.turn == PlayerColor::Black {
            self.fullmove_number += 1;
        }

        // Flip side to move
        self.hash ^= SIDE_KEY;
        self.turn = self.turn.opponent();

        // Track move for repetition detection.
        self.move_history.push(MoveHistoryEntry {
            from_x: m.from.x,
            from_y: m.from.y,
            to_x: m.to.x,
            to_y: m.to.y,
            piece_type: piece.piece_type(),
        });
        self.plies_from_null += 1;
        self.plies_since_rights_loss = if undo_info.special_rights_removed.is_empty() {
            self.plies_since_rights_loss.saturating_add(1)
        } else {
            0
        };
        if self.halfmove_clock == 0 {
            self.clock_reset_had_ep = self.en_passant.is_some();
        }

        // Compute distance to previous occurrence for repetition detection:
        // of same position. 0 = no repetition, positive = distance to twofold, negative = threefold.
        self.repetition = 0;
        let end = self.repetition_window();
        if end >= 4 {
            let current_hash = self.hash;
            let mut i = 4usize;
            let mut first_match: Option<i32> = None;
            while i <= end {
                let idx = self.hash_stack.len().saturating_sub(i);
                if idx < self.hash_stack.len() && self.hash_stack[idx] == current_hash {
                    if first_match.is_none() {
                        // First match: store distance as positive (twofold)
                        first_match = Some(i as i32);
                        // Continue searching for a second match (threefold)
                    } else if let Some(m) = first_match {
                        // Second match: this is threefold! Store as negative.
                        self.repetition = -m;
                        break;
                    }
                }
                i += 2;
            }
            // If we only found one match, store it as positive (twofold)
            if self.repetition == 0
                && let Some(dist) = first_match
            {
                self.repetition = dist;
            }
        }

        delta.after = self.hash;
        self.nnue_log.push(delta);
        undo_info
    }

    pub fn undo_move(&mut self, m: &Move, undo: UndoMove) {
        use crate::search::zobrist::{material_key, material_key_at, pawn_key, piece_key};

        // Restore hashes
        self.hash_stack.pop();
        self.hash = undo.old_hash;

        // Revert turn
        self.turn = self.turn.opponent();

        if self.turn == PlayerColor::Black {
            self.fullmove_number -= 1;
        }

        // Revert piece move
        // Get the piece from the 'to' square
        let mut piece = self.board.remove_piece(&m.to.x, &m.to.y).unwrap();
        // Update spatial indices: remove piece from destination square
        self.spatial_indices.remove(m.to.x, m.to.y);

        if piece.piece_type() == PieceType::Pawn {
            self.pawn_hash ^= pawn_key(piece.color(), m.to.x, m.to.y);
        } else {
            if piece.color() == PlayerColor::White {
                self.white_nonpawn_hash ^=
                    piece_key(piece.piece_type(), piece.color(), m.to.x, m.to.y);
            } else {
                self.black_nonpawn_hash ^=
                    piece_key(piece.piece_type(), piece.color(), m.to.x, m.to.y);
            }
            if piece.piece_type().is_minor() {
                self.minor_hash ^= piece_key(piece.piece_type(), piece.color(), m.to.x, m.to.y);
            }
        }

        // Handle Promotion Revert
        if m.promotion.is_some() {
            // Convert back to pawn: Remove promo type, Add pawn type
            self.material_hash = self.material_hash.wrapping_sub(material_key_at(
                piece.piece_type(),
                piece.color(),
                m.to.x,
                m.to.y,
            ));
            self.material_hash = self
                .material_hash
                .wrapping_add(material_key(PieceType::Pawn, piece.color()));

            // Convert back to pawn
            let pawn_val = self.get_piece_value(PieceType::Pawn, piece.color());
            let promo_val = self.get_piece_value(piece.piece_type(), piece.color());

            if piece.color() == PlayerColor::White {
                self.material_score -= promo_val;
                self.material_score += pawn_val;
                self.white_pawn_count = self.white_pawn_count.saturating_add(1);
            } else {
                self.material_score += promo_val;
                self.material_score -= pawn_val;
                self.black_pawn_count = self.black_pawn_count.saturating_add(1);
            }
            self.total_phase = undo.old_total_phase;
            piece = Piece::new(PieceType::Pawn, piece.color());
        }

        // Move back to 'from'
        self.board.set_piece(m.from.x, m.from.y, piece);
        // Update spatial indices for moved piece back on source square
        self.spatial_indices.add(m.from.x, m.from.y, piece.packed());

        if piece.piece_type() == PieceType::Pawn {
            self.pawn_hash ^= pawn_key(piece.color(), m.from.x, m.from.y);
        } else {
            if piece.color() == PlayerColor::White {
                self.white_nonpawn_hash ^=
                    piece_key(piece.piece_type(), piece.color(), m.from.x, m.from.y);
            } else {
                self.black_nonpawn_hash ^=
                    piece_key(piece.piece_type(), piece.color(), m.from.x, m.from.y);
            }
            if piece.piece_type().is_minor() {
                self.minor_hash ^= piece_key(piece.piece_type(), piece.color(), m.from.x, m.from.y);
            }
        }

        if let Some(captured) = undo.captured_piece {
            // Restore material hash
            if captured.color() != PlayerColor::Neutral {
                self.material_hash = self.material_hash.wrapping_add(material_key_at(
                    captured.piece_type(),
                    captured.color(),
                    m.to.x,
                    m.to.y,
                ));
            }

            // Only update piece counts and material for non-neutral pieces
            if captured.color() != PlayerColor::Neutral {
                let value = self.get_piece_value(captured.piece_type(), captured.color());
                if captured.color() == PlayerColor::White {
                    self.material_score += value;
                    self.white_piece_count = self.white_piece_count.saturating_add(1);
                    if captured.piece_type() == PieceType::Pawn {
                        self.white_pawn_count = self.white_pawn_count.saturating_add(1);
                    }
                } else {
                    self.material_score -= value;
                    self.black_piece_count = self.black_piece_count.saturating_add(1);
                    if captured.piece_type() == PieceType::Pawn {
                        self.black_pawn_count = self.black_pawn_count.saturating_add(1);
                    }
                }
            }
            self.board.set_piece(m.to.x, m.to.y, captured);
            // Update spatial indices for restored captured piece
            self.spatial_indices.add(m.to.x, m.to.y, captured.packed());

            if captured.piece_type() == PieceType::Pawn {
                self.pawn_hash ^=
                    crate::search::zobrist::pawn_key(captured.color(), m.to.x, m.to.y);
            } else {
                if captured.color() == PlayerColor::White {
                    self.white_nonpawn_hash ^= crate::search::zobrist::piece_key(
                        captured.piece_type(),
                        captured.color(),
                        m.to.x,
                        m.to.y,
                    );
                } else if captured.color() == PlayerColor::Black {
                    self.black_nonpawn_hash ^= crate::search::zobrist::piece_key(
                        captured.piece_type(),
                        captured.color(),
                        m.to.x,
                        m.to.y,
                    );
                }
                if captured.piece_type().is_minor() {
                    self.minor_hash ^= crate::search::zobrist::piece_key(
                        captured.piece_type(),
                        captured.color(),
                        m.to.x,
                        m.to.y,
                    );
                }
            }
        }

        // Handle En Passant capture undo - use the stored captured piece
        if let Some(captured_pawn) = undo.ep_captured_piece
            && let Some(ep) = &undo.old_en_passant
        {
            // Restore the captured piece (could be a pawn or promoted piece)
            self.board
                .set_piece(ep.pawn_square.x, ep.pawn_square.y, captured_pawn);
            self.spatial_indices
                .add(ep.pawn_square.x, ep.pawn_square.y, captured_pawn.packed());

            self.ep_victim_bookkeeping(captured_pawn, ep.pawn_square.x, ep.pawn_square.y, false);
        }

        // Handle Castling Revert
        if piece.piece_type().can_castle() {
            let dx = m.to.x - m.from.x;
            // Must mirror make_move exactly, or undo restores a partner that
            // never moved and the board silently diverges.
            if dx.abs() == 2 && m.to.y == m.from.y {
                // Castling was performed. Move rook back.
                if m.partner_x != crate::moves::NO_PARTNER {
                    let partner_coord = Coordinate::new(m.partner_x, m.from.y);
                    let direction = if dx > 0 { 1 } else { -1 };
                    let rook_to_x = m.to.x - direction;
                    if let Some(rook) = self.board.remove_piece(&rook_to_x, &m.from.y) {
                        self.board.set_piece(partner_coord.x, partner_coord.y, rook);
                        // Update spatial indices for rook moved back
                        self.spatial_indices.remove(rook_to_x, m.from.y);
                        self.spatial_indices
                            .add(partner_coord.x, partner_coord.y, rook.packed());

                        // Revert non-pawn hash for rook
                        if rook.color() == PlayerColor::White {
                            self.white_nonpawn_hash ^=
                                piece_key(rook.piece_type(), rook.color(), rook_to_x, m.from.y);
                            self.white_nonpawn_hash ^= piece_key(
                                rook.piece_type(),
                                rook.color(),
                                partner_coord.x,
                                partner_coord.y,
                            );
                        } else {
                            self.black_nonpawn_hash ^=
                                piece_key(rook.piece_type(), rook.color(), rook_to_x, m.from.y);
                            self.black_nonpawn_hash ^= piece_key(
                                rook.piece_type(),
                                rook.color(),
                                partner_coord.x,
                                partner_coord.y,
                            );
                        }
                        // From/to swapped: XOR self-inverts either way, but the
                        // material add/sub only reverses with the operands flipped.
                        self.castling_partner_aux_hashes(
                            rook,
                            rook_to_x,
                            m.from.y,
                            partner_coord.x,
                            partner_coord.y,
                        );
                    }
                }
            }
        }

        // Restore state
        self.en_passant = undo.old_en_passant;
        // Re-insert removed special rights instead of restoring entire HashSet
        for coord in undo.special_rights_removed {
            self.special_rights.insert(coord);
        }
        // Restore royal positions
        self.white_royals = undo.old_white_royals;
        self.black_royals = undo.old_black_royals;
        self.halfmove_clock = undo.old_halfmove_clock;
        self.repetition = undo.old_repetition;
        self.plies_since_rights_loss = undo.old_plies_since_rights_loss;
        self.clock_reset_had_ep = undo.old_clock_reset_had_ep;
        self.total_phase = undo.old_total_phase;

        // Restore castling state
        self.effective_castling_rights = undo.old_effective_castling_rights;
        self.castling_partner_counts = undo.old_castling_partner_counts;

        // Pop move history (reverse of make_move push)
        self.move_history.pop();
        self.nnue_log.pop();
        self.plies_from_null = self.plies_from_null.saturating_sub(1);
    }

    pub fn perft(&mut self, depth: usize) -> u64 {
        if depth == 0 {
            return 1;
        }
        // One move buffer per ply so recursion doesn't overwrite
        let mut bufs: Vec<MoveList> = (0..=depth).map(|_| MoveList::new()).collect();
        self.perft_buf(depth, 0, &mut bufs)
    }

    fn perft_buf(&mut self, depth: usize, ply: usize, bufs: &mut [MoveList]) -> u64 {
        if depth == 0 {
            return 1;
        }

        bufs[ply].clear();
        self.get_pseudo_legal_moves_into(&mut bufs[ply]);

        let move_count = bufs[ply].len();
        let mut nodes = 0u64;
        for i in 0..move_count {
            let m = bufs[ply][i];
            let undo = self.make_move(&m);
            nodes += self.perft_buf(depth - 1, ply + 1, bufs);
            self.undo_move(&m, undo);
        }
        nodes
    }

    pub fn setup_position_from_icn(&mut self, position_icn: &str) {
        self.board = Board::new();
        // History and the move-rule limit are not part of a position; a reused
        // state must come out identical to a freshly constructed one.
        self.hash_stack.clear();
        self.move_history.clear();
        self.nnue_log.clear();
        self.game_rules.move_rule_limit = None;
        self.special_rights.clear();
        self.en_passant = None;
        self.turn = PlayerColor::White;
        self.halfmove_clock = 0;
        self.fullmove_number = 1;
        self.material_score = 0;

        self.game_rules.promotion_ranks.white.clear();
        self.game_rules.promotion_ranks.black.clear();
        self.white_promo_rank = i64::MIN;
        self.black_promo_rank = i64::MAX;
        self.multi_promo_ranks = false;

        // An absent token means the default, not the previous position's value:
        // a retained royal count makes has_lost_by_royal_capture fire at once.
        self.game_rules.promotion_types = None;
        self.game_rules.promotions_allowed = None;
        self.game_rules.white_win_condition = WinCondition::default();
        self.game_rules.black_win_condition = WinCondition::default();
        self.variant = None;
        self.game_rules.variant = None;
        self.starting_white_royals = 0;
        self.starting_black_royals = 0;
        self.white_back_rank = 1;
        self.black_back_rank = 8;

        // World border is process-global (`moves::set_world_bounds`), so an ICN with no
        // border token must reset it, not silently inherit the previous position's
        // border — absence has to mean unbounded, same as every other explicit field.
        crate::moves::set_world_bounds(
            -crate::moves::PLAY_BORDER_CAP,
            crate::moves::PLAY_BORDER_CAP,
            -crate::moves::PLAY_BORDER_CAP,
            crate::moves::PLAY_BORDER_CAP,
        );

        let mut content = position_icn.trim();

        // Scan for Variant Tag [Variant "Name"]
        while content.starts_with('[') {
            if let Some(end) = content.find(']') {
                let tag = &content[1..end];
                if tag.starts_with("Variant \"")
                    && let Some(v_end) = tag[9..].find('"')
                {
                    let v_name = &tag[9..9 + v_end];
                    self.variant = Variant::parse(v_name);
                    self.game_rules.variant = self.variant;
                }
                content = content[end + 1..].trim();
            } else {
                break;
            }
        }

        if content.is_empty() {
            return;
        }

        // Tokenize by whitespace
        let tokens: Vec<&str> = content.split_whitespace().collect();
        let mut moves_to_play = Vec::new();
        let mut wc_list = Vec::new();
        // `(white conditions|black conditions)` when the players' win conditions differ.
        let mut player_wc: [Option<Vec<WinCondition>>; 2] = [None, None];
        let mut pieces_token = None;

        // Handle the case where it's just pieces
        if tokens.len() == 1 && !tokens[0].contains('>') {
            self.parse_icn_pieces(tokens[0]);
            self.finalize_setup();
            self.eval_kind = crate::evaluation::eval_kind::detect(self);
            return;
        }

        for token in tokens {
            if token == "-" {
                continue;
            }

            if token.contains('>') || token.contains('x') {
                for m in token.split('|') {
                    if !m.is_empty() {
                        moves_to_play.push(m);
                    }
                }
                continue;
            }

            // Identify token by structure
            if token == "w" {
                self.turn = PlayerColor::White;
            } else if token == "b" {
                self.turn = PlayerColor::Black;
            } else if token.contains('/')
                && token.chars().next().is_some_and(|c| c.is_ascii_digit())
            {
                // Clocks: halfmove/limit
                let parts: Vec<&str> = token.split('/').collect();
                if let Some(hm_str) = parts.first() {
                    self.halfmove_clock = hm_str.parse().unwrap_or(0);
                }
                if parts.len() > 1 {
                    self.game_rules.move_rule_limit = parts[1].parse::<u32>().ok();
                }
            } else if token.starts_with('(')
                && token.ends_with(')')
                && token[1..].starts_with(|c: char| c.is_ascii_alphabetic())
            {
                // Promotion rules open with a rank number, win conditions with a word.
                for (idx, side) in token[1..token.len() - 1].split('|').take(2).enumerate() {
                    player_wc[idx] = Some(side.split(',').filter_map(|w| w.parse().ok()).collect());
                }
            } else if token.starts_with('(') && token.ends_with(')') {
                // Promotion Rules: (w_rank;w_pieces|b_rank;b_pieces)
                let inner = &token[1..token.len() - 1];
                let sides: Vec<&str> = inner.split('|').collect();
                let mut promo_types = Vec::new();
                let mut seen_promos = FxHashSet::default();

                for (idx, side_str) in sides.iter().enumerate() {
                    let parts: Vec<&str> = side_str.split(';').collect();
                    if parts.is_empty() {
                        continue;
                    }
                    // Ranks are comma-separated, e.g. (8,17|1,10), and every one promotes.
                    let ranks: Vec<i64> =
                        parts[0].split(',').filter_map(|r| r.parse().ok()).collect();
                    if let (Some(&lo), Some(&hi)) = (ranks.iter().min(), ranks.iter().max()) {
                        if idx == 0 {
                            self.white_promo_rank = lo;
                            self.game_rules.promotion_ranks.white = ranks;
                        } else {
                            self.black_promo_rank = hi;
                            self.game_rules.promotion_ranks.black = ranks;
                        }
                    }

                    if parts.len() > 1 {
                        let types: Vec<&str> = parts[1].split(',').collect();
                        for t in &types {
                            let pt = PieceType::from_site_code(&t.to_uppercase());
                            if pt != PieceType::Void && seen_promos.insert(pt) {
                                promo_types.push(pt);
                            }
                        }
                        self.game_rules.promotions_allowed =
                            Some(types.iter().map(|s| s.to_string()).collect());
                        self.game_rules.promotion_types = Some(promo_types.clone());
                    }
                }
            } else if token.split(',').count() == 4
                && token
                    .chars()
                    .all(|c| c.is_ascii_digit() || c == ',' || c == '-' || c == '_')
            {
                // World Border: left,right,bottom,top. An unbounded (`_`) or out-of-reach edge
                // is the engine's own cap.
                let bounds: Vec<&str> = token.split(',').collect();
                let cap = crate::moves::PLAY_BORDER_CAP;
                let edge = |s: &str, low: bool| -> Option<i64> {
                    if s == "_" {
                        return Some(if low { -cap } else { cap });
                    }
                    s.parse::<i64>()
                        .map(|v| v.clamp(-cap, cap))
                        .ok()
                        .or_else(|| {
                            let digits = s.strip_prefix('-').unwrap_or(s);
                            (!digits.is_empty() && digits.bytes().all(|b| b.is_ascii_digit()))
                                .then(|| if s.starts_with('-') { -cap } else { cap })
                        })
                };
                if let (Some(l), Some(r), Some(b), Some(t)) = (
                    edge(bounds[0], true),
                    edge(bounds[1], false),
                    edge(bounds[2], true),
                    edge(bounds[3], false),
                ) {
                    crate::moves::set_world_bounds(l, r, b, t);
                }
            } else if token.contains('|')
                || (token.contains(',') && token.chars().any(|c| c.is_ascii_uppercase()))
            {
                // Pieces segment typically contains '|' or pieces like 'P1,2' (uppercase P)
                pieces_token = Some(token);
            } else if token.contains(',')
                && token.split(',').count() == 2
                && !token.chars().any(|c| c.is_ascii_alphabetic())
            {
                // En Passant: x,y
                let parts: Vec<&str> = token.split(',').collect();
                if let (Ok(x), Ok(y)) = (parts[0].parse::<i64>(), parts[1].parse::<i64>()) {
                    let pawn_y = if self.turn == PlayerColor::White {
                        y - 1
                    } else {
                        y + 1
                    };
                    self.en_passant = Some(EnPassantState {
                        square: Coordinate::new(x, y),
                        pawn_square: Coordinate::new(x, pawn_y),
                        hashed: true,
                    });
                }
            } else if let Ok(val) = token.parse::<u32>() {
                self.fullmove_number = val;
            } else {
                // Check if it's a win condition list
                for wc_str in token.split(',') {
                    if let Ok(wc) = wc_str.parse::<WinCondition>() {
                        wc_list.push(wc);
                    }
                }
            }
        }

        // Now parse pieces if found
        if let Some(p) = pieces_token {
            self.parse_icn_pieces(p);
        }

        // Recompute piece counts/lists BEFORE selecting win conditions
        self.recompute_piece_counts();
        self.initial_phase = self.total_phase;

        // Finalize win conditions based on piece presence
        let white_has_royal = self.white_pieces.iter().any(|&(px, py)| {
            self.board
                .get_piece(px, py)
                .map(|p| p.piece_type().is_royal())
                .unwrap_or(false)
        });
        let black_has_royal = self.black_pieces.iter().any(|&(px, py)| {
            self.board
                .get_piece(px, py)
                .map(|p| p.piece_type().is_royal())
                .unwrap_or(false)
        });

        let [white_wc, black_wc] = &player_wc;
        self.game_rules.white_win_condition =
            WinCondition::select(white_wc.as_ref().unwrap_or(&wc_list), black_has_royal);
        self.game_rules.black_win_condition =
            WinCondition::select(black_wc.as_ref().unwrap_or(&wc_list), white_has_royal);

        self.finalize_setup();

        for move_str in moves_to_play {
            let clean_move =
                move_str.trim_start_matches(|c: char| c.is_alphabetic() && c != '>' && c != 'x');
            let parts: Vec<&str> = if clean_move.contains('>') {
                clean_move.split('>').collect()
            } else {
                clean_move.split('x').collect()
            };
            if parts.len() == 2 {
                let from_str = parts[0];
                let mut to_str = parts[1];
                let mut promotion = None;

                if let Some(idx) = to_str.find('=') {
                    promotion = Some(&to_str[idx + 1..]);
                    to_str = &to_str[..idx];
                }

                let parse_coord = |s: &str| -> Option<(i64, i64)> {
                    let p: Vec<&str> = s.split(',').collect();
                    if p.len() != 2 {
                        return None;
                    }
                    let y_part =
                        p[1].trim_matches(|c| c == '+' || c == '!' || c == '#' || c == '?');
                    Some((p[0].parse().ok()?, y_part.parse().ok()?))
                };

                if let (Some((fx, fy)), Some((tx, ty))) =
                    (parse_coord(from_str), parse_coord(to_str))
                {
                    self.make_move_coords(fx, fy, tx, ty, promotion);
                }
            }
        }

        // Classify the evaluator from the final board
        self.eval_kind = crate::evaluation::eval_kind::detect(self);
    }

    fn parse_icn_pieces(&mut self, piece_segment: &str) {
        for piece_def in piece_segment.split('|') {
            if piece_def.is_empty() {
                continue;
            }

            let parts: Vec<&str> = piece_def.split(',').collect();
            if parts.len() != 2 {
                continue;
            }

            let piece_info_raw = parts[0];
            let y_raw = parts[1];

            let split_idx = piece_info_raw
                .find(|c: char| c.is_ascii_digit() || c == '-')
                .unwrap_or(piece_info_raw.len());
            let (code_str, x_str_raw) = piece_info_raw.split_at(split_idx);

            if code_str.is_empty() {
                continue;
            }

            let mut has_special_rights = false;
            let x_str = if let Some(stripped) = x_str_raw.strip_suffix('+') {
                has_special_rights = true;
                stripped
            } else {
                x_str_raw
            };

            let y_str = if let Some(stripped) = y_raw.strip_suffix('+') {
                has_special_rights = true;
                stripped
            } else {
                y_raw
            };

            let x: i64 = x_str.parse().unwrap_or(0);
            let y: i64 = y_str.parse().unwrap_or(0);

            let first_char = code_str.chars().next().unwrap();
            let is_white = first_char.is_uppercase();
            let mut color = if is_white {
                PlayerColor::White
            } else {
                PlayerColor::Black
            };

            let piece_type = PieceType::from_site_code(&code_str.to_uppercase());
            if piece_type.is_neutral_type() {
                color = PlayerColor::Neutral;
            }

            self.board.set_piece(x, y, Piece::new(piece_type, color));

            if has_special_rights {
                self.special_rights.insert(Coordinate::new(x, y));
            }
        }
    }

    fn finalize_setup(&mut self) {
        // 1. Rebuild piece lists and counts to find royals
        self.recompute_piece_counts();
        self.initial_phase = self.total_phase;

        // 2. Set starting royal counts if not already set (e.g. at game start)
        if self.starting_white_royals == 0 {
            self.starting_white_royals = self.white_royals.len() as u8;
        }
        if self.starting_black_royals == 0 {
            self.starting_black_royals = self.black_royals.len() as u8;
        }

        // 3. Calculate dynamic bonuses
        let win_total = 1000;
        self.white_royal_bonus = match self.game_rules.black_win_condition {
            WinCondition::AllRoyalsCaptured => {
                if self.starting_white_royals > 0 {
                    win_total / self.starting_white_royals as i32
                } else {
                    50
                }
            }
            WinCondition::RoyalCapture => win_total,
            _ => 50,
        };
        self.black_royal_bonus = match self.game_rules.white_win_condition {
            WinCondition::AllRoyalsCaptured => {
                if self.starting_black_royals > 0 {
                    win_total / self.starting_black_royals as i32
                } else {
                    50
                }
            }
            WinCondition::RoyalCapture => win_total,
            _ => 50,
        };

        // 4. Calculate initial material score now that we have bonuses
        self.material_score = 0;
        for &coord in &self.white_pieces {
            if let Some(piece) = self.board.get_piece(coord.0, coord.1) {
                self.material_score += self.get_piece_value(piece.piece_type(), piece.color());
            }
        }
        for &coord in &self.black_pieces {
            if let Some(piece) = self.board.get_piece(coord.0, coord.1) {
                self.material_score -= self.get_piece_value(piece.piece_type(), piece.color());
            }
        }

        let (min_x, max_x, min_y, max_y) = crate::moves::get_coord_bounds();

        // Filter special rights outside world bounds
        self.special_rights
            .retain(|c| c.x >= min_x && c.x <= max_x && c.y >= min_y && c.y <= max_y);

        // Filter en passant outside world bounds
        if let Some(ep) = self.en_passant
            && (ep.square.x < min_x
                || ep.square.x > max_x
                || ep.square.y < min_y
                || ep.square.y > max_y
                || ep.pawn_square.x < min_x
                || ep.pawn_square.x > max_x
                || ep.pawn_square.y < min_y
                || ep.pawn_square.y > max_y)
        {
            self.en_passant = None;
        }

        // Auto-detect back ranks based on King positions ONLY if not already blocked
        if let Some(wk) = self.white_royals.first() {
            self.white_back_rank = wk.y;
        }
        if let Some(bk) = self.black_royals.first() {
            self.black_back_rank = bk.y;
        }

        self.game_rules
            .promotion_ranks
            .white
            .retain(|&r| r >= min_y && r <= max_y);
        self.game_rules
            .promotion_ranks
            .black
            .retain(|&r| r >= min_y && r <= max_y);
        // The single cached rank is the first each side's pawns reach.
        if let Some(&r) = self.game_rules.promotion_ranks.white.iter().min() {
            self.white_promo_rank = r;
        }
        if let Some(&r) = self.game_rules.promotion_ranks.black.iter().max() {
            self.black_promo_rank = r;
        }
        self.multi_promo_ranks = self.game_rules.promotion_ranks.white.len() > 1
            || self.game_rules.promotion_ranks.black.len() > 1;

        // Validate promotion ranks against world bounds
        if self.white_promo_rank < min_y || self.white_promo_rank > max_y {
            self.white_promo_rank = i64::MIN;
        }
        if self.black_promo_rank < min_y || self.black_promo_rank > max_y {
            self.black_promo_rank = i64::MAX;
        }

        // Cache starting non-pawn piece counts for phase detection
        self.init_starting_piece_counts();

        self.recompute_hash();

        self.spatial_indices.rebuild(&self.board);
        self.recenter_windows();
    }

    /// Moves each line map's window onto its densest cluster of pieces, so far-off pieces
    /// cannot drag it into empty space. Pure indexing, speed only. The tile and rights
    /// windows stay at the origin: a movable origin cost their hot lookups more than it earned.
    pub fn recenter_windows(&mut self) {
        let mut xs = Vec::with_capacity(self.board.len());
        let mut ys = Vec::with_capacity(self.board.len());
        for (x, y, _) in self.board.iter() {
            xs.push(x);
            ys.push(y);
        }
        if xs.is_empty() {
            return;
        }
        let mut diffs: Vec<i64> = xs
            .iter()
            .zip(&ys)
            .map(|(x, y)| x.wrapping_sub(*y))
            .collect();
        let mut sums: Vec<i64> = xs
            .iter()
            .zip(&ys)
            .map(|(x, y)| x.wrapping_add(*y))
            .collect();
        let (cols, rows) = (densest_center(&mut xs, 128), densest_center(&mut ys, 128));
        self.spatial_indices.recenter(
            rows,
            cols,
            densest_center(&mut diffs, 256),
            densest_center(&mut sums, 256),
        );
    }

    #[cfg(any(test, not(target_arch = "wasm32"), feature = "parallel_solver"))]
    pub fn setup_variant(&mut self, variant: Variant) {
        self.setup_position_from_icn(variant.starting_icn());
    }

    #[cfg(any(test, not(target_arch = "wasm32"), feature = "parallel_solver"))]
    pub fn setup_standard_chess(&mut self) {
        self.setup_variant(Variant::Classical);
    }
}

#[cfg(test)]
mod tests {
    #[test]
    fn test_reused_setup_matches_fresh_setup() {
        use super::GameState;
        let with_move = "w 0/100 1 (8;q|1;q) K1,1|k8,8|R4,4 4,4>4,5";
        let bare = "w (8;q|1;q) K1,1|k8,8|R4,4";
        let mut reused = GameState::new();
        reused.setup_position_from_icn(with_move);
        assert!(
            !reused.hash_stack.is_empty() || !reused.move_history.is_empty(),
            "precondition: the first setup must leave history behind"
        );
        reused.setup_position_from_icn(bare);
        let mut fresh = GameState::new();
        fresh.setup_position_from_icn(bare);
        assert_eq!(reused.hash_stack.len(), fresh.hash_stack.len());
        assert_eq!(reused.move_history.len(), fresh.move_history.len());
        assert_eq!(
            reused.game_rules.move_rule_limit,
            fresh.game_rules.move_rule_limit
        );
    }

    use super::*;
    /// Under a capture-based win condition there is no check to evade, so the
    /// royal may legally step onto an attacked square. Without this the engine
    /// can run out of moves and return no bestmove in a non-terminal position.
    #[test]
    fn capture_variant_king_may_step_onto_attacked_square() {
        let mut game = GameState::new();
        game.setup_position_from_icn(
            "b 0/100 1 (8|1) allroyalscaptured,allroyalscaptured k5,2+|R4,6|K5,9+",
        );
        assert!(game.king_capturable(PlayerColor::Black));
        let mut moves = crate::moves::MoveList::new();
        game.get_pseudo_legal_moves_into(&mut moves);
        assert!(
            moves
                .iter()
                .any(|m| m.from.x == 5 && m.from.y == 2 && m.to.x == 4 && m.to.y == 2),
            "royal-capture king must be allowed onto the attacked file"
        );
    }

    /// The site writes differing win conditions per player as `(white|black)`, which
    /// must not be mistaken for the promotion-rules token.
    #[test]
    fn per_player_win_conditions_parse() {
        let mut game = GameState::new();
        game.setup_position_from_icn("w 0/100 1 (8|1) (royalcapture|checkmate) K5,1+|k5,8+|Q4,1");
        assert_eq!(
            game.game_rules.white_win_condition,
            WinCondition::RoyalCapture
        );
        assert_eq!(game.game_rules.black_win_condition, WinCondition::Checkmate);
        assert_eq!(game.game_rules.promotion_ranks.white, vec![8]);
    }

    /// Pawn_Horde is asymmetric: Black has the only royal, so White wins by
    /// checkmate while Black wins by capturing all pieces. Black's king must
    /// still not be allowed to step onto an attacked square.
    #[test]
    fn asymmetric_variant_king_may_not_step_into_check() {
        let mut game = GameState::new();
        game.setup_position_from_icn(
            "b 0/100 1 (2|-7) checkmate,allpiecescaptured k5,2+|R4,6|P1,-2+",
        );
        assert_eq!(game.game_rules.white_win_condition, WinCondition::Checkmate);
        assert_eq!(
            game.game_rules.black_win_condition,
            WinCondition::AllPiecesCaptured
        );
        // Black's king is NOT capturable: White must mate it.
        assert!(!game.king_capturable(PlayerColor::Black));

        // The rook on file 4 attacks the whole file; k5,2 -> 4,2 walks into it.
        let mut moves = crate::moves::MoveList::new();
        game.get_pseudo_legal_moves_into(&mut moves);
        let steps_into_check = moves
            .iter()
            .any(|m| m.from.x == 5 && m.from.y == 2 && m.to.x == 4 && m.to.y == 2);
        assert!(
            !steps_into_check,
            "black king stepped onto an attacked square legally"
        );
    }

    use std::sync::Mutex;
    use std::sync::OnceLock;

    /// A royal that also leaps has legal (2,1) moves. Matching castling on dx
    /// alone moved the rook on one, and undo then put it back somewhere else.
    #[test]
    fn royal_centaur_knight_leap_is_not_castling() {
        let mut game = GameState::new();
        game.setup_position_from_icn("w 0/100 1 (8|1) RC5,1+|R8,1+|k5,8");
        game.recompute_piece_counts();
        game.recompute_hash();

        let before = game.board.get_piece(8, 1).expect("rook starts at 8,1");
        // (2,1) from 5,1 -> 7,2: dx.abs() == 2, but a knight leap, not castling.
        let m = game
            .get_pseudo_legal_moves()
            .into_iter()
            .find(|m| m.to.x == 7 && m.to.y == 2)
            .expect("royal centaur can leap to 7,2");
        assert!(
            m.partner_x == crate::moves::NO_PARTNER,
            "a knight leap is not a castle"
        );

        let undo = game.make_move(&m);
        assert_eq!(
            game.board.get_piece(8, 1).map(|p| p.piece_type()),
            Some(before.piece_type()),
            "the rook must not move on a knight leap"
        );
        game.undo_move(&m, undo);
        assert_eq!(
            game.board.get_piece(8, 1).map(|p| p.piece_type()),
            Some(before.piece_type())
        );
        assert!(game.board.get_piece(5, 1).is_some(), "royal is back home");
    }

    #[test]
    fn royal_queen_never_castles() {
        let mut game = create_test_game_from_icn("w RQ5,1+|R8,1+|R1,1+|k5,8");
        assert_eq!(game.castling_partner_counts, [0; 4]);
        assert_eq!(game.effective_castling_rights, 0);

        let moves = game.get_pseudo_legal_moves();
        assert!(
            moves
                .iter()
                .all(|m| m.partner_x == crate::moves::NO_PARTNER)
        );
        let slide = *moves
            .iter()
            .find(|m| m.from == Coordinate::new(5, 1) && m.to == Coordinate::new(7, 1))
            .expect("royal queen slides two squares along its row");

        let undo = game.make_move(&slide);
        assert!(
            game.board.get_piece(8, 1).is_some(),
            "the rook must not move"
        );
        assert!(game.board.get_piece(6, 1).is_none());
        game.undo_move(&slide, undo);
    }

    /// Asserts after make AND undo: an asymmetric pair poisons every later TT key,
    /// which a plain round-trip check would miss.
    #[rustfmt::skip]
    fn assert_incremental_state_matches_scratch(game: &mut GameState, label: &str) {
        let (ph, mh, wpc, bpc) = (
            game.pawn_hash,
            game.material_hash,
            game.white_pawn_count,
            game.black_pawn_count,
        );
        let (wnp, bnp, mnh) = (game.white_nonpawn_hash, game.black_nonpawn_hash, game.minor_hash);
        game.recompute_correction_hashes();
        game.recompute_piece_counts();
        assert_eq!(ph, game.pawn_hash, "{label}: pawn_hash drifted");
        assert_eq!(mh, game.material_hash, "{label}: material_hash drifted");
        assert_eq!(wpc, game.white_pawn_count, "{label}: white_pawn_count drifted");
        assert_eq!(bpc, game.black_pawn_count, "{label}: black_pawn_count drifted");
        assert_eq!(wnp, game.white_nonpawn_hash, "{label}: white_nonpawn_hash drifted");
        assert_eq!(bnp, game.black_nonpawn_hash, "{label}: black_nonpawn_hash drifted");
        assert_eq!(mnh, game.minor_hash, "{label}: minor_hash drifted");
    }

    /// Every incremental hash must equal a from-scratch recompute after each make,
    /// and must return to its previous value after the matching undo. Covers the move
    /// kinds one variant at a time so the world-bounds global is never interleaved.
    /// A knightrider attacks along knight rays without limit, but the attack query
    /// that decides legality stops after 20 hops, so a king step onto a square only a
    /// distant rider covers was returned as legal.
    #[test]
    fn root_rejects_king_step_into_a_distant_knightrider_ray() {
        let mut game = GameState::new();
        // Black knightrider at (21,42): 21 hops of (-1,-2) reach (0,0) on a clear ray.
        game.setup_position_from_icn("w 0/100 1 K1,1+|k9,9+|nr21,42");
        let target = Coordinate::new(0, 0);
        let mut moves = crate::moves::MoveList::new();
        game.get_pseudo_legal_moves_into(&mut moves);
        let step = moves
            .iter()
            .find(|m| m.from == Coordinate::new(1, 1) && m.to == target)
            .copied();
        let Some(step) = step else {
            return; // that king step is not generated here; nothing to assert
        };
        let undo = game.make_move(&step);
        let illegal = game.is_move_illegal();
        game.undo_move(&step, undo);
        assert!(
            illegal,
            "king stepped onto a square a knightrider covers from 21 hops away"
        );
    }

    #[test]
    fn incremental_hashes_match_scratch_across_make_and_undo() {
        for variant in [
            crate::Variant::Classical,
            crate::Variant::Palace,
            crate::Variant::CoaIPNO,
            crate::Variant::PawnHorde,
            crate::Variant::Obstocean,
        ] {
            let mut game = GameState::new();
            game.setup_position_from_icn(variant.starting_icn());
            game.variant = Some(variant);

            // Deterministic walk: take a spread of moves at each ply rather than
            // always the first, so captures and promotions are actually reached.
            for ply in 0..24usize {
                let snapshot = (
                    game.hash,
                    game.pawn_hash,
                    game.white_nonpawn_hash,
                    game.black_nonpawn_hash,
                    game.material_hash,
                    game.minor_hash,
                );

                let mut moves = crate::moves::MoveList::new();
                game.get_pseudo_legal_moves_into(&mut moves);
                let legal: Vec<_> = moves
                    .iter()
                    .copied()
                    .filter(|m| {
                        let undo = game.make_move(m);
                        let ok = !game.is_move_illegal();
                        game.undo_move(m, undo);
                        ok
                    })
                    .collect();
                if legal.is_empty() {
                    break;
                }
                let m = legal[(ply * 7 + 3) % legal.len()];

                let undo = game.make_move(&m);

                // Primary key, checked against a full rebuild.
                let inc_hash = game.hash;
                game.recompute_hash();
                assert_eq!(
                    inc_hash, game.hash,
                    "{variant:?} ply {ply}: hash drifted on {m:?}"
                );
                assert_incremental_state_matches_scratch(
                    &mut game,
                    &format!("{variant:?} ply {ply} make"),
                );

                game.undo_move(&m, undo);

                assert_eq!(
                    snapshot,
                    (
                        game.hash,
                        game.pawn_hash,
                        game.white_nonpawn_hash,
                        game.black_nonpawn_hash,
                        game.material_hash,
                        game.minor_hash,
                    ),
                    "{variant:?} ply {ply}: undo did not restore every hash after {m:?}"
                );

                game.make_move(&m);
            }
        }
    }

    #[test]
    fn en_passant_on_promoted_double_push_keeps_hashes_consistent() {
        // Palace geometry: y=2 double-pushes onto promo rank y=4, so the pawn
        // promotes and en passant then captures a promoted piece.
        let mut game = GameState::new();
        game.setup_position_from_icn("w 0/100 1 (4|2) K5,1|k5,8|P3,2+|p4,4+");
        assert_incremental_state_matches_scratch(&mut game, "setup");

        let mut moves = crate::moves::MoveList::new();
        game.get_pseudo_legal_moves_into(&mut moves);
        let Some(dp) = moves
            .iter()
            .find(|m| m.from == Coordinate::new(3, 2) && m.to == Coordinate::new(3, 4))
            .copied()
        else {
            return; // geometry not generated here; nothing to assert
        };
        let undo = game.make_move(&dp);
        assert_incremental_state_matches_scratch(&mut game, "after promoting double push");

        // Black takes en passant onto the skipped square, removing the promoted piece.
        if let Some(ep) = game
            .get_pseudo_legal_moves()
            .iter()
            .find(|m| m.from == Coordinate::new(4, 4) && m.to == Coordinate::new(3, 3))
            .copied()
        {
            let undo2 = game.make_move(&ep);
            assert_incremental_state_matches_scratch(&mut game, "after en passant on promoted");
            game.undo_move(&ep, undo2);
            assert_incremental_state_matches_scratch(&mut game, "after undo en passant");
        }
        game.undo_move(&dp, undo);
        assert_incremental_state_matches_scratch(&mut game, "after undo double push");
    }

    static BOUNDS_LOCK: OnceLock<Mutex<()>> = OnceLock::new();

    fn get_bounds_lock() -> &'static Mutex<()> {
        BOUNDS_LOCK.get_or_init(|| Mutex::new(()))
    }

    /// Helper to reset world bounds to defaults
    fn reset_world_bounds() {
        crate::moves::set_world_bounds(
            -crate::moves::PLAY_BORDER_CAP,
            crate::moves::PLAY_BORDER_CAP,
            -crate::moves::PLAY_BORDER_CAP,
            crate::moves::PLAY_BORDER_CAP,
        );
    }

    /// Helper to acquire bounds lock for tests that modify bounds
    fn with_bounds_lock<F, R>(f: F) -> R
    where
        F: FnOnce() -> R,
    {
        let _guard = get_bounds_lock().lock().unwrap_or_else(|e| e.into_inner());
        f()
    }

    /// Helper to create a minimal game state for testing
    fn create_test_game() -> GameState {
        reset_world_bounds();
        create_test_game_from_icn("w (8;q|1;q) K5,1|k5,8")
    }

    /// The leaper fast path in evasion generation must leave the evasion list
    /// unchanged, move for move, against the generate-and-filter path it skips.
    #[test]
    fn evasion_leaper_fast_path_is_identical() {
        let evasions = |g: &GameState, fast: bool| {
            super::EVASION_LEAPER_FAST.with(|c| c.set(fast));
            let mut out = MoveList::new();
            g.get_evasion_moves_into(&mut out);
            super::EVASION_LEAPER_FAST.with(|c| c.set(true));
            out
        };
        let mut checked = 0;
        let mut leaper_captures = 0;
        let mut compare = |g: &GameState| {
            if !g.is_in_check() {
                return;
            }
            let (slow, fast) = (evasions(g, false), evasions(g, true));
            assert_eq!(slow.as_slice(), fast.as_slice());
            checked += 1;
            leaper_captures += fast
                .iter()
                .filter(|m| {
                    crate::attacks::attacks_like_knight(m.piece.piece_type())
                        || crate::attacks::attacks_like_king(m.piece.piece_type())
                        || matches!(
                            m.piece.piece_type(),
                            PieceType::Camel
                                | PieceType::Giraffe
                                | PieceType::Zebra
                                | PieceType::Hawk
                        )
                })
                .filter(|m| g.board.get_piece(m.to.x, m.to.y).is_some())
                .count();
        };
        // Every leaper type near a checking rook, some reaching it.
        compare(&create_test_game_from_icn(
            "w (8;q|1;q) K0,0|r0,5|k20,20|N1,3|N4,4|CA3,6|CA5,5|GI1,1|GI4,6|ZE2,2|ZE3,8|HA2,5|HA3,3|GU1,5|CE1,4|CE3,2",
        ));
        for v in [
            crate::Variant::ScatteredLeapers,
            crate::Variant::CoaIP,
            crate::Variant::Classical,
            crate::Variant::Palace,
        ] {
            for seed in 0..40u64 {
                let mut g = create_test_game_from_icn(v.starting_icn());
                let mut r = seed.wrapping_mul(0x9E3779B97F4A7C15) | 1;
                for _ in 0..80 {
                    compare(&g);
                    crate::moves::set_slider_cache_bypass(true);
                    let pseudo = g.get_pseudo_legal_moves();
                    crate::moves::set_slider_cache_bypass(false);
                    let moves: Vec<Move> = pseudo
                        .iter()
                        .filter(|m| {
                            let undo = g.make_move(m);
                            let ok = !g.is_move_illegal();
                            g.undo_move(m, undo);
                            ok
                        })
                        .copied()
                        .collect();
                    if moves.is_empty() {
                        break;
                    }
                    r ^= r << 13;
                    r ^= r >> 7;
                    r ^= r << 17;
                    let caps: Vec<_> = moves
                        .iter()
                        .filter(|m| g.board.get_piece(m.to.x, m.to.y).is_some())
                        .collect();
                    let m = if !caps.is_empty() && r % 3 == 0 {
                        *caps[(r >> 8) as usize % caps.len()]
                    } else {
                        moves[(r >> 8) as usize % moves.len()]
                    };
                    g.make_move(&m);
                }
            }
        }
        assert!(checked >= 200, "only {checked} positions in check");
        assert!(
            leaper_captures >= 50,
            "only {leaper_captures} leaper captures exercised"
        );
    }

    /// Evasion lists hold each move once; the capture of a checker used to be
    /// emitted by both a blocking section and the filtered generator.
    #[test]
    fn evasion_moves_are_unique() {
        let g = create_test_game_from_icn(
            "w (8;q|1;q) K0,0|r0,5|k20,20|N1,3|CA3,6|CE1,4|HA2,5|GU1,5|R4,5|B5,0",
        );
        assert!(g.is_in_check());
        let mut out = MoveList::new();
        g.get_evasion_moves_into(&mut out);
        for (i, m) in out.iter().enumerate() {
            assert!(!out[..i].contains(m), "duplicate evasion {m:?}");
        }
        let to_checker = out.iter().filter(|m| m.to == Coordinate::new(0, 5)).count();
        assert!(
            to_checker >= 5,
            "expected several checker captures, got {to_checker}"
        );
    }

    /// In double check one block answers both when a checker is a Huygen or a Rose.
    #[test]
    fn blocks_a_double_check_through_a_huygen_or_rose() {
        for (icn, from, to) in [
            (
                "w 0/100 1 _,_,_,_ K0,0|hu0,1000000000001063|r0,500000000000531|k1,27|B-7000000000000000,-6999999999998428",
                Coordinate::new(-7_000_000_000_000_000, -6_999_999_999_998_428),
                Coordinate::new(0, 1572),
            ),
            (
                "w 0/100 1 _,_,_,_ K0,0|k40,40|b9,9|ro0,6|N-2,1|R3,1",
                Coordinate::new(3, 1),
                Coordinate::new(3, 3),
            ),
            (
                "w 0/100 1 _,_,_,_ K0,0|k40,40|r11,0|ro4,4|RO0,4|R4,2",
                Coordinate::new(4, 2),
                Coordinate::new(4, 0),
            ),
        ] {
            let mut g = create_test_game_from_icn(icn);
            let mut out = MoveList::new();
            g.get_evasion_moves_into(&mut out);
            let block = out.iter().find(|m| m.from == from && m.to == to);
            let block = *block.unwrap_or_else(|| panic!("no block in {icn}"));
            let undo = g.make_move(&block);
            assert!(!g.is_move_illegal(), "block left in check: {icn}");
            g.undo_move(&block, undo);
        }
    }

    /// Rights far outside the bitboard window: castling, the partner counts, the
    /// precise castling hash (two partners a side) and make/undo must all see them.
    #[test]
    fn castling_with_several_partners_on_a_far_rank() {
        let (x, y) = (1_000_000_000_000_000_000i64, -42_629_629_468_368_998i64);
        let mut game = create_test_game_from_icn(&format!(
            "w K{x},{y}+|R{},{y}+|R{},{y}+|R{},{y}+|R{},{y}+|r{},{y}+|k0,0",
            x + 3,
            x + 7,
            x - 4,
            x - 9,
            x + 20,
        ));
        assert_eq!(game.castling_partner_counts, [2, 2, 0, 0]);

        let castles: Vec<Move> = game
            .get_pseudo_legal_moves()
            .into_iter()
            .filter(|m| m.partner_x != crate::moves::NO_PARTNER)
            .collect();
        let partners: Vec<i64> = castles.iter().map(|m| m.partner_x).collect();
        assert_eq!(
            partners,
            vec![x - 4, x + 3],
            "only the nearest partner a side castles"
        );

        let before = (game.hash, game.special_rights.clone());
        for m in &castles {
            let undo = game.make_move(m);
            assert!(!game.special_rights.contains(&Coordinate::new(x, y)));
            let incremental = game.hash;
            game.recompute_hash();
            assert_eq!(
                game.hash, incremental,
                "incremental hash drifted after {m:?}"
            );
            game.undo_move(m, undo);
            assert_eq!((game.hash, game.special_rights.clone()), before);
        }
    }

    /// A few pieces far away must not pull the windows off the main cluster: the
    /// densest placement keeps the home pieces inside, where a mean would not.
    #[test]
    fn windows_stay_on_the_main_cluster() {
        let mut game = create_test_game_from_icn(
            "w (8|1) P1,2+|P2,2+|P3,2+|P4,2+|P5,2+|P6,2+|P7,2+|P8,2+|K5,1+|Q4,1|N2,1|N7,1|B3,1|B6,1             |R10000001,1|R10000008,1|Q-9999996,1             |p1,7+|p2,7+|p3,7+|p4,7+|p5,7+|p6,7+|p7,7+|p8,7+|k5,8+|q4,8|r1,8+|r8,8+|n2,8|n7,8|b3,8|b6,8",
        );
        game.recenter_windows();
        let idx = &game.spatial_indices;
        let (rows, cols) = (idx.rows.window_center(), idx.cols.window_center());
        // Every home square (files and ranks 1..=8) must sit inside the 128-wide windows.
        assert!((1..=8).all(|k| (k - rows).abs() < 64 && (k - cols).abs() < 64));
        assert!(
            cols.abs() < 1000,
            "the far sliders pulled the file window to {cols}"
        );
    }

    fn create_test_game_from_icn(icn: &str) -> GameState {
        reset_world_bounds();
        let mut game = GameState::new();
        game.setup_position_from_icn(icn);
        game
    }

    #[test]
    fn test_parse_icn_full() {
        with_bounds_lock(|| {
            reset_world_bounds();
            let icn = "[Event \"Complex Game\"] w 10,3 5/100 1 (8;am,q|1;am,q) -100,500,-35,100 checkmate,royalcapture,allroyalscaptured,allpiecescaptured K5,1+|k5,8+";
            let mut game = GameState::new();
            game.setup_position_from_icn(icn);

            // Check header info
            assert_eq!(game.turn, PlayerColor::White);
            assert_eq!(game.halfmove_clock, 5);
            assert_eq!(game.game_rules.move_rule_limit, Some(100));
            assert_eq!(game.fullmove_number, 1);
            assert_eq!(game.white_promo_rank, 8);
            assert_eq!(game.black_promo_rank, 1);

            // En passant square (10,3). White turn, so Black pawn just moved 10,4->10,2.
            // Pawn being captured is at 10,2.
            let ep = game.en_passant.unwrap();
            assert_eq!(ep.square, Coordinate::new(10, 3));
            assert_eq!(ep.pawn_square, Coordinate::new(10, 2));

            // Check world bounds
            let (min_x, max_x, min_y, max_y) = crate::moves::get_coord_bounds();
            assert_eq!(min_x, -100);
            assert_eq!(max_x, 500);
            assert_eq!(min_y, -35);
            assert_eq!(max_y, 100);

            // Check win conditions
            // Priority: Checkmate
            assert_eq!(game.game_rules.white_win_condition, WinCondition::Checkmate);
            assert_eq!(game.game_rules.black_win_condition, WinCondition::Checkmate);

            let allowed = game.game_rules.promotions_allowed.as_ref().unwrap();
            assert!(allowed.contains(&"am".to_string()));
            assert!(allowed.contains(&"q".to_string()));

            // Check pieces
            let k = game.board.get_piece(5, 1).unwrap();
            assert_eq!(k.piece_type(), PieceType::King);

            reset_world_bounds();
        });
    }

    #[test]
    fn test_is_fifty_returns_false_when_no_rule() {
        let mut game = create_test_game();
        game.game_rules.move_rule_limit = None;
        game.halfmove_clock = 200;
        assert!(
            !game.is_fifty(),
            "Should never trigger draw when no move rule limit"
        );
    }

    #[test]
    fn test_is_fifty_returns_false_below_limit() {
        let mut game = create_test_game();
        game.game_rules.move_rule_limit = Some(100);
        game.halfmove_clock = 99;
        assert!(!game.is_fifty(), "Should not trigger draw below limit");
    }

    #[test]
    fn test_is_fifty_returns_true_at_limit() {
        let mut game = create_test_game();
        game.game_rules.move_rule_limit = Some(100);
        game.halfmove_clock = 100;
        assert!(game.is_fifty(), "Should trigger draw at limit");
    }

    #[test]
    fn test_is_fifty_returns_true_above_limit() {
        let mut game = create_test_game();
        game.game_rules.move_rule_limit = Some(100);
        game.halfmove_clock = 150;
        assert!(game.is_fifty(), "Should trigger draw above limit");
    }

    #[test]
    fn test_is_fifty_under_null_move() {
        let mut game = create_test_game();
        game.game_rules.move_rule_limit = Some(100);
        game.halfmove_clock = 100;
        game.null_moves = 1;
        assert!(
            game.is_fifty(),
            "the move clock still runs below a null move"
        );
    }

    #[test]
    fn test_is_fifty_custom_limit() {
        let mut game = create_test_game();
        game.game_rules.move_rule_limit = Some(150); // 75-move rule
        game.halfmove_clock = 149;
        assert!(!game.is_fifty());
        game.halfmove_clock = 150;
        assert!(game.is_fifty());
    }

    #[test]
    fn test_rose_check_detection() {
        let mut game = create_test_game_from_icn("b (8;q|1;q) RO3,7|k5,8|K5,1");
        game.special_rights.clear();

        game.spatial_indices = SpatialIndices::new(&game.board);

        // Test: The king at (5,8) should be attacked by the white rose at (3,7)
        let king_pos = Coordinate::new(5, 8);
        let is_attacked = crate::moves::is_square_attacked(
            &game.board,
            &king_pos,
            PlayerColor::White,
            &game.spatial_indices,
        );

        assert!(
            is_attacked,
            "Rose at (3,7) should give check to king at (5,8)"
        );

        // Also test that the game correctly identifies it's in check
        assert!(game.is_in_check(), "Game should report being in check");

        // And test that non-king moves are illegal (must respond to check)
        let mut all_moves = MoveList::new();
        game.get_pseudo_legal_moves_into(&mut all_moves);

        // All legal moves should either move the king or block/capture the rose
        for m in all_moves.iter() {
            if m.piece.piece_type() != PieceType::King {
                // If it's not a king move, it must capture the rose
                assert_eq!(
                    (m.to.x, m.to.y),
                    (3, 7),
                    "Non-king move {:?} should capture the rose at (3,7)",
                    m
                );
            }
        }
    }

    #[test]
    fn test_distant_slider_block() {
        let mut game = create_test_game_from_icn("w (8;q|1;q) K-4,-2|R7,2|b26,-32|k100,100");
        game.special_rights.clear();

        assert!(game.is_in_check(), "White king should be in check");

        let mut moves = MoveList::new();
        game.get_pseudo_legal_moves_into(&mut moves);

        // Rook at (7, 2) should be able to move to (7, -13) to block
        let can_block = moves
            .iter()
            .any(|m| m.from.x == 7 && m.from.y == 2 && m.to.x == 7 && m.to.y == -13);
        assert!(
            can_block,
            "Rook should be able to block distant bishop check"
        );
    }

    #[test]
    fn test_is_repetition_no_repetition() {
        let game = create_test_game();
        assert!(!game.is_repetition(5), "No repetition initially");
    }

    #[test]
    fn test_is_repetition_twofold_within_search() {
        let mut game = create_test_game();
        game.repetition = 2; // Positive = twofold, distance = 2
        // Only draw if repetition < ply (both occurrences in search tree)
        assert!(!game.is_repetition(1), "ply=1 < repetition=2, not a draw");
        assert!(!game.is_repetition(2), "ply=2 == repetition=2, not a draw");
        assert!(game.is_repetition(3), "ply=3 > repetition=2, is a draw");
    }

    /// A king losing its castling right ends the repetition window even though no castle
    /// was possible, as on the site: the shuffle back home is a twofold, not a threefold.
    #[test]
    fn repetition_window_stops_at_a_lost_special_right() {
        let mut game = GameState::new();
        game.setup_position_from_icn("w 0/100 1 K5,1+|Q4,4|k5,8");
        for _ in 0..2 {
            game.make_move_coords(5, 1, 5, 2, None);
            game.make_move_coords(5, 8, 5, 7, None);
            game.make_move_coords(5, 2, 5, 1, None);
            game.make_move_coords(5, 7, 5, 8, None);
        }
        assert_eq!(
            game.repetition, 4,
            "only the return after the lost right repeats"
        );
    }

    /// The position right after a double push carries its en passant square, which the
    /// site tells apart even when no pawn can take it.
    #[test]
    fn repetition_window_skips_an_en_passant_position() {
        let mut game = GameState::new();
        game.setup_position_from_icn("w 0/100 1 K5,1|N2,1|P1,2+|k5,8|n2,8");
        game.make_move_coords(1, 2, 1, 4, None);
        for _ in 0..2 {
            game.make_move_coords(2, 8, 3, 6, None);
            game.make_move_coords(2, 1, 3, 3, None);
            game.make_move_coords(3, 6, 2, 8, None);
            game.make_move_coords(3, 3, 2, 1, None);
        }
        assert_eq!(game.repetition, 4, "the en passant position is not counted");
    }

    /// A rook on a Huygen's check line blocks 137 squares from it, past the primes under
    /// 128 the old scan tried, so the block was missing from the evasion list.
    #[test]
    fn rook_on_a_huygen_check_line_blocks_far_from_the_checker() {
        let mut game = GameState::new();
        game.setup_position_from_icn("w 0/100 1 K0,0|R0,1|P0,3|hu0,139|k50,50");
        assert!(game.is_in_check());
        let mut out = crate::moves::MoveList::new();
        game.get_evasion_moves_into(&mut out);
        assert!(
            out.iter()
                .any(|m| (m.from.x, m.from.y, m.to.x, m.to.y) == (0, 1, 0, 2))
        );
    }

    /// Several promotion ranks per side all promote, and each pawn heads for the next
    /// one ahead of it; only the base evaluator follows that.
    #[test]
    fn icn_parses_several_promotion_ranks() {
        let mut game = GameState::new();
        game.setup_position_from_icn("w 0/100 1 (8,17|1,-8) K5,1|k5,30|P3,16|p3,2");
        assert_eq!(game.game_rules.promotion_ranks.white, vec![8, 17]);
        assert_eq!(game.game_rules.promotion_ranks.black, vec![1, -8]);
        assert_eq!((game.white_promo_rank, game.black_promo_rank), (8, 1));
        assert!(game.multi_promo_ranks);
        assert_eq!(game.white_promo_rank_for(3), 8);
        assert_eq!(game.white_promo_rank_for(10), 17);
        assert_eq!(game.white_promo_rank_for(20), 8, "past every rank");
        assert_eq!(game.black_promo_rank_for(5), 1);
        assert_eq!(game.black_promo_rank_for(0), -8);
        assert_eq!(
            crate::evaluation::eval_kind::detect(&game),
            crate::evaluation::eval_kind::EvalKind::Generic
        );
        let moves = game.get_pseudo_legal_moves();
        let promotes = |m: &&Move| (m.from.y, m.to.y) == (16, 17) && m.promotion.is_some();
        assert!(moves.iter().any(|m| promotes(&m)));
    }

    /// A knightrider a billion hops from a far rook check still finds its block, by
    /// testing the pieces on its line rather than walking every hop.
    #[test]
    fn knightrider_blocks_a_far_check_without_walking_the_hops() {
        let mut game = GameState::new();
        game.setup_position_from_icn("w 0/100 1 K0,0|NR0,1000000000|r1000000000000,0|k5,5");
        let mut out = crate::moves::MoveList::new();
        game.get_evasion_moves_into(&mut out);
        assert!(
            out.iter()
                .any(|m| (m.from.x, m.from.y, m.to.x, m.to.y)
                    == (0, 1_000_000_000, 2_000_000_000, 0))
        );
    }

    /// A knightrider checking from 40 hops away is still blocked exactly: the rook's
    /// interposition on its path must be in the evasion list.
    #[test]
    fn far_knightrider_check_keeps_slider_blocks() {
        let mut game = GameState::new();
        game.setup_position_from_icn("w 0/100 1 K0,0|R10,-5|nr40,80|k50,50");
        let mut out = crate::moves::MoveList::new();
        game.get_evasion_moves_into(&mut out);
        assert!(
            out.iter()
                .any(|m| (m.from.x, m.from.y, m.to.x, m.to.y) == (10, -5, 10, 20)),
            "rook block on the knightrider's 10th hop is missing"
        );
    }

    /// The exact root list holds a knightrider's quiet check past its hop window, as the
    /// interior quiet stage does.
    #[test]
    fn root_list_has_far_knightrider_quiet_checks() {
        let mut game = GameState::new();
        game.setup_position_from_icn("w 0/100 1 NR0,0|K-20,-20|k14,25");
        let moves = game.get_pseudo_legal_moves();
        assert!(
            moves
                .iter()
                .any(|m| (m.from.x, m.from.y, m.to.x, m.to.y) == (0, 0, 12, 24))
        );
    }

    #[test]
    fn test_is_repetition_threefold() {
        let mut game = create_test_game();
        game.repetition = -3; // Negative = threefold
        // Threefold is always a draw (negative is always < positive ply)
        assert!(game.is_repetition(1), "Threefold should always draw");
        assert!(game.is_repetition(10), "Threefold should always draw");
    }

    #[test]
    fn test_upcoming_repetition_shuffle_return() {
        let mut game = create_test_game_from_icn("w (8;q|1;q) K5,1|R1,1|k5,8|r8,8");
        game.special_rights.clear();

        game.make_move_coords(1, 1, 1, 2, None); // Ra2
        game.make_move_coords(8, 8, 8, 7, None); // ...rh7
        assert!(!game.upcoming_repetition(10), "window too short");
        game.make_move_coords(1, 2, 1, 1, None); // Ra1

        // Black to move: rh7-h8 recreates the starting position.
        assert!(game.upcoming_repetition(10));
        // At/below root the target position must itself have repeated.
        assert!(!game.upcoming_repetition(1));
    }

    #[test]
    fn test_upcoming_repetition_at_root_needs_prior_occurrence() {
        let mut game = create_test_game_from_icn("w (8;q|1;q) K5,1|R1,1|k5,8|r8,8");
        game.special_rights.clear();

        game.make_move_coords(1, 1, 1, 2, None);
        game.make_move_coords(8, 8, 8, 7, None);
        game.make_move_coords(1, 2, 1, 1, None);
        game.make_move_coords(8, 7, 8, 8, None); // start position revisited
        game.make_move_coords(1, 1, 1, 2, None);
        game.make_move_coords(8, 8, 8, 7, None);
        game.make_move_coords(1, 2, 1, 1, None);

        // Black to move at the root: rh7-h8 reaches the start position,
        // which already occurred earlier on the same side to move.
        assert!(game.upcoming_repetition(1));
    }

    #[test]
    fn test_upcoming_repetition_blocked_return_path() {
        // Knight vacates (1,3), the rook slides through that square, the
        // knight returns: the position differs from 3 plies ago only by the
        // rook, but the rook's return path is now blocked.
        let mut game = create_test_game_from_icn("b (8;q|1;q) K20,1|R1,4|k20,8|n1,3");
        game.special_rights.clear();

        game.make_move_coords(1, 3, 3, 4, None); // n leaves the file
        game.make_move_coords(1, 4, 1, 1, None); // R slides through (1,3)
        game.make_move_coords(3, 4, 1, 3, None); // n returns

        assert!(!game.upcoming_repetition(10));
    }

    #[test]
    fn test_upcoming_repetition_clear_return_path() {
        // Same shape but the knight shuffle never touches the rook's file:
        // the rook can move back and repeat.
        let mut game = create_test_game_from_icn("b (8;q|1;q) K20,1|R1,4|k20,8|n5,3");
        game.special_rights.clear();

        game.make_move_coords(5, 3, 7, 4, None);
        game.make_move_coords(1, 4, 1, 1, None);
        game.make_move_coords(7, 4, 5, 3, None);

        assert!(game.upcoming_repetition(10));
    }

    #[test]
    fn test_null_move_resets_repetition() {
        let mut game = create_test_game();
        game.repetition = -3;
        game.make_null_move();
        assert!(
            !game.is_repetition(5),
            "a null move starts a new repetition window"
        );
    }

    #[test]
    fn test_null_move_flips_turn() {
        let mut game = create_test_game();
        game.turn = PlayerColor::White;
        game.make_null_move();
        assert_eq!(game.turn, PlayerColor::Black);
        game.unmake_null_move();
        assert_eq!(game.turn, PlayerColor::White);
    }

    #[test]
    fn test_null_move_clears_en_passant() {
        let mut game = create_test_game();
        game.en_passant = Some(EnPassantState {
            square: Coordinate::new(4, 3),
            pawn_square: Coordinate::new(4, 4),
            hashed: true,
        });
        game.make_null_move();
        assert!(game.en_passant.is_none(), "En passant should be cleared");
        game.unmake_null_move();
        // Note: en_passant is not restored by unmake_null_move (standard behavior)
    }

    #[test]
    fn test_null_move_increments_counter() {
        let mut game = create_test_game();
        assert_eq!(game.null_moves, 0);
        game.make_null_move();
        assert_eq!(game.null_moves, 1);
        game.make_null_move();
        assert_eq!(game.null_moves, 2);
        game.unmake_null_move();
        assert_eq!(game.null_moves, 1);
    }

    #[test]
    fn test_null_move_hash_restored() {
        let mut game = create_test_game();
        let original_hash = game.hash;
        game.make_null_move();
        assert_ne!(game.hash, original_hash, "Hash should change");
        game.unmake_null_move();
        assert_eq!(game.hash, original_hash, "Hash should be restored");
    }

    #[test]
    fn test_king_positions_tracked() {
        let game = create_test_game_from_icn("w (8;q|1;q) K3,3|k7,7");

        assert_eq!(
            game.white_royals.first().copied(),
            Some(Coordinate::new(3, 3))
        );
        assert_eq!(
            game.black_royals.first().copied(),
            Some(Coordinate::new(7, 7))
        );
    }

    #[test]
    fn test_royal_centaur_tracked_as_king() {
        let game = create_test_game_from_icn("w (8;q|1;q) RC4,4|rq6,6");

        assert_eq!(
            game.white_royals.first().copied(),
            Some(Coordinate::new(4, 4))
        );
        assert_eq!(
            game.black_royals.first().copied(),
            Some(Coordinate::new(6, 6))
        );
    }

    #[test]
    fn test_piece_counts_accurate() {
        let game = create_test_game_from_icn("w (8;q|1;q) K1,1|Q2,1|P3,1|P4,1|k1,8|r2,8");

        assert_eq!(game.white_piece_count, 4);
        assert_eq!(game.black_piece_count, 2);
        assert_eq!(game.white_pawn_count, 2);
        assert_eq!(game.black_pawn_count, 0);
    }

    #[test]
    fn test_non_pawn_material_tracked() {
        let mut game = create_test_game_from_icn("w (8;q|1;q) K1,1|k1,8");

        assert!(
            !game.has_non_pawn_material(PlayerColor::White),
            "Only king = no NPM"
        );

        game.setup_position_from_icn("w (8;q|1;q) K1,1|N2,1|k1,8");

        assert!(
            game.has_non_pawn_material(PlayerColor::White),
            "Knight = has NPM"
        );
    }

    #[test]
    fn test_hash_changes_on_move() {
        let mut game = GameState::new();
        game.setup_standard_chess();
        let initial_hash = game.hash;

        // Make a simple pawn move
        let moves = game.get_pseudo_legal_moves();
        if let Some(m) = moves.first() {
            let _undo = game.make_move(m);
            assert_ne!(game.hash, initial_hash, "Hash should change after move");
        }
    }

    #[test]
    fn test_hash_restored_on_unmake() {
        let mut game = GameState::new();
        game.setup_standard_chess();
        let initial_hash = game.hash;

        let moves = game.get_pseudo_legal_moves();
        if let Some(m) = moves.first() {
            let undo = game.make_move(m);
            game.undo_move(m, undo);
            assert_eq!(
                game.hash, initial_hash,
                "Hash should be restored after undo"
            );
        }
    }

    #[test]
    fn test_recompute_hash_matches_incremental() {
        let mut game = GameState::new();
        game.setup_standard_chess();

        // Make several moves
        for _ in 0..5 {
            let moves = game.get_pseudo_legal_moves();
            let legal_moves: Vec<_> = moves
                .iter()
                .filter(|m| {
                    let undo = game.make_move(m);
                    let illegal = game.is_move_illegal();
                    game.undo_move(m, undo);
                    !illegal
                })
                .collect();

            if let Some(m) = legal_moves.first() {
                let _undo = game.make_move(m);
            } else {
                break;
            }
        }

        let incremental_hash = game.hash;
        game.recompute_hash();
        assert_eq!(
            game.hash, incremental_hash,
            "Recomputed hash should match incremental"
        );
    }

    #[test]
    fn test_halfmove_clock_increments() {
        let mut game = create_test_game();
        game.setup_position_from_icn("w (8;q|1;q) K5,1|k5,8|N4,4");

        // Knight move (not pawn, not capture) should increment
        let m = Move {
            from: Coordinate::new(4, 4),
            to: Coordinate::new(5, 6),
            piece: Piece::new(PieceType::Knight, PlayerColor::White),
            promotion: None,
            partner_x: crate::moves::NO_PARTNER,
        };

        game.halfmove_clock = 10;
        let _undo = game.make_move(&m);
        assert_eq!(game.halfmove_clock, 11, "Should increment on quiet move");
    }

    #[test]
    fn test_halfmove_clock_resets_on_pawn() {
        let mut game = create_test_game();
        game.setup_position_from_icn("w (8;q|1;q) K5,1|k5,8|P4,2");

        let m = Move {
            from: Coordinate::new(4, 2),
            to: Coordinate::new(4, 3),
            piece: Piece::new(PieceType::Pawn, PlayerColor::White),
            promotion: None,
            partner_x: crate::moves::NO_PARTNER,
        };

        game.halfmove_clock = 50;
        let _undo = game.make_move(&m);
        assert_eq!(game.halfmove_clock, 0, "Should reset on pawn move");
    }

    #[test]
    fn test_halfmove_clock_resets_on_capture() {
        let mut game = create_test_game();
        game.setup_position_from_icn("w (8;q|1;q) K5,1|k5,8|N4,4|p5,6");

        let m = Move {
            from: Coordinate::new(4, 4),
            to: Coordinate::new(5, 6),
            piece: Piece::new(PieceType::Knight, PlayerColor::White),
            promotion: None,
            partner_x: crate::moves::NO_PARTNER,
        };

        game.halfmove_clock = 50;
        let _undo = game.make_move(&m);
        assert_eq!(game.halfmove_clock, 0, "Should reset on capture");
    }

    #[test]
    fn test_halfmove_clock_restored_on_unmake() {
        let mut game = create_test_game();
        game.setup_position_from_icn("w (8;q|1;q) K5,1|k5,8|N4,4");

        let m = Move {
            from: Coordinate::new(4, 4),
            to: Coordinate::new(5, 6),
            piece: Piece::new(PieceType::Knight, PlayerColor::White),
            promotion: None,
            partner_x: crate::moves::NO_PARTNER,
        };

        game.halfmove_clock = 42;
        let undo = game.make_move(&m);
        game.undo_move(&m, undo);
        assert_eq!(game.halfmove_clock, 42, "Should restore halfmove clock");
    }

    #[test]
    fn test_is_lone_king_endgame_both_have_pieces() {
        let game = create_test_game_from_icn("w (8;q|1;q) K1,1|Q2,1|k1,8|r2,8");

        assert!(!game.is_lone_king_endgame());
    }

    #[test]
    fn test_is_lone_king_endgame_white_lone_king() {
        let game = create_test_game_from_icn("w (8;q|1;q) K1,1|k1,8|r2,8");

        assert!(game.is_lone_king_endgame());
    }

    #[test]
    fn test_is_lone_king_endgame_black_lone_king() {
        let game = create_test_game_from_icn("w (8;q|1;q) K1,1|Q2,1|k1,8");

        assert!(game.is_lone_king_endgame());
    }

    #[test]
    fn test_is_in_check_basic() {
        let game = create_test_game_from_icn("w (8;q|1;q) K5,1|k5,8|r5,4");

        assert!(
            game.is_in_check(),
            "White king should be in check from rook"
        );
    }

    #[test]
    fn test_is_in_check_knight() {
        let game = create_test_game_from_icn("w (8;q|1;q) K5,1|k5,8|n4,3");

        assert!(
            game.is_in_check(),
            "White king should be in check from knight"
        );
    }

    #[test]
    fn test_is_in_check_no_check() {
        let game = create_test_game_from_icn("w (8;q|1;q) K5,1|k5,8|r3,4");

        assert!(!game.is_in_check(), "White king should not be in check");
    }

    #[test]
    fn test_setup_standard_chess() {
        with_bounds_lock(|| {
            reset_world_bounds();
            let mut game = GameState::new();
            game.setup_standard_chess();

            // Check piece counts
            assert_eq!(game.white_piece_count, 16);
            assert_eq!(game.black_piece_count, 16);

            // Check king positions
            assert_eq!(
                game.white_royals.first().copied(),
                Some(Coordinate::new(5, 1))
            );
            assert_eq!(
                game.black_royals.first().copied(),
                Some(Coordinate::new(5, 8))
            );

            assert_eq!(game.turn, PlayerColor::White);

            // Check promotion ranks set
            assert_eq!(game.white_promo_rank, 8);
            assert_eq!(game.black_promo_rank, 1);
        });
    }

    #[test]
    fn test_all_variants_setup() {
        let variants = [
            Variant::Classical,
            Variant::ConfinedClassical,
            Variant::ClassicalPlus,
            Variant::CoaIP,
            Variant::CoaIPHO,
            Variant::CoaIPRO,
            Variant::CoaIPNO,
            Variant::Palace,
            Variant::Pawndard,
            Variant::Core,
            Variant::Standarch,
            Variant::SpaceClassic,
            Variant::Space,
            Variant::Abundance,
            Variant::PawnHorde,
            Variant::Knightline,
            Variant::Obstocean,
            Variant::Chess,
        ];

        for &v in &variants {
            let mut game = GameState::new();
            game.setup_variant(v);
            assert!(
                game.white_piece_count > 0,
                "Variant {:?} should have white pieces",
                v
            );
            assert!(
                game.black_piece_count > 0,
                "Variant {:?} should have black pieces",
                v
            );
        }
    }

    #[test]
    fn test_standard_chess_has_moves() {
        let mut game = GameState::new();
        game.setup_standard_chess();

        let moves = game.get_pseudo_legal_moves();
        // In infinite chess, sliders can have many more moves than classical chess
        // Just verify we have some moves available
        assert!(!moves.is_empty(), "Should have legal moves at start");
    }

    #[test]
    fn test_make_undo_move_restores_state() {
        let mut game = create_test_game_from_icn("w (8;q|1;q) K5,1|k5,8|P4,2");

        let original_hash = game.hash;
        let original_piece_count = game.white_piece_count;

        // Create and make a move
        let mv = Move::new(
            Coordinate::new(4, 2),
            Coordinate::new(4, 3),
            Piece::new(PieceType::Pawn, PlayerColor::White),
        );

        let undo = game.make_move(&mv);
        assert!(
            game.board.get_piece(4, 3).is_some(),
            "Pawn should be at new position"
        );
        assert!(
            game.board.get_piece(4, 2).is_none(),
            "Original position should be empty"
        );

        game.undo_move(&mv, undo);
        assert!(
            game.board.get_piece(4, 2).is_some(),
            "Pawn should be restored"
        );
        assert!(
            game.board.get_piece(4, 3).is_none(),
            "New position should be empty after undo"
        );
        assert_eq!(game.hash, original_hash, "Hash should be restored");
        assert_eq!(
            game.white_piece_count, original_piece_count,
            "Piece count should match"
        );
    }

    #[test]
    fn test_has_special_right() {
        let mut game = GameState::new();
        game.board
            .set_piece(5, 1, Piece::new(PieceType::King, PlayerColor::White));
        game.special_rights.insert(Coordinate::new(5, 1));

        assert!(game.has_special_right(&Coordinate::new(5, 1)));
        assert!(!game.has_special_right(&Coordinate::new(1, 1)));
    }

    #[test]
    fn test_halfmove_clock_increment() {
        let mut game = create_test_game_from_icn("w (8;q|1;q) K5,1|k5,8|R4,4");

        let initial_clock = game.halfmove_clock;

        // Make a quiet rook move (non-pawn, non-capture)
        let mv = Move::new(
            Coordinate::new(4, 4),
            Coordinate::new(4, 5),
            Piece::new(PieceType::Rook, PlayerColor::White),
        );
        let _undo = game.make_move(&mv);

        assert_eq!(
            game.halfmove_clock,
            initial_clock + 1,
            "Halfmove clock should increment for quiet move"
        );
    }

    #[test]
    fn test_halfmove_clock_resets_on_pawn_move() {
        let mut game = create_test_game_from_icn("w (8;q|1;q) K5,1|k5,8|P4,2");
        game.halfmove_clock = 10; // Simulate some moves having been made

        let mv = Move::new(
            Coordinate::new(4, 2),
            Coordinate::new(4, 3),
            Piece::new(PieceType::Pawn, PlayerColor::White),
        );
        let _undo = game.make_move(&mv);

        assert_eq!(
            game.halfmove_clock, 0,
            "Halfmove clock should reset on pawn move"
        );
    }

    #[test]
    fn test_is_repetition_basic() {
        let game = create_test_game();

        // At ply 0, no repetition initially
        assert!(!game.is_repetition(0));
    }

    #[test]
    fn test_has_non_pawn_material() {
        let game = create_test_game_from_icn("w (8;q|1;q) K5,1|k5,8|R4,4");

        assert!(
            game.has_non_pawn_material(PlayerColor::White),
            "White should have non-pawn material"
        );
        assert!(
            !game.has_non_pawn_material(PlayerColor::Black),
            "Black should not have non-pawn material (only king)"
        );
    }

    // TESTS FOR UNTESTED HIGH-IMPACT FUNCTIONS

    #[test]
    fn test_recompute_piece_counts_empty_board() {
        let mut game = GameState::new();
        game.recompute_piece_counts();

        assert_eq!(game.white_piece_count, 0);
        assert_eq!(game.black_piece_count, 0);
    }

    #[test]
    fn test_recompute_piece_counts_standard_setup() {
        let mut game = GameState::new();
        game.setup_standard_chess();
        let original_white = game.white_piece_count;
        let original_black = game.black_piece_count;

        game.recompute_piece_counts();

        assert_eq!(game.white_piece_count, original_white);
        assert_eq!(game.black_piece_count, original_black);
    }

    #[test]
    fn test_recompute_piece_counts_tracks_royals() {
        let mut game = create_test_game_from_icn("w (8;q|1;q) K5,1|k5,8");
        game.recompute_piece_counts();

        assert!(game.white_royals.contains(&Coordinate::new(5, 1)));
        assert!(game.black_royals.contains(&Coordinate::new(5, 8)));
    }

    #[test]
    fn test_recompute_piece_counts_non_pawn_material() {
        let mut game = create_test_game_from_icn("w (8;q|1;q) K5,1|k5,8|R4,1");
        game.recompute_piece_counts();

        assert!(game.has_non_pawn_material(PlayerColor::White));
    }

    #[test]
    fn test_recompute_piece_counts_no_non_pawn_material() {
        let mut game = create_test_game_from_icn("w (8;q|1;q) K5,1|k5,8|P4,2");
        game.recompute_piece_counts();

        assert!(!game.has_non_pawn_material(PlayerColor::White));
    }

    #[test]
    fn test_exact_move_list_excludes_rose_pinned_moves() {
        // A rose pins along a spiral, so a pinned piece can sit off every queen ray and
        // pass the pin-map test. The exact list must still not offer its moves.
        let mut game = GameState::new();
        game.setup_position_from_icn("w (8;q|1;q) CH0,1|GU1,1|N2,1|N7,1|P0,2|P1,2|P3,2|P4,2|P5,2|P6,2|P7,2|P2,3|ro4,4|p1,5|p2,6|p3,6|p0,7|p4,7|p5,7|p6,7|p7,7|CH9,0|R10,0|GU8,1|P11,1|P10,2|P9,3|P8,4|p8,7|p9,7|p10,7|ro-1,9|gu8,8|ch9,8|r10,8|p11,8|Q-3,-18|RO9,-7|gu1,8|n2,8|b3,8|k5,8|b6,8|n5,9|P-2,1|R-1,1|P-1,2|ch-1,6|p-2,7|p-1,7|q1,21|r-6,-6|P-4,-6|P-1,-5|P-2,-4|RO-1,-4|P-3,-3|P0,-5|B5,-1|K6,-1");
        game.recompute_piece_counts();

        let mut moves = crate::moves::MoveList::new();
        game.get_pseudo_legal_moves_into(&mut moves);

        for m in moves.iter() {
            if m.from != Coordinate::new(7, 1) {
                continue;
            }
            let mut probe = game.clone();
            let undo = probe.make_move(m);
            let illegal = probe.is_move_illegal();
            probe.undo_move(m, undo);
            assert!(
                !illegal,
                "exact list offered an illegal rose-pinned knight move to ({},{})",
                m.to.x, m.to.y
            );
        }
    }

    #[test]
    fn test_is_legal_fast_defers_for_multiple_royals() {
        // With two royals, a move clear of the first royal's rays could still
        // expose the second, so is_legal_fast must defer to the full verifier.
        let mut multi = GameState::new();
        multi.setup_position_from_icn("w (8;q|1;q) K1,1|K3,3|R5,4|k8,8");
        multi.recompute_piece_counts();
        assert!(multi.white_royals.len() >= 2, "expected two white royals");

        let rook = Piece::new(PieceType::Rook, PlayerColor::White);
        let m = Move {
            from: Coordinate::new(5, 4),
            to: Coordinate::new(6, 4),
            piece: rook,
            promotion: None,
            partner_x: crate::moves::NO_PARTNER,
        };
        // (5,4) is off every ray from the first royal (1,1).
        assert!(
            !multi.is_legal_fast(&m, false),
            "multi-royal must defer to the full legality check"
        );

        // Control: a single royal with identical geometry stays on the fast path.
        let mut single = GameState::new();
        single.setup_position_from_icn("w (8;q|1;q) K1,1|R5,4|k8,8");
        single.recompute_piece_counts();
        assert!(single.is_legal_fast(&m, false));
    }

    #[test]
    fn test_get_piece_value_king() {
        let game = GameState::new();
        let king_value = game.get_piece_value(PieceType::King, PlayerColor::White);

        // King should have significant value
        assert!(king_value > 0);
    }

    #[test]
    fn test_get_piece_value_varies_by_piece_type() {
        let game = GameState::new();
        let pawn_value = game.get_piece_value(PieceType::Pawn, PlayerColor::White);
        let queen_value = game.get_piece_value(PieceType::Queen, PlayerColor::White);

        assert!(pawn_value > 0);
        assert!(queen_value > pawn_value);
    }

    #[test]
    fn test_has_pieces_true() {
        let game = create_test_game_from_icn("w (8;q|1;q) K5,1|k5,8");

        assert!(game.has_pieces(PlayerColor::White));
        assert!(game.has_pieces(PlayerColor::Black));
    }

    #[test]
    fn test_has_pieces_false() {
        let game = GameState::new();

        assert!(!game.has_pieces(PlayerColor::White));
        assert!(!game.has_pieces(PlayerColor::Black));
    }

    #[test]
    fn test_must_escape_check_basic() {
        let game = create_test_game_from_icn("w (8;q|1;q) K5,1|k5,8");

        // Just verify it doesn't panic
        let _ = game.must_escape_check();
    }

    #[test]
    fn test_king_capturable_default() {
        let game = GameState::new();

        // Verify it returns a boolean
        let _ = game.king_capturable(PlayerColor::White);
    }

    #[test]
    fn test_enemy_king_pos() {
        let mut game = create_test_game_from_icn("w (8;q|1;q) K5,1|k7,7");
        game.turn = PlayerColor::White;

        let enemy_pos = game.enemy_king_pos();
        assert_eq!(enemy_pos, Some(&Coordinate::new(7, 7)));
    }

    #[test]
    fn test_init_starting_piece_counts_standard() {
        let mut game = GameState::new();
        game.setup_standard_chess();
        game.init_starting_piece_counts();

        // Should have non-zero starting piece counts for non-king material
        assert!(game.starting_white_pieces > 0);
        assert!(game.starting_black_pieces > 0);
    }

    #[test]
    fn test_is_draw_king_vs_king() {
        let game = create_test_game_from_icn("w (8;q|1;q) K5,1|k5,8");

        assert!(crate::evaluation::insufficient_material::evaluate_insufficient_material(&game));
    }

    #[test]
    fn test_is_draw_with_non_pawn_material() {
        let game = create_test_game_from_icn("w (8;q|1;q) K5,1|k5,8|R4,1");

        // With rook material, not a draw
        let result =
            crate::evaluation::insufficient_material::evaluate_insufficient_material(&game);
        // Just verify it returns a boolean without panicking
        let _ = result;
    }

    #[test]
    fn test_is_draw_returns_boolean() {
        let game = create_test_game_from_icn("w (8;q|1;q) K5,1|k5,8");
        let is_draw =
            crate::evaluation::insufficient_material::evaluate_insufficient_material(&game);

        // Should return true for K vs K
        assert!(is_draw);
    }

    #[test]
    fn test_has_lost_by_royal_capture_default() {
        let game = create_test_game_from_icn("w (8;q|1;q) K5,1|k5,8");

        // Standard chess - not applicable
        assert!(!game.has_lost_by_royal_capture());
    }

    #[test]
    fn test_perft_depth_zero() {
        let mut game = GameState::new();
        let count = game.perft(0);

        // Depth 0 should return 1 (the position itself)
        assert_eq!(count, 1);
    }

    #[test]
    fn test_perft_standard_depth_one() {
        let mut game = GameState::new();
        game.setup_standard_chess();
        let count = game.perft(1);

        // Standard chess with full board setup - verify it returns a count
        // The actual count depends on the board setup
        assert!(count > 0);
    }

    #[test]
    fn test_compute_pins_structure() {
        let game = create_test_game_from_icn("w (8;q|1;q) K5,1|k5,8");
        let king_pos = Coordinate::new(5, 1);

        let pins = game.compute_pins(&king_pos, PlayerColor::White);

        // Empty position should have no pins
        assert_eq!(pins.len(), 0);
    }

    #[test]
    fn test_recompute_correction_hashes() {
        let mut game = create_test_game_from_icn("w (8;q|1;q) K5,1|k5,8|P4,2");

        // Pawn hash should be recomputed - just verify no panic
        game.recompute_correction_hashes();
    }

    #[test]
    fn test_make_move_coords_simple() {
        let mut game = create_test_game_from_icn("w (8;q|1;q) K5,1|k5,8|R4,4");

        // make_move_coords takes raw i64 coordinates
        game.make_move_coords(4, 4, 4, 5, None);

        // Verify move was made (rook moved from 4,4 to 4,5)
        assert!(game.board.get_piece(4, 5).is_some());
    }

    #[test]
    fn test_is_move_illegal_after_setup() {
        let game = GameState::new();

        // After empty setup, no moves should be illegal because there are no pieces
        assert!(!game.is_move_illegal());
    }
}
