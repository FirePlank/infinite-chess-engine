//! Exports Stage-A eval-net training records by replaying the texel corpus
//! (`data_gen` JSONL) and the SPRT game archives (`games/sprt/*.json`), then
//! recomputing the CURRENT static eval and feature vector at every kept
//! position. Recorded evals are only ever targets, never inputs, so a corpus
//! played by any older engine version still trains today's residual.
//!
//! World bounds are process-global, so games are grouped by variant and each
//! group runs as its own parallel pass.

use apeiron::Variant;
use apeiron::board::PlayerColor;
use apeiron::eval_net::variant_features::{VariantFeatures, VariantLayout};
use apeiron::eval_net::{FeatureCollector, NUM_FEATURES, feature_vector, schema_hash};
use apeiron::evaluation::{base, eval_kind::EvalKind, insufficient_material};
use apeiron::game::GameState;
use clap::Parser;
use rayon::prelude::*;
use serde::Deserialize;
use std::collections::{HashMap, HashSet};
use std::fs::File;
use std::io::{BufRead, BufReader, BufWriter, Seek, SeekFrom, Write};
use std::path::PathBuf;
use std::sync::Mutex;
use std::sync::atomic::{AtomicU64, Ordering};
use std::time::Instant;

const MAGIC: &[u8; 8] = b"AEVDAT01";
const VERSION: u32 = 1;
/// The exported layout's (input count, schema hash): the generic vector, or a
/// specialized evaluator's own layout under `--eval-kind`.
static LAYOUT: std::sync::OnceLock<(usize, u64)> = std::sync::OnceLock::new();
static GENERIC: std::sync::OnceLock<bool> = std::sync::OnceLock::new();

/// Feature vector + static/teacher cp + flags + game id + ply.
fn record_size() -> usize {
    LAYOUT.get().unwrap().0 * 2 + 18
}

/// A specialized evaluator's layout, or None for the generic evaluator.
fn variant_layout(kind: EvalKind) -> Option<&'static VariantLayout> {
    use apeiron::evaluation::variants;
    match kind {
        EvalKind::Chess => Some(&variants::chess::NET_LAYOUT),
        EvalKind::Obstocean => Some(&variants::obstocean::NET_LAYOUT),
        EvalKind::PawnHorde => Some(&variants::pawn_horde::NET_LAYOUT),
        EvalKind::Generic => None,
    }
}
const HEADER_SIZE: u64 = 36;
const MATE_FLOOR: i32 = apeiron::search::MATE_SCORE;

/// Games set up sequentially per parallel replay pass; bounds peak memory.
const SETUP_CHUNK: usize = 512;
static UNPARSED_MOVES: AtomicU64 = AtomicU64::new(0);
/// `--hash-counts`: each hash-sidecar row also carries the position's piece counts.
static HASH_COUNTS: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);
static MIRRORED: AtomicU64 = AtomicU64::new(0);
static MIRROR_REJECTED: AtomicU64 = AtomicU64::new(0);
static KEEP_KEYS: std::sync::OnceLock<HashSet<u64>> = std::sync::OnceLock::new();
static KEEP_HASHES: std::sync::OnceLock<HashSet<u64>> = std::sync::OnceLock::new();
static HASH_OUT: std::sync::OnceLock<Mutex<BufWriter<File>>> = std::sync::OnceLock::new();
static REL: std::sync::OnceLock<RelSink> = std::sync::OnceLock::new();
/// `--nnue-out`: fixed records (`.rec`) and their sparse features (`.sp`), written together.
type NnueSink = Mutex<(BufWriter<File>, BufWriter<File>, u64)>;
static NO_LABEL: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);
static NN: std::sync::OnceLock<NnueSink> = std::sync::OnceLock::new();

/// One `--nnue-out` record: the Stage-A inputs (side to move first), the engine's pre-blend
/// static eval, teacher and result for the side to move, then both views' sparse features.
#[allow(clippy::too_many_arguments)]
fn write_nnue(
    pos: &GameState,
    fc: &FeatureCollector,
    stm_score: i32,
    teacher_white: i32,
    wdl_white: f32,
    vid: u8,
    source: u8,
    game_id: u32,
    ply: usize,
) {
    use apeiron::eval_net::nnue;
    let Some(sink) = NN.get() else {
        return;
    };
    let black = pos.turn == PlayerColor::Black;
    let sign = if black { -1 } else { 1 };
    let mut sp: Vec<u16> = Vec::with_capacity(64);
    let mut n = [0u16; 2];
    for (v, view) in [pos.turn, pos.turn.opponent()].into_iter().enumerate() {
        if !nnue::for_each_feature(pos, fc, view, |f| {
            sp.push(f as u16);
            n[v] += 1;
        }) {
            return;
        }
    }
    let x = apeiron::eval_net::net_inputs(pos, fc, nnue::DENSE, true);
    let engine = stm_score + sign * apeiron::eval_net::residual_white(pos, fc);
    let wdl = if black { 1.0 - wdl_white } else { wdl_white };
    let mut rec = Vec::with_capacity(nnue::DENSE * 2 + 20);
    for f in x {
        rec.extend_from_slice(&f.to_le_bytes());
    }
    rec.extend_from_slice(&(engine.clamp(-20000, 20000) as i16).to_le_bytes());
    rec.extend_from_slice(&((sign * teacher_white).clamp(-20000, 20000) as i16).to_le_bytes());
    rec.push(if wdl > 0.75 {
        2
    } else if wdl > 0.25 {
        1
    } else {
        0
    });
    rec.push(vid);
    rec.push(source);
    rec.push(0);
    rec.extend_from_slice(&n[0].to_le_bytes());
    rec.extend_from_slice(&n[1].to_le_bytes());
    rec.extend_from_slice(&game_id.to_le_bytes());
    rec.extend_from_slice(&(ply.min(65535) as u16).to_le_bytes());
    // The embedded NNUE's own output, so the trainer can check its integer parity.
    let nn = nnue::NNUE.as_ref().and_then(|n| n.evaluate(pos, fc)).unwrap_or(0);
    rec.extend_from_slice(&(nn.clamp(-32767, 32767) as i16).to_le_bytes());
    let spb: Vec<u8> = sp.iter().flat_map(|f| f.to_le_bytes()).collect();
    let mut g = sink.lock().unwrap();
    g.0.write_all(&rec).unwrap();
    g.1.write_all(&spb).unwrap();
    g.2 += 1;
}

/// `--pieces`: 20-byte position records (`.ph`) and 8 bytes per piece (`.pp`), y up for the mover.
static PC: std::sync::OnceLock<NnueSink> = std::sync::OnceLock::new();

#[allow(clippy::too_many_arguments)]
fn write_pieces(
    pos: &GameState,
    fc: &FeatureCollector,
    stm_score: i32,
    teacher_white: i32,
    wdl_white: f32,
    vid: u8,
    game_id: u32,
    ply: usize,
) {
    let Some(sink) = PC.get() else {
        return;
    };
    let black = pos.turn == PlayerColor::Black;
    let sign = if black { -1 } else { 1 };
    let c16 = |v: i32| (v.clamp(-20000, 20000) as i16).to_le_bytes();
    let king = pos
        .board
        .iter()
        .find(|(_, _, p)| p.color() == pos.turn && p.piece_type().is_royal())
        .map_or((4, 4), |(x, y, _)| (x, y));
    let mut pieces = Vec::with_capacity(512);
    let mut n = 0u8;
    for (x, y, p) in pos.board.iter() {
        if n == 255 {
            break;
        }
        n += 1;
        let who = if p.color() == PlayerColor::Neutral {
            0
        } else if p.color() == pos.turn {
            32
        } else {
            64
        };
        pieces.push(p.piece_type() as u8 | who);
        pieces.push(pos.special_rights.contains(&apeiron::board::Coordinate::new(x, y)) as u8);
        let promo = if p.color() == PlayerColor::White {
            pos.white_promo_rank_for(y) - y
        } else {
            y - pos.black_promo_rank_for(y)
        };
        for v in [x - king.0, sign as i64 * (y - king.1), promo] {
            pieces.extend_from_slice(&(v.clamp(-30000, 30000) as i16).to_le_bytes());
        }
    }
    let wdl = if black { 1.0 - wdl_white } else { wdl_white };
    let mut rec = Vec::with_capacity(20);
    rec.extend_from_slice(&game_id.to_le_bytes());
    rec.extend_from_slice(&(ply.min(65535) as u16).to_le_bytes());
    rec.extend_from_slice(&[vid, (wdl * 2.0).round() as u8]);
    rec.extend_from_slice(&c16(sign * teacher_white));
    rec.extend_from_slice(&c16(apeiron::evaluation::evaluate(pos)));
    rec.extend_from_slice(&c16(
        stm_score + sign * apeiron::eval_net::residual_white(pos, fc),
    ));
    rec.extend_from_slice(&c16(apeiron::eval_net::nnue::NNUE
        .as_ref()
        .and_then(|n| n.evaluate(pos, fc))
        .unwrap_or(0)));
    rec.extend_from_slice(&[n, pos.halfmove_clock.min(255) as u8, 0, 0]);
    let mut g = sink.lock().unwrap();
    g.0.write_all(&rec).unwrap();
    g.1.write_all(&pieces).unwrap();
    g.2 += 1;
}

/// The `--rel-out` output, filled from the same replay as the main one.
struct RelSink {
    writer: Mutex<BufWriter<File>>,
    stats: Stats,
    keep_hashes: Option<HashSet<u64>>,
    hash_out: Option<Mutex<BufWriter<File>>>,
    /// Subtracted from the shared game id, so this output numbers its games exactly
    /// as a run over the SPRT archives alone would (ids pick the validation split).
    id_shift: std::sync::atomic::AtomicU32,
}

/// One output's filters and counters, as `consider` applies them.
struct Cfg<'a> {
    min_ply: usize,
    sample: f64,
    from: f64,
    nnue_only: bool,
    max_abs_cp: i32,
    quiet_tolerance: i32,
    perturb: usize,
    leaves: usize,
    leaf_nodes: u64,
    screen: u64,
    screen_min: f64,
    relabel_depth: usize,
    relabel_ms: u64,
    key_columns: usize,
    keep_keys: Option<&'a HashSet<u64>>,
    keep_hashes: Option<&'a HashSet<u64>>,
    stats: &'a Stats,
    /// Only positions this evaluator scores: it can change mid-game (a horde whose
    /// pawns promoted is scored by the base evaluator).
    kind: EvalKind,
}

#[derive(Default)]
struct Acc {
    kept: u64,
    corr: [f64; 5],
}

/// FNV-style fold over the leading feature columns and the static eval; must
/// match `keys()` in `evalnet/join_labels.py`.
fn record_key(x: &[i16], n: usize, static_white: i16) -> u64 {
    let prime = 0x0000_0100_0000_01B3u64;
    let mut h = 0xCBF2_9CE4_8422_2325u64;
    for &v in &x[..n] {
        h = (h ^ v as u16 as u64).wrapping_mul(prime);
    }
    (h ^ static_white as u16 as u64).wrapping_mul(prime)
}
static EXCLUDED: std::sync::OnceLock<Vec<String>> = std::sync::OnceLock::new();
const SOURCE_TEXEL: u8 = 0;
const SOURCE_SPRT: u8 = 1;
/// Internal only: relabelling always rewrites the stored source to fixed-depth.
const SOURCE_HUMAN: u8 = 2;

const ALL_VARIANTS: &[Variant] = &[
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
    Variant::ScatteredLeapers,
    Variant::DoubleKingClassical,
    Variant::DoubleKingChess,
    Variant::TripleKingMaze,
    Variant::AllPiecesClassical,
];

#[derive(Parser, Debug)]
#[command(about = "Export Stage-A eval-net training records from game corpora")]
struct Cli {
    /// data_gen JSONL corpora (repeatable).
    #[arg(long)]
    texel: Vec<PathBuf>,
    /// Human games JSON (infinitechess.org export: array of {variant, result,
    /// termination, icn}). Carries no evals, so pair it with --relabel-depth.
    #[arg(long)]
    human: Option<PathBuf>,
    /// Comma-separated variants to drop from every source.
    #[arg(long, default_value = "Abundance")]
    exclude_variants: String,
    /// Fraction of eligible human-game positions to keep.
    #[arg(long, default_value_t = 0.05)]
    human_sample: f64,
    /// Directory of SPRT games*.json archives.
    #[arg(long)]
    sprt_dir: Option<PathBuf>,
    /// Only SPRT files whose name contains this substring.
    #[arg(long)]
    sprt_filter: Option<String>,
    /// Only SPRT files `games_<n>_*` with test number n at least this (0 = all).
    #[arg(long, default_value_t = 0)]
    sprt_min_test: u32,
    /// Only SPRT test files whose `summary_*` twin reports |Elo| below this: drops broken or
    /// lopsided candidates, and files with no summary (0 = no filter).
    #[arg(long, default_value_t = 0.0)]
    sprt_max_abs_elo: f64,
    /// Also write NNUE training records (`<path>.rec` + `<path>.sp`) for generic positions.
    #[arg(long)]
    nnue_out: Option<PathBuf>,
    /// Write PREFIX.ph and PREFIX.pp: every kept position as a list of pieces.
    #[arg(long)]
    pieces: Option<PathBuf>,
    /// Stop after this many SPRT files (0 = all).
    #[arg(long, default_value_t = 0)]
    sprt_max_files: usize,
    /// Fraction of eligible SPRT positions to keep (decorrelates plies).
    #[arg(long, default_value_t = 0.35)]
    sprt_sample: f64,
    /// Start of the sampled share, in [0, 1): 0.25 with a sample of 0.25 keeps the positions
    /// that an earlier export of the same directory at 0.25 left out.
    #[arg(long, default_value_t = 0.0)]
    sprt_from: f64,
    /// Write only the `--nnue-out` records; `--out` keeps just its header.
    #[arg(long)]
    nnue_only: bool,
    /// Fraction of eligible texel positions to keep.
    #[arg(long, default_value_t = 1.0)]
    texel_sample: f64,
    /// Sign multiplier turning a recorded [%eval] into White-ahead cp. The
    /// archives store Black-ahead values, hence -1; the run prints the
    /// teacher/static correlation so a wrong sign is obvious.
    #[arg(long, default_value_t = -1)]
    sprt_eval_sign: i32,
    /// Skip positions before this ply.
    #[arg(long, default_value_t = 12)]
    min_ply: usize,
    /// Skip positions whose recorded teacher differs from the recomputed
    /// static eval by more than this (cp); crude tactical-noise filter.
    #[arg(long, default_value_t = 400)]
    quiet_tolerance: i32,
    /// Skip positions with |teacher| above this (cp).
    #[arg(long, default_value_t = 2000)]
    max_abs_cp: i32,
    #[arg(long, default_value = "evalnet/eval_net_data.bin")]
    out: PathBuf,
    /// Re-label every kept position with a fixed-depth search of the CURRENT engine
    /// instead of the recorded eval (0 = keep recorded). Records are then tagged as
    /// fixed-depth (source 0).
    #[arg(long, default_value_t = 0)]
    relabel_depth: usize,
    /// Play 1..=N random legal moves off each sampled game position before labelling
    /// (needs --relabel-depth, since recorded evals no longer apply).
    #[arg(long, default_value_t = 0)]
    perturb: usize,
    /// Export positions quiescence evaluated in a search from each sampled game position
    /// instead of the position itself, this many per search, each labelled by its own search
    /// (needs --relabel-depth; --nodes bounds every search).
    #[arg(long, default_value_t = 0)]
    leaves: usize,
    #[arg(long, default_value_t = 0)]
    nodes: u64,
    /// With --leaves: nodes of each leaf's label search (0 = --nodes).
    #[arg(long, default_value_t = 0)]
    leaf_nodes: u64,
    /// With --leaves: first search each leaf this many nodes and label only those whose score
    /// moves at least --screen-min in win probability from the static evaluation.
    #[arg(long, default_value_t = 0)]
    screen: u64,
    #[arg(long, default_value_t = 0.05)]
    screen_min: f64,
    /// With --leaves: skip the label search (teacher 0), to rebuild the leaves of an earlier run.
    #[arg(long)]
    no_label: bool,
    /// Continue an interrupted export: reopen `--out`, restore the record count and
    /// game-id counter from `<out>.progress`, and skip archive files already done.
    #[arg(long, default_value_t = false)]
    resume: bool,
    /// Also write every kept position colour-mirrored (colours swapped, board
    /// reflected between the promotion ranks, labels negated) so the net learns
    /// White and Black symmetrically.
    #[arg(long, default_value_t = false)]
    mirror: bool,
    /// Keep only positions whose key (see `record_key`) is in this file of LE u64s;
    /// used to re-export an earlier sample in a newer layout.
    #[arg(long)]
    keep_keys: Option<PathBuf>,
    /// Write each record's Zobrist hash (LE u64, record order) to this sidecar, so
    /// labels can be carried across an eval change that alters every feature key.
    #[arg(long)]
    hash_out: Option<PathBuf>,
    /// Append the position's piece counts (u8 per [White, Black] x piece type, 2 x 32
    /// bytes) to every hash-sidecar row, for fitting material values offline.
    #[arg(long)]
    hash_counts: bool,
    /// Keep only positions whose Zobrist hash is in this file of LE u64s.
    #[arg(long)]
    keep_hashes: Option<PathBuf>,
    /// Also write the fine-tune positions from the same replay: SPRT archive games only,
    /// with the --rel-* filters below, numbered and deduplicated as their own run.
    #[arg(long)]
    rel_out: Option<PathBuf>,
    #[arg(long, default_value_t = 1.0)]
    rel_sprt_sample: f64,
    #[arg(long, default_value_t = 12)]
    rel_min_ply: usize,
    #[arg(long, default_value_t = 100000)]
    rel_quiet_tolerance: i32,
    #[arg(long)]
    rel_keep_hashes: Option<PathBuf>,
    #[arg(long)]
    rel_hash_out: Option<PathBuf>,
    /// Override a tunable eval parameter for this export (`name=value`, repeatable), so
    /// an offline screen can try parameter variants without a rebuild. Needs a build
    /// with `--features data_gen,eval_tuning`.
    #[arg(long = "param")]
    params: Vec<String>,
    /// Which evaluator's positions to export: generic, chess, obstocean or pawn_horde.
    /// A specialized evaluator's score is the static eval and its own layout the inputs.
    #[arg(long, default_value = "generic")]
    eval_kind: String,
    /// With `--eval-kind`, write the generic feature vector instead of the evaluator's
    /// own layout, to measure which generic inputs that evaluator's net would use.
    #[arg(long)]
    generic_features: bool,
    /// Leading feature columns the key covers (the older layout's width).
    #[arg(long, default_value_t = apeiron::eval_net::features::NUM_FEATURES)]
    key_columns: usize,
    /// Hard time cap per re-label search in ms.
    #[arg(long, default_value_t = 3000)]
    relabel_ms: u64,
    #[arg(long, default_value_t = 8)]
    tt_mb: usize,
    #[arg(long, default_value_t = 0)]
    threads: usize,
}

// ---------------------------------------------------------------------------
// corpus records
// ---------------------------------------------------------------------------

#[derive(Deserialize)]
struct TexelPosition {
    ply: usize,
    score: i32,
    #[serde(default)]
    hmc: u32,
    #[serde(default)]
    cap: bool,
    #[serde(default)]
    promo: bool,
    #[serde(default)]
    chk: bool,
    #[serde(default)]
    quiet: bool,
}

#[derive(Deserialize)]
struct TexelGame {
    variant: String,
    wdl: f32,
    start_icn: String,
    moves: Vec<String>,
    positions: Vec<TexelPosition>,
}

/// One replayable game with a White-ahead teacher score per ply (None where
/// the engine reported a mate or nothing).
struct Game {
    variant: String,
    /// White's result: 1.0, 0.5, 0.0.
    wdl: f32,
    start_icn: String,
    moves: Vec<String>,
    teacher: Vec<Option<i32>>,
    /// Plies excluded up front (texel's non-quiet flag, captures, checks).
    skip: Vec<bool>,
    source: u8,
}

fn canon(name: &str) -> String {
    name.to_lowercase()
        .chars()
        .filter(|c| c.is_alphanumeric())
        .collect()
}

fn variant_id(name: &str) -> u8 {
    let want = canon(name);
    ALL_VARIANTS
        .iter()
        .position(|v| canon(v.to_str()) == want)
        .map_or(255, |i| i as u8)
}

fn parse_move(mv: &str) -> Option<(i64, i64, i64, i64, Option<String>)> {
    let (coords, promo) = match mv.split_once('=') {
        Some((c, p)) => (c, Some(p.to_lowercase())),
        None => (mv, None),
    };
    let (from, to) = coords.split_once('>')?;
    let mut fp = from.split(',');
    let mut tp = to.split(',');
    let fx = fp.next()?.trim().parse().ok()?;
    let fy = fp.next()?.trim().parse().ok()?;
    let tx = tp.next()?.trim().parse().ok()?;
    let ty = tp.next()?.trim().parse().ok()?;
    Some((fx, fy, tx, ty, promo))
}

#[derive(Deserialize)]
struct HumanGame {
    variant: String,
    result: String,
    #[serde(default)]
    termination: String,
    icn: String,
}

/// Human games start from the variant's standard position; the ICN only carries
/// headers, the side/clock prefix and the move list.
fn human_to_game(h: HumanGame) -> Option<Game> {
    let term = h.termination.to_lowercase();
    if term.contains("disconnect") || term.contains("abort") || term.contains("abandon") {
        return None;
    }
    let wdl = match h.result.as_str() {
        "1-0" => 1.0,
        "0-1" => 0.0,
        "1/2-1/2" => 0.5,
        _ => return None,
    };
    let variant = ALL_VARIANTS
        .iter()
        .find(|v| canon(v.to_str()) == canon(&h.variant))?;
    let blob = h.icn.split_whitespace().find(|t| t.contains('>'))?;
    let moves: Vec<String> = blob.split('|').map(|m| m.trim().to_string()).collect();
    if moves.len() < 20 {
        return None;
    }
    let n = moves.len();
    Some(Game {
        variant: variant.to_str().to_string(),
        wdl,
        start_icn: format!(
            "[Variant \"{}\"] {}",
            variant.to_str(),
            variant.starting_icn()
        ),
        moves,
        // Placeholder teacher: only --relabel-depth gives these positions a label.
        teacher: vec![Some(0); n],
        skip: vec![false; n],
        source: SOURCE_HUMAN,
    })
}

fn texel_to_game(t: TexelGame) -> Game {
    let n = t.moves.len();
    let mut teacher = vec![None; n];
    let mut skip = vec![true; n];
    for p in &t.positions {
        if p.ply < n && p.score.abs() < MATE_FLOOR {
            teacher[p.ply] = Some(p.score);
            skip[p.ply] = !p.quiet || p.cap || p.promo || p.chk || p.hmc >= 40;
        }
    }
    Game {
        variant: t.variant,
        wdl: t.wdl,
        start_icn: t.start_icn,
        moves: t.moves,
        teacher,
        skip,
        source: SOURCE_TEXEL,
    }
}

/// Parses one SPRT archive entry: `[Tag "v"]... <position ICN> <move blob>`.
/// The `{[%clk ..] [%eval ..]}` comments contain spaces, so the body is found
/// by walking the leading tags and then splitting at the first `>` token.
fn parse_sprt_game(s: &str, eval_sign: i32) -> Option<Game> {
    let mut rest = s.trim_start();
    let mut tags: HashMap<String, String> = HashMap::new();
    while let Some(after) = rest.strip_prefix('[') {
        let key_end = after.find(' ')?;
        let key = &after[..key_end];
        let q1 = after.find('"')?;
        let q2 = q1 + 1 + after[q1 + 1..].find('"')?;
        let close = q2 + 1 + after[q2 + 1..].find(']')?;
        tags.insert(key.to_string(), after[q1 + 1..q2].to_string());
        rest = after[close + 1..].trim_start();
    }
    let variant = tags.get("Variant")?.clone();
    let wdl = match tags.get("Result")?.as_str() {
        "1-0" => 1.0,
        "0-1" => 0.0,
        "1/2-1/2" => 0.5,
        _ => return None,
    };
    if let Some(term) = tags.get("Termination") {
        let t = term.to_lowercase();
        if t.contains("time") || t.contains("illegal") || t.contains("failure") {
            return None;
        }
    }

    // Position tokens never contain '>'; the first one that does starts the moves.
    let body_start = rest
        .split_whitespace()
        .find(|tok| tok.contains('>'))
        .map(|tok| tok.as_ptr() as usize - rest.as_ptr() as usize);
    let (position, blob) = match body_start {
        Some(off) => (rest[..off].trim(), rest[off..].trim()),
        None => return None,
    };
    let start_icn = format!("[Variant \"{variant}\"] {position}");

    let mut moves = Vec::new();
    let mut teacher = Vec::new();
    for entry in blob.split('|') {
        let entry = entry.trim();
        if entry.is_empty() {
            continue;
        }
        let (mv, comment) = match entry.split_once('{') {
            Some((m, c)) => (m.trim(), c.trim_end_matches('}')),
            None => (entry, ""),
        };
        let mut t = None;
        if let Some(pos) = comment.find("[%eval ") {
            let after = &comment[pos + 7..];
            if let Some(end) = after.find(']')
                && let Ok(v) = after[..end].trim().parse::<f64>()
            {
                t = Some(((v * 100.0).round() as i32) * eval_sign);
            }
        }
        moves.push(mv.to_string());
        teacher.push(t);
    }
    if moves.is_empty() {
        return None;
    }
    let n = moves.len();
    Some(Game {
        variant,
        wdl,
        start_icn,
        moves,
        teacher,
        skip: vec![false; n],
        source: SOURCE_SPRT,
    })
}

// ---------------------------------------------------------------------------
// replay + record building
// ---------------------------------------------------------------------------

struct Stats {
    kept: AtomicU64,
    games: AtomicU64,
    dup: AtomicU64,
    /// Sums for the teacher/static correlation, one per source.
    corr: Mutex<[[f64; 5]; 2]>,
    per_variant: Mutex<HashMap<String, u64>>,
}

fn splitmix(mut z: u64) -> u64 {
    z = z.wrapping_add(0x9E37_79B9_7F4A_7C15);
    z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
    z ^ (z >> 31)
}

/// Plays `steps` uniformly random legal moves from `g`; None if a side runs out.
fn perturb(g: &GameState, steps: usize, seed: u64) -> Option<GameState> {
    let mut pos = g.clone();
    let mut rng = seed;
    for _ in 0..steps {
        let mut list = apeiron::moves::MoveList::new();
        pos.get_pseudo_legal_moves_into(&mut list);
        let n = list.len();
        if n == 0 {
            return None;
        }
        rng = splitmix(rng);
        let start = (rng % n as u64) as usize;
        let mut played = false;
        for k in 0..n {
            let m = list[(start + k) % n];
            let undo = pos.make_move(&m);
            if pos.is_move_illegal() {
                pos.undo_move(&m, undo);
            } else {
                played = true;
                break;
            }
        }
        if !played {
            return None;
        }
    }
    Some(pos)
}

/// Deterministic per-(game, ply) sample in [0, 1).
fn unit_interval(seed: u64) -> f64 {
    (splitmix(seed) >> 11) as f64 / (1u64 << 53) as f64
}

#[cfg(feature = "eval_tuning")]
fn apply_param_overrides(overrides: &[String]) {
    if overrides.is_empty() {
        return;
    }
    let mut v: serde_json::Value =
        serde_json::from_str(&apeiron::evaluation::params::get_eval_params_as_json()).unwrap();
    for kv in overrides {
        let (k, val) = kv.split_once('=').expect("--param takes name=value");
        assert!(v.get(k).is_some(), "unknown eval parameter {k}");
        v[k] = serde_json::json!(
            val.parse::<i64>()
                .expect("--param value must be an integer")
        );
        eprintln!("param {k} = {val}");
    }
    assert!(apeiron::evaluation::params::set_eval_params_from_json(
        &v.to_string()
    ));
}

#[cfg(not(feature = "eval_tuning"))]
fn apply_param_overrides(overrides: &[String]) {
    assert!(
        overrides.is_empty(),
        "--param needs a build with --features eval_tuning"
    );
}

fn target_kind(name: &str) -> EvalKind {
    match name {
        "chess" => EvalKind::Chess,
        "obstocean" => EvalKind::Obstocean,
        "pawn_horde" => EvalKind::PawnHorde,
        _ => EvalKind::Generic,
    }
}

/// Offers the position before `ply`'s move to one output, applying that output's filters
/// exactly as a run of its own would.
#[allow(clippy::too_many_arguments)]
fn consider(
    c: &Cfg,
    seen: &[Mutex<HashSet<u64>>],
    out: &mut Vec<u8>,
    hashes: &mut Vec<u8>,
    acc: &mut Acc,
    game: &Game,
    g: &GameState,
    mirror: Option<&(GameState, i64)>,
    ply: usize,
    (tx, ty): (i64, i64),
    promo: &Option<String>,
    game_id: u32,
    vid: u8,
) {
    let eligible = ply >= c.min_ply
        && !game.skip[ply]
        && game.teacher[ply].is_some_and(|t| t.abs() < c.max_abs_cp)
        && g.halfmove_clock < 40
        && (g.white_piece_count + g.black_piece_count) >= 4
        // The played move must be quiet: no capture, no promotion.
        && promo.is_none()
        && g.board.get_piece(tx, ty).is_none()
        && (c.sample >= 1.0
            || (c.from..c.from + c.sample)
                .contains(&unit_interval(((game_id as u64) << 20) | ply as u64)));
    if eligible && !g.is_in_check() && !insufficient_material::evaluate_insufficient_material(g) {
        // A position --keep-hashes would drop later costs only its replay here, not a
        // clone and an eval.
        if c.perturb == 0 && c.keep_hashes.is_some_and(|k| !k.contains(&g.hash)) {
            c.stats.dup.fetch_add(1, Ordering::Relaxed);
            return;
        }
        // With --perturb, step off the game line by a few random legal moves, so the
        // net also trains on the unbalanced positions the search evaluates.
        let pos = if c.perturb > 0 {
            let steps = 1
                + (splitmix(((game_id as u64) << 24) ^ ply as u64 ^ 0xA5A5) % c.perturb as u64)
                    as usize;
            match perturb(g, steps, ((game_id as u64) << 20) | ply as u64) {
                Some(p) => p,
                None => {
                    return;
                }
            }
        } else {
            g.clone()
        };
        if c.perturb > 0
            && (pos.is_in_check() || insufficient_material::evaluate_insufficient_material(&pos))
        {
            return;
        }
        if c.leaves > 0 {
            for pos in leaves_of(&pos, c, ((game_id as u64) << 20) | ply as u64) {
                emit(c, seen, out, hashes, acc, game, pos, mirror, ply, game_id, vid);
            }
        } else {
            emit(c, seen, out, hashes, acc, game, pos, mirror, ply, game_id, vid);
        }
    }
}

/// Positions quiescence evaluated in a search from `root`, a random `c.leaves` of them.
fn leaves_of(root: &GameState, c: &Cfg, seed: u64) -> Vec<GameState> {
    use apeiron::search::LEAVES;
    LEAVES.with_borrow_mut(|l| {
        *l = Default::default();
        l.cap = c.leaves;
        l.rng = splitmix(seed) | 1;
    });
    let _ = apeiron::search::get_best_move(&mut root.clone(), 64, c.relabel_ms as u128, true, false);
    LEAVES.with_borrow_mut(|l| {
        l.cap = 0;
        std::mem::take(&mut l.got)
    })
}

/// Writes `pos` (the position before `ply`'s move, or one its search evaluated).
#[allow(clippy::too_many_arguments)]
fn emit(
    c: &Cfg,
    seen: &[Mutex<HashSet<u64>>],
    out: &mut Vec<u8>,
    hashes: &mut Vec<u8>,
    acc: &mut Acc,
    game: &Game,
    pos: GameState,
    mirror: Option<&(GameState, i64)>,
    ply: usize,
    game_id: u32,
    vid: u8,
) {
    {
        if c.leaves > 0
            && (pos.is_in_check() || insufficient_material::evaluate_insufficient_material(&pos))
        {
            return;
        }
        // Positions where the engine skips the net are never trained on.
        if pos.eval_kind != c.kind || base::net_off(&pos) {
            return;
        }
        let mut teacher = game.teacher[ply].unwrap();
        let mut source = game.source;
        if c.leaves > 0 && NO_LABEL.load(Ordering::Relaxed) {
            teacher = 0;
            source = 2;
        } else if c.relabel_depth > 0 {
            let search = |nodes: u64| {
                apeiron::search::OWN_NODE_LIMIT.set(nodes);
                let r = apeiron::search::get_best_move(
                    &mut pos.clone(),
                    c.relabel_depth,
                    c.relabel_ms as u128,
                    true,
                    false,
                );
                apeiron::search::OWN_NODE_LIMIT.set(0);
                r
            };
            let mut seen_first = 0;
            if c.leaves > 0 && c.screen > 0 {
                let Some((bm, score, _)) = search(c.screen) else { return };
                let p = |v: i32| 1.0 / (1.0 + (-f64::from(v) / 532.0).exp());
                let moved = (p(score) - p(apeiron::evaluation::evaluate(&pos))).abs();
                if moved < c.screen_min
                    || bm.promotion.is_some()
                    || pos.board.get_piece(bm.to.x, bm.to.y).is_some()
                {
                    return;
                }
                seen_first = score;
            }
            let Some((bm, score, _)) = search(if c.leaves > 0 { c.leaf_nodes } else { 0 }) else {
                return;
            };
            if std::env::var_os("SCREENSTAT").is_some() {
                let cap = pos.board.get_piece(bm.to.x, bm.to.y).is_some();
                eprintln!("SS {game_id} {ply} {} {seen_first} {score} {cap}", apeiron::evaluation::evaluate(&pos));
            }
            // Same quiet definition as data_gen: the chosen move must not capture
            // or promote, and the score must be a real evaluation.
            if (score.abs() >= MATE_FLOOR && c.leaves == 0)
                || bm.promotion.is_some()
                || pos.board.get_piece(bm.to.x, bm.to.y).is_some()
            {
                return;
            }
            teacher = if pos.turn == PlayerColor::Black {
                -score
            } else {
                score
            };
            // (A leaf has no game result: the trainer takes source 2 as score only.)
            source = if c.leaves > 0 { 2 } else { SOURCE_TEXEL };
        }
        let mut fc = FeatureCollector::default();
        let mut vf = VariantFeatures::default();
        let stm_score = match pos.eval_kind {
            EvalKind::Chess => apeiron::evaluation::variants::chess::evaluate_traced(&pos, &mut vf),
            EvalKind::Obstocean => {
                apeiron::evaluation::variants::obstocean::evaluate_traced(&pos, &mut vf)
            }
            EvalKind::PawnHorde => {
                apeiron::evaluation::variants::pawn_horde::evaluate_traced(&pos, &mut vf)
            }
            EvalKind::Generic => base::evaluate_inner_traced(&pos, &mut fc),
        };
        let own =
            variant_layout(pos.eval_kind).filter(|_| !GENERIC.get().copied().unwrap_or(false));
        let (x, phase): (Vec<i16>, i32) = match own {
            Some(l) => (vf.x[..l.len()].to_vec(), vf.phase),
            None => {
                if pos.eval_kind != EvalKind::Generic {
                    base::evaluate_inner_traced(&pos, &mut fc);
                }
                (feature_vector(&pos, &fc).to_vec(), fc.inputs.phase)
            }
        };
        let static_white = if pos.turn == PlayerColor::Black {
            -stm_score
        } else {
            stm_score
        };
        if (teacher - static_white).abs() <= c.quiet_tolerance {
            let shard = &seen[(pos.hash % seen.len() as u64) as usize];
            let keep = c.keep_keys.is_none_or(|k| {
                let st = static_white.clamp(-20000, 20000) as i16;
                k.contains(&record_key(&x, c.key_columns, st))
            }) && c.keep_hashes.is_none_or(|k| k.contains(&pos.hash));
            let fresh = keep && shard.lock().unwrap().insert(pos.hash);
            if fresh {
                if pos.eval_kind == EvalKind::Generic {
                    write_pieces(&pos, &fc, stm_score, teacher, game.wdl, vid, game_id, ply);
                    write_nnue(&pos, &fc, stm_score, teacher, game.wdl, vid, source, game_id, ply);
                }
                if c.nnue_only {
                    return;
                }
                for f in &x {
                    out.extend_from_slice(&f.to_le_bytes());
                }
                out.extend_from_slice(&(static_white.clamp(-20000, 20000) as i16).to_le_bytes());
                out.extend_from_slice(&(teacher.clamp(-20000, 20000) as i16).to_le_bytes());
                out.push(if game.wdl > 0.75 {
                    2
                } else if game.wdl > 0.25 {
                    1
                } else {
                    0
                });
                out.push(pos.turn as u8);
                out.push(vid);
                out.push(source);
                out.push(phase.clamp(0, 255) as u8);
                out.push(0);
                out.extend_from_slice(&game_id.to_le_bytes());
                out.extend_from_slice(&(ply.min(65535) as u16).to_le_bytes());
                out.extend_from_slice(&[0u8; 2]);
                hashes.extend_from_slice(&pos.hash.to_le_bytes());
                if HASH_COUNTS.load(Ordering::Relaxed) {
                    hashes.extend_from_slice(&piece_counts(&pos, &fc));
                }
                acc.kept += 1;
                if c.perturb == 0
                    && let Some((m, _)) = mirror
                {
                    let mut mfc = FeatureCollector::default();
                    let m_stm = base::evaluate_inner_traced(m, &mut mfc);
                    let m_static = if m.turn == PlayerColor::Black {
                        -m_stm
                    } else {
                        m_stm
                    };
                    // A sound mirror scores exactly the negated static eval.
                    if m.eval_kind == EvalKind::Generic && m_static == -static_white {
                        for f in feature_vector(m, &mfc) {
                            out.extend_from_slice(&f.to_le_bytes());
                        }
                        out.extend_from_slice(
                            &(m_static.clamp(-20000, 20000) as i16).to_le_bytes(),
                        );
                        out.extend_from_slice(
                            &((-teacher).clamp(-20000, 20000) as i16).to_le_bytes(),
                        );
                        out.push(if game.wdl > 0.75 {
                            0
                        } else if game.wdl > 0.25 {
                            1
                        } else {
                            2
                        });
                        out.push(m.turn as u8);
                        out.push(vid);
                        out.push(source);
                        out.push(mfc.inputs.phase.clamp(0, 255) as u8);
                        out.push(0);
                        out.extend_from_slice(&game_id.to_le_bytes());
                        out.extend_from_slice(&(ply.min(65535) as u16).to_le_bytes());
                        out.extend_from_slice(&[0u8; 2]);
                        hashes.extend_from_slice(&m.hash.to_le_bytes());
                        acc.kept += 1;
                        MIRRORED.fetch_add(1, Ordering::Relaxed);
                    } else {
                        MIRROR_REJECTED.fetch_add(1, Ordering::Relaxed);
                    }
                }
                let (t, s) = (teacher as f64, static_white as f64);
                let _ = source;
                acc.corr[0] += 1.0;
                acc.corr[1] += t;
                acc.corr[2] += s;
                acc.corr[3] += t * s;
                acc.corr[4] += t * t;
            } else {
                c.stats.dup.fetch_add(1, Ordering::Relaxed);
            }
        }
    }
}

#[allow(clippy::too_many_arguments)]
fn replay(
    game: &Game,
    mut g: GameState,
    mut mirror: Option<(GameState, i64)>,
    game_id: u32,
    cli: &Cli,
    seen: &[Mutex<HashSet<u64>>],
    rel_seen: &[Mutex<HashSet<u64>>],
    stats: &Stats,
    out: &mut [Vec<u8>; 4],
) {
    let target = target_kind(&cli.eval_kind);
    if g.eval_kind != target {
        return;
    }
    let sample = match game.source {
        SOURCE_TEXEL => cli.texel_sample,
        SOURCE_HUMAN => cli.human_sample,
        _ => cli.sprt_sample,
    };
    let main = Cfg {
        min_ply: cli.min_ply,
        sample,
        from: if game.source == SOURCE_SPRT {
            cli.sprt_from
        } else {
            0.0
        },
        nnue_only: cli.nnue_only,
        max_abs_cp: cli.max_abs_cp,
        quiet_tolerance: cli.quiet_tolerance,
        perturb: cli.perturb,
        leaves: cli.leaves,
        leaf_nodes: cli.leaf_nodes,
        screen: cli.screen,
        screen_min: cli.screen_min,
        relabel_depth: cli.relabel_depth,
        relabel_ms: cli.relabel_ms,
        key_columns: cli.key_columns,
        keep_keys: KEEP_KEYS.get(),
        keep_hashes: KEEP_HASHES.get(),
        stats,
        kind: target,
    };
    let rel = REL.get().filter(|_| game.source == SOURCE_SPRT).map(|r| {
        let cfg = Cfg {
            min_ply: cli.rel_min_ply,
            sample: cli.rel_sprt_sample,
            from: 0.0,
            nnue_only: false,
            max_abs_cp: cli.max_abs_cp,
            quiet_tolerance: cli.rel_quiet_tolerance,
            perturb: 0,
            leaves: 0,
            leaf_nodes: 0,
            screen: 0,
            screen_min: 0.0,
            relabel_depth: 0,
            relabel_ms: 0,
            key_columns: cli.key_columns,
            keep_keys: None,
            keep_hashes: r.keep_hashes.as_ref(),
            stats: &r.stats,
            kind: target,
        };
        (cfg, game_id - r.id_shift.load(Ordering::Relaxed))
    });
    let vid = variant_id(&game.variant);
    stats.games.fetch_add(1, Ordering::Relaxed);
    if let Some((r, _)) = &rel {
        r.stats.games.fetch_add(1, Ordering::Relaxed);
    }
    let (mut acc, mut rel_acc) = (Acc::default(), Acc::default());
    let [main_out, main_hashes, rel_out, rel_hashes] = out;

    for (ply, mv) in game.moves.iter().enumerate() {
        let Some((fx, fy, tx, ty, promo)) = parse_move(mv) else {
            // Coordinates beyond i64 (possible in site games) end the replay here.
            UNPARSED_MOVES.fetch_add(1, Ordering::Relaxed);
            break;
        };
        let m = mirror.as_ref().filter(|_| cli.mirror);
        consider(
            &main,
            seen,
            main_out,
            main_hashes,
            &mut acc,
            game,
            &g,
            m,
            ply,
            (tx, ty),
            &promo,
            game_id,
            vid,
        );
        if let Some((r, rel_id)) = &rel {
            consider(
                r,
                rel_seen,
                rel_out,
                rel_hashes,
                &mut rel_acc,
                game,
                &g,
                None,
                ply,
                (tx, ty),
                &promo,
                *rel_id,
                vid,
            );
        }
        advance(&mut g, &mut mirror, (fx, fy, tx, ty), promo.as_deref());
    }

    record(stats, game, &acc);
    if let Some((r, _)) = &rel {
        record(r.stats, game, &rel_acc);
    }
}

fn record(stats: &Stats, game: &Game, acc: &Acc) {
    if acc.kept > 0 {
        stats.kept.fetch_add(acc.kept, Ordering::Relaxed);
        let mut c = stats.corr.lock().unwrap();
        let row = &mut c[usize::from(game.source != SOURCE_TEXEL)];
        for (r, a) in row.iter_mut().zip(acc.corr) {
            *r += a;
        }
        *stats
            .per_variant
            .lock()
            .unwrap()
            .entry(game.variant.clone())
            .or_default() += acc.kept;
    }
}

/// Piece counts by colour (White then Black) and `PieceType as usize`, saturating at 255.
fn piece_counts(g: &GameState, fc: &FeatureCollector) -> [u8; 64] {
    let mut c = [0u8; 64];
    for (_, _, p) in g.board.iter() {
        let side = match p.color() {
            PlayerColor::White => 0,
            PlayerColor::Black => 32,
            _ => continue,
        };
        let slot = &mut c[side + (p.piece_type() as usize).min(21)];
        *slot = slot.saturating_add(1);
    }
    // Slots 22-24 / 54-56: the side's king exposure against queen-like checkers (open
    // rays with no own or neutral piece within 3, enemy queen-like present, own and neutral
    // pieces within 2 squares of the king).
    let counts = c;
    let queen_like =
        |side: usize| -> u8 { [8usize, 7, 11, 12, 9].iter().any(|&t| counts[side + t] > 0) as u8 };
    for (us, side, them) in [
        (PlayerColor::White, 0usize, 32usize),
        (PlayerColor::Black, 32, 0),
    ] {
        let kings = if us == PlayerColor::White {
            &g.white_royals
        } else {
            &g.black_royals
        };
        let Some(k) = kings.first() else { continue };
        let mut open = 0u8;
        for (dx, dy) in [
            (1, 0),
            (-1, 0),
            (0, 1),
            (0, -1),
            (1, 1),
            (1, -1),
            (-1, 1),
            (-1, -1),
        ] {
            let shut = g
                .spatial_indices
                .find_first_blocker(k.x, k.y, dx, dy)
                .is_some_and(|(x, y, p)| {
                    (x - k.x).abs().max((y - k.y).abs()) <= 3
                        && (p.color() == us || p.color() == PlayerColor::Neutral)
                });
            open += !shut as u8;
        }
        let near = g
            .board
            .iter()
            .filter(|(x, y, p)| {
                (p.color() == us || p.color() == PlayerColor::Neutral)
                    && (x - k.x).abs().max((y - k.y).abs()) <= 2
                    && !(x == &k.x && y == &k.y)
            })
            .count()
            .min(255) as u8;
        c[side + 22] = open;
        c[side + 23] = queen_like(them);
        c[side + 24] = near;
    }
    // Slots 25-27 / 57-59: the eval's own king-line tactics for the side's first royal
    // (own pieces pinned to it, their value / 100, enemy discovered-check setups).
    for (s, side) in [(0usize, 0usize), (1, 32)] {
        for (k, &v) in fc.inputs.king_tactics[s].iter().enumerate() {
            c[side + 25 + k] = v.clamp(0, 255) as u8;
        }
    }
    // Slots 28-30 / 60-62: the side's slider rays shut by its own piece within 2, rays
    // whose first piece is its own pawn, and rays open to infinity.
    for (us, side) in [(PlayerColor::White, 0usize), (PlayerColor::Black, 32usize)] {
        let (mut shut, mut own_pawn, mut open, mut reach) = (0u32, 0u32, 0u32, 0u32);
        for (x, y, p) in g.board.iter() {
            let pt = p.piece_type();
            if p.color() != us {
                continue;
            }
            let ortho = apeiron::attacks::is_ortho_slider(pt);
            let diag = apeiron::attacks::is_diag_slider(pt);
            for (dx, dy) in [
                (1, 0),
                (-1, 0),
                (0, 1),
                (0, -1),
                (1, 1),
                (1, -1),
                (-1, 1),
                (-1, -1),
            ] {
                if !(if dx == 0 || dy == 0 { ortho } else { diag }) {
                    continue;
                }
                match g.spatial_indices.find_first_blocker(x, y, dx, dy) {
                    None => open += 1,
                    Some((bx, by, b)) => {
                        reach += ((bx - x).abs().max((by - y).abs()) - 1).min(7) as u32;
                        let own = b.color() == us;
                        shut += (own && (bx - x).abs().max((by - y).abs()) <= 2) as u32;
                        own_pawn +=
                            (own && b.piece_type() == apeiron::board::PieceType::Pawn) as u32;
                    }
                }
            }
        }
        c[side + 28] = shut.min(255) as u8;
        c[side + 29] = own_pawn.min(255) as u8;
        c[side + 30] = open.min(255) as u8;
        // Slot 31 / 63: free squares before the first piece on its blocked slider rays, each capped at 7.
        c[side + 31] = reach.min(255) as u8;
    }
    c
}

fn template(templates: &mut HashMap<String, GameState>, icn: &str) -> GameState {
    if let Some(g) = templates.get(icn) {
        return g.clone();
    }
    let mut g = GameState::new();
    g.setup_position_from_icn(icn);
    g.recompute_piece_counts();
    g.recompute_hash();
    templates.insert(icn.to_string(), g.clone());
    g
}

/// Runs one bounds-homogeneous group in parallel and appends its records.
fn run_group(
    games: &[Game],
    first_id: u32,
    cli: &Cli,
    stats: &Stats,
    writer: &Mutex<BufWriter<File>>,
) {
    if games.is_empty() {
        return;
    }
    // `setup_position_from_icn` resets the process-global bounds to unbounded
    // before applying the ICN's token, so setups must never overlap a replay:
    // set up a chunk sequentially, then replay it in parallel.
    // A group's games share a handful of start positions: set each up once and clone it,
    // since parsing the ICN per game was the single-threaded bulk of an export.
    let mut templates: HashMap<String, GameState> = HashMap::new();
    let seen: Vec<Mutex<HashSet<u64>>> = (0..64).map(|_| Mutex::new(HashSet::new())).collect();
    let rel_seen: Vec<Mutex<HashSet<u64>>> = (0..64).map(|_| Mutex::new(HashSet::new())).collect();
    for (ci, chunk) in games.chunks(SETUP_CHUNK).enumerate() {
        // Without the mirror, setting up only reads the shared templates, so the clones
        // run in parallel once every start position of the chunk has one.
        if !cli.mirror {
            for game in chunk {
                if !templates.contains_key(&game.start_icn) {
                    template(&mut templates, &game.start_icn);
                }
            }
        }
        let states: Vec<(GameState, Option<(GameState, i64)>)> = if !cli.mirror {
            // GameState's caches are not Sync, so each job clones from its own copy.
            let jobs = rayon::current_num_threads().max(1);
            let per_job = chunk.len().div_ceil(jobs).max(1);
            let copies: Vec<HashMap<String, GameState>> = (0..chunk.len().div_ceil(per_job))
                .map(|_| templates.clone())
                .collect();
            chunk
                .par_chunks(per_job)
                .zip(copies.into_par_iter())
                .flat_map_iter(|(games, tpl)| {
                    games
                        .iter()
                        .map(move |g| (tpl[&g.start_icn].clone(), None))
                        .collect::<Vec<_>>()
                })
                .collect()
        } else {
            chunk
                .iter()
                .map(|game| {
                    let g = template(&mut templates, &game.start_icn);
                    // The mirror replays the whole game reflected, so starting squares and
                    // special rights match; setup stays sequential for the global bounds.
                    let m = if cli.mirror {
                        mirror_icn(&g, &game.start_icn).map(|icn| {
                            let mut m = GameState::new();
                            m.setup_position_from_icn(&icn);
                            m.recompute_piece_counts();
                            m.recompute_hash();
                            (m, g.white_promo_rank + g.black_promo_rank)
                        })
                    } else {
                        None
                    };
                    // Setting up the mirror may leave its own bounds; restore the original's.
                    if m.is_some() {
                        let mut again = GameState::new();
                        again.setup_position_from_icn(&game.start_icn);
                    }
                    (g, m)
                })
                .collect()
        };
        let base_id = first_id + (ci * SETUP_CHUNK) as u32;
        let outputs: Vec<[Vec<u8>; 4]> = chunk
            .par_iter()
            .zip(states.into_par_iter())
            .enumerate()
            .map(|(i, (game, (g, m)))| {
                let mut out: [Vec<u8>; 4] = Default::default();
                replay(
                    game,
                    g,
                    m,
                    base_id + i as u32,
                    cli,
                    &seen,
                    &rel_seen,
                    stats,
                    &mut out,
                );
                out
            })
            .collect();
        let mut w = writer.lock().unwrap();
        let mut hw = HASH_OUT.get().map(|h| h.lock().unwrap());
        let rel = REL.get();
        let mut rw = rel.map(|r| r.writer.lock().unwrap());
        let mut rhw = rel
            .and_then(|r| r.hash_out.as_ref())
            .map(|h| h.lock().unwrap());
        for [c, h, rc, rh] in outputs {
            w.write_all(&c).unwrap();
            if let Some(hw) = hw.as_mut() {
                hw.write_all(&h).unwrap();
            }
            if let Some(rw) = rw.as_mut() {
                rw.write_all(&rc).unwrap();
            }
            if let Some(rhw) = rhw.as_mut() {
                rhw.write_all(&rh).unwrap();
            }
        }
    }
}

/// ICN of `g` with colours swapped and the board reflected across the midline of the
/// two promotion ranks. None when the start ICN carries anything this cannot mirror
/// exactly (asymmetric bounds, win conditions, unknown tokens) or ranks are missing.
fn mirror_icn(g: &GameState, start_icn: &str) -> Option<String> {
    if g.white_promo_rank == i64::MIN || g.black_promo_rank == i64::MAX {
        return None;
    }
    let s = g.white_promo_rank + g.black_promo_rank;
    let body = start_icn.rsplit(']').next()?.trim();
    let toks: Vec<&str> = body.split_whitespace().collect();
    let mut middle = Vec::new();
    // Skip turn, clock and fullmove; stop at the piece list.
    for t in toks.iter().skip(3) {
        if t.contains('>')
            || (t.contains(',')
                && t.chars().any(|c| c.is_ascii_alphabetic())
                && !t.starts_with('('))
        {
            break;
        }
        if let Some(inner) = t.strip_prefix('(').and_then(|x| x.strip_suffix(')')) {
            let (w, b) = inner.split_once('|')?;
            let flip = |side: &str| -> Option<String> {
                let (ranks, types) = match side.split_once(';') {
                    Some((r, ty)) => (r, Some(ty)),
                    None => (side, None),
                };
                let rs: Option<Vec<String>> = ranks
                    .split(',')
                    .filter(|r| !r.is_empty())
                    .map(|r| r.parse::<i64>().ok().map(|v| (s - v).to_string()))
                    .collect();
                let rs = rs?.join(",");
                Some(match types {
                    Some(ty) => format!("{rs};{ty}"),
                    None => rs,
                })
            };
            middle.push(format!("({}|{})", flip(b)?, flip(w)?));
        } else if t.split(',').count() == 4
            && t.chars()
                .all(|c| c.is_ascii_digit() || c == ',' || c == '-')
        {
            let v: Vec<i64> = t
                .split(',')
                .map(|x| x.parse().ok())
                .collect::<Option<_>>()?;
            // Only a vertically symmetric border keeps the process-global bounds identical.
            if v[2] + v[3] != s && !(v[2] == -v[3] && v[3] >= 1_000_000) {
                return None;
            }
            middle.push(t.to_string());
        } else {
            return None;
        }
    }
    let mut pieces: Vec<String> = Vec::new();
    for (x, y, p) in g.board.iter() {
        let code = p.piece_type().to_site_code();
        let code = match p.color() {
            PlayerColor::White => code.to_lowercase(),
            PlayerColor::Black => code.to_uppercase(),
            PlayerColor::Neutral => code.to_string(),
        };
        let plus = if g.has_special_right(&apeiron::board::Coordinate::new(x, y)) {
            "+"
        } else {
            ""
        };
        pieces.push(format!("{code}{x},{}{plus}", s - y));
    }
    let turn = if g.turn == PlayerColor::White {
        "b"
    } else {
        "w"
    };
    let limit = g.game_rules.move_rule_limit.unwrap_or(100);
    Some(format!(
        "{turn} {}/{limit} {} {} {}",
        g.halfmove_clock,
        g.fullmove_number,
        middle.join(" "),
        pieces.join("|")
    ))
}

/// Plays one game move, and its reflection on the mirrored game when there is one.
fn advance(
    g: &mut GameState,
    mirror: &mut Option<(GameState, i64)>,
    (fx, fy, tx, ty): (i64, i64, i64, i64),
    promo: Option<&str>,
) {
    g.make_move_coords(fx, fy, tx, ty, promo);
    if let Some((m, s)) = mirror.as_mut() {
        m.make_move_coords(fx, *s - fy, tx, *s - ty, promo);
    }
}

/// Resume state kept beside the output file.
struct Progress {
    kept: u64,
    next_id: u32,
    sources_done: bool,
    done: HashSet<String>,
}

impl Progress {
    fn load(path: &PathBuf) -> Option<Progress> {
        let text = std::fs::read_to_string(path).ok()?;
        let mut p = Progress {
            kept: 0,
            next_id: 1,
            sources_done: false,
            done: HashSet::new(),
        };
        for line in text.lines() {
            let (k, v) = line.split_once(' ').unwrap_or((line, ""));
            match k {
                "kept" => p.kept = v.parse().ok()?,
                "next_id" => p.next_id = v.parse().ok()?,
                "sources_done" => p.sources_done = true,
                "done" => {
                    p.done.insert(v.to_string());
                }
                _ => {}
            }
        }
        Some(p)
    }
}

/// Flushes every record so far, patches the header count, and appends `event`
/// plus the counters to the progress file, so a kill loses at most one archive file.
fn checkpoint(
    writer: &Mutex<BufWriter<File>>,
    stats: &Stats,
    next_id: u32,
    progress: &PathBuf,
    event: &str,
) {
    let mut w = writer.lock().unwrap();
    w.flush().unwrap();
    if let Some(h) = HASH_OUT.get() {
        h.lock().unwrap().flush().unwrap();
    }
    let kept = stats.kept.load(Ordering::Relaxed);
    let f = w.get_mut();
    f.seek(SeekFrom::Start(HEADER_SIZE - 8)).unwrap();
    f.write_all(&kept.to_le_bytes()).unwrap();
    f.seek(SeekFrom::End(0)).unwrap();
    f.sync_data().unwrap();
    let mut log = std::fs::OpenOptions::new()
        .create(true)
        .append(true)
        .open(progress)
        .unwrap();
    writeln!(
        log,
        "{event}
kept {kept}
next_id {next_id}"
    )
    .unwrap();
}

/// A fresh record file with its header; the count is patched in when the run ends.
fn new_output(path: &PathBuf) -> File {
    let mut f = File::create(path).unwrap();
    f.write_all(MAGIC).unwrap();
    f.write_all(&VERSION.to_le_bytes()).unwrap();
    let (n, schema) = *LAYOUT.get().unwrap();
    f.write_all(&(n as u32).to_le_bytes()).unwrap();
    f.write_all(&schema.to_le_bytes()).unwrap();
    f.write_all(&(record_size() as u32).to_le_bytes()).unwrap();
    f.write_all(&0u64.to_le_bytes()).unwrap();
    assert_eq!(f.stream_position().unwrap(), HEADER_SIZE);
    f
}

fn group_by_variant(games: Vec<Game>) -> Vec<Vec<Game>> {
    let excluded: Vec<String> = EXCLUDED.get().map_or_else(Vec::new, |v| v.clone());
    let mut map: HashMap<String, Vec<Game>> = HashMap::new();
    for g in games {
        if excluded.contains(&canon(&g.variant)) {
            continue;
        }
        map.entry(canon(&g.variant)).or_default().push(g);
    }
    // Name breaks size ties: HashMap order changes per run, and group order sets the
    // game ids the sampling is keyed on, so an unstable order resampled every export.
    let mut groups: Vec<(String, Vec<Game>)> = map.into_iter().collect();
    groups.sort_by(|a, b| b.1.len().cmp(&a.1.len()).then_with(|| a.0.cmp(&b.0)));
    groups.into_iter().map(|(_, g)| g).collect()
}

fn main() {
    let cli = Cli::parse();
    if let Some(p) = &cli.pieces {
        let open = |e: &str| BufWriter::new(File::create(p.with_extension(e)).unwrap());
        let _ = PC.set(Mutex::new((open("ph"), open("pp"), 0)));
    }
    if let Some(p) = &cli.nnue_out {
        let open = |ext: &str| BufWriter::new(File::create(p.with_extension(ext)).unwrap());
        let _ = NN.set(Mutex::new((open("rec"), open("sp"), 0)));
        use apeiron::eval_net::nnue;
        std::fs::write(
            p.with_extension("meta"),
            format!(
                "{{\"num_sparse\": {}, \"acc\": {}, \"dense\": {}, \"qa\": {}, \"schema\": {}}}
",
                nnue::NUM_SPARSE,
                nnue::ACC,
                nnue::DENSE,
                nnue::QA,
                nnue::schema_hash()
            ),
        )
        .unwrap();
    }
    HASH_COUNTS.store(cli.hash_counts, Ordering::Relaxed);
    assert!(cli.leaves == 0 || (cli.relabel_depth > 0 && !cli.mirror));
    apeiron::search::set_node_limit(cli.nodes);
    NO_LABEL.store(cli.no_label, Ordering::Relaxed);
    let layout = variant_layout(target_kind(&cli.eval_kind))
        .filter(|_| !cli.generic_features)
        .map_or((NUM_FEATURES, schema_hash()), |l| {
            (l.len(), l.schema_hash())
        });
    LAYOUT.set(layout).unwrap();
    GENERIC.set(cli.generic_features).unwrap();
    if cli.threads > 0 {
        rayon::ThreadPoolBuilder::new()
            .num_threads(cli.threads)
            .build_global()
            .unwrap();
    }
    if let Some(dir) = cli.out.parent() {
        std::fs::create_dir_all(dir).unwrap();
    }
    apeiron::search::set_tt_size_mb(cli.tt_mb);
    apply_param_overrides(&cli.params);
    if let Some(path) = &cli.keep_hashes {
        let bytes = std::fs::read(path).unwrap();
        let set: HashSet<u64> = bytes
            .chunks_exact(8)
            .map(|c| u64::from_le_bytes(c.try_into().unwrap()))
            .collect();
        eprintln!("keep-hashes: {} hashes", set.len());
        let _ = KEEP_HASHES.set(set);
    }
    if let Some(path) = &cli.keep_keys {
        let bytes = std::fs::read(path).unwrap();
        let set: HashSet<u64> = bytes
            .chunks_exact(8)
            .map(|c| u64::from_le_bytes(c.try_into().unwrap()))
            .collect();
        eprintln!("keep-keys: {} keys", set.len());
        let _ = KEEP_KEYS.set(set);
    }
    let _ = EXCLUDED.set(
        cli.exclude_variants
            .split(',')
            .filter(|v| !v.trim().is_empty())
            .map(canon)
            .collect(),
    );
    if let Some(path) = &cli.rel_out {
        assert!(!cli.resume, "--rel-out cannot resume");
        let read_set = |p: &PathBuf| -> HashSet<u64> {
            let bytes = std::fs::read(p).unwrap();
            bytes
                .chunks_exact(8)
                .map(|c| u64::from_le_bytes(c.try_into().unwrap()))
                .collect()
        };
        let _ = REL.set(RelSink {
            writer: Mutex::new(BufWriter::with_capacity(1 << 24, new_output(path))),
            stats: Stats {
                kept: AtomicU64::new(0),
                games: AtomicU64::new(0),
                dup: AtomicU64::new(0),
                corr: Mutex::new([[0.0; 5]; 2]),
                per_variant: Mutex::new(HashMap::new()),
            },
            keep_hashes: cli.rel_keep_hashes.as_ref().map(read_set),
            hash_out: cli
                .rel_hash_out
                .as_ref()
                .map(|p| Mutex::new(BufWriter::new(File::create(p).unwrap()))),
            id_shift: std::sync::atomic::AtomicU32::new(0),
        });
    }
    let progress_path = PathBuf::from(format!("{}.progress", cli.out.display()));
    let prior = if cli.resume {
        Progress::load(&progress_path)
    } else {
        None
    };
    if let Some(path) = &cli.hash_out {
        // On resume the sidecar is cut back to the records kept, one hash each.
        let f = match &prior {
            Some(p) => {
                let mut f = std::fs::OpenOptions::new()
                    .read(true)
                    .write(true)
                    .open(path)
                    .unwrap();
                f.set_len(p.kept * 8).unwrap();
                f.seek(SeekFrom::End(0)).unwrap();
                f
            }
            None => File::create(path).unwrap(),
        };
        let _ = HASH_OUT.set(Mutex::new(BufWriter::new(f)));
    }
    let rec = record_size();
    let file = if let Some(p) = &prior {
        let mut f = std::fs::OpenOptions::new()
            .read(true)
            .write(true)
            .open(&cli.out)
            .unwrap();
        // Drop any partial record written after the last completed file.
        f.set_len(HEADER_SIZE + p.kept * rec as u64).unwrap();
        f.seek(SeekFrom::End(0)).unwrap();
        eprintln!(
            "resume: {} records, {} archive files already done",
            p.kept,
            p.done.len()
        );
        f
    } else {
        let _ = std::fs::remove_file(&progress_path);
        new_output(&cli.out)
    };
    let writer = Mutex::new(BufWriter::with_capacity(1 << 24, file));

    let stats = Stats {
        kept: AtomicU64::new(0),
        games: AtomicU64::new(0),
        dup: AtomicU64::new(0),
        corr: Mutex::new([[0.0; 5]; 2]),
        per_variant: Mutex::new(HashMap::new()),
    };
    let start = Instant::now();
    let mut next_id: u32 = prior.as_ref().map_or(1, |p| p.next_id);
    if let Some(p) = &prior {
        stats.kept.store(p.kept, Ordering::Relaxed);
    }
    // Texel and human sources are fast and run first; a resume past them skips both.
    let resumed_past_sources = prior.as_ref().is_some_and(|p| p.sources_done);
    let texel_sources: &[PathBuf] = if resumed_past_sources {
        &[]
    } else {
        &cli.texel
    };

    for path in texel_sources {
        let t0 = Instant::now();
        let reader = BufReader::new(File::open(path).unwrap());
        let games: Vec<Game> = reader
            .lines()
            .map_while(Result::ok)
            .filter_map(|l| serde_json::from_str::<TexelGame>(&l).ok())
            .map(texel_to_game)
            .collect();
        let n = games.len();
        for group in group_by_variant(games) {
            run_group(&group, next_id, &cli, &stats, &writer);
            next_id += group.len() as u32;
        }
        eprintln!(
            "[texel] {} : {} games, {} records total ({:.1}s)",
            path.display(),
            n,
            stats.kept.load(Ordering::Relaxed),
            t0.elapsed().as_secs_f64()
        );
    }

    if let Some(path) = cli.human.as_ref().filter(|_| !resumed_past_sources) {
        assert!(
            cli.relabel_depth > 0 || cli.keep_keys.is_some() || cli.keep_hashes.is_some(),
            "--human needs --relabel-depth (or --keep-keys to re-export labelled positions)"
        );
        let t0 = Instant::now();
        let text = std::fs::read_to_string(path).unwrap();
        let raw: Vec<HumanGame> = serde_json::from_str(&text).unwrap();
        let games: Vec<Game> = raw.into_iter().filter_map(human_to_game).collect();
        let n = games.len();
        for group in group_by_variant(games) {
            run_group(&group, next_id, &cli, &stats, &writer);
            next_id += group.len() as u32;
        }
        eprintln!(
            "[human] {} games, {} records total ({:.1}s)",
            n,
            stats.kept.load(Ordering::Relaxed),
            t0.elapsed().as_secs_f64()
        );
    }

    if let Some(dir) = &cli.sprt_dir {
        let mut files: Vec<PathBuf> = std::fs::read_dir(dir)
            .unwrap()
            .filter_map(|e| e.ok().map(|e| e.path()))
            .filter(|p| {
                let name = p.file_name().unwrap().to_string_lossy();
                name.contains("games") && name.ends_with(".json")
            })
            .filter(|p| {
                cli.sprt_filter
                    .as_ref()
                    .is_none_or(|f| p.to_string_lossy().contains(f.as_str()))
            })
            .filter(|p| {
                cli.sprt_max_abs_elo <= 0.0 || {
                    let name = p.file_name().unwrap().to_string_lossy();
                    let summary = name
                        .strip_prefix("games_")
                        .and_then(|r| r.strip_suffix(".json"))
                        .map(|r| p.with_file_name(format!("summary_{r}.txt")));
                    summary
                        .and_then(|s| std::fs::read_to_string(s).ok())
                        .and_then(|t| {
                            t.lines()
                                .find_map(|l| l.trim().strip_prefix("Elo:"))
                                .and_then(|v| v.split_whitespace().next()?.parse::<f64>().ok())
                        })
                        .is_some_and(|e| e.abs() < cli.sprt_max_abs_elo)
                }
            })
            .filter(|p| {
                cli.sprt_min_test == 0 || {
                    let name = p.file_name().unwrap().to_string_lossy();
                    name.strip_prefix("games_")
                        .and_then(|r| r.split('_').next())
                        .and_then(|n| n.parse::<u32>().ok())
                        .is_some_and(|n| n >= cli.sprt_min_test)
                }
            })
            .collect();
        files.sort();
        if cli.sprt_max_files > 0 {
            files.truncate(cli.sprt_max_files);
        }
        let total = files.len();
        if !resumed_past_sources {
            checkpoint(&writer, &stats, next_id, &progress_path, "sources_done");
        }
        if let Some(r) = REL.get() {
            r.id_shift.store(next_id - 1, Ordering::Relaxed);
        }
        let done: HashSet<String> = prior.as_ref().map_or_else(HashSet::new, |p| p.done.clone());
        // The next archive is read and parsed on its own thread while this one replays;
        // files still arrive in order, so game ids are unchanged.
        let (tx, rx) = std::sync::mpsc::sync_channel::<(usize, String, Option<Vec<Game>>)>(1);
        let eval_sign = cli.sprt_eval_sign;
        std::thread::scope(|scope| {
            let files = &files;
            let done = &done;
            scope.spawn(move || {
                for (fi, path) in files.iter().enumerate() {
                    let fname = path.file_name().unwrap().to_string_lossy().to_string();
                    if done.contains(&fname) {
                        continue;
                    }
                    let games = std::fs::read_to_string(path).ok().and_then(|text| {
                        let entries = serde_json::from_str::<Vec<String>>(&text).ok();
                        if entries.is_none() {
                            eprintln!(
                                "[sprt] {} : not a JSON string array, skipped",
                                path.display()
                            );
                        }
                        entries
                    });
                    let games = games.map(|entries| {
                        entries
                            .par_iter()
                            .filter_map(|s| parse_sprt_game(s, eval_sign))
                            .collect::<Vec<Game>>()
                    });
                    if tx.send((fi, fname, games)).is_err() {
                        break;
                    }
                }
            });
            for (fi, fname, games) in rx {
                let Some(games) = games else {
                    continue;
                };
                let t0 = Instant::now();
                let n = games.len();
                for group in group_by_variant(games) {
                    run_group(&group, next_id, &cli, &stats, &writer);
                    next_id += group.len() as u32;
                }
                eprintln!(
                    "[sprt {}/{}] {} : {} games, {} records total ({:.1}s)",
                    fi + 1,
                    total,
                    fname,
                    n,
                    stats.kept.load(Ordering::Relaxed),
                    t0.elapsed().as_secs_f64()
                );
                checkpoint(
                    &writer,
                    &stats,
                    next_id,
                    &progress_path,
                    &format!("done {fname}"),
                );
            }
        });
    }

    if let Some(pc) = PC.get() {
        let mut g = pc.lock().unwrap();
        g.0.flush().unwrap();
        g.1.flush().unwrap();
        println!("pieces: {} positions", g.2);
    }
    if let Some(nn) = NN.get() {
        let mut g = nn.lock().unwrap();
        g.0.flush().unwrap();
        g.1.flush().unwrap();
        eprintln!("nnue: {} records", g.2);
    }
    // Patch the record count into the header.
    let kept = stats.kept.load(Ordering::Relaxed);
    let mut w = writer.into_inner().unwrap();
    w.flush().unwrap();
    let mut file = w.into_inner().unwrap();
    file.seek(SeekFrom::Start(HEADER_SIZE - 8)).unwrap();
    file.write_all(&kept.to_le_bytes()).unwrap();
    file.flush().unwrap();
    if let Some(h) = HASH_OUT.get() {
        h.lock().unwrap().flush().unwrap();
    }
    if let Some(r) = REL.get() {
        let rel_kept = r.stats.kept.load(Ordering::Relaxed);
        let mut w = r.writer.lock().unwrap();
        w.flush().unwrap();
        let f = w.get_mut();
        f.seek(SeekFrom::Start(HEADER_SIZE - 8)).unwrap();
        f.write_all(&rel_kept.to_le_bytes()).unwrap();
        f.flush().unwrap();
        if let Some(h) = &r.hash_out {
            h.lock().unwrap().flush().unwrap();
        }
        eprintln!(
            "rel: {} games replayed, {} records, {} zobrist dups skipped",
            r.stats.games.load(Ordering::Relaxed),
            rel_kept,
            r.stats.dup.load(Ordering::Relaxed)
        );
    }

    eprintln!(
        "done: {} games replayed, {} records, {} zobrist dups skipped, {:.1}s",
        stats.games.load(Ordering::Relaxed),
        kept,
        stats.dup.load(Ordering::Relaxed),
        start.elapsed().as_secs_f64()
    );
    eprintln!(
        "replays cut short by an unparseable move: {}",
        UNPARSED_MOVES.load(Ordering::Relaxed)
    );
    if cli.mirror {
        eprintln!(
            "mirror: {} twins written, {} rejected (static eval not exactly negated)",
            MIRRORED.load(Ordering::Relaxed),
            MIRROR_REJECTED.load(Ordering::Relaxed)
        );
    }
    let corr = stats.corr.lock().unwrap();
    for (src, name) in [(SOURCE_TEXEL, "texel"), (SOURCE_SPRT, "sprt")] {
        let c = corr[src as usize];
        if c[0] < 2.0 {
            continue;
        }
        let n = c[0];
        let (mt, ms) = (c[1] / n, c[2] / n);
        let cov = c[3] / n - mt * ms;
        // Covariance normalized by the teacher variance: the regression slope of
        // static on teacher, ~1 when the sign is right and negative when flipped.
        let vt = c[4] / n - mt * mt;
        eprintln!(
            "[{name}] n={n:.0} mean teacher={mt:.1} mean static={ms:.1} cov/var_t={:.3} (must be clearly positive; negative = eval sign is flipped)",
            if vt > 0.0 { cov / vt } else { 0.0 }
        );
    }
    let mut pv: Vec<(String, u64)> = stats
        .per_variant
        .lock()
        .unwrap()
        .clone()
        .into_iter()
        .collect();
    pv.sort_by_key(|(_, n)| std::cmp::Reverse(*n));
    for (v, n) in pv {
        eprintln!("  {v:<24} {n:>10}");
    }
}
