//! Search tuning parameters, each declared once in the `search_params!` table as
//! `name: type = default => (min, max, c_end, r_end, description)`. The table
//! generates the accessors, `SearchParams` and `TUNABLE_PARAM_SPECS`, so external
//! scripts cannot drift from the engine; spsa rewrites its defaults in place.

#[cfg(any(feature = "param_tuning", feature = "search_tuning"))]
use once_cell::sync::Lazy;
#[cfg(any(feature = "param_tuning", feature = "search_tuning"))]
use serde::{Deserialize, Serialize};
#[cfg(any(feature = "param_tuning", feature = "search_tuning"))]
use std::sync::RwLock;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum SearchParamKind {
    I32,
    Usize,
    U8,
}

#[derive(Debug, Clone, Copy)]
pub struct SearchParamSpec {
    pub name: &'static str,
    pub kind: SearchParamKind,
    pub default: i64,
    pub min: i64,
    pub max: i64,
    pub c_end: f64,
    pub r_end: f64,
    pub description: &'static str,
}

impl SearchParamSpec {
    pub const fn new(
        name: &'static str,
        kind: SearchParamKind,
        default: i64,
        min: i64,
        max: i64,
        c_end: f64,
        r_end: f64,
        description: &'static str,
    ) -> Self {
        Self {
            name,
            kind,
            default,
            min,
            max,
            c_end,
            r_end,
            description,
        }
    }

    #[inline]
    pub fn clamp_value(self, value: i64) -> i64 {
        value.clamp(self.min, self.max)
    }
}

macro_rules! param_kind {
    (i32) => {
        SearchParamKind::I32
    };
    (usize) => {
        SearchParamKind::Usize
    };
    (u8) => {
        SearchParamKind::U8
    };
}

macro_rules! search_params {
    ($(
        $(#[$meta:meta])*
        $name:ident: $ty:ident = $default:literal
        => ($min:literal, $max:literal, $c_end:literal, $r_end:literal, $desc:literal);
    )*) => {
        #[cfg(any(feature = "param_tuning", feature = "search_tuning"))]
        #[derive(Debug, Clone, Serialize, Deserialize)]
        #[serde(default)]
        pub struct SearchParams {
            $(pub $name: $ty,)*
        }

        #[cfg(any(feature = "param_tuning", feature = "search_tuning"))]
        impl Default for SearchParams {
            fn default() -> Self {
                Self { $($name: $default,)* }
            }
        }

        $(
            $(#[$meta])*
            #[cfg(any(feature = "param_tuning", feature = "search_tuning"))]
            #[inline]
            pub fn $name() -> $ty {
                param!($name)
            }

            $(#[$meta])*
            #[cfg(not(any(feature = "param_tuning", feature = "search_tuning")))]
            #[inline(always)]
            pub fn $name() -> $ty {
                cells::$name.load(std::sync::atomic::Ordering::Relaxed) as $ty
            }
        )*

        #[allow(non_upper_case_globals)]
        mod cells {
            $(pub static $name: std::sync::atomic::AtomicI32 = std::sync::atomic::AtomicI32::new($default as i32);)*
        }

        fn cell(name: &str) -> &'static std::sync::atomic::AtomicI32 {
            match name {
                $(stringify!($name) => &cells::$name,)*
                _ => panic!("no setting {name}"),
            }
        }

        pub const TUNABLE_PARAM_SPECS: &[SearchParamSpec] = &[
            $(
                SearchParamSpec::new(
                    stringify!($name), param_kind!($ty), $default, $min, $max, $c_end, $r_end, $desc,
                ),
            )*
        ];
    };
}

#[cfg(any(feature = "param_tuning", feature = "search_tuning"))]
pub static SEARCH_PARAMS: Lazy<RwLock<SearchParams>> =
    Lazy::new(|| RwLock::new(SearchParams::default()));

#[cfg(any(feature = "param_tuning", feature = "search_tuning"))]
pub fn set_search_params_from_json(json: &str) -> bool {
    match serde_json::from_str::<SearchParams>(json) {
        Ok(params) => match SEARCH_PARAMS.write() {
            Ok(mut guard) => {
                *guard = params;
                true
            }
            Err(_) => false,
        },
        Err(_) => false,
    }
}

#[cfg(any(feature = "param_tuning", feature = "search_tuning"))]
pub fn get_search_params_as_json() -> String {
    match SEARCH_PARAMS.read() {
        Ok(guard) => serde_json::to_string(&*guard).unwrap_or_else(|_| "{}".to_string()),
        Err(_) => "{}".to_string(),
    }
}

#[cfg(any(feature = "param_tuning", feature = "search_tuning"))]
macro_rules! param {
    ($field:ident) => {{ SEARCH_PARAMS.read().unwrap().$field }};
}

search_params! {
    /// Razoring margin per ply of depth.
    razoring_quad: i32 = 230 => (100, 500, 12.0, 0.002, "Razoring quadratic margin");
    nmp_min_depth: usize = 3 => (1, 8, 1.0, 0.002, "Null move minimum depth");
    nmp_base: i32 = 350 => (100, 600, 16.0, 0.002, "Null move base margin");
    nmp_depth_mult: i32 = 36 => (8, 48, 2.0, 0.002, "Null move depth multiplier");
    nmp_reduction_base: usize = 7 => (2, 12, 1.0, 0.002, "Null move reduction numerator");
    nmp_reduction_div: usize = 2 => (1, 8, 1.0, 0.002, "Null move reduction divisor");
    lmr_min_depth: usize = 3 => (1, 8, 1.0, 0.002, "Late move reduction minimum depth");
    lmr_min_moves: usize = 2 => (1, 16, 1.0, 0.002, "Late move reduction minimum move count");
    lmr_divisor: usize = 2 => (1, 8, 1.0, 0.002, "Late move reduction divisor");
    lmr_cutoff_thresh: u8 = 2 => (1, 8, 1.0, 0.002, "Late move reduction cutoff threshold");
    lmr_tt_history_thresh: i32 = -1000 => (-4000, 0, 64.0, 0.002, "Late move reduction TT history threshold");
    hlp_max_depth: usize = 4 => (1, 8, 1.0, 0.002, "History leaf pruning maximum depth");
    hlp_min_moves: usize = 4 => (1, 16, 1.0, 0.002, "History leaf pruning minimum move count");
    hlp_history_reduce: i32 = 300 => (-2000, 2000, 64.0, 0.002, "History threshold for extra late-move reduction");
    hlp_history_leaf: i32 = 0 => (-2000, 2000, 64.0, 0.002, "History threshold for pruning leaf moves");
    lmp_base: usize = 3 => (1, 12, 1.0, 0.002, "Late move pruning base");
    lmp_depth_mult: usize = 1 => (0, 6, 1.0, 0.002, "Late move pruning depth multiplier");
    aspiration_window: i32 = 45 => (8, 256, 8.0, 0.002, "Initial aspiration window");
    aspiration_fail_mult: i32 = 4 => (2, 8, 1.0, 0.002, "Aspiration fail expansion multiplier");
    aspiration_max_window: i32 = 1000 => (256, 4000, 64.0, 0.002, "Maximum aspiration window");
    rfp_max_depth: usize = 14 => (1, 20, 1.0, 0.002, "Reverse futility maximum depth");
    rfp_mult_tt: i32 = 86 => (1, 256, 4.0, 0.002, "Reverse futility TT multiplier");
    rfp_mult_no_tt: i32 = 72 => (1, 256, 4.0, 0.002, "Reverse futility non-TT multiplier");
    rfp_improving_mult: i32 = 2474 => (256, 4096, 64.0, 0.002, "Reverse futility improving multiplier");
    rfp_worsening_mult: i32 = 600 => (0, 2048, 32.0, 0.002, "Reverse futility worsening multiplier");
    probcut_margin: i32 = 200 => (0, 512, 8.0, 0.002, "ProbCut margin");
    probcut_improving: i32 = 63 => (0, 256, 4.0, 0.002, "ProbCut improving adjustment");
    probcut_min_depth: usize = 5 => (1, 12, 1.0, 0.002, "ProbCut minimum depth");
    probcut_depth_sub: usize = 4 => (1, 8, 1.0, 0.002, "ProbCut depth subtraction");
    probcut_divisor: i32 = 315 => (32, 1024, 16.0, 0.002, "ProbCut static-eval divisor");
    low_depth_probcut_margin: i32 = 680 => (128, 2048, 32.0, 0.002, "Low-depth ProbCut margin");
    iir_min_depth: usize = 3 => (1, 12, 1.0, 0.002, "Internal iterative reduction minimum depth");
    see_capture_linear: i32 = 183 => (0, 512, 8.0, 0.002, "SEE capture pruning linear term");
    see_capture_hist_div: i32 = 29 => (1, 128, 2.0, 0.002, "SEE capture history divisor");
    see_quiet_quad: i32 = 35 => (1, 128, 2.0, 0.002, "SEE quiet pruning quadratic term");
    see_winning_threshold: i32 = 0 => (-256, 256, 8.0, 0.002, "SEE threshold for classifying winning captures");
    sort_hash: i32 = 6_000_000 => (1_000_000, 10_000_000, 100_000.0, 0.002, "Hash move ordering bonus");
    sort_winning_capture: i32 = 1_000_000 => (100_000, 4_000_000, 50_000.0, 0.002, "Winning capture ordering bonus");
    sort_killer1: i32 = 900_000 => (100_000, 4_000_000, 50_000.0, 0.002, "Primary killer ordering bonus");
    sort_killer2: i32 = 800_000 => (100_000, 4_000_000, 50_000.0, 0.002, "Secondary killer ordering bonus");
    sort_countermove: i32 = 600_000 => (100_000, 4_000_000, 50_000.0, 0.002, "Countermove ordering bonus");
    history_bonus_base: i32 = 335 => (0, 1024, 16.0, 0.002, "History bonus base");
    history_bonus_sub: i32 = 250 => (0, 1024, 16.0, 0.002, "History bonus subtraction");
    history_bonus_cap: i32 = 1330 => (64, 8192, 64.0, 0.002, "History bonus cap");
    history_max_gravity: i32 = 16384 => (1024, 32768, 256.0, 0.002, "History gravity clamp");
    pawn_history_bonus_scale: i32 = 2 => (0, 8, 1.0, 0.002, "Pawn history bonus scale");
    pawn_history_malus_scale: i32 = 9 => (0, 64, 4.0, 0.002, "Pawn history malus scale, in sixteenths");
    delta_margin: i32 = 306 => (0, 512, 8.0, 0.002, "Quiescence delta pruning margin");
    r_killers: i32 = 0 => (-100000, 100000, 1.0, 0.002, "tuned");
    r_countermove: i32 = 0 => (-100000, 100000, 1.0, 0.002, "tuned");
    r_lowply: i32 = 0 => (-100000, 100000, 1.0, 0.002, "tuned");
    r_evaldiff: i32 = 0 => (-100000, 100000, 1.0, 0.002, "tuned");
    r_hind_ext: i32 = 0 => (-100000, 100000, 1.0, 0.002, "tuned");
    r_hind_red: i32 = 0 => (-100000, 100000, 1.0, 0.002, "tuned");
    r_smallpc: i32 = 0 => (-100000, 100000, 1.0, 0.002, "tuned");
    r_checkext: i32 = 0 => (-100000, 100000, 1.0, 0.002, "tuned");
    r_farslider: i32 = 0 => (-100000, 100000, 1.0, 0.002, "tuned");
    r_ttshort_up: i32 = 0 => (-100000, 100000, 1.0, 0.002, "tuned");
    r_ttshort_low: i32 = 0 => (-100000, 100000, 1.0, 0.002, "tuned");
    r_childverify: i32 = 0 => (-100000, 100000, 1.0, 0.002, "tuned");
    r_smooth: i32 = 0 => (-100000, 100000, 1.0, 0.002, "tuned");
    r_statcmp: i32 = 0 => (-100000, 100000, 1.0, 0.002, "tuned");
    r_ttpvfail: i32 = 0 => (-100000, 100000, 1.0, 0.002, "tuned");
    r_oppbound: i32 = 0 => (-100000, 100000, 1.0, 0.002, "tuned");
    r_ttmh_lmr: i32 = 0 => (-100000, 100000, 1.0, 0.002, "tuned");
    r_shallow: i32 = 0 => (-100000, 100000, 1.0, 0.002, "tuned");
    r_relmr_credit: i32 = 0 => (-100000, 100000, 1.0, 0.002, "tuned");
    r_ttcut_prior: i32 = 0 => (-100000, 100000, 1.0, 0.002, "tuned");
    r_ttcut_malus: i32 = 0 => (-100000, 100000, 1.0, 0.002, "tuned");
    r_priorcap: i32 = 0 => (-100000, 100000, 1.0, 0.002, "tuned");
    r_pvcredit: i32 = 0 => (-100000, 100000, 1.0, 0.002, "tuned");
    r_recap_see: i32 = 0 => (-100000, 100000, 1.0, 0.002, "tuned");
    r_checkorder_see: i32 = 0 => (-100000, 100000, 1.0, 0.002, "tuned");
    r_rfp_ttpv: i32 = 0 => (-100000, 100000, 1.0, 0.002, "tuned");
    r_nullimpr: i32 = 0 => (-100000, 100000, 1.0, 0.002, "tuned");
    r_improving4: i32 = 0 => (-100000, 100000, 1.0, 0.002, "tuned");
    r_capto: i32 = 0 => (-100000, 100000, 1.0, 0.002, "tuned");
    r_fromto: i32 = 0 => (-100000, 100000, 1.0, 0.002, "tuned");
    r_threat_lmr: i32 = 0 => (-100000, 100000, 1.0, 0.002, "tuned");
    r_nmp_opp: i32 = 0 => (-100000, 100000, 1.0, 0.002, "tuned");
    t_corr_np: i32 = 34 => (-100000, 100000, 1.0, 0.002, "tuned");
    t_corr_opp: i32 = 8 => (-100000, 100000, 1.0, 0.002, "tuned");
    t_corr_min: i32 = 23 => (-100000, 100000, 1.0, 0.002, "tuned");
    t_corr_mat: i32 = 17 => (-100000, 100000, 1.0, 0.002, "tuned");
    t_corr_lm: i32 = 18 => (-100000, 100000, 1.0, 0.002, "tuned");
    t_escape: i32 = 40 => (-100000, 100000, 1.0, 0.002, "tuned");
    t_decay: i32 = 729 => (-100000, 100000, 1.0, 0.002, "tuned");
    t_sortlim: i32 = 3560 => (-100000, 100000, 1.0, 0.002, "tuned");
    t_se_depth: i32 = 6 => (-100000, 100000, 1.0, 0.002, "tuned");
    t_verify: i32 = 16 => (-100000, 100000, 1.0, 0.002, "tuned");
    t_qs_even: i32 = 4 => (-100000, 100000, 1.0, 0.002, "tuned");
    t_effort: i32 = 960 => (-100000, 100000, 1.0, 0.002, "tuned");
    t_prior: i32 = 50 => (-100000, 100000, 1.0, 0.002, "tuned");
    t_cw_two: i32 = 712 => (-100000, 100000, 1.0, 0.002, "tuned");
    t_cw_four: i32 = 410 => (-100000, 100000, 1.0, 0.002, "tuned");
    t_ttmh_se: i32 = 150 => (-100000, 100000, 1.0, 0.002, "tuned");
    t_maxmult: i32 = 250 => (-100000, 100000, 1.0, 0.002, "tuned");
    t_check_lmr: i32 = 1 => (-100000, 100000, 1.0, 0.002, "tuned");
    t_lmp_open: i32 = 480 => (-100000, 100000, 1.0, 0.002, "tuned");
    t_malus: i32 = 100 => (-100000, 100000, 1.0, 0.002, "tuned");
    t_opt_time: i32 = 94 => (-100000, 100000, 1.0, 0.002, "tuned");
    t_instab: i32 = 170 => (-100000, 100000, 1.0, 0.002, "tuned");
    t_ord_check: i32 = 24000 => (-100000, 100000, 1.0, 0.002, "tuned");
    t_corr_div: i32 = 95 => (-100000, 100000, 1.0, 0.002, "tuned");
    t_hist_prune: i32 = 5000 => (-100000, 100000, 1.0, 0.002, "tuned");
    t_ord_pawn: i32 = 400 => (-100000, 100000, 1.0, 0.002, "tuned");
}

// Fixed ordering offsets, never tuned.
pub const DEFAULT_SORT_LOSING_CAPTURE: i32 = 0;
pub const DEFAULT_SORT_QUIET: i32 = 0;

/// Rewrites the default of every parameter-table row that `new_default` names,
/// leaving all other bytes of `source` (line endings included) untouched.
/// Returns the new source and how many rows changed.
pub fn rewrite_table_defaults(
    source: &str,
    new_default: impl Fn(&str) -> Option<i64>,
) -> (String, usize) {
    let mut out = String::with_capacity(source.len());
    let mut changed = 0;
    for line in source.split_inclusive('\n') {
        match rewrite_row(line, &new_default) {
            Some(row) => {
                out.push_str(&row);
                changed += 1;
            }
            None => out.push_str(line),
        }
    }
    (out, changed)
}

fn rewrite_row(line: &str, new_default: &impl Fn(&str) -> Option<i64>) -> Option<String> {
    let (head, rest) = line.split_once(" = ")?;
    let name = head.split(':').next()?.trim();
    if name.is_empty() || !name.bytes().all(|b| b.is_ascii_alphanumeric() || b == b'_') {
        return None;
    }
    let value = new_default(name)?;
    let end = rest.find(" =>").or_else(|| rest.find(';'))?;
    rest[..end].trim().replace('_', "").parse::<i64>().ok()?;
    Some(format!("{head} = {value}{}", &rest[end..]))
}

/// (name, value when up, value when down); setting i goes up for the side whose bit i is set.
const FACTORS: &[(&str, i32, i32)] = &[
    ("r_killers", 1, 0),
    ("r_countermove", 1, 0),
    ("r_lowply", 1, 0),
    ("r_evaldiff", 1, 0),
    ("r_hind_ext", 1, 0),
    ("r_hind_red", 1, 0),
    ("r_smallpc", 1, 0),
    ("r_checkext", 1, 0),
    ("r_farslider", 1, 0),
    ("r_ttshort_up", 1, 0),
    ("r_ttshort_low", 1, 0),
    ("r_childverify", 1, 0),
    ("r_smooth", 1, 0),
    ("r_statcmp", 1, 0),
    ("r_ttpvfail", 1, 0),
    ("r_oppbound", 1, 0),
    ("r_ttmh_lmr", 1, 0),
    ("r_shallow", 1, 0),
    ("r_relmr_credit", 1, 0),
    ("r_ttcut_prior", 1, 0),
    ("r_ttcut_malus", 1, 0),
    ("r_priorcap", 1, 0),
    ("r_pvcredit", 1, 0),
    ("r_recap_see", 1, 0),
    ("r_checkorder_see", 1, 0),
    ("r_rfp_ttpv", 1, 0),
    ("r_nullimpr", 1, 0),
    ("r_improving4", 1, 0),
    ("r_capto", 1, 0),
    ("r_fromto", 1, 0),
    ("r_threat_lmr", 1, 0),
    ("r_nmp_opp", 1, 0),
    ("t_corr_np", 44, 24),
    ("t_corr_opp", 18, -2),
    ("t_corr_min", 31, 15),
    ("t_corr_mat", 25, 9),
    ("t_corr_lm", 26, 10),
    ("t_escape", 64, 16),
    ("t_decay", 900, 540),
    ("t_sortlim", 5000, 2200),
    ("probcut_min_depth", 6, 4),
    ("nmp_min_depth", 4, 2),
    ("hlp_max_depth", 5, 3),
    ("hlp_min_moves", 5, 3),
    ("lmr_cutoff_thresh", 3, 1),
    ("t_se_depth", 7, 5),
    ("t_verify", 99, 12),
    ("t_qs_even", 5, 3),
    ("aspiration_fail_mult", 6, 3),
    ("t_effort", 975, 945),
    ("t_prior", 75, 25),
    ("t_cw_two", 880, 540),
    ("t_cw_four", 560, 260),
    ("t_ttmh_se", 250, 100),
    ("t_maxmult", 310, 200),
    ("t_check_lmr", 2, 0),
    ("t_lmp_open", 620, 380),
    ("t_malus", 125, 75),
    ("pawn_history_malus_scale", 16, 2),
    ("aspiration_window", 58, 32),
    ("t_opt_time", 104, 84),
    ("t_instab", 240, 100),
    ("t_ord_check", 34000, 16000),
    ("t_corr_div", 120, 78),
    ("t_hist_prune", 6200, 4100),
    ("t_ord_pawn", 520, 280),
];

pub fn factor_bit(seed: u64, i: usize) -> bool {
    let mut z = seed.wrapping_add((i as u64 + 1).wrapping_mul(0x9E3779B97F4A7C15));
    z = (z ^ (z >> 30)).wrapping_mul(0xBF58476D1CE4E5B9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94D049BB133111EB);
    (z ^ (z >> 31)) & 1 == 1
}

/// TUNE=<seed>:<+|-> sets every factor to one of its two values; the other side gets the opposite ones.
pub fn init_from_env() {
    let Ok(v) = std::env::var("TUNE") else { return };
    let (seed, side) = v.split_once(':').expect("TUNE=<seed>:<+|->");
    let seed: u64 = seed.parse().expect("seed");
    for (i, &(name, up, down)) in FACTORS.iter().enumerate() {
        let v = if factor_bit(seed, i) == (side == "+") { up } else { down };
        cell(name).store(v, std::sync::atomic::Ordering::Relaxed);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A default outside its own range makes the first SPSA perturbation clamp
    /// both candidates to the same wrong side.
    #[test]
    fn search_param_specs_have_valid_ranges_and_defaults() {
        for spec in TUNABLE_PARAM_SPECS {
            assert!(
                spec.min <= spec.default && spec.default <= spec.max,
                "{}: default {} outside [{}, {}]",
                spec.name,
                spec.default,
                spec.min,
                spec.max
            );
            assert_eq!(spec.clamp_value(spec.min - 1000), spec.min);
            assert_eq!(spec.clamp_value(spec.max + 1000), spec.max);
        }
    }

    #[test]
    fn test_params_default() {
        assert!(
            TUNABLE_PARAM_SPECS
                .iter()
                .any(|spec| spec.name == "delta_margin")
        );
        assert!(
            !TUNABLE_PARAM_SPECS
                .iter()
                .any(|spec| spec.name == "nmp_reduction")
        );
    }

    #[test]
    fn rewrite_table_defaults_touches_only_named_rows() {
        let src = "    a: i32 = -5 => (1, 2, 1.0, 0.002, \"x = 1;\");\r\n    b = 1_000;\n    let c = 3;\n";
        let (out, n) = rewrite_table_defaults(src, |name| match name {
            "a" => Some(7),
            "b" => Some(-2),
            "c" => Some(9),
            _ => None,
        });
        assert_eq!(n, 2);
        assert_eq!(
            out,
            "    a: i32 = 7 => (1, 2, 1.0, 0.002, \"x = 1;\");\r\n    b = -2;\n    let c = 3;\n"
        );
    }
}
