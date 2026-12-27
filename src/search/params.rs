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
    hlp_max_depth: usize = 4 => (1, 8, 1.0, 0.002, "History leaf pruning maximum depth");
    hlp_min_moves: usize = 5 => (1, 16, 1.0, 0.002, "History leaf pruning minimum move count");
    hlp_history_reduce: i32 = 300 => (-2000, 2000, 64.0, 0.002, "History threshold for extra late-move reduction");
    hlp_history_leaf: i32 = 0 => (-2000, 2000, 64.0, 0.002, "History threshold for pruning leaf moves");
    lmp_base: usize = 2 => (1, 12, 1.0, 0.002, "Late move pruning base");
    lmp_depth_mult: usize = 1 => (0, 6, 1.0, 0.002, "Late move pruning depth multiplier");
    aspiration_window: i32 = 28 => (8, 256, 8.0, 0.002, "Initial aspiration window");
    aspiration_fail_mult: i32 = 3 => (2, 8, 1.0, 0.002, "Aspiration fail expansion multiplier");
    aspiration_max_window: i32 = 1000 => (256, 4000, 64.0, 0.002, "Maximum aspiration window");
    rfp_max_depth: usize = 14 => (1, 20, 1.0, 0.002, "Reverse futility maximum depth");
    rfp_mult_tt: i32 = 96 => (1, 256, 4.0, 0.002, "Reverse futility TT multiplier");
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
    history_bonus_sub: i32 = 150 => (0, 1024, 16.0, 0.002, "History bonus subtraction");
    history_bonus_cap: i32 = 1330 => (64, 8192, 64.0, 0.002, "History bonus cap");
    history_max_gravity: i32 = 16384 => (1024, 32768, 256.0, 0.002, "History gravity clamp");
    pawn_history_bonus_scale: i32 = 2 => (0, 8, 1.0, 0.002, "Pawn history bonus scale");
    pawn_history_malus_scale: i32 = 9 => (0, 64, 4.0, 0.002, "Pawn history malus scale, in sixteenths");
    delta_margin: i32 = 306 => (0, 512, 8.0, 0.002, "Quiescence delta pruning margin");
    t_l_off: i32 = -400 => (-100000, 100000, 1.0, 0.002, "tuned");
    t_l_mul: i32 = 100 => (-100000, 100000, 1.0, 0.002, "tuned");
    t_l_nonimp: i32 = 1024 => (-100000, 100000, 1.0, 0.002, "tuned");
    t_l_ttcap: i32 = 1024 => (-100000, 100000, 1.0, 0.002, "tuned");
    t_l_cut: i32 = 1024 => (-100000, 100000, 1.0, 0.002, "tuned");
    t_l_hist: i32 = 4096 => (-100000, 100000, 1.0, 0.002, "tuned");
    t_l_cont: i32 = 6144 => (-100000, 100000, 1.0, 0.002, "tuned");
    t_l_corr: i32 = 15185 => (-100000, 100000, 1.0, 0.002, "tuned");
    t_l_cutoff: i32 = 1024 => (-100000, 100000, 1.0, 0.002, "tuned");
    t_l_alln: i32 = 1024 => (-100000, 100000, 1.0, 0.002, "tuned");
    t_l_check: i32 = 1024 => (-100000, 100000, 1.0, 0.002, "tuned");
    t_l_shuf: i32 = 1024 => (-100000, 100000, 1.0, 0.002, "tuned");
    t_l_evade: i32 = 1024 => (-100000, 100000, 1.0, 0.002, "tuned");
    t_l_ttpv: i32 = 0 => (-100000, 100000, 1.0, 0.002, "tuned");
    t_pace_q: i32 = 130 => (-100000, 100000, 1.0, 0.002, "tuned");
    t_pace_m: i32 = 110 => (-100000, 100000, 1.0, 0.002, "tuned");
    t_pace_s: i32 = 70 => (-100000, 100000, 1.0, 0.002, "tuned");
    t_mtg: i32 = 112 => (-100000, 100000, 1.0, 0.002, "tuned");
    t_plyexp: i32 = 461 => (-100000, 100000, 1.0, 0.002, "tuned");
    t_k: i32 = 51 => (-100000, 100000, 1.0, 0.002, "tuned");
    t_center: i32 = 1215 => (-100000, 100000, 1.0, 0.002, "tuned");
    t_effort_f: i32 = 76 => (-100000, 100000, 1.0, 0.002, "tuned");
    t_proact: i32 = 50 => (-100000, 100000, 1.0, 0.002, "tuned");
    t_h_main: i32 = 100 => (-100000, 100000, 1.0, 0.002, "tuned");
    t_h_ft: i32 = 100 => (-100000, 100000, 1.0, 0.002, "tuned");
    t_h_cont: i32 = 100 => (-100000, 100000, 1.0, 0.002, "tuned");
    t_h_malus: i32 = 100 => (-100000, 100000, 1.0, 0.002, "tuned");
    t_h_capmalus: i32 = 125 => (-100000, 100000, 1.0, 0.002, "tuned");
    t_h_pv: i32 = 0 => (-100000, 100000, 1.0, 0.002, "tuned");
    r_malus_decay: i32 = 0 => (-100000, 100000, 1.0, 0.002, "tuned");
    t_h_prior: i32 = 50 => (-100000, 100000, 1.0, 0.002, "tuned");
    t_att: i32 = 18 => (-100000, 100000, 1.0, 0.002, "tuned");
    t_c_hist: i32 = 8 => (-100000, 100000, 1.0, 0.002, "tuned");
    t_c_quiet: i32 = 8 => (-100000, 100000, 1.0, 0.002, "tuned");
    t_c_see: i32 = -18 => (-100000, 100000, 1.0, 0.002, "tuned");
    t_c_att: i32 = 1 => (-100000, 100000, 1.0, 0.002, "tuned");
    t_ch_rate: i32 = 100 => (-100000, 100000, 1.0, 0.002, "tuned");
    t_ch_lm: i32 = 64 => (-100000, 100000, 1.0, 0.002, "tuned");
    t_corr_div: i32 = 95 => (-100000, 100000, 1.0, 0.002, "tuned");
    t_corr_lm: i32 = 18 => (-100000, 100000, 1.0, 0.002, "tuned");
    t_se_hist: i32 = 150 => (-100000, 100000, 1.0, 0.002, "tuned");
    t_se_win: i32 = 4 => (-100000, 100000, 1.0, 0.002, "tuned");
    t_se_double: i32 = 2 => (-100000, 100000, 1.0, 0.002, "tuned");
    t_se_dep: i32 = 50 => (-100000, 100000, 1.0, 0.002, "tuned");
    t_share_top: i32 = 79 => (-100000, 100000, 1.0, 0.002, "tuned");
    t_share_low: i32 = 69 => (-100000, 100000, 1.0, 0.002, "tuned");
    t_iir_all: i32 = 2 => (-100000, 100000, 1.0, 0.002, "tuned");
    t_lmp_open: i32 = 500 => (-100000, 100000, 1.0, 0.002, "tuned");
    t_corr_opp: i32 = 22 => (-100000, 100000, 1.0, 0.002, "tuned");
    t_fall: i32 = 150 => (-100000, 100000, 1.0, 0.002, "tuned");
    t_deeper: i32 = 43 => (-100000, 100000, 1.0, 0.002, "tuned");
    t_hind: i32 = 173 => (-100000, 100000, 1.0, 0.002, "tuned");
    t_rfp_beta: i32 = 2 => (-100000, 100000, 1.0, 0.002, "tuned");
    t_tt_keep: i32 = 4 => (-100000, 100000, 1.0, 0.002, "tuned");
    t_nmp_imp: i32 = 47 => (-100000, 100000, 1.0, 0.002, "tuned");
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
    ("t_l_off", -100, -700),
    ("t_l_mul", 118, 84),
    ("t_l_nonimp", 1500, 600),
    ("t_l_ttcap", 1500, 600),
    ("t_l_cut", 1700, 700),
    ("t_l_hist", 5400, 3100),
    ("t_l_cont", 8200, 4600),
    ("t_l_corr", 20000, 11000),
    ("t_l_cutoff", 1500, 600),
    ("t_l_alln", 1500, 600),
    ("t_l_check", 1600, 500),
    ("t_l_shuf", 1700, 400),
    ("t_l_evade", 1700, 500),
    ("t_l_ttpv", 600, -300),
    ("t_pace_q", 168, 105),
    ("t_pace_m", 140, 88),
    ("t_pace_s", 95, 58),
    ("t_mtg", 140, 85),
    ("t_plyexp", 540, 390),
    ("t_k", 70, 36),
    ("t_center", 1600, 850),
    ("t_effort_f", 88, 64),
    ("t_proact", 65, 38),
    ("t_h_main", 130, 76),
    ("t_h_ft", 130, 76),
    ("t_h_cont", 130, 76),
    ("t_h_malus", 125, 80),
    ("t_h_capmalus", 160, 95),
    ("t_h_pv", 1, -1),
    ("r_malus_decay", 1, 0),
    ("t_h_prior", 70, 35),
    ("t_att", 23, 12),
    ("t_c_hist", 11, 6),
    ("t_c_quiet", 16, 5),
    ("t_c_see", 10, -60),
    ("t_c_att", 2, 0),
    ("t_ch_rate", 140, 70),
    ("t_ch_lm", 100, 40),
    ("t_corr_div", 118, 76),
    ("t_corr_lm", 26, 10),
    ("t_se_hist", 220, 100),
    ("t_se_win", 5, 3),
    ("t_se_double", 3, 1),
    ("t_se_dep", 58, 42),
    ("t_share_top", 87, 71),
    ("t_share_low", 78, 60),
    ("t_iir_all", 1, 2),
    ("aspiration_window", 36, 21),
    ("t_lmp_open", 600, 410),
    ("history_bonus_sub", 250, 50),
    ("rfp_mult_tt", 108, 84),
    ("t_corr_opp", 30, 14),
    ("t_fall", 190, 115),
    ("t_deeper", 62, 26),
    ("t_hind", 230, 120),
    ("t_rfp_beta", 3, 1),
    ("t_tt_keep", 6, 2),
    ("t_nmp_imp", 80, 14),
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
