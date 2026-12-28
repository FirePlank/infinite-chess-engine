//! Reported scores: at +100 the engine, playing itself, scores 75% of the points (wins plus half
//! the draws), and at `cp` it scores `1 / (1 + 3^(-cp / 100))` of them.

use super::MATE_SCORE;
use crate::evaluation::eval_kind::{self, EvalKind};
use crate::game::GameState;

/// Internal score reported as +100, fitted per evaluator on self-play games at 10+0.1. One
/// number each: scaling by position predicts results barely better, and makes the score
/// jump when a trade changes the scale.
pub fn report_scale(game: &GameState) -> i32 {
    match eval_kind::detect(game) {
        EvalKind::Generic => 400,
        EvalKind::Chess => 240,
        EvalKind::Obstocean => 375,
        EvalKind::PawnHorde => 260,
    }
}

/// An internal score on the reported scale, given the root position's [`report_scale`]. Mate
/// scores pass through unchanged.
pub fn report_cp(score: i32, scale: i32) -> i32 {
    if score.abs() > MATE_SCORE {
        return score;
    }
    (score as f64 * 100.0 / scale as f64).round() as i32
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_report_cp_scales_and_keeps_mates() {
        assert_eq!(report_cp(400, 400), 100);
        assert_eq!(report_cp(-150, 300), -50);
        let mate = super::super::MATE_VALUE - 3;
        assert_eq!(report_cp(mate, 400), mate);
        assert_eq!(report_cp(-mate, 400), -mate);
    }

    #[test]
    fn test_scale_follows_the_evaluator() {
        let scale = |variant| {
            let mut game = GameState::new();
            game.setup_variant(variant);
            report_scale(&game)
        };
        assert_eq!(scale(crate::Variant::Classical), 400);
        assert_eq!(scale(crate::Variant::Chess), 240);
        assert_eq!(scale(crate::Variant::Obstocean), 375);
        assert_eq!(scale(crate::Variant::PawnHorde), 260);
    }
}
