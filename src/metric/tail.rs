//! Scoring, calibration and conditional means for `reg:exceedance` ladders.
//!
//! [`TailGrid`] weights the trapezoid rule of `exceedance-brier` by a
//! caller-specified function of the threshold. Use the same grid and weights
//! across models. Zero weight excludes that threshold's contribution. This
//! approximates threshold-weighted CRPS over the observed grid only; no
//! probability curve outside its endpoints is inferred. The scoring weights
//! are independent of [`TrainingParams::exceedance_weight`](crate::config::TrainingParams::exceedance_weight).
//!
//! ```
//! use hessboost::metric::{EvalMetric, tail::{TailGrid, expected_shortfall}};
//! use hessboost::objective::Thresholds;
//! # fn main() -> hessboost::error::Result<()> {
//! let k = Thresholds::new([0., 1., 2.])?;
//! let grid = TailGrid::new(k.clone(), vec![0., 1., 2.])?;
//! let score = EvalMetric::ExceedanceTwCrps(grid).build(3)?;
//! let p = [1., 0.5, 0.25];
//! assert_eq!(score.eval(&p, &[1.], None), 0.3125);
//! assert_eq!(expected_shortfall(&k, &p)?[1], Some(1.75));
//! # Ok(())
//! # }
//! ```

use super::quantile::ExceedanceBrier;
use crate::error::{HessboostError, Result};
use crate::objective::Thresholds;

/// Validated grid for [`super::EvalMetric::ExceedanceTwCrps`].
#[derive(Debug, Clone, PartialEq)]
pub struct TailGrid {
    thresholds: Thresholds,
    weights: Vec<f64>,
}

impl TailGrid {
    /// At least two thresholds and a nonnegative finite weight per threshold
    /// (`exceedance_score_weight`), with positive finite integrated mass.
    pub fn new(thresholds: Thresholds, weights: Vec<f64>) -> Result<Self> {
        let grid = Self {
            thresholds,
            weights,
        };
        grid.metric()?;
        Ok(grid)
    }

    pub(super) fn metric(&self) -> Result<ExceedanceBrier> {
        ExceedanceBrier::new(self.thresholds.clone())?.weighted(&self.weights)
    }

    /// The threshold ladder.
    pub fn thresholds(&self) -> &Thresholds {
        &self.thresholds
    }

    /// Scores' threshold multipliers, before quadrature.
    pub fn weights(&self) -> &[f64] {
        &self.weights
    }
}

/// Weighted calibration in the large at a single threshold. Compare
/// `predicted` with `observed`; equality can hide errors within subgroups.
#[derive(Debug, Copy, Clone, Default)]
#[non_exhaustive]
pub struct Calibration {
    /// Threshold of the event `y >= threshold`.
    pub threshold: f64,
    /// Mean predicted event probability.
    pub predicted: f64,
    /// Empirical frequency of the event.
    pub observed: f64,
    /// Mean squared probability error for this event.
    pub brier: f64,
}

fn check_row(row: &[f32]) -> Result<()> {
    if row.iter().any(|p| !(0.0..=1.0).contains(p)) || row.windows(2).any(|p| p[0] < p[1]) {
        return Err(HessboostError::invalid_data(
            "probabilities",
            "expected nonincreasing probabilities in [0, 1]",
        ));
    }
    Ok(())
}

/// One report per threshold from row-major exceedance probabilities and
/// one finite label per row. Optional nonnegative finite row weights must
/// have positive total mass.
pub fn calibration(
    grid: &Thresholds,
    probabilities: &[f32],
    labels: &[f32],
    weights: Option<&[f32]>,
) -> Result<Vec<Calibration>> {
    let k = grid.values();
    let expected = k
        .len()
        .checked_mul(labels.len())
        .ok_or_else(|| HessboostError::invalid_param("labels", "prediction size overflow"))?;
    if probabilities.len() != expected {
        return Err(HessboostError::dimension_mismatch(
            "probabilities",
            expected,
            probabilities.len(),
        ));
    }
    if let Some(ws) = weights
        && ws.len() != labels.len()
    {
        return Err(HessboostError::dimension_mismatch(
            "weights",
            labels.len(),
            ws.len(),
        ));
    }
    let mut stats: Vec<_> = k
        .iter()
        .map(|&threshold| Calibration {
            threshold,
            ..Calibration::default()
        })
        .collect();
    let mut sum = 0.;
    for (i, (&y, row)) in labels
        .iter()
        .zip(probabilities.chunks_exact(k.len()))
        .enumerate()
    {
        check_row(row)?;
        if !y.is_finite() {
            return Err(HessboostError::invalid_data("labels", "must be finite"));
        }
        let w = weights.map_or(1., |ws| f64::from(ws[i]));
        if !w.is_finite() || w < 0. {
            return Err(HessboostError::invalid_data(
                "weights",
                "must be finite and nonnegative",
            ));
        }
        sum += w;
        for (s, &p) in stats.iter_mut().zip(row) {
            let t = f64::from(u8::from(f64::from(y) >= s.threshold));
            s.predicted += w * f64::from(p);
            s.observed += w * t;
            s.brier += w * (f64::from(p) - t).powi(2);
        }
    }
    if sum == 0. {
        return Err(HessboostError::invalid_data(
            "weights",
            "positive total weight required",
        ));
    }
    for s in &mut stats {
        s.predicted /= sum;
        s.observed /= sum;
        s.brier /= sum;
    }
    Ok(stats)
}

/// Estimate `E[min(Y, last_threshold) | Y >= k_j]` at every threshold in
/// one reverse pass over a row. Returns `None` where the conditioning
/// probability is zero. Assumes linear survival between grid points
/// (equivalently assigns each segment's mass its midpoint for the mean).
/// The last probability is mass at the cap; the severity beyond that point
/// is unidentifiable from a finite grid. Choose the cap accordingly.
pub fn expected_shortfall(grid: &Thresholds, probabilities: &[f32]) -> Result<Vec<Option<f64>>> {
    let k = grid.values();
    if probabilities.len() != k.len() {
        return Err(HessboostError::dimension_mismatch(
            "probabilities",
            k.len(),
            probabilities.len(),
        ));
    }
    check_row(probabilities)?;
    let mut out = vec![None; k.len()];
    let mut mean = k[k.len() - 1];
    for j in (0..k.len()).rev() {
        if probabilities[j] == 0. {
            continue;
        }
        if j + 1 < k.len() {
            let share = f64::from(probabilities[j + 1]) / f64::from(probabilities[j]);
            let mid = k[j].midpoint(k[j + 1]);
            mean = if share == 1. {
                mean
            } else if mid.is_sign_positive() == mean.is_sign_positive() {
                mid + share * (mean - mid)
            } else {
                (1. - share) * mid + share * mean
            };
        }
        out[j] = Some(mean);
    }
    Ok(out)
}
