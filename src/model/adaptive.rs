//! Adaptive mixtures of scalar predictions from independently fitted models.
//!
//! [`AdaptiveEnsemble`] averages in prediction space. Each half-life tracks
//! each member's exponentially weighted mean loss, initially zero. On feedback
//! it moves that mean a fraction `1 - 2^(-1 / half_life)` toward the new loss.
//! Within a timescale the weights are proportional to `exp(-rate * mean_loss)`;
//! the mixture uses the arithmetic mean of these weight vectors. Larger rates
//! favor the best recent member more strongly. Tune in inverse loss units on a
//! chronological validation stream with realistic feedback delays.
//!
//! Half-lives count **received labels**. Keep the [`Forecast`] until its
//! label arrives; update in arrival order, dropping receipts for missing
//! labels. No clock, retraining, member selection or persistence is implied.
//! Members must predict the same quantity in the same units. Use one ensemble
//! per target. Squared loss also gives Brier weighting for event probabilities.
//!
//! ```
//! use hessboost::model::adaptive::{AdaptiveEnsemble, Score};
//! # fn main() -> hessboost::error::Result<()> {
//! // Replay two recorded forecasts; keep column order fixed throughout.
//! let mut mix = AdaptiveEnsemble::new(2, Score::Squared, 1.0, &[4.0, 32.0])?;
//! let mut first = mix.combine(&[1.0, 3.0])?;
//! let mut second = mix.combine(&[2.0, 4.0])?;
//! assert_eq!(first.value(), 2.0);
//! mix.update(&mut second, 2.0)?;
//! mix.update(&mut first, 1.0)?;
//! assert!(mix.weights()[0] > 0.5);
//! # Ok(())
//! # }
//! ```

use std::sync::Arc;

use super::{BoostedModel, Iterations};
use crate::check::{ensure, positive};
use crate::error::{HessboostError, Result};

/// Per-member loss used when a scalar label arrives.
#[derive(Clone, Copy, Debug)]
#[non_exhaustive]
pub enum Score {
    /// Squared error.
    Squared,
    /// Absolute error.
    Absolute,
    /// Pinball loss at a level strictly between zero and one.
    Pinball(f64),
}

impl Score {
    fn loss(self, prediction: f32, label: f32) -> f64 {
        let error = f64::from(label) - f64::from(prediction);
        match self {
            Self::Squared => error * error,
            Self::Absolute => error.abs(),
            Self::Pinball(alpha) => error * if error >= 0.0 { alpha } else { alpha - 1.0 },
        }
    }
}

/// One issued prediction and the original member values. Can be scored once.
#[derive(Debug)]
pub struct Forecast {
    owner: Arc<()>,
    members: Vec<f32>,
    value: f64,
    scored: bool,
}

impl Forecast {
    /// Weighted prediction at issue time.
    pub fn value(&self) -> f64 {
        self.value
    }

    /// Predictions in member order, before weighting.
    pub fn members(&self) -> &[f32] {
        &self.members
    }
}

#[derive(Debug)]
struct Tracker {
    step: f64,
    losses: Vec<f64>,
}

/// Online weights for a fixed set of scalar forecasters. See the [module](self).
#[derive(Debug)]
pub struct AdaptiveEnsemble {
    models: Vec<BoostedModel>,
    owner: Arc<()>,
    score: Score,
    rate: f64,
    trackers: Vec<Tracker>,
    weights: Vec<f64>,
    scratch: Vec<f64>,
}

impl AdaptiveEnsemble {
    /// Start uniformly for replay using [`Self::combine`]. `rate` and every
    /// half-life must be finite and positive. Supply at least one timescale.
    pub fn new(count: usize, score: Score, rate: f64, half_lives: &[f64]) -> Result<Self> {
        ensure("count", count > 0, "must have at least one member")?;
        positive("rate", rate)?;
        if let Score::Pinball(alpha) = score {
            ensure("alpha", alpha > 0.0 && alpha < 1.0, "must be in (0, 1)")?;
        }
        ensure("half_lives", !half_lives.is_empty(), "must not be empty")?;
        let buffer = |initial| {
            let mut values = Vec::new();
            values.try_reserve_exact(count).map_err(|_| {
                HessboostError::invalid_param("count", "cannot allocate member state")
            })?;
            values.resize(count, initial);
            Ok::<_, HessboostError>(values)
        };
        let mut trackers = Vec::new();
        for &half_life in half_lives {
            positive("half_lives", half_life)?;
            trackers.push(Tracker {
                step: -(-std::f64::consts::LN_2 / half_life).exp_m1(),
                losses: buffer(0.0)?,
            });
        }
        Ok(Self {
            models: Vec::new(),
            owner: Arc::new(()),
            score,
            rate,
            trackers,
            weights: buffer(1.0 / count as f64)?,
            scratch: buffer(0.0)?,
        })
    }

    /// As [`Self::new`], also taking ownership of scalar boosters for
    /// [`Self::predict_row`]. Feature count is checked; the caller is
    /// responsible for consistent column order, encoding and target units.
    pub fn from_models(
        models: Vec<BoostedModel>,
        score: Score,
        rate: f64,
        half_lives: &[f64],
    ) -> Result<Self> {
        let mut ensemble = Self::new(models.len(), score, rate, half_lives)?;
        for model in &models {
            if model.n_outputs() != 1 {
                return Err(HessboostError::incompatible_model(
                    "outputs",
                    "expected scalar boosters",
                ));
            }
            if model.n_features() != models[0].n_features() {
                return Err(HessboostError::incompatible_model(
                    "features",
                    "member widths differ",
                ));
            }
        }
        ensemble.models = models;
        Ok(ensemble)
    }

    /// Current mixture weights, in member order.
    pub fn weights(&self) -> &[f64] {
        &self.weights
    }

    /// Predict one dense row with each booster's [`Iterations::Best`].
    pub fn predict_row(&self, row: &[f32]) -> Result<Forecast> {
        ensure(
            "models",
            !self.models.is_empty(),
            "use from_models to attach boosters",
        )?;
        let members = self
            .models
            .iter()
            .map(|model| model.predict_row(row, Iterations::Best))
            .collect::<Result<_>>()?;
        self.issue(members)
    }

    /// Combine one finite prediction per member, in the original order.
    pub fn combine(&self, members: &[f32]) -> Result<Forecast> {
        if members.len() != self.weights.len() {
            return Err(HessboostError::dimension_mismatch(
                "members",
                self.weights.len(),
                members.len(),
            ));
        }
        self.issue(members.to_vec())
    }

    fn issue(&self, members: Vec<f32>) -> Result<Forecast> {
        if members.iter().any(|x| !x.is_finite()) {
            return Err(HessboostError::invalid_data(
                "members",
                "predictions must be finite",
            ));
        }
        let value = self
            .weights
            .iter()
            .zip(&members)
            .map(|(w, &p)| w * f64::from(p))
            .sum();
        Ok(Forecast {
            owner: Arc::clone(&self.owner),
            members,
            value,
            scored: false,
        })
    }

    /// Score the receipt's original predictions. Foreign or already scored
    /// receipts and nonfinite labels leave both state and receipt unchanged.
    pub fn update(&mut self, forecast: &mut Forecast, label: f32) -> Result<()> {
        ensure(
            "forecast",
            Arc::ptr_eq(&self.owner, &forecast.owner) && !forecast.scored,
            "expected an unscored forecast from this ensemble",
        )?;
        if !label.is_finite() {
            return Err(HessboostError::invalid_data("label", "must be finite"));
        }
        self.weights.fill(0.0);
        let count = self.trackers.len() as f64;
        for tracker in &mut self.trackers {
            let mut best = f64::INFINITY;
            for (mean, &prediction) in tracker.losses.iter_mut().zip(&forecast.members) {
                // Even squared differences of finite f32s fit in f64.
                *mean = (1.0 - tracker.step) * *mean
                    + tracker.step * self.score.loss(prediction, label);
                best = best.min(*mean);
            }
            // Subtract before multiplying: even if a losing exponent tends
            // to -infinity the best member contributes exactly one.
            let mut sum = 0.0;
            for (w, &mean) in self.scratch.iter_mut().zip(&tracker.losses) {
                *w = (-self.rate * (mean - best)).exp();
                sum += *w;
            }
            for (w, &part) in self.weights.iter_mut().zip(&self.scratch) {
                *w += part / sum / count;
            }
        }
        forecast.scored = true;
        Ok(())
    }
}
