//! Adaptive prediction bands with delayed, possibly missing feedback.
//!
//! [`BandCalibrator`] owns a separate state per horizon. Issue the original
//! lower bound, point forecast and upper bound together. A common location
//! shift tracks the mean residual of the original point. Two corrections
//! expand the shifted bounds independently by `step * (miss - target)` on
//! feedback. Misses are strict comparisons against the **issued** bounds.
//! Negative corrections can shrink a band to an empty interval (`lower >
//! upper`); callers should explicitly handle such forecasts.
//!
//! Feedback is applied in arrival order. Group correlated observations into
//! a single [`BandCalibrator::update_block`] to give their mean residual and
//! miss fractions one step, regardless of the block size. Set rates separately
//! for each horizon in units of blocks. Mark missing labels explicitly; they
//! retire receipts without contributing to any average. Selective missingness,
//! delay and dependence can all affect coverage. There is no finite-sample,
//! conditional or delayed coverage guarantee.
//!
//! ```
//! use hessboost::conformal::online::bands::{BandCalibrator, BandParams};
//! # fn main() -> hessboost::error::Result<()> {
//! let fast = BandParams::new(0.1, 0.1, 0.05, 0.05, 0.2)?;
//! let slow = BandParams::new(0.1, 0.1, 0.01, 0.02, 0.05)?;
//! let mut bands = BandCalibrator::new(42, &[fast, slow])?;
//! bands.predict(1, 0., 1., 3.)?;
//! bands.predict(1, 2., 3., 4.)?;
//! let mut restored = BandCalibrator::decode(&bands.encode()?)?;
//! let open: Vec<_> = restored.pending().collect();
//! restored.update_block(&[(open[1], Some(5.)), (open[0], None)])?;
//! assert_eq!(restored.pending().len(), 0);
//! # Ok(())
//! # }
//! ```

use std::collections::{BTreeMap, BTreeSet};

use serde::{Deserialize, Serialize};

use crate::check::{ensure, positive, unit};
use crate::conformal::Interval;
use crate::error::{HessboostError, Result};

/// Tail targets, correction steps in label units and a location smoothing rate.
#[derive(Clone, Copy, Debug, Serialize)]
pub struct BandParams {
    lower_alpha: f64,
    upper_alpha: f64,
    lower_step: f64,
    upper_step: f64,
    bias_rate: f64,
}

impl BandParams {
    /// Positive tail targets summing to less than one, positive finite
    /// steps and a bias rate in `[0, 1]` (zero disables location tracking).
    pub fn new(
        lower_alpha: f64,
        upper_alpha: f64,
        lower_step: f64,
        upper_step: f64,
        bias_rate: f64,
    ) -> Result<Self> {
        positive("lower_alpha", lower_alpha)?;
        positive("upper_alpha", upper_alpha)?;
        ensure(
            "alpha",
            lower_alpha + upper_alpha < 1.0,
            "tail targets must sum to less than one",
        )?;
        positive("lower_step", lower_step)?;
        positive("upper_step", upper_step)?;
        unit("bias_rate", bias_rate)?;
        Ok(Self {
            lower_alpha,
            upper_alpha,
            lower_step,
            upper_step,
            bias_rate,
        })
    }
}

impl<'de> Deserialize<'de> for BandParams {
    fn deserialize<D: serde::Deserializer<'de>>(d: D) -> std::result::Result<Self, D::Error> {
        #[derive(Deserialize)]
        #[serde(deny_unknown_fields)]
        struct Params {
            lower_alpha: f64,
            upper_alpha: f64,
            lower_step: f64,
            upper_step: f64,
            bias_rate: f64,
        }
        let p = Params::deserialize(d)?;
        Self::new(
            p.lower_alpha,
            p.upper_alpha,
            p.lower_step,
            p.upper_step,
            p.bias_rate,
        )
        .map_err(serde::de::Error::custom)
    }
}

/// Corrections currently applied to one horizon.
#[derive(Debug, Clone, Copy, Default, Serialize, Deserialize, PartialEq)]
#[serde(deny_unknown_fields)]
#[non_exhaustive]
pub struct Corrections {
    /// Added to the point and both bounds.
    pub bias: f64,
    /// Subtracted from the shifted lower bound.
    pub lower: f64,
    /// Added to the shifted upper bound.
    pub upper: f64,
}

impl Corrections {
    fn finite(self) -> bool {
        self.bias.is_finite() && self.lower.is_finite() && self.upper.is_finite()
    }
}

#[derive(Debug, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
struct Horizon {
    params: BandParams,
    corrections: Corrections,
}

/// An issued band, valid once in the originating stream (including after restore).
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct BandForecast {
    stream: u64,
    index: u64,
    horizon: usize,
    original: f64,
    shifted: f64,
    lower: f64,
    upper: f64,
}

impl BandForecast {
    /// Zero-based index across horizons. Persist this with external label keys.
    pub fn index(self) -> u64 {
        self.index
    }

    /// Horizon index used to issue this band.
    pub fn horizon(self) -> usize {
        self.horizon
    }

    /// Bias-adjusted point forecast.
    pub fn point(self) -> f64 {
        self.shifted
    }

    /// Issued bounds, including any negative corrections.
    pub fn interval(self) -> Interval<f64> {
        Interval {
            lower: self.lower,
            upper: self.upper,
        }
    }
}

/// Mutable stream of bands. Retains each receipt until explicitly resolved.
#[derive(Debug)]
pub struct BandCalibrator {
    stream: u64,
    next: u64,
    horizons: Vec<Horizon>,
    pending: BTreeMap<u64, BandForecast>,
}

impl BandCalibrator {
    /// Supply a unique application-assigned stream ID and one parameter set
    /// per horizon, indexed from zero. Avoid reusing IDs across resets or
    /// running two writers from one checkpoint.
    pub fn new(stream: u64, horizons: &[BandParams]) -> Result<Self> {
        ensure(
            "horizons",
            !horizons.is_empty(),
            "at least one horizon is required",
        )?;
        Ok(Self {
            stream,
            next: 0,
            horizons: horizons
                .iter()
                .map(|&params| Horizon {
                    params,
                    corrections: Corrections::default(),
                })
                .collect(),
            pending: BTreeMap::new(),
        })
    }

    /// The pending forecasts in issue order, including restored receipts.
    pub fn pending(&self) -> impl ExactSizeIterator<Item = BandForecast> + '_ {
        self.pending.values().copied()
    }

    /// Current location shift and independent outward corrections.
    pub fn corrections(&self, horizon: usize) -> Result<Corrections> {
        self.horizons
            .get(horizon)
            .map(|h| h.corrections)
            .ok_or_else(|| HessboostError::invalid_param("horizon", "index out of range"))
    }

    /// Issue a band. The input bounds must be ordered and all inputs finite.
    /// The point may be outside the band (e.g. a mean in a skewed distribution).
    pub fn predict(
        &mut self,
        horizon: usize,
        lower: f64,
        point: f64,
        upper: f64,
    ) -> Result<BandForecast> {
        let c = self.corrections(horizon)?;
        if !lower.is_finite() || !point.is_finite() || !upper.is_finite() || lower > upper {
            return Err(HessboostError::invalid_data(
                "band",
                "expected finite forecasts and lower <= upper",
            ));
        }
        let f = BandForecast {
            stream: self.stream,
            index: self.next,
            horizon,
            original: point,
            shifted: point + c.bias,
            lower: lower + c.bias - c.lower,
            upper: upper + c.bias + c.upper,
        };
        ensure(
            "band",
            f.lower.is_finite() && f.upper.is_finite() && f.shifted.is_finite(),
            "corrected forecast overflow",
        )?;
        self.next = self
            .next
            .checked_add(1)
            .ok_or_else(|| HessboostError::invalid_param("forecast", "issue counter exhausted"))?;
        self.pending.insert(f.index, f);
        Ok(f)
    }

    /// Resolve one receipt with its observed label, or `None` for a missing label.
    pub fn update(&mut self, forecast: BandForecast, label: Option<f64>) -> Result<()> {
        self.update_block(&[(forecast, label)])
    }

    /// Resolve one nonempty block from a single horizon, atomically.
    /// The bias moves `bias_rate` of the way toward the block's mean raw
    /// residual `label - original_point`. All-missing blocks only retire receipts.
    pub fn update_block(&mut self, block: &[(BandForecast, Option<f64>)]) -> Result<()> {
        let &(first, _) = block
            .first()
            .ok_or_else(|| HessboostError::invalid_param("block", "must not be empty"))?;
        let mut seen = BTreeSet::new();
        let mut n = 0;
        let (mut low, mut high, mut residual) = (0usize, 0usize, 0.0);
        let mut c = self.corrections(first.horizon)?;
        let p = self.horizons[first.horizon].params;
        for &(f, y) in block {
            ensure(
                "forecast",
                f.horizon == first.horizon
                    && self.pending.get(&f.index) == Some(&f)
                    && seen.insert(f.index),
                "expected distinct pending forecasts from one horizon",
            )?;
            if let Some(y) = y {
                if !y.is_finite() {
                    return Err(HessboostError::invalid_data("label", "must be finite"));
                }
                n += 1usize;
                low += usize::from(y < f.lower);
                high += usize::from(y > f.upper);
                if p.bias_rate > 0.0 {
                    let part = 1.0 / n as f64;
                    residual = residual * (1.0 - part) + (y - f.original) * part;
                }
            }
        }
        if n > 0 {
            c.bias = (1.0 - p.bias_rate) * c.bias + p.bias_rate * residual;
            c.lower += p.lower_step * (low as f64 / n as f64 - p.lower_alpha);
            c.upper += p.upper_step * (high as f64 / n as f64 - p.upper_alpha);
            ensure("block", c.finite(), "correction overflow")?;
            self.horizons[first.horizon].corrections = c;
        }
        for index in seen {
            self.pending.remove(&index);
        }
        Ok(())
    }

    /// Versioned JSON containing all configuration, state and unresolved
    /// forecasts. Protect it as you would the original predictions.
    pub fn encode(&self) -> Result<Vec<u8>> {
        #[derive(Serialize)]
        struct Snapshot<'a> {
            version: u8,
            stream: u64,
            next: u64,
            horizons: &'a [Horizon],
            pending: Vec<BandForecast>,
        }
        Ok(serde_json::to_vec(&Snapshot {
            version: 1,
            stream: self.stream,
            next: self.next,
            horizons: &self.horizons,
            pending: self.pending().collect(),
        })?)
    }

    /// Resume from [`Self::encode`], checking version, configuration,
    /// dimensions, stream identity, issue indices and receipt uniqueness.
    pub fn decode(bytes: &[u8]) -> Result<Self> {
        #[derive(Deserialize)]
        #[serde(deny_unknown_fields)]
        struct Snapshot {
            version: u8,
            stream: u64,
            next: u64,
            horizons: Vec<Horizon>,
            pending: Vec<BandForecast>,
        }
        let s: Snapshot = serde_json::from_slice(bytes)?;
        if s.version != 1
            || s.horizons.is_empty()
            || s.horizons.iter().any(|h| {
                !h.corrections.finite() || (h.params.bias_rate == 0.0 && h.corrections.bias != 0.0)
            })
        {
            return Err(HessboostError::model_format("invalid band checkpoint"));
        }
        let mut pending = BTreeMap::new();
        for f in s.pending {
            if f.stream != s.stream
                || f.horizon >= s.horizons.len()
                || f.index >= s.next
                || pending.contains_key(&f.index)
            {
                return Err(HessboostError::model_format("invalid pending band"));
            }
            pending.insert(f.index, f);
        }
        Ok(Self {
            stream: s.stream,
            next: s.next,
            horizons: s.horizons,
            pending,
        })
    }
}
