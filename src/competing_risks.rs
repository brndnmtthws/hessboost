//! Discrete-time survival boosting for mutually exclusive first events.
//!
//! For example, a unit may fail for one of two reasons or still be running
//! at last observation. Fit one multiclass booster to the conditional outcome
//! in each interval, given survival to its start. Class zero means no event;
//! class `c + 1` means first event of cause `c`. Each subject contributes a
//! row for each observed interval, with a final numeric interval index.
//! This is the discrete-time likelihood with one shared model for all times
//! and causes. A cause's cumulative incidence accounts for the probability
//! of having survived **all** causes so far.
//!
//! # Assumptions and limits
//!
//! Use baseline features available at time zero. Right censoring must be
//! noninformative conditional on these features. Choose endpoints before
//! evaluation; censoring inside an interval discards its partial exposure,
//! which can bias estimates on coarse grids. There is no delayed entry,
//! interval censoring, recurrent event or time-varying covariate support.
//! Split by subject before expansion. The dense expanded design uses up to
//! `subjects × intervals × (features + 1)` values. Row sampling acts on
//! intervals. Use `split_groups` to require distinct subjects per child.
//!
//! ```
//! use hessboost::competing_risks::{CompetingRisks, Observation};
//! use hessboost::objective::Multiclass;
//! use hessboost::prelude::*;
//! # fn main() -> Result<()> {
//! let x = DMatrix::from_dense(&[0., 1., 2., 3.], 4, 1)?;
//! let observations = [
//!     Observation::Event { time: 0.5, cause: 0 },
//!     Observation::Event { time: 2.0, cause: 1 },
//!     Observation::Censored { time: 1.5 },
//!     Observation::Censored { time: 3.0 },
//! ];
//! let params = TrainingParams::builder()
//!     .objective(Objective::Softprob(Multiclass::new(3)?))
//!     .build()?;
//! let fit = CompetingRisks::fit(&params, &x, &observations, &[1., 2.], 5)?;
//! let curve = fit.predict_row(&[1.5], ..)?;
//! let last = &curve[1];
//! assert!((last.survival + last.incidence.iter().sum::<f64>() - 1.).abs() < 1e-12);
//! # Ok(())
//! # }
//! ```

use crate::check::ensure;
use crate::config::TrainingParams;
use crate::data::{DMatrix, FeatureType};
use crate::error::{HessboostError, Result};
use crate::model::{BoostedModel, Iterations};
use crate::objective::Objective;
use crate::training::train;

/// Follow-up of one subject. Time starts at zero.
#[derive(Clone, Copy, Debug)]
#[non_exhaustive]
pub enum Observation {
    /// First event at a finite positive time. Causes are zero-based.
    Event {
        /// Time of the first observed event.
        time: f64,
        /// Index in the incidence and probability vectors.
        cause: usize,
    },
    /// Known event-free through a finite, nonnegative time.
    Censored {
        /// Last observation time.
        time: f64,
    },
}

/// One point on a subject's estimated curve, in probability units.
#[derive(Clone, Debug, PartialEq)]
#[non_exhaustive]
pub struct RiskPoint {
    /// Inclusive right endpoint of the interval.
    pub time: f64,
    /// Probability of no event through this time.
    pub survival: f64,
    /// Probability of a first event in this interval, by cause, from time zero.
    pub probability: Vec<f64>,
    /// Probability of a first event by this time, by cause.
    pub incidence: Vec<f64>,
}

/// A conditional multiclass hazard model and the times its indices represent.
#[derive(Debug)]
pub struct CompetingRisks {
    model: BoostedModel,
    endpoints: Vec<f64>,
}

// The appended interval index and class labels are stored in f32.
const MAX_INDEX: usize = 1 << 24;

fn validate_grid(endpoints: &[f64]) -> Result<()> {
    ensure(
        "endpoints",
        !endpoints.is_empty()
            && endpoints.len() <= MAX_INDEX + 1
            && endpoints.iter().all(|&t| t.is_finite() && t > 0.)
            && endpoints.windows(2).all(|p| p[0] < p[1]),
        "expected 1 to 16777217 strictly increasing, positive finite endpoints",
    )
}

/// Number of fully observed event-free intervals and optional terminal class.
fn exposure(obs: Observation, endpoints: &[f64], causes: usize) -> Result<(usize, Option<usize>)> {
    match obs {
        Observation::Event { time, cause } => {
            if !time.is_finite() || time <= 0. {
                return Err(HessboostError::invalid_data(
                    "time",
                    "event time must be finite and positive",
                ));
            }
            if cause >= causes {
                return Err(HessboostError::invalid_data(
                    "cause",
                    "event cause outside the configured classes",
                ));
            }
            let n = endpoints.partition_point(|&t| t < time);
            Ok((n, (n < endpoints.len()).then_some(cause + 1)))
        }
        Observation::Censored { time } => {
            if !time.is_finite() || time < 0. {
                return Err(HessboostError::invalid_data(
                    "time",
                    "censor time must be finite and nonnegative",
                ));
            }
            Ok((endpoints.partition_point(|&t| t <= time), None))
        }
    }
}

fn expand(
    data: &DMatrix,
    observations: &[Observation],
    endpoints: &[f64],
    causes: usize,
) -> Result<DMatrix> {
    if observations.len() != data.n_rows() {
        return Err(HessboostError::dimension_mismatch(
            "observations",
            data.n_rows(),
            observations.len(),
        ));
    }
    for (input, present) in [
        ("labels", data.labels().is_some()),
        ("label_bounds", data.label_lower_bound().is_some()),
        ("group", data.group().is_some()),
        ("base_margin", data.base_margin().is_some()),
        ("feature_weights", data.feature_weights().is_some()),
    ] {
        if present {
            return Err(HessboostError::invalid_data(
                input,
                "unsupported metadata for competing risks",
            ));
        }
    }
    let too_large = || HessboostError::invalid_data("observations", "expanded matrix too large");
    let cols = data.n_cols().checked_add(1).ok_or_else(too_large)?;
    let mut rows = 0usize;
    let mut supported = false;
    for (r, &obs) in observations.iter().enumerate() {
        let (n, event) = exposure(obs, endpoints, causes)?;
        let count = n + usize::from(event.is_some());
        rows = rows.checked_add(count).ok_or_else(too_large)?;
        supported |= count == endpoints.len() && data.weights().is_none_or(|w| w[r] > 0.);
    }
    if !supported {
        return Err(HessboostError::invalid_data(
            "observations",
            "last interval has no positive-weight observation",
        ));
    }
    if rows > u32::MAX as usize {
        return Err(too_large());
    }
    let mut x = Vec::new();
    x.try_reserve_exact(rows.checked_mul(cols).ok_or_else(too_large)?)
        .map_err(|_| too_large())?;
    let mut labels = Vec::with_capacity(rows);
    let mut weights = Vec::new();
    let mut groups = Vec::new();
    for (r, &obs) in observations.iter().enumerate() {
        let (n, event) = exposure(obs, endpoints, causes)?;
        let start = x.len();
        for (j, class) in std::iter::repeat_n(0, n).chain(event).enumerate() {
            if j == 0 {
                x.extend((0..data.n_cols()).map(|c| data.get(r, c).unwrap_or(f32::NAN)));
            } else {
                x.extend_from_within(start..start + data.n_cols());
            }
            x.push(j as f32);
            labels.push(class as f32);
            if let Some(w) = data.weights() {
                weights.push(w[r]);
            }
            if let Some(ids) = data.split_groups() {
                groups.push(ids[r]);
            }
        }
    }
    let mut types = data.feature_types().to_vec();
    types.push(FeatureType::Numerical);
    let mut matrix = DMatrix::from_dense_vec(x, rows, cols)?
        .with_feature_types(&types)?
        .with_labels(&labels)?;
    if !weights.is_empty() {
        matrix = matrix.with_weights(&weights)?;
    }
    if !groups.is_empty() {
        matrix = matrix.with_split_groups(&groups)?;
    }
    Ok(matrix)
}

impl CompetingRisks {
    /// Fit `multi:softprob` with `num_class = causes + 1` (at least two
    /// causes). Supply a feature matrix without labels, bounds, base margins,
    /// query groups or feature weights. Row weights and split group IDs are
    /// repeated per observed interval. Feature-indexed parameters refer to
    /// the expanded design, whose last column is the interval index.
    ///
    /// Intervals are `(previous_endpoint, endpoint]`, starting at zero.
    /// Events beyond the grid contribute only event-free rows. At least one
    /// positive-weight subject must contribute to the last interval.
    pub fn fit(
        params: &TrainingParams,
        data: &DMatrix,
        observations: &[Observation],
        endpoints: &[f64],
        rounds: usize,
    ) -> Result<Self> {
        validate_grid(endpoints)?;
        let Objective::Softprob(classes) = &params.objective else {
            return Err(HessboostError::invalid_param(
                "objective",
                "competing risks requires multi:softprob",
            ));
        };
        let causes = classes.num_class() - 1;
        ensure(
            "num_class",
            (2..=MAX_INDEX).contains(&causes),
            "expected 2 to 16777216 causes plus one event-free class",
        )?;
        let matrix = expand(data, observations, endpoints, causes)?;
        let model = train(params, &matrix, rounds)?;
        Ok(Self {
            model,
            endpoints: endpoints.to_vec(),
        })
    }

    /// The underlying classifier. Save it using the usual model formats
    /// and store [`Self::endpoints`] and cause ordering alongside it.
    pub fn model(&self) -> &BoostedModel {
        &self.model
    }

    /// Interval endpoints in chronological order.
    pub fn endpoints(&self) -> &[f64] {
        &self.endpoints
    }

    /// Reattach the original grid to a loaded classifier. The caller must
    /// preserve the grid, appended column and class semantics: a plain
    /// `multi:softprob` file cannot identify these.
    pub fn from_model(model: BoostedModel, endpoints: &[f64]) -> Result<Self> {
        validate_grid(endpoints)?;
        if !matches!(model.objective().built_in(), Some(Objective::Softprob(_)))
            || !(3..=MAX_INDEX + 1).contains(&model.n_outputs())
            || model.n_features() < 2
        {
            return Err(HessboostError::incompatible_model(
                "model",
                "expected a competing risks classifier with an interval column",
            ));
        }
        Ok(Self {
            model,
            endpoints: endpoints.to_vec(),
        })
    }

    /// Compute the survival and cumulative incidence curves for one row of
    /// baseline features (`NaN` missing). The interval column is added here.
    /// At each step multiply each conditional event probability by the
    /// preceding survival, then multiply survival by the no-event probability.
    pub fn predict_row(
        &self,
        row: &[f32],
        iterations: impl Into<Iterations>,
    ) -> Result<Vec<RiskPoint>> {
        let width = self.model.n_features() - 1;
        if row.len() != width {
            return Err(HessboostError::dimension_mismatch("row", width, row.len()));
        }
        let iterations = iterations.into();
        let mut input = row.to_vec();
        input.push(0.);
        let mut probabilities = vec![0.; self.model.n_outputs()];
        let mut survival = 1.;
        let mut incidence = vec![0.; probabilities.len() - 1];
        let mut curve = Vec::with_capacity(self.endpoints.len());
        for (j, &time) in self.endpoints.iter().enumerate() {
            input[width] = j as f32;
            self.model
                .predict_row_into(&input, iterations, &mut probabilities)?;
            // Normalize the f32 softmax in f64 before compounding over time.
            let total = probabilities.iter().map(|&x| f64::from(x)).sum::<f64>();
            if !total.is_finite() || total <= 0. || probabilities.iter().any(|&p| p < 0.) {
                return Err(HessboostError::incompatible_model(
                    "probabilities",
                    "invalid conditional probabilities",
                ));
            }
            let mut probability = Vec::with_capacity(incidence.len());
            for (sum, &p) in incidence.iter_mut().zip(&probabilities[1..]) {
                let mass = survival * (f64::from(p) / total);
                *sum += mass;
                probability.push(mass);
            }
            survival *= f64::from(probabilities[0]) / total;
            curve.push(RiskPoint {
                time,
                survival,
                probability,
                incidence: incidence.clone(),
            });
        }
        Ok(curve)
    }
}
