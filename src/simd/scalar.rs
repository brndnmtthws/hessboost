//! Scalar formulas shared by dispatch fallbacks and NEON tails.

use super::{
    BINARY_LOG_LOSS_EPSILON, LOG_LOSS_EPSILON, RowWeights, prediction_floor, sigmoid_scalar,
};
use crate::objective::GradPair;

pub(super) fn logistic_gradient(
    preds: &[f32],
    labels: &[f32],
    weights: Option<&[f32]>,
    scale_pos_weight: f32,
    min_hess: f32,
    out: &mut [GradPair],
    range: std::ops::Range<usize>,
) {
    for index in range {
        let label = labels[index];
        let probability = sigmoid_scalar(preds[index]);
        let mut weight = weights.map_or(1.0, |values| values[index]);
        if label == 1.0 {
            weight *= scale_pos_weight;
        }
        out[index] = GradPair::new(
            (probability - label) * weight,
            (probability * (1.0 - probability)).max(min_hess) * weight,
        );
    }
}

pub(super) fn poisson_gradient(
    preds: &[f32],
    labels: &[f32],
    weights: Option<&[f32]>,
    out: &mut [GradPair],
    range: std::ops::Range<usize>,
) {
    for index in range {
        let weight = weights.map_or(1.0, |values| values[index]);
        let mu = preds[index].exp();
        let y = labels[index];
        out[index] = GradPair::new((mu - y) * weight, (2.0 * mu + y) * weight / 3.0);
    }
}

pub(super) fn gamma_gradient(
    preds: &[f32],
    labels: &[f32],
    weights: Option<&[f32]>,
    scale_pos_weight: f32,
    out: &mut [GradPair],
    range: std::ops::Range<usize>,
) {
    for index in range {
        let label = labels[index];
        let mut weight = weights.map_or(1.0, |values| values[index]);
        if label == 1.0 {
            weight *= scale_pos_weight;
        }
        let p = preds[index].exp();
        let scaled = label / p;
        out[index] = GradPair::new((1.0 - scaled) * weight, (2.0 * scaled + 1.0) / 3.0 * weight);
    }
}

pub(super) fn tweedie_gradient(
    preds: &[f32],
    labels: &[f32],
    weights: Option<&[f32]>,
    rho: f32,
    out: &mut [GradPair],
    range: std::ops::Range<usize>,
) {
    for index in range {
        let weight = weights.map_or(1.0, |values| values[index]);
        let margin = preds[index];
        let label = labels[index];
        let a = label * ((1.0 - rho) * margin).exp();
        let b = ((2.0 - rho) * margin).exp();
        out[index] = GradPair::new((b - a) * weight, (rho * a + (3.0 - rho) * b) * weight / 3.0);
    }
}

/// `(Σ wᵢ·term(i), Σ wᵢ)` over `range`, with unit weights when `weights` is
/// `None`: the accumulation shared by the weighted metric sums.
#[inline]
fn weighted_sum(
    weights: Option<RowWeights<'_>>,
    range: std::ops::Range<usize>,
    term: impl Fn(usize) -> f64,
) -> (f64, f64) {
    let mut sum = 0.0;
    let mut weight_sum = 0.0;
    for index in range {
        let weight = weights.map_or(1.0, |weights| f64::from(weights.get(index)));
        sum += weight * term(index);
        weight_sum += weight;
    }
    (sum, weight_sum)
}

pub(super) fn distance_sum<const SQUARED: bool>(
    preds: &[f32],
    labels: &[f32],
    weights: Option<RowWeights<'_>>,
    range: std::ops::Range<usize>,
) -> (f64, f64) {
    weighted_sum(weights, range, |index| {
        let difference = f64::from(preds[index]) - f64::from(labels[index]);
        if SQUARED {
            difference * difference
        } else {
            difference.abs()
        }
    })
}

pub(super) fn classification_error_sum(
    preds: &[f32],
    labels: &[f32],
    weights: Option<RowWeights<'_>>,
    range: std::ops::Range<usize>,
) -> (f64, f64) {
    let mut wrong = 0.0;
    let mut weight_sum = 0.0;
    for index in range {
        let weight = weights.map_or(1.0, |weights| f64::from(weights.get(index)));
        if (preds[index] > 0.5) != (labels[index] > 0.5) {
            wrong += weight;
        }
        weight_sum += weight;
    }
    (wrong, weight_sum)
}

/// XGBoost's `logloss` term `x·ln(max(y, ε))`, exactly `0` when `x == 0`;
/// `max` keeps a NaN `y` like `std::max(y, eps)`. Out-of-range predictions
/// (e.g. `binary:logitraw` margins) are not clamped to `[0, 1]`.
fn xlogy(x: f64, y: f64) -> f64 {
    if x == 0.0 {
        0.0
    } else {
        let floored = if y < BINARY_LOG_LOSS_EPSILON {
            BINARY_LOG_LOSS_EPSILON
        } else {
            y
        };
        x * floored.ln()
    }
}

/// XGBoost's `logloss` of one `label` and `probability`:
/// `−y·ln(max(p, ε)) − (1 − y)·ln(max(1 − p, ε))`, a zero-coefficient term
/// dropped.
pub(super) fn log_loss_term(label: f64, probability: f64) -> f64 {
    xlogy(-label, probability) + xlogy(-(1.0 - label), 1.0 - probability)
}

pub(super) fn log_loss(
    preds: &[f32],
    labels: &[f32],
    weights: Option<RowWeights<'_>>,
    range: std::ops::Range<usize>,
) -> (f64, f64) {
    weighted_sum(weights, range, |index| {
        log_loss_term(f64::from(labels[index]), f64::from(preds[index]))
    })
}

/// `poisson-nloglik` includes `log(y!)`. Cache common integer counts so
/// scoring another round only needs a lookup. Non-integral labels use Γ.
pub(super) fn log_factorial(y: f32) -> f64 {
    use std::sync::LazyLock;
    static SMALL: LazyLock<[f64; 256]> = LazyLock::new(|| {
        let mut table = [0.0; 256];
        for n in 2..table.len() {
            table[n] = table[n - 1] + (n as f64).ln();
        }
        table
    });
    let n = y as usize;
    if n < SMALL.len() && y == n as f32 {
        SMALL[n]
    } else {
        crate::objective::distributional::special::ln_gamma(f64::from(y) + 1.0)
    }
}

/// Tweedie at power 1 omits the Poisson normalizing constant.
fn poisson_without_constant(y: f64, p: f64) -> f64 {
    if y == 0.0 || p.is_infinite() {
        p
    } else {
        p - y * p.ln()
    }
}

pub(super) fn positive_nloglik<const GAMMA: bool>(
    preds: &[f32],
    labels: &[f32],
    weights: Option<RowWeights<'_>>,
    range: std::ops::Range<usize>,
) -> (f64, f64) {
    weighted_sum(weights, range, |index| {
        let prediction = f64::from(preds[index]).clamp(prediction_floor::<GAMMA>(), f64::INFINITY);
        let label = f64::from(labels[index]);
        if GAMMA {
            label / prediction + prediction.ln()
        } else {
            log_factorial(labels[index]) + poisson_without_constant(label, prediction)
        }
    })
}

pub(super) fn tweedie_nloglik(
    preds: &[f32],
    labels: &[f32],
    weights: Option<RowWeights<'_>>,
    rho: f64,
    range: std::ops::Range<usize>,
) -> (f64, f64) {
    weighted_sum(weights, range, |index| {
        let prediction = f64::from(preds[index]);
        let label = f64::from(labels[index]);
        if rho == 1.0 {
            return poisson_without_constant(label, prediction);
        }
        let first = label * prediction.powf(1.0 - rho) / (1.0 - rho);
        let second = prediction.powf(2.0 - rho) / (2.0 - rho);
        -first + second
    })
}

/// Multiclass log loss over the label `rows` of a row-major `num_class`
/// prediction matrix.
pub(super) fn multiclass_log_loss(
    preds: &[f32],
    labels: &[f32],
    weights: Option<&[f32]>,
    num_class: usize,
    rows: std::ops::Range<usize>,
) -> (f64, f64) {
    weighted_sum(weights.map(RowWeights::from), rows, |row| {
        -f64::from(preds[row * num_class + labels[row] as usize])
            .clamp(LOG_LOSS_EPSILON, 1.0)
            .ln()
    })
}
