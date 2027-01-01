//! Alpha-list regression objectives: quantile (`reg:quantileerror`) and
//! expectile (`reg:expectileerror`) regression, one model output per alpha
//! against the same scalar label.

use super::absolute::residual_scales;
use super::{Expectiles, GradPair, Loss, Quantiles, fit_stump, weighted_label_mean};
use crate::K_RT_EPS_F32;
use crate::config::QuantileKernel;
use crate::error::Result;
use crate::metric::EvalMetric;

/// Bandwidth factor `c` of XGBoost's smoothed quantile score
/// (`kSmoothingScale`).
const SMOOTHING_SCALE: f32 = 0.04;
/// Relative floor of the quantile surrogate curvature `tanh(x)/x`
/// (`kMinSurrogateRatio`).
const MIN_SURROGATE_RATIO: f32 = 3.0e-4;

/// Quantile regression (`reg:quantileerror`) with XGBoost 3.4's
/// automatically scaled, logistic-smoothed pinball score.
///
/// Output `j` estimates the `alpha[j]` quantile of the (single) label. Each
/// gradient call computes, per output, the scale `S_j = (Σ wᵢ √|rᵢⱼ| / Σ
/// wᵢ)²` of the residuals `r = margin − label` and, with `x = r / (0.04 S_j)`,
/// emits `g = w·S_j/2·(tanh x + 1 − 2α_j)` and the majorizing curvature `h =
/// w/(2·0.04)·max(tanh(x)/x, 3e-4)` (`tanh(x)/x = 1` at `x = 0`), all in
/// `f32`. A non-positive scale (e.g. zero total weight) or a zero row weight
/// gives an exactly zero pair.
///
/// The intercept of output `j` is the label's `alpha[j]` step quantile
/// (XGBoost `RadixSelect`). Predictions sort each row's outputs ascending, so
/// reported quantiles never cross; there is no link function.
#[derive(Debug, Clone)]
pub(crate) struct Quantile {
    levels: Quantiles,
    alpha: Vec<f32>,
    kernel: QuantileKernel,
}

impl Quantile {
    /// The loss at the levels `levels`.
    pub(crate) fn from_levels(levels: Quantiles) -> Self {
        Quantile {
            alpha: levels.alpha_f32(),
            levels,
            kernel: QuantileKernel::Logistic,
        }
    }

    pub(crate) fn with_kernel(mut self, kernel: QuantileKernel) -> Self {
        self.kernel = kernel;
        self
    }

    /// The loss at the quantile levels `alpha` (XGBoost `quantile_alpha`).
    ///
    /// # Errors
    ///
    /// `alpha` is empty, has an entry outside `[0, 1]`, or is not ascending.
    #[cfg(test)]
    pub(crate) fn new(alpha: &[f64]) -> Result<Self> {
        Ok(Quantile::from_levels(Quantiles::new(
            alpha.iter().copied(),
        )?))
    }
}

/// One output's smoothed pinball pair for residual `r`, scale `s`, level
/// `alpha`, and row weight `w` (XGBoost `QuantileRegression::GetGradient`).
#[inline]
fn quantile_pair(r: f32, s: f32, alpha: f32, w: f32, kernel: QuantileKernel) -> GradPair {
    if s.is_nan() || s <= 0.0 || w == 0.0 {
        return GradPair::new(0.0, 0.0);
    }
    let x = r / (SMOOTHING_SCALE * s);
    let (slope, at_zero) = match kernel {
        QuantileKernel::Logistic => (x.tanh(), 1.0),
        QuantileKernel::Uniform => (x.clamp(-1., 1.), 1.0),
        QuantileKernel::Epanechnikov => {
            let t = x.clamp(-1., 1.);
            (t * (1.5 - 0.5 * t * t), 1.5)
        }
    };
    let ratio = if x == 0.0 { at_zero } else { slope / x };
    let ratio = ratio.max(MIN_SURROGATE_RATIO);
    let grad = 0.5 * s * (slope + 1.0 - 2.0 * alpha);
    let hess = 0.5 / SMOOTHING_SCALE * ratio;
    GradPair::new(w * grad, w * hess)
}

/// XGBoost `common::Quantile`: linear interpolation on the `(n + 1)α` grid,
/// clamped to the extremes, over the values already sorted ascending. `NaN`
/// for no values. Also each exact leaf's quantile without sample weights
/// ([`LeafEstimation::Exact`](crate::config::LeafEstimation::Exact)).
pub(crate) fn interpolated_quantile(alpha: f32, sorted: &[f32]) -> f32 {
    let Some((&first, &last)) = sorted.first().zip(sorted.last()) else {
        return f32::NAN;
    };
    let alpha = f64::from(alpha);
    let n = sorted.len() as f64;
    if alpha <= 1.0 / (n + 1.0) {
        return first;
    }
    if alpha >= n / (n + 1.0) {
        return last;
    }
    let x = alpha * (n + 1.0);
    let k = x.floor() - 1.0;
    let d = (x - 1.0) - k;
    let v0 = sorted[k as usize];
    let v1 = sorted[k as usize + 1];
    (f64::from(v0) + d * f64::from(v1 - v0)) as f32
}

/// XGBoost `common::WeightedQuantile` of `(value, weight)` pairs in
/// ascending value order: the first value whose `f32` cumulative weight
/// reaches `α · total` (no interpolation), capped at the largest value.
/// `NaN` for no pairs. The weights are non-negative, so the cumulative
/// weight never decreases. Also each exact leaf's quantile with sample
/// weights ([`LeafEstimation::Exact`](crate::config::LeafEstimation::Exact)).
pub(crate) fn weighted_step_quantile<I>(alpha: f32, sorted: I) -> f32
where
    I: IntoIterator<Item = (f32, f32)>,
    I::IntoIter: Clone,
{
    let pairs = sorted.into_iter();
    // XGBoost's inclusive scan: the first pair's weight, then running sums.
    let cumulative = || {
        pairs
            .clone()
            .scan(None, |acc: &mut Option<f32>, (value, weight)| {
                let sum = acc.map_or(weight, |acc| acc + weight);
                *acc = Some(sum);
                Some((value, sum))
            })
    };
    let Some((last, total)) = cumulative().last() else {
        return f32::NAN;
    };
    let thresh = (f64::from(total) * f64::from(alpha)) as f32;
    // `partition_point(|sum| sum < thresh)` over the non-decreasing sums,
    // including its first pair for a NaN threshold.
    #[allow(
        clippy::neg_cmp_op_on_partial_ord,
        reason = "a NaN threshold must select like `partition_point(|sum| sum < thresh)`"
    )]
    let reached = |&(_, sum): &(f32, f32)| !(sum < thresh);
    cumulative().find(reached).map_or(last, |(value, _)| value)
}

/// XGBoost 3.5's intercepts: the first positive-mass value reaching each
/// rank, with the extreme positive-mass values at the endpoints. Share one
/// sorted column and `f64` cumulative weights across all requested levels.
/// Exact leaf refits retain their separate interpolation and weight rules.
pub(super) fn intercepts(labels: &[f32], weights: Option<&[f32]>, levels: &[f32]) -> Vec<f32> {
    let order = crate::data::sort::stable_order(labels);
    if order.is_empty() {
        return vec![0.0; levels.len()];
    }
    let Some(weights) = weights else {
        return levels
            .iter()
            .map(|&a| {
                let rank = (f64::from(a) * order.len() as f64).ceil() as usize;
                labels[order[rank.saturating_sub(1)]]
            })
            .collect();
    };
    let mut total = 0.0;
    let mut cdf = Vec::with_capacity(order.len());
    for i in order {
        let weight = weights[i];
        if weight > 0.0 {
            total += f64::from(weight);
            cdf.push((total, labels[i]));
        }
    }
    let Some(&(_, last)) = cdf.last() else {
        return vec![0.0; levels.len()];
    };
    levels
        .iter()
        .map(|&a| {
            if a == 1.0 {
                return last;
            }
            let rank = f64::from(a) * total;
            let pos = cdf.partition_point(|&(sum, _)| sum < rank);
            cdf[pos].1
        })
        .collect()
}

impl Loss for Quantile {
    fn name(&self) -> &'static str {
        "reg:quantileerror"
    }

    fn n_outputs(&self) -> usize {
        self.alpha.len()
    }

    fn gradient(
        &self,
        preds: &[f32],
        labels: &[f32],
        weights: Option<&[f32]>,
        out: &mut [GradPair],
    ) {
        let k = self.alpha.len();
        let n = labels.len();
        let scales = residual_scales(preds, weights, k, |i, _| labels[i]);
        let alpha = &self.alpha;
        super::rowwise_gradient(
            n,
            k,
            preds,
            labels,
            weights,
            out,
            |preds, labels, weights, out| {
                for (i, (row, out_row)) in preds
                    .chunks_exact(k)
                    .zip(out.chunks_exact_mut(k))
                    .enumerate()
                {
                    let y = labels[i];
                    let w = weights.map_or(1.0, |ws| ws[i]);
                    for j in 0..k {
                        out_row[j] = quantile_pair(row[j] - y, scales[j], alpha[j], w, self.kernel);
                    }
                }
            },
        );
    }

    /// Insertion-sort each row's outputs ascending (XGBoost's non-crossing
    /// `PredTransform`).
    fn pred_transform(&self, preds: &mut [f32]) {
        for row in preds.chunks_exact_mut(self.alpha.len()) {
            for i in 1..row.len() {
                let value = row[i];
                let mut pos = i;
                while pos > 0 && row[pos - 1] > value {
                    row[pos] = row[pos - 1];
                    pos -= 1;
                }
                row[pos] = value;
            }
        }
    }

    /// The identity: XGBoost's quantile `ProbToMargin` is the identity, so
    /// the stored `base_score` is the margin row itself, in output order,
    /// not the sorted prediction.
    fn margins_to_probs(&self, _margins: &mut [f32]) {}

    /// Every output is fitted to the same single label column.
    fn validate_info(&self, info: &crate::data::MetaInfo) -> Result<()> {
        super::check_label_width(info, 1)
    }

    fn base_margins_info(&self, info: &crate::data::MetaInfo) -> Vec<f32> {
        intercepts(info.label_values(), info.weights, &self.alpha)
    }

    fn default_metric(&self) -> EvalMetric {
        EvalMetric::Quantile(self.levels.clone())
    }
}

/// Expectile regression (`reg:expectileerror`), XGBoost's non-crossing
/// multi-expectile parameterization.
///
/// Margins `u` map to predictions `q₀ = u₀`, `q_k = q_{k−1} + 1e-6 +
/// softplus(u_k)`, so expectiles are strictly increasing. With `d_k = q_k −
/// y` and asymmetric weight `a_k = 1 − α_k` for `d_k ≥ 0` (else `α_k`),
/// output `j` gets the diagonal Gauss–Newton pair `g_j = s_j Σ_{k≥j} w a_k
/// d_k`, `h_j = s_j² Σ_{k≥j} w a_k` with chain factor `s₀ = 1`, `s_j =
/// sigmoid(u_j)`, in `f32`.
///
/// The intercept is one Newton step of each expectile loss from the
/// (weighted) label mean, plus the mean, made non-decreasing by a running
/// maximum, then mapped to margins with the inverse softplus gaps.
#[derive(Debug, Clone)]
pub(crate) struct Expectile {
    levels: Expectiles,
    alpha: Vec<f32>,
}

impl Expectile {
    /// The loss at the levels `levels`.
    pub(crate) fn from_levels(levels: Expectiles) -> Self {
        Expectile {
            alpha: levels.alpha_f32(),
            levels,
        }
    }

    /// The loss at the expectile levels `alpha` (XGBoost `expectile_alpha`).
    ///
    /// # Errors
    ///
    /// `alpha` is empty, has an entry outside `[0, 1]`, or is not ascending.
    #[cfg(test)]
    pub(crate) fn new(alpha: &[f64]) -> Result<Self> {
        Ok(Expectile::from_levels(Expectiles::new(
            alpha.iter().copied(),
        )?))
    }
}

/// XGBoost `common::SoftPlus` in `f32`.
#[inline]
fn softplus(x: f32) -> f32 {
    if x > 0.0 {
        x + (-x).exp().ln_1p()
    } else {
        x.exp().ln_1p()
    }
}

/// XGBoost `common::SoftPlusInv` in `f32`, clamping its argument to at least
/// `1e-6`.
#[inline]
fn softplus_inv(x: f32) -> f32 {
    let x = x.max(K_RT_EPS_F32);
    x + (-(-x).exp_m1()).ln()
}

/// Asymmetric squared-loss weight of an expectile residual `diff = q − y`.
#[inline]
fn expectile_scale(diff: f32, alpha: f32) -> f32 {
    if diff >= 0.0 { 1.0 - alpha } else { alpha }
}

impl Loss for Expectile {
    fn name(&self) -> &'static str {
        "reg:expectileerror"
    }

    fn n_outputs(&self) -> usize {
        self.alpha.len()
    }

    fn gradient(
        &self,
        preds: &[f32],
        labels: &[f32],
        weights: Option<&[f32]>,
        out: &mut [GradPair],
    ) {
        let k = self.alpha.len();
        let n = labels.len();
        let alpha = &self.alpha;
        super::rowwise_gradient(
            n,
            k,
            preds,
            labels,
            weights,
            out,
            |preds, labels, weights, out| {
                // Each row's expectiles `q_kk`, rebuilt once per row.
                let mut q = vec![0.0f32; k];
                for (i, (row, out_row)) in preds
                    .chunks_exact(k)
                    .zip(out.chunks_exact_mut(k))
                    .enumerate()
                {
                    let label = labels[i];
                    let w = weights.map_or(1.0, |ws| ws[i]);
                    let mut pred = row[0];
                    for (kk, slot) in q.iter_mut().enumerate() {
                        if kk > 0 {
                            pred += K_RT_EPS_F32 + softplus(row[kk]);
                        }
                        *slot = pred;
                    }
                    for j in 0..k {
                        let mut grad_sum = 0.0f32;
                        let mut hess_sum = 0.0f32;
                        for (&pred, &a) in q[j..].iter().zip(&alpha[j..]) {
                            let diff = pred - label;
                            let scale = expectile_scale(diff, a);
                            grad_sum += scale * diff * w;
                            hess_sum += scale * w;
                        }
                        let chain = if j == 0 {
                            1.0
                        } else {
                            crate::simd::sigmoid_scalar(row[j])
                        };
                        out_row[j] = GradPair::new(chain * grad_sum, chain * chain * hess_sum);
                    }
                }
            },
        );
    }

    /// Rebuild each row's expectiles from the first margin and the softplus
    /// gaps.
    fn pred_transform(&self, preds: &mut [f32]) {
        for row in preds.chunks_exact_mut(self.alpha.len()) {
            let mut pred = row[0];
            for value in &mut row[1..] {
                pred += K_RT_EPS_F32 + softplus(*value);
                *value = pred;
            }
        }
    }

    /// Inverse of [`Expectile::pred_transform`] on one row: each
    /// later entry becomes the inverse softplus of its gap to the previous
    /// prediction, less `1e-6` (XGBoost `ProbToMargin`).
    fn probs_to_margins(&self, scores: &mut [f32]) {
        for j in (1..scores.len()).rev() {
            let gap = scores[j] - scores[j - 1];
            scores[j] = softplus_inv(gap - K_RT_EPS_F32);
        }
    }

    /// Every output is fitted to the same single label column.
    fn validate_info(&self, info: &crate::data::MetaInfo) -> Result<()> {
        super::check_label_width(info, 1)
    }

    fn base_margins_info(&self, info: &crate::data::MetaInfo) -> Vec<f32> {
        let (labels, weights) = (info.label_values(), info.weights);
        let k = self.alpha.len();
        let mean = weighted_label_mean(labels, weights);
        let mut gpair = Vec::with_capacity(labels.len() * k);
        for (i, &y) in labels.iter().enumerate() {
            let diff = mean - y;
            let w = weights.map_or(1.0, |ws| ws[i]);
            for &a in &self.alpha {
                let scale = expectile_scale(diff, a);
                gpair.push(GradPair::new(scale * diff * w, scale * w));
            }
        }
        let mut out = fit_stump(&gpair, k);
        for v in &mut out {
            *v += mean;
        }
        for j in 1..k {
            out[j] = out[j].max(out[j - 1]);
        }
        self.probs_to_margins(&mut out);
        out
    }

    fn default_metric(&self) -> EvalMetric {
        EvalMetric::Expectile(self.levels.clone())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::error::HessboostError;
    use crate::model::Iterations;
    use crate::model::ModelFormat;
    use crate::objective::Objective;
    use crate::objective::{base_margins, gradient_pairs};
    use crate::training::Trainer;

    #[test]
    fn compact_kernel_slopes_and_curvatures() {
        use QuantileKernel::{Epanechnikov, Uniform};
        for (kernel, at_zero, at_half) in [(Uniform, 1., 0.5), (Epanechnikov, 1.5, 0.6875)] {
            let pair = |x| quantile_pair(x * SMOOTHING_SCALE, 1., 0.5, 1., kernel);
            assert_eq!(pair(0.), GradPair::new(0., 12.5 * at_zero));
            assert_eq!(pair(0.5), GradPair::new(0.5 * at_half, 25. * at_half));
            assert_eq!(pair(-0.5).grad, -pair(0.5).grad);
            assert_eq!(pair(2.), GradPair::new(0.5, 6.25));
            assert_eq!(quantile_pair(1., 0., 0.9, 1., kernel), GradPair::default());
        }
    }

    #[test]
    fn alpha_lists_are_validated() {
        for bad in [&[][..], &[0.5, 0.2], &[-0.1], &[1.5], &[f64::NAN]] {
            assert!(Quantile::new(bad).is_err(), "{bad:?}");
            assert!(Expectile::new(bad).is_err(), "{bad:?}");
        }
        // Equal neighbours and both endpoints are allowed.
        assert!(Quantile::new(&[0.0, 0.5, 0.5, 1.0]).is_ok());
        assert!(Expectile::new(&[0.0, 1.0]).is_ok());
    }

    /// With 19 zero residuals and one of −4, the scale is `S = (2/20)² =
    /// 0.01`; the zero residual has `x = 0` (curvature ratio 1) and the
    /// outlier `x = −4/(0.04·0.01) = −10⁴`, whose ratio `10⁻⁴` is floored at
    /// `3e-4`.
    #[test]
    fn quantile_gradient_at_zero_and_saturated_residuals() {
        let obj = Quantile::new(&[0.25]).unwrap();
        let mut labels = vec![0.0f32; 20];
        labels[19] = 4.0;
        let out = gradient_pairs(&obj, &[0.0; 20], &labels, None);
        let s = 0.01f32;
        assert_eq!(out[0], GradPair::new(0.5 * s * (1.0 - 0.5), 12.5));
        let tanh = (-4.0f32 / (SMOOTHING_SCALE * s)).tanh();
        assert_eq!(out[19].grad, 0.5 * s * (tanh + 1.0 - 0.5));
        assert_eq!(out[19].hess, 0.5 / SMOOTHING_SCALE * MIN_SURROGATE_RATIO);
        // The saturated gradient approaches the pinball slope −α (times S).
        assert!((out[19].grad + 0.25 * s).abs() < 1e-8);
    }

    /// All residuals zero → `S = 0` → every pair is exactly zero; a zero row
    /// weight zeroes its pair while the others keep the weighted scale.
    #[test]
    fn quantile_gradient_zero_scale_and_zero_weight() {
        let obj = Quantile::new(&[0.5]).unwrap();
        let out = gradient_pairs(&obj, &[1.0, 2.0], &[1.0, 2.0], None);
        assert!(out.iter().all(|p| *p == GradPair::new(0.0, 0.0)));

        let out = gradient_pairs(&obj, &[1.0, 0.0], &[0.0, 0.0], Some(&[0.0, 2.0]));
        assert_eq!(out[0], GradPair::new(0.0, 0.0));
        // Only the zero-weight row has a residual, so S = 0 for everyone.
        assert_eq!(out[1], GradPair::new(0.0, 0.0));

        let out = gradient_pairs(&obj, &[1.0, 1.0], &[0.0, 0.0], Some(&[0.0, 2.0]));
        assert_eq!(out[0], GradPair::new(0.0, 0.0));
        // S = (2·1 / 2)² = 1, x = 25: grad = 2·½·tanh(25), hess = 2·12.5·tanh(25)/25.
        let t = 25.0f32.tanh();
        assert_eq!(
            out[1],
            GradPair::new(2.0 * (0.5 * (t + 1.0 - 1.0)), 2.0 * (12.5 * (t / 25.0)))
        );
    }

    /// Every output uses its own alpha and its own scale.
    #[test]
    fn quantile_outputs_use_their_own_alpha() {
        let obj = Quantile::new(&[0.1, 0.9]).unwrap();
        let out = gradient_pairs(&obj, &[0.0, 0.0], &[0.0], None);
        // r = 0 on both outputs but S = 0 there too: zero pairs.
        assert_eq!(out, vec![GradPair::default(); 2]);
        let out = gradient_pairs(&obj, &[-10.0, 10.0, 10.0, 10.0], &[0.0, 0.0], None);
        // Output 0 residuals {-10, 10}: gradients of opposite sign around the
        // alpha tilt; output 1 residuals {10, 10}: both at the +x saturation.
        let tilt0 = 1.0 - 2.0 * 0.1f32;
        let tilt1 = 1.0 - 2.0 * 0.9f32;
        assert!(out[0].grad < 0.0 && out[2].grad > 0.0);
        assert_eq!(out[1].grad, out[3].grad);
        assert!((out[1].grad - 0.5 * 10.0 * (1.0 + tilt1)).abs() < 1e-4);
        assert!((out[2].grad - 0.5 * 10.0 * (1.0 + tilt0)).abs() < 1e-4);
    }

    #[test]
    fn quantile_transform_sorts_each_row() {
        let obj = Quantile::new(&[0.1, 0.5, 0.9]).unwrap();
        let mut p = [3.0, 1.0, 2.0, 0.0, 5.0, -1.0];
        obj.pred_transform(&mut p);
        assert_eq!(p, [1.0, 2.0, 3.0, -1.0, 0.0, 5.0]);
    }

    /// Both weighted and unweighted intercepts use the inverse empirical CDF.
    #[test]
    fn quantile_intercepts() {
        let obj = Quantile::new(&[0.1, 0.25, 0.5, 0.9]).unwrap();
        let labels = [4.0f32, 1.0, 3.0, 2.0];
        assert_eq!(base_margins(&obj, &labels, None), vec![1.0, 1.0, 2.0, 4.0]);
        // Sorted weights 1,1,1,5 (labels 1,2,3,4): cdf 1,2,3,8.
        let w = [5.0f32, 1.0, 1.0, 1.0];
        // thresholds 0.8, 2, 4, 7.2 → first cdf ≥ threshold: 1, 2, 4, 4.
        assert_eq!(
            base_margins(&obj, &labels, Some(&w)),
            vec![1.0, 2.0, 4.0, 4.0]
        );
        assert_eq!(base_margins(&obj, &[], None), vec![0.0; 4]);
        assert_eq!(
            intercepts(&labels, Some(&[0.0, 0.0, 1.0, 1.0]), &[0.0, 0.5, 1.0]),
            vec![2.0, 2.0, 3.0]
        );
    }

    #[test]
    fn expectile_transform_is_monotone_and_inverts() {
        let obj = Expectile::new(&[0.1, 0.5, 0.9]).unwrap();
        let mut p = [2.0, -30.0, 3.0];
        obj.pred_transform(&mut p);
        assert_eq!(p[0], 2.0);
        assert!(p[0] < p[1] && p[1] < p[2]);
        let mut scores = [0.5f32, 1.0, 3.0];
        obj.probs_to_margins(&mut scores);
        obj.pred_transform(&mut scores);
        for (a, b) in scores.iter().zip([0.5f32, 1.0, 3.0]) {
            assert!((a - b).abs() < 1e-5, "{scores:?}");
        }
        // Equal prediction-space scores clamp to the minimal gap.
        let mut tied = [1.0f32, 1.0];
        obj.probs_to_margins(&mut tied);
        assert_eq!(tied[1], softplus_inv(K_RT_EPS_F32));
    }

    /// For one output the pair is the asymmetric squared loss; the first
    /// output of a pair also collects the later output's term, the later one
    /// is scaled by `sigmoid(u)`.
    #[test]
    fn expectile_gradient_formulas() {
        let single = Expectile::new(&[0.2]).unwrap();
        let out = gradient_pairs(&single, &[1.0, -1.0], &[0.0, 0.0], Some(&[2.0, 0.0]));
        assert_eq!(out[0], GradPair::new(0.8 * 1.0 * 2.0, 0.8 * 2.0));
        assert_eq!(out[1], GradPair::new(0.0, 0.0));

        let obj = Expectile::new(&[0.2, 0.8]).unwrap();
        let out = gradient_pairs(&obj, &[0.0, 0.0], &[1.0], None);
        let q1 = K_RT_EPS_F32 + softplus(0.0);
        let (d0, d1) = (-1.0f32, q1 - 1.0);
        let (a0, a1) = (0.2f32, if d1 >= 0.0 { 0.2 } else { 0.8 });
        assert_eq!(out[0], GradPair::new(a0 * d0 + a1 * d1, a0 + a1));
        let s = 0.5f32;
        assert_eq!(out[1], GradPair::new(s * (a1 * d1), s * s * a1));
    }

    #[test]
    fn expectile_intercept_is_newton_step_from_mean_then_running_max() {
        let obj = Expectile::new(&[0.5]).unwrap();
        // α = 0.5 is the mean.
        assert_eq!(base_margins(&obj, &[1.0, 2.0, 6.0], None), vec![3.0]);
        let obj = Expectile::new(&[0.1, 0.9]).unwrap();
        let labels = [0.0f32, 0.0, 0.0, 10.0];
        let mut q = base_margins(&obj, &labels, None);
        obj.pred_transform(&mut q);
        // mean 2.5: α=0.1 → residuals {2.5×3 at weight 0.9, −7.5 at 0.1}:
        // step −(6.75 − 0.75)/(2.7 + 0.1) → 2.5 − 2.142857.
        let low = 2.5 - (6.0f64 / 2.8) as f32;
        let high = 2.5 - ((0.75f64 - 6.75) / (0.3 + 0.9)) as f32;
        assert!(
            (q[0] - low).abs() < 1e-6 && (q[1] - high).abs() < 1e-5,
            "{q:?}"
        );
        // A running max keeps equal alphas' intercepts ordered.
        let tied = Expectile::new(&[0.5, 0.5]).unwrap();
        let mut q = base_margins(&tied, &labels, None);
        tied.pred_transform(&mut q);
        assert!(q[1] >= q[0]);
    }

    /// End to end: three quantile outputs train against one label column,
    /// report the averaged `quantile` metric by default, never cross, and
    /// cover increasing label fractions.
    #[test]
    fn multi_quantile_training_is_calibrated_and_ordered() {
        use crate::config::TrainingParams;
        let n = 400;
        let x: Vec<f32> = (0..n).map(|i| i as f32 / n as f32).collect();
        // Deterministic noise with a spread that grows with x.
        let y: Vec<f32> = x
            .iter()
            .enumerate()
            .map(|(i, &v)| v + (1.0 + v) * (((i * 7919) % 1000) as f32 / 1000.0 - 0.5))
            .collect();
        let d = crate::test_support::labeled_dense(&x, n, 1, &y);
        let params = TrainingParams::builder()
            .objective(Objective::Quantile(
                Quantiles::new(vec![0.1, 0.5, 0.9]).unwrap(),
            ))
            .max_depth(3)
            .eta(0.3)
            .build()
            .unwrap();
        let result = Trainer::new(&params, &d, 30)
            .eval(&d, "train")
            .train()
            .unwrap();
        let history = &result.history;
        assert_eq!(history.metrics(), ["quantile"]);
        assert!(history.last().unwrap().values()[0] < history.round(0).unwrap().values()[0]);
        let pred = result.model.predict(&d, Iterations::Best).unwrap();
        assert_eq!((pred.n_rows(), pred.width()), (n, 3));
        let mut below = [0usize; 3];
        for (row, &yi) in pred.rows().zip(&y) {
            assert!(row[0] <= row[1] && row[1] <= row[2], "{row:?}");
            for (count, &q) in below.iter_mut().zip(row) {
                *count += usize::from(yi <= q);
            }
        }
        let frac = below.map(|c| c as f64 / n as f64);
        for (f, alpha) in frac.iter().zip([0.1, 0.5, 0.9]) {
            assert!((f - alpha).abs() < 0.1, "coverage {frac:?}");
        }
    }

    /// XGBoost stores quantile intercepts as margins in output order: the
    /// export-side mapping is the identity, not the sorting transform.
    #[test]
    fn quantile_intercepts_export_unsorted() {
        let obj = Quantile::new(&[0.1, 0.9]).unwrap();
        let mut stored = [10.0f32, 0.0];
        obj.margins_to_probs(&mut stored);
        assert_eq!(stored, [10.0, 0.0]);
    }

    /// An XGBoost-JSON round trip keeps unsorted per-output intercepts where
    /// they are, so margins and sorted predictions are unchanged.
    #[test]
    fn quantile_xgboost_round_trip_keeps_intercept_order() {
        use crate::config::TrainingParams;
        use crate::model::{BoostedModel, Predictions};
        let n = 32;
        let x: Vec<f32> = (0..n).map(|i| i as f32 / n as f32).collect();
        let d = crate::test_support::labeled_dense(&x, n, 1, &x);
        let params = TrainingParams::builder()
            .objective(Objective::Quantile(Quantiles::new(vec![0.1, 0.9]).unwrap()))
            .max_depth(2)
            .build()
            .unwrap();
        let mut model = crate::training::train(&params, &d, 3).unwrap();
        model.set_base_scores(vec![10.0, 0.0]);
        let restored = BoostedModel::decode(
            model.encode(ModelFormat::XgboostJson).unwrap(),
            ModelFormat::XgboostJson,
        )
        .unwrap();
        assert_eq!(restored.base_scores(), [10.0, 0.0]);
        let close = |a: Predictions, b: Predictions| {
            assert_eq!((a.n_rows(), a.width()), (b.n_rows(), b.width()));
            for (x, y) in a.as_slice().iter().zip(b.as_slice()) {
                assert!((x - y).abs() <= 1e-5 * x.abs().max(1.0), "{a:?} vs {b:?}");
            }
        };
        close(
            model.predict_margin(&d, Iterations::Best).unwrap(),
            restored.predict_margin(&d, Iterations::Best).unwrap(),
        );
        close(
            model.predict(&d, Iterations::Best).unwrap(),
            restored.predict(&d, Iterations::Best).unwrap(),
        );
    }

    /// Every alpha output fits the one label column: a label matrix is
    /// refused for the alpha objectives.
    #[test]
    fn alpha_objectives_require_one_label_column() {
        use crate::config::TrainingParams;
        use crate::data::DMatrix;
        use crate::objective::{Expectiles, Objective, Quantiles};
        let d = DMatrix::from_dense(&[0.0, 1.0], 2, 1)
            .unwrap()
            .with_label_matrix(&[0.0, 1.0, 1.0, 2.0], 2)
            .unwrap();
        for objective in [
            Objective::Quantile(Quantiles::new([0.1, 0.9]).unwrap()),
            Objective::Expectile(Expectiles::new([0.1, 0.9]).unwrap()),
        ] {
            let params = TrainingParams::builder()
                .objective(objective)
                .build()
                .unwrap();
            assert!(matches!(
                Trainer::new(&params, &d, 1).train(),
                Err(HessboostError::InvalidData {
                    input: "labels",
                    ..
                })
            ));
        }
    }

    /// A trained quantile model records its alphas, so the saved model
    /// rebuilds its objective and loads.
    #[test]
    fn trained_alphas_rebuild_on_load() {
        use crate::config::TrainingParams;
        use crate::model::BoostedModel;
        use crate::objective::{Objective, Quantiles};
        let d =
            crate::test_support::labeled_dense(&[0.0, 1.0, 2.0, 3.0], 4, 1, &[0.0, 1.0, 2.0, 3.0]);
        let objective = Objective::Quantile(Quantiles::new([0.1, 0.9]).unwrap());
        let params = TrainingParams::builder()
            .objective(objective.clone())
            .build()
            .unwrap();
        let model = Trainer::new(&params, &d, 1).train().unwrap().model;
        let loaded = BoostedModel::decode(
            model.encode(ModelFormat::Binary).unwrap(),
            ModelFormat::Binary,
        )
        .unwrap();
        assert_eq!(loaded.objective().built_in(), Some(&objective));
    }
}
