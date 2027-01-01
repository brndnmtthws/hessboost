use super::{BoostedModel, Predictions, Shrinkage, Transform, shrink_margins};
use crate::data::{DMatrix, Rows, check_len, rejects_dense, rejects_dense_values};
use crate::error::{HessboostError, Result};
use crate::objective::Objective;
use crate::objective::distributional::Dist;
use crate::tree::compact::{
    CompactForest, FEATURE_LANES, LANES, LaneBlock, fill_lanes, fill_selected_lanes, key,
};
use crate::tree::scalar_tree_output;
use rayon::prelude::*;
use std::ops::{Bound, Range, RangeBounds};

/// Classes whose margins [`BoostedModel::predict_row_into`] forms at once,
/// on the stack, for a `multi:softmax` row (more are formed chunk by chunk).
const CLASS_CHUNK: usize = 64;

/// The boosting iterations a prediction uses (XGBoost's `iteration_range`).
///
/// Every prediction method of [`BoostedModel`] takes one as
/// `impl Into<Iterations>`, so a call passes either [`Iterations::Best`] or
/// any Rust range of iteration indices: `..` is the whole model regardless
/// of early stopping, `..n` the first `n` iterations, `2..5` iterations 2
/// to 4 (`2..=4` and `2..` work too). The intercept / dataset
/// `base_margin` is always included, so an empty range predicts it alone.
///
/// Leaf, contribution, and interaction predictions accept only ranges
/// starting at iteration 0 (as in XGBoost); [`BoostedModel::slice`] cuts
/// out a later start. [`Iterations::Best`] always starts there, so every
/// prediction accepts it. A `gblinear` model has no boosting iterations to
/// select and accepts only `..` (and [`Iterations::Best`], which is `..`
/// for it).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
#[non_exhaustive]
pub enum Iterations {
    /// The effective iterations: `..best_iteration + 1` after early
    /// stopping, else every iteration (`..`).
    #[default]
    Best,
    /// The iterations between two bounds, as any Rust range describes
    /// them (the [`From`] conversion builds this from one).
    Range {
        /// First iteration (`Unbounded`: iteration 0).
        start: Bound<usize>,
        /// End of the range (`Unbounded`: through the last iteration).
        end: Bound<usize>,
    },
}

impl<R: RangeBounds<usize>> From<R> for Iterations {
    fn from(range: R) -> Self {
        Iterations::Range {
            start: range.start_bound().cloned(),
            end: range.end_bound().cloned(),
        }
    }
}

impl BoostedModel {
    /// Margins from the trees `trees` (tree ids) without validating `rows`.
    pub(crate) fn margin_from_trees(
        &self,
        rows: Rows<'_>,
        trees: std::ops::Range<usize>,
    ) -> Vec<f32> {
        let n = rows.n_rows();
        let k = self.n_outputs();
        // Initialize from the dataset's per-instance base margin when present
        // (it overrides the per-output intercepts, matching XGBoost); otherwise
        // use the trained global bias.
        let mut out = self.initial_margins(rows);
        // A gblinear model predicts from its linear parameters and ignores the
        // (empty) tree ensemble: margin(row, k) = base_score[k] + bias[k] +
        // Σ_f weights[f][k] * x[row, f], with missing features contributing 0.
        if let Some(lm) = &self.linear {
            // Each row adds its bias, then its features in ascending order.
            let add_row = |(row, margin): (usize, &mut [f32])| {
                for (m, &b) in margin.iter_mut().zip(&lm.bias) {
                    *m += b;
                }
                self.for_each_linear_contribution(rows, row, |_f, c, v| {
                    margin[c] += v as f32;
                });
            };
            // Rows are independent, so parallel rows give the serial result.
            if n >= PREDICT_BLOCK_ROWS && rayon::current_num_threads() > 1 {
                out.par_chunks_mut(k)
                    .with_min_len(PREDICT_BLOCK_ROWS)
                    .enumerate()
                    .for_each(add_row);
            } else {
                out.chunks_mut(k).enumerate().for_each(add_row);
            }
            return out;
        }
        self.accumulate_forest(rows, &mut out, trees, |ti| self.tree_weight(ti));
        out
    }

    /// Sum `weight(t) * leaf(row, t)` into `out[row * k + tree_output(t)]` for
    /// the trees in `trees`, where `k` is the output count. Rows are traversed
    /// in cache-friendly blocks (parallel across blocks); per (row, output)
    /// slot the trees are still summed in ascending order, so the result is
    /// bit-identical to the sequential tree-outer loop. Ensembles with linear
    /// leaves take a per-row path instead, since the compact forest stores
    /// constant leaf values only.
    pub(super) fn accumulate_forest(
        &self,
        rows: Rows<'_>,
        out: &mut [f32],
        trees: std::ops::Range<usize>,
        weight: impl Fn(usize) -> f32 + Sync,
    ) {
        // No tree to sum: nothing to load the rows for.
        if trees.is_empty() {
            return;
        }
        let k = self.n_outputs();
        if rows.n_rows() < LANES {
            let mut block = RowBlock::new(rows);
            if !matches!(block, RowBlock::Wide { .. }) {
                block.load(0, rows.n_rows());
                for (r, margin) in out.chunks_exact_mut(k).enumerate() {
                    // Retain the initialized intercept or per-row base margin;
                    // only add the requested trees, in their original order.
                    self.add_row_trees(
                        block.row(r).expect("non-wide small blocks expose rows"),
                        trees.clone(),
                        &(0..k),
                        &weight,
                        |_, _| {},
                        margin,
                    );
                }
                return;
            }
        }
        if self.has_vector_leaves() {
            self.traverse_blocks(
                rows,
                out,
                k,
                trees.clone(),
                |block, forest, r, out_row| {
                    block.accumulate_row_vector(forest, r, trees.clone(), &weight, out_row);
                },
                |block, forest, ti, rows, out_block, stride| {
                    block.accumulate_vector(forest, ti, rows, weight(ti), out_block, stride);
                },
            );
            return;
        }
        if self.trees[trees.clone()]
            .iter()
            .any(|tree| tree.linear_leaves().is_some())
        {
            crate::tree::linear::accumulate_forest(
                &self.trees,
                trees,
                |t| self.tree_output(t),
                rows,
                out,
                k,
                weight,
            );
            return;
        }
        let parallel = self.num_parallel_tree;
        self.traverse_blocks(
            rows,
            out,
            k,
            trees.clone(),
            |block, forest, r, out_row| {
                block.accumulate_row(forest, r, trees.clone(), parallel, &weight, out_row);
            },
            |block, forest, ti, rows, out_block, stride| {
                block.accumulate(
                    forest,
                    ti,
                    rows,
                    weight(ti),
                    &mut out_block[self.tree_output(ti)..],
                    stride,
                );
            },
        );
    }

    /// Block-parallel traversal of the trees in `trees` over `rows`, writing
    /// into `out` laid out `[row][stride]`: `row_op` handles one loaded row of
    /// the small-batch path, `tree_op` one tree over a loaded block of rows.
    /// Tiny batches (online serving) skip the thread pool and overlap the
    /// trees of each row instead of the rows of each tree; larger inputs
    /// process rows in blocks whose feature rows stay in cache while every
    /// tree walks them, with blocks running in parallel.
    fn traverse_blocks<T: Send>(
        &self,
        rows: Rows<'_>,
        out: &mut [T],
        stride: usize,
        trees: std::ops::Range<usize>,
        row_op: impl Fn(&RowBlock, &CompactForest, usize, &mut [T]),
        tree_op: impl Fn(&RowBlock, &CompactForest, usize, usize, &mut [T], usize) + Sync,
    ) {
        let n = rows.n_rows();
        let forest = self.compact_forest();
        if n < LANES {
            let mut block = RowBlock::new(rows);
            block.load(0, n);
            for (r, out_row) in out.chunks_exact_mut(stride).enumerate() {
                row_op(&block, forest, r, out_row);
            }
            return;
        }
        out.par_chunks_mut(PREDICT_BLOCK_ROWS * stride)
            .enumerate()
            .for_each_init(
                || RowBlock::new(rows),
                |block, (bi, out_block)| {
                    let start = bi * PREDICT_BLOCK_ROWS;
                    let rows = out_block.len() / stride;
                    block.load_for_forest(start, rows, forest);
                    for ti in trees.clone() {
                        tree_op(block, forest, ti, rows, out_block, stride);
                    }
                },
            );
    }

    /// Predictions in the objective's reported space from the boosting
    /// `iterations` ([`Iterations`]; [`Iterations::Best`] for the effective
    /// ones). `multi:softprob` returns an `n_rows × num_class` probability
    /// matrix while `multi:softmax` returns one class index per row,
    /// encoded as `f32` (the first of equal largest margins, as XGBoost).
    ///
    /// They are the margins of [`Self::predict_margin`] through
    /// [`Self::transform_margins_into`], which transforms each value (each
    /// row, for softmax and the sorted quantiles) on its own, so a row's
    /// predictions have the same bits in every batch, the single row of
    /// [`Self::predict_row`] included.
    ///
    /// # Errors
    ///
    /// As for [`Self::predict_margin`].
    pub fn predict(
        &self,
        data: &DMatrix,
        iterations: impl Into<Iterations>,
    ) -> Result<Predictions> {
        Ok(self.transform_margins(self.predict_margin(data, iterations)?))
    }

    /// For multiclass, the predicted class index per row (argmax over classes).
    /// For single-output models this returns the transformed prediction rounded
    /// to the nearest class at 0.5. A multi-target model (label matrix) is
    /// multi-label: each target is thresholded at 0.5 independently, giving
    /// `n_rows × n_targets` decisions laid out `[row][target]`. Predicts
    /// from the boosting `iterations` ([`Iterations`]).
    ///
    /// # Errors
    ///
    /// As for [`Self::predict_margin`].
    pub fn predict_class(
        &self,
        data: &DMatrix,
        iterations: impl Into<Iterations>,
    ) -> Result<Predictions<u32>> {
        Ok(self.classes(&self.predict(data, iterations)?))
    }

    /// The predictions of [`Self::predict`] from the margins of
    /// [`Self::predict_margin`] (shared with the GPU predictors).
    pub(crate) fn transform_margins(&self, margin: Predictions) -> Predictions {
        self.transform().predictions(margin)
    }

    /// Values per row of [`Self::predict`] (and of
    /// [`Self::predict_row_into`]'s output): [`Self::n_outputs`], except `1`
    /// for `multi:softmax`, which predicts one class index per row.
    pub fn prediction_width(&self) -> usize {
        self.transform().width(self.n_outputs)
    }

    /// The prediction of one margin of a single-output model, by the
    /// objective's transform (the sigmoid of `binary:logistic`, the `exp` of
    /// the log-link objectives, the identity for squared error, ...): bit
    /// for bit what [`Self::predict`] reports for a row with that margin.
    ///
    /// # Errors
    ///
    /// [`HessboostError::IncompatibleModel`] (`outputs`) for a model with
    /// several outputs; use [`Self::transform_margins_into`].
    pub fn transform_margin(&self, margin: f32) -> Result<f32> {
        one_value_per_row(self.n_outputs, "transform_margins_into")?;
        let mut value = [margin];
        self.transform().apply(&mut value, 1);
        Ok(value[0])
    }

    /// Write the predictions of rows of margins into `out`: `margins` holds
    /// whole rows of [`Self::n_outputs`] margins (`[row][output]`, as
    /// [`Self::predict_margin`] lays them out) and `out` the same rows of
    /// [`Self::prediction_width`] values. The transform of
    /// [`Self::predict`], without allocating: `predict` of any batch is bit
    /// for bit this transform of its `predict_margin`.
    ///
    /// # Errors
    ///
    /// [`HessboostError::DimensionMismatch`] when `margins` is not whole rows
    /// or `out` does not hold one prediction row per margin row.
    pub fn transform_margins_into(&self, margins: &[f32], out: &mut [f32]) -> Result<()> {
        let k = self.n_outputs;
        if !margins.len().is_multiple_of(k) {
            return Err(HessboostError::dimension_mismatch(
                "margins (whole rows of the model's outputs)",
                margins.len().next_multiple_of(k),
                margins.len(),
            ));
        }
        let transform = self.transform();
        let rows = margins.len() / k;
        check_len(
            "transformed predictions",
            out.len(),
            rows * transform.width(k),
        )?;
        transform.apply_into(margins, out, k);
        Ok(())
    }

    /// The margin of one row of feature values, for a single-output model:
    /// [`Self::predict_margin_row_into`] into one value.
    ///
    /// # Errors
    ///
    /// [`HessboostError::IncompatibleModel`] (`outputs`) for a model with
    /// several outputs, plus the errors of [`Self::predict_margin_row_into`].
    pub fn predict_margin_row(
        &self,
        row: &[f32],
        iterations: impl Into<Iterations>,
    ) -> Result<f32> {
        one_value_per_row(self.n_outputs, "predict_margin_row_into")?;
        let mut out = [0.0];
        self.predict_margin_row_into(row, iterations, &mut out)?;
        Ok(out[0])
    }

    /// Write the margins of one row of feature values into `out` (one per
    /// output, [`Self::n_outputs`]): `row` holds one value per feature, `NaN`
    /// for a missing one, as in a matrix from [`DMatrix::from_dense`]. The
    /// margins are that row's [`Self::predict_margin`] in any batch, bit for
    /// bit (tree weights, model shrinkage, missing-value routing, linear
    /// leaves, and [`Iterations::Best`] included), computed without building
    /// a matrix and, once the model's first row prediction has laid out its
    /// trees for rows, without allocating. The intercepts are the model's: a
    /// row has no `base_margin`.
    ///
    /// On AArch64, shallow single-output numeric models can use a packed
    /// layout with preweighted leaves. For latency-sensitive use, make one
    /// call when loading the model to build the row layout ahead of time.
    ///
    /// # Errors
    ///
    /// [`HessboostError::DimensionMismatch`] when `row` does not hold one
    /// value per feature or `out` one per output,
    /// [`HessboostError::InvalidData`] (`row`) for an infinite value, plus the
    /// errors of [`Self::predict_margin`] for `iterations`.
    pub fn predict_margin_row_into(
        &self,
        row: &[f32],
        iterations: impl Into<Iterations>,
        out: &mut [f32],
    ) -> Result<()> {
        let iterations = self.row_request(row, iterations.into())?;
        check_len("row margins", out.len(), self.n_outputs)?;
        self.margin_row(row, iterations, 0..self.n_outputs, out);
        Ok(())
    }

    /// The prediction of one row of feature values, for a model that
    /// predicts one value per row: [`Self::predict_row_into`] into one value.
    ///
    /// # Errors
    ///
    /// [`HessboostError::IncompatibleModel`] (`outputs`) for a model whose
    /// [`Self::prediction_width`] is not 1, plus the errors of
    /// [`Self::predict_row_into`].
    pub fn predict_row(&self, row: &[f32], iterations: impl Into<Iterations>) -> Result<f32> {
        one_value_per_row(self.prediction_width(), "predict_row_into")?;
        let mut out = [0.0];
        self.predict_row_into(row, iterations, &mut out)?;
        Ok(out[0])
    }

    /// Write the predictions of one row of feature values into `out`
    /// ([`Self::prediction_width`] values: one per output, a `dist:*` model's
    /// natural parameters, a `multi:softprob` row's probabilities, or
    /// `multi:softmax`'s class index): [`Self::predict_margin_row_into`]'s
    /// margins through [`Self::transform_margins_into`], so bit for bit that
    /// row's [`Self::predict`] in any batch, without allocating.
    ///
    /// # Errors
    ///
    /// [`HessboostError::DimensionMismatch`] when `row` does not hold one
    /// value per feature or `out` one per predicted value,
    /// [`HessboostError::InvalidData`] (`row`) for an infinite value, plus the
    /// errors of [`Self::predict_margin`] for `iterations`.
    ///
    /// ```
    /// use hessboost::objective::{Multiclass, Objective};
    /// use hessboost::prelude::*;
    ///
    /// # fn main() -> Result<()> {
    /// let x: Vec<f32> = (0..60).map(|i| (i % 30) as f32).collect();
    /// let y: Vec<f32> = (0..30).map(|i| (i % 3) as f32).collect();
    /// let dtrain = DMatrix::from_dense(&x, 30, 2)?.with_labels(&y)?;
    /// let params = TrainingParams::builder()
    ///     .objective(Objective::Softprob(Multiclass::new(3)?))
    ///     .build()?;
    /// let model = train(&params, &dtrain, 5)?;
    ///
    /// let mut probabilities = [0.0; 3];
    /// model.predict_row_into(&[4.0, f32::NAN], Iterations::Best, &mut probabilities)?;
    /// let batch = model.predict(&DMatrix::from_dense(&[4.0, f32::NAN], 1, 2)?, Iterations::Best)?;
    /// assert_eq!(probabilities, batch.as_slice());
    /// # Ok(())
    /// # }
    /// ```
    pub fn predict_row_into(
        &self,
        row: &[f32],
        iterations: impl Into<Iterations>,
        out: &mut [f32],
    ) -> Result<()> {
        let iterations = self.row_request(row, iterations.into())?;
        let transform = self.transform();
        check_len(
            "row predictions",
            out.len(),
            transform.width(self.n_outputs),
        )?;
        if let Transform::ClassIndex = transform {
            out[0] = self.row_class(row, iterations) as f32;
        } else {
            self.margin_row(row, iterations, 0..self.n_outputs, out);
            transform.apply(out, self.n_outputs);
        }
        Ok(())
    }

    /// Check one row of features (one finite or `NaN` value per feature, as
    /// a dense matrix requires) and resolve `iterations` for it as
    /// [`Self::predict_margin`] does. The scan runs on the calling thread,
    /// as everything the row methods do: they never enter rayon.
    fn row_request(&self, row: &[f32], iterations: Iterations) -> Result<Range<usize>> {
        check_len("prediction feature count", row.len(), self.n_features)?;
        if rejects_dense(row, f32::NAN) {
            return Err(HessboostError::invalid_data(
                "row",
                "non-missing feature values must be finite",
            ));
        }
        self.margin_iterations(iterations)
    }

    /// `multi:softmax`'s class of one row from the resolved `iterations`:
    /// XGBoost's `FindMaxIndex` over its margins (the first of equal maxima,
    /// as [`Transform::ClassIndex`] picks it), whose margins are formed
    /// [`CLASS_CHUNK`] classes at a time on the stack.
    fn row_class(&self, row: &[f32], iterations: Range<usize>) -> usize {
        let k = self.n_outputs;
        let mut chunk = [0.0f32; CLASS_CHUNK];
        let (mut best, mut best_margin) = (0, f32::NAN);
        for start in (0..k).step_by(CLASS_CHUNK) {
            let end = (start + CLASS_CHUNK).min(k);
            let margins = &mut chunk[..end - start];
            self.margin_row(row, iterations.clone(), start..end, margins);
            for (class, &margin) in (start..end).zip(margins.iter()) {
                if class == 0 || margin > best_margin {
                    (best, best_margin) = (class, margin);
                }
            }
        }
        best
    }

    /// The margins of outputs `outputs` of one dense `row` (`NaN` = missing)
    /// from the resolved `iterations`, into `out` (one per output), with the
    /// batch paths' arithmetic cell by cell: the intercept, then gblinear's
    /// bias and its feature terms in feature order, or every tree's weighted
    /// value in tree order (for a shrunk model, each iteration's shrink
    /// before its trees).
    fn margin_row(
        &self,
        row: &[f32],
        iterations: Range<usize>,
        outputs: Range<usize>,
        out: &mut [f32],
    ) {
        debug_assert_eq!(out.len(), outputs.len());
        let k = self.n_outputs;
        if let Some(linear) = &self.linear {
            let base = &self.base_score[outputs.clone()];
            for ((m, &b), &bias) in out
                .iter_mut()
                .zip(base)
                .zip(&linear.bias()[outputs.clone()])
            {
                *m = b + bias;
            }
            for (f, &x) in row.iter().enumerate() {
                if x.is_nan() {
                    continue;
                }
                let weights = &linear.weights()[f * k..(f + 1) * k][outputs.clone()];
                for (m, &w) in out.iter_mut().zip(weights) {
                    *m += (f64::from(w) * f64::from(x)) as f32;
                }
            }
            return;
        }
        let per = self.trees_per_iteration();
        if let Some(shrinkage) = &self.shrinkage {
            out.copy_from_slice(&shrinkage.base_scores()[outputs.clone()]);
            let factors = shrinkage.factors();
            if outputs.len() == k {
                // One walk: every iteration shrinks the margins before its
                // first tree adds to them.
                let shrink = |t: usize, out: &mut [f32]| {
                    if t.is_multiple_of(per) {
                        shrink_margins(out, factors[t / per]);
                    }
                };
                let trees = self.iteration_trees(iterations);
                self.add_row_trees(row, trees, &outputs, |_| 1.0, shrink, out);
            } else {
                for i in iterations {
                    shrink_margins(out, factors[i]);
                    let trees = i * per..(i + 1) * per;
                    self.add_row_trees(row, trees, &outputs, |_| 1.0, |_, _| {}, out);
                }
            }
            return;
        }
        let trees = self.iteration_trees(iterations);
        #[cfg(target_arch = "aarch64")]
        if k == 1
            && let Some(packed) = self.layouts.packed.get_or_init(|| {
                crate::tree::compact::PackedForest::new(&self.trees, |i| self.tree_weight(i))
                    .map(Box::new)
            })
        {
            out[0] = packed.margin(row, trees, self.base_score[0]);
            return;
        }
        out.copy_from_slice(&self.base_score[outputs.clone()]);
        let weight = |t| self.tree_weight(t);
        if outputs.len() == k {
            self.add_row_trees(row, trees, &outputs, weight, |_, _| {}, out);
        } else {
            for i in trees.start / per..trees.end / per {
                let trees = i * per..(i + 1) * per;
                self.add_row_trees(row, trees, &outputs, weight, |_, _| {}, out);
            }
        }
    }

    /// `out[o - outputs.start] += weight(t) * tree_t(row)[o]` for the outputs
    /// `o` in `outputs` and the trees `t` of `trees` (whole iterations, or
    /// one iteration when `outputs` is not every output) feeding them, in
    /// tree order per output, calling `before(t, out)` before tree `t` adds
    /// its value, through the model's row walk ([`Self::row_walk`]).
    fn add_row_trees(
        &self,
        row: &[f32],
        trees: Range<usize>,
        outputs: &Range<usize>,
        weight: impl Fn(usize) -> f32,
        mut before: impl FnMut(usize, &mut [f32]),
        out: &mut [f32],
    ) {
        let walk = self.row_walk();
        let k = self.n_outputs;
        if self.has_vector_leaves() {
            walk.walk_vector(row, trees, |t, values| {
                before(t, out);
                let w = weight(t);
                for (o, &v) in out.iter_mut().zip(&values[outputs.clone()]) {
                    *o += w * v;
                }
            });
            return;
        }
        // A scalar tree feeds one output; within an iteration the trees of
        // the outputs `outputs` are contiguous.
        let parallel = self.num_parallel_tree;
        let trees = if outputs.len() == k {
            trees
        } else {
            trees.start + outputs.start * parallel..trees.start + outputs.end * parallel
        };
        if let [margin] = out {
            // Every tree of `trees` feeds the one output, summed in a
            // register rather than through memory.
            let mut sum = *margin;
            walk.walk_scalar(row, trees, |t, v| {
                before(t, std::slice::from_mut(&mut sum));
                sum += weight(t) * v;
            });
            *margin = sum;
        } else {
            let slot = |t: usize| scalar_tree_output(t, parallel, k) - outputs.start;
            walk.walk_scalar(row, trees, |t, v| {
                before(t, out);
                out[slot(t)] += weight(t) * v;
            });
        }
    }

    /// The class decisions of [`Self::predict_class`] from the
    /// predictions `probs` of [`Self::predict`] (shared with the GPU
    /// predictor).
    pub(crate) fn classes(&self, probs: &Predictions) -> Predictions<u32> {
        let k = self.n_outputs();
        if k == 1 || self.n_targets > 1 {
            let values = probs
                .as_slice()
                .iter()
                .map(|&p| u32::from(p > 0.5))
                .collect();
            return Predictions::new(values, probs.n_rows(), probs.width());
        }
        if self
            .objective
            .built_in()
            .is_some_and(Objective::predicts_class_index)
        {
            let values = probs.as_slice().iter().map(|&class| class as u32).collect();
            return Predictions::new(values, probs.n_rows(), 1);
        }
        let values = probs
            .rows()
            .map(|row| crate::simd::argmax_scalar(row) as u32)
            .collect();
        Predictions::new(values, probs.n_rows(), 1)
    }

    /// Per-row leaf indices for each tree of the boosting `iterations`
    /// (shape `n_rows × trees`, row-major, trees in [`Self::trees`] order).
    /// `..` walks every tree regardless of early stopping;
    /// [`Iterations::Best`] only the trees through `best_iteration`, like
    /// the other predictions. As in XGBoost a range must start at
    /// iteration `0`; use [`Self::slice`] for a later start.
    ///
    /// # Errors
    ///
    /// [`HessboostError::DimensionMismatch`] when `data` does not fit the
    /// model, [`HessboostError::IncompatibleModel`] (`iterations`) for
    /// `iterations` past the model's, [`HessboostError::InvalidParameter`]
    /// (`iterations`) for an inverted range or one starting after
    /// iteration `0`.
    #[allow(
        clippy::redundant_closure_for_method_calls,
        reason = "the method path is not general enough over the block lifetime"
    )]
    pub fn predict_leaf(
        &self,
        data: &DMatrix,
        iterations: impl Into<Iterations>,
    ) -> Result<Predictions<u32>> {
        self.validate_prediction_data(data)?;
        let t = self.prefix_trees(iterations.into(), "leaf prediction")?;
        let n = data.n_rows();
        let mut out = vec![0u32; n * t];
        if t == 0 {
            return Ok(Predictions::new(out, n, t));
        }
        self.traverse_blocks(
            data.into(),
            &mut out,
            t,
            0..t,
            |block, forest, r, out_row| block.original_leaf_ids_for_row(forest, r, out_row),
            |block, forest, ti, rows, out_block, stride| {
                block.original_leaf_ids(forest, ti, rows, &mut out_block[ti..], stride);
            },
        );
        Ok(Predictions::new(out, n, t))
    }

    /// Raw margin predictions from the boosting `iterations`
    /// ([`Iterations`]: [`Iterations::Best`] for the effective iterations,
    /// `[0, best_iteration + 1)` after early stopping, else all; or a range
    /// such as `..`, `..n`, `2..5`), laid out `[row][output]` (`n_outputs`
    /// wide).
    ///
    /// For a model trained with model shrinkage
    /// ([`TrainingParams::model_shrink`](crate::config::TrainingParams::model_shrink)),
    /// `..n` is the model after `n` iterations, predicted with training's
    /// arithmetic (bit for bit the margins training reached after `n`
    /// rounds, and the predictions of the same run stopped there): from the
    /// unshrunk intercepts, every iteration shrinks the margins and adds its
    /// trees. A dataset's `base_margin` replaces the shrunk intercepts (it
    /// is added to the trees' shrunk sum). Ranges starting after iteration 0
    /// are refused, since the ensemble is rescaled every iteration.
    ///
    /// # Errors
    ///
    /// [`HessboostError::DimensionMismatch`] when `data` does not fit the
    /// model, [`HessboostError::IncompatibleModel`] (`iterations`) for
    /// `iterations` past the model's (or, for a shrunk model, one starting
    /// after iteration 0), [`HessboostError::InvalidParameter`]
    /// (`iterations`) for an inverted or overflowing range.
    pub fn predict_margin(
        &self,
        data: &DMatrix,
        iterations: impl Into<Iterations>,
    ) -> Result<Predictions> {
        self.validate_prediction_data(data)?;
        self.margins_of(data.into(), iterations.into())
    }

    /// The margins of the checked `rows` from `iterations`, as
    /// [`Self::predict_margin`] defines them.
    fn margins_of(&self, rows: Rows<'_>, iterations: Iterations) -> Result<Predictions> {
        let iterations = self.margin_iterations(iterations)?;
        let values = match &self.shrinkage {
            Some(shrinkage) => self.shrunk_margins(shrinkage, rows, iterations.end),
            None => self.margin_from_trees(rows, self.iteration_trees(iterations)),
        };
        Ok(Predictions::new(values, rows.n_rows(), self.n_outputs()))
    }

    /// The margins of rows of feature values, read in place: `rows` is
    /// row-major, [`Self::n_features`] values per row, `NaN` for a missing
    /// one. Bit for bit [`Self::predict_margin`] of a matrix of them from
    /// [`DMatrix::from_dense`], without copying them into one (the batch
    /// counterpart of [`Self::predict_margin_row_into`]); no rows give no
    /// margins.
    ///
    /// # Errors
    ///
    /// [`HessboostError::DimensionMismatch`] when `rows` is not whole rows,
    /// [`HessboostError::InvalidData`] (`rows`) for an infinite value, plus
    /// the errors of [`Self::predict_margin`] for `iterations`.
    pub fn predict_margin_rows(
        &self,
        rows: &[f32],
        iterations: impl Into<Iterations>,
    ) -> Result<Predictions> {
        let rows = self.dense_rows(rows)?;
        self.margins_of(rows, iterations.into())
    }

    /// The predictions of rows of feature values, read in place (as
    /// [`Self::predict_margin_rows`] reads them): bit for bit
    /// [`Self::predict`] of a matrix of them, without copying them into one.
    ///
    /// ```
    /// use hessboost::prelude::*;
    ///
    /// # fn main() -> Result<()> {
    /// let x: Vec<f32> = (0..40).map(|i| i as f32).collect();
    /// let dtrain = DMatrix::from_dense(&x, 20, 2)?.with_labels(&x[..20])?;
    /// let model = train(&TrainingParams::default(), &dtrain, 3)?;
    /// let rows = [1.0, f32::NAN, 7.5, 3.0];
    /// let matrix = DMatrix::from_dense(&rows, 2, 2)?;
    /// assert_eq!(
    ///     model.predict_rows(&rows, Iterations::Best)?,
    ///     model.predict(&matrix, Iterations::Best)?,
    /// );
    /// # Ok(())
    /// # }
    /// ```
    ///
    /// # Errors
    ///
    /// As for [`Self::predict_margin_rows`].
    pub fn predict_rows(
        &self,
        rows: &[f32],
        iterations: impl Into<Iterations>,
    ) -> Result<Predictions> {
        Ok(self.transform_margins(self.predict_margin_rows(rows, iterations)?))
    }

    /// Check borrowed dense rows: whole rows of the model's features, every
    /// value finite or `NaN` (what a dense matrix accepts).
    fn dense_rows<'a>(&self, values: &'a [f32]) -> Result<Rows<'a>> {
        let n_cols = self.n_features;
        if !values.len().is_multiple_of(n_cols) {
            return Err(HessboostError::dimension_mismatch(
                "rows (whole rows of the model's features)",
                values.len().next_multiple_of(n_cols),
                values.len(),
            ));
        }
        if rejects_dense_values(values, f32::NAN) {
            return Err(HessboostError::invalid_data(
                "rows",
                "non-missing feature values must be finite",
            ));
        }
        Ok(Rows::Dense { values, n_cols })
    }

    /// The iterations of a margin prediction ([`Self::resolve_iterations`]),
    /// refusing a shrunk model's ranges that start after iteration 0: every
    /// later iteration rescaled the earlier ones, so `a..b` alone is no
    /// model.
    pub(super) fn margin_iterations(&self, iterations: Iterations) -> Result<Range<usize>> {
        let iterations = self.resolve_iterations(iterations, "iterations")?;
        if self.shrinkage.is_some() && iterations.start != 0 {
            return Err(HessboostError::incompatible_model(
                "iterations",
                format!(
                    "a model trained with model shrinkage rescales its earlier iterations \
                     every iteration, so {}..{} has no meaning; use a range starting at 0",
                    iterations.start, iterations.end
                ),
            ));
        }
        Ok(iterations)
    }

    /// The margins of a shrunk model after its first `k` iterations, with
    /// training's arithmetic ([`shrinkage`]): from
    /// [`Shrinkage::start_margins`], every iteration shrinks every margin
    /// ([`shrink_margins`]) and then adds its trees, each once per cell in
    /// tree order (the blocked traversal keeps that order per cell).
    fn shrunk_margins(&self, shrinkage: &Shrinkage, rows: Rows<'_>, k: usize) -> Vec<f32> {
        let mut out = shrinkage.start_margins(rows);
        self.shrink_and_add(shrinkage, rows, &mut out, 0..k);
        shrinkage.finish_margins(rows, &mut out);
        out
    }

    /// Continue the shrunk margins `out` (before
    /// [`Shrinkage::finish_margins`]) through `iterations`: every iteration
    /// shrinks every margin and then adds its trees. Running `a..b` and then
    /// `b..c` is running `a..c`: each cell sees the same operations in the
    /// same order.
    fn shrink_and_add(
        &self,
        shrinkage: &Shrinkage,
        rows: Rows<'_>,
        out: &mut [f32],
        iterations: Range<usize>,
    ) {
        let factors = shrinkage.factors();
        let per = self.trees_per_iteration();
        let n_out = self.n_outputs();
        let trees = iterations.start * per..iterations.end * per;
        let unit = |_: usize| 1.0f32;
        if self.trees[trees.clone()]
            .iter()
            .any(|tree| tree.linear_leaves().is_some())
        {
            for i in iterations {
                shrink_margins(out, factors[i]);
                crate::tree::linear::accumulate_forest(
                    &self.trees,
                    i * per..(i + 1) * per,
                    |t| self.tree_output(t),
                    rows,
                    out,
                    n_out,
                    unit,
                );
            }
        } else {
            let vector = self.has_vector_leaves();
            let parallel = self.num_parallel_tree;
            self.traverse_blocks(
                rows,
                out,
                n_out,
                trees,
                |block, forest, r, out_row| {
                    for i in iterations.clone() {
                        shrink_margins(out_row, factors[i]);
                        let layer = i * per..(i + 1) * per;
                        if vector {
                            block.accumulate_row_vector(forest, r, layer, unit, out_row);
                        } else {
                            block.accumulate_row(forest, r, layer, parallel, unit, out_row);
                        }
                    }
                },
                |block, forest, ti, rows, out_block, stride| {
                    if ti % per == 0 {
                        shrink_margins(&mut out_block[..rows * stride], factors[ti / per]);
                    }
                    if vector {
                        block.accumulate_vector(forest, ti, rows, 1.0, out_block, stride);
                    } else {
                        let out = &mut out_block[self.tree_output(ti)..];
                        block.accumulate(forest, ti, rows, 1.0, out, stride);
                    }
                },
            );
        }
    }

    /// The margins of the models after each of the `ends` iterations
    /// (ascending, each at most [`Self::num_boost_rounds`]), concatenated
    /// `[member][row][output]`: bit for bit
    /// [`Self::predict_margin`]`(data, ..end)` of every `end`, from one
    /// pass over the trees. The trees of `..ends[0]`, then those up to
    /// `ends[1]`, and so on, add onto the running margins, which are copied
    /// out at every end; the accumulation adds each tree once per cell in
    /// tree order either way (for a shrunk model, each iteration shrinks
    /// before it adds), so a split pass sums what one pass over `..end`
    /// does.
    pub(crate) fn prefix_margins(&self, data: &DMatrix, ends: &[usize]) -> Result<Vec<f32>> {
        self.validate_prediction_data(data)?;
        let rows = Rows::from(data);
        let cells = data.n_rows() * self.n_outputs();
        let mut margins = Vec::with_capacity(ends.len() * cells);
        let mut start = 0;
        if let Some(shrinkage) = &self.shrinkage {
            let mut out = shrinkage.start_margins(rows);
            for &end in ends {
                self.shrink_and_add(shrinkage, rows, &mut out, start..end);
                let member = margins.len();
                margins.extend_from_slice(&out);
                shrinkage.finish_margins(rows, &mut margins[member..]);
                start = end;
            }
        } else {
            let mut out = self.initial_margins(rows);
            for &end in ends {
                let trees = self.iteration_trees(start..end);
                self.accumulate_forest(rows, &mut out, trees, |ti| self.tree_weight(ti));
                margins.extend_from_slice(&out);
                start = end;
            }
        }
        Ok(margins)
    }

    /// Refuse anything but the whole ensemble of a shrunk model, for the
    /// predictions (`what`) that read the stored tree weights directly;
    /// [`Self::slice`]`(..k, 1)` builds the model after `k` iterations.
    pub(crate) fn refuse_partial_shrunk_range(
        &self,
        trees: &Range<usize>,
        what: &str,
    ) -> Result<()> {
        if self.shrinkage.is_none() || (trees.start == 0 && trees.end == self.trees.len()) {
            return Ok(());
        }
        Err(HessboostError::incompatible_model(
            "iterations",
            format!(
                "{what} of a model trained with model shrinkage covers the whole ensemble \
                 only; `slice(..k, 1)` builds the model after `k` iterations"
            ),
        ))
    }

    /// The predicted distribution of every row for a model trained with a
    /// distributional `dist:*` objective (see
    /// [`crate::objective::distributional`]): one [`Dist`] per row, with its
    /// mean, variance, CDF, quantiles, log density, CRPS, intervals and
    /// sampling. The margins, from the boosting `iterations`
    /// ([`Iterations`]), are mapped through the links in `f64`.
    ///
    /// # Errors
    ///
    /// [`HessboostError::IncompatibleModel`] (`objective`) if the model's
    /// objective is not a `dist:*` objective, plus the errors of
    /// [`Self::predict_margin`].
    pub fn predict_distribution(
        &self,
        data: &DMatrix,
        iterations: impl Into<Iterations>,
    ) -> Result<Vec<Dist>> {
        let family = self
            .objective
            .built_in()
            .and_then(Objective::dist_family)
            .ok_or_else(|| {
                HessboostError::incompatible_model(
                    "objective",
                    format!(
                        "`{}` does not predict distributions; train with a `dist:*` objective",
                        self.objective.name()
                    ),
                )
            })?;
        let margin = self.predict_margin(data, iterations)?;
        Ok(margin
            .as_slice()
            .chunks_exact(family.n_params())
            .map(|row| {
                let mut eta = [0.0; crate::objective::distributional::MAX_PARAMS];
                for (e, &m) in eta.iter_mut().zip(row) {
                    *e = f64::from(m);
                }
                family.dist_from_margins(&eta[..row.len()])
            })
            .collect())
    }
}

/// Margin buffer for `rows` (`[row][output]`): the per-output intercepts
/// `base_score` broadcast to every row, overridden by the dataset's
/// per-instance `base_margin` when present (one value per row, or one per row
/// and output). Shared by every model representation that predicts.
pub(crate) fn initial_margins(base_score: &[f32], rows: Rows<'_>) -> Vec<f32> {
    let n = rows.n_rows();
    let k = base_score.len();
    match rows.base_margin() {
        Some(bm) if bm.len() == n * k => bm.to_vec(),
        Some(bm) if bm.len() == n => bm.iter().flat_map(|&m| std::iter::repeat_n(m, k)).collect(),
        _ => {
            // Broadcast by doubling: `log2(n)` bulk copies instead of one
            // tiny copy per row (100k `extend_from_slice` calls on the big
            // dense cases, paid by every margin pass). Bit-identical: the
            // same values land in the same slots.
            let mut out = Vec::with_capacity(n * k);
            if n > 0 {
                out.extend_from_slice(base_score);
                let mut filled = 1;
                while filled < n {
                    let take = (n - filled).min(filled);
                    let len = out.len();
                    out.extend_from_within(len - take * k..len);
                    filled += take;
                }
            }
            out
        }
    }
}

/// Refuse a model with other than one value per row of what a scalar method
/// returns (`width`: its outputs, or its prediction width), naming the
/// `_into` method that serves it.
fn one_value_per_row(width: usize, instead: &str) -> Result<()> {
    if width == 1 {
        return Ok(());
    }
    Err(HessboostError::incompatible_model(
        "outputs",
        format!("the model gives {width} values per row; use `{instead}`"),
    ))
}

/// Rows per prediction block: the block's feature rows stay in cache while
/// every tree walks them. Must be a multiple of [`LANES`].
const PREDICT_BLOCK_ROWS: usize = 256;
const _: () = assert!(PREDICT_BLOCK_ROWS.is_multiple_of(LANES));

/// Widest CSR matrix that is densified block-by-block for prediction. Wider
/// matrices fall back to per-lookup row scans.
const MAX_DENSIFY_COLS: usize = 4096;

/// Which CSR matrices [`RowBlock::build`] densifies into a scratch buffer.
#[derive(Clone, Copy)]
enum Densify {
    /// Matrices up to this many columns; wider ones stay sparse.
    UpTo(usize),
    /// Every matrix, whatever its width.
    Always,
}

/// A block of consecutive rows exposed as dense feature vectors (`NaN` =
/// missing) for [`CompactForest`] traversal. Dense `NaN`-sentinel matrices are
/// viewed in place. Dense matrices with another sentinel and CSR rows are
/// materialized into a per-block scratch buffer so each node lookup is a single
/// indexed load. Both keep a lane-major copy of the full [`LANES`]-row groups
/// for the batch kernel.
pub(super) enum RowBlock<'a> {
    View {
        data: &'a [f32],
        n_cols: usize,
        start: usize,
        lanes: Vec<u32>,
    },
    Scratch {
        source: &'a DMatrix,
        n_cols: usize,
        /// Row-major tail rows (those past the last full [`LANES`] group).
        scratch: Vec<f32>,
        lanes: Vec<u32>,
        /// Block row index of the first tail row.
        tail_start: usize,
    },
    /// Very wide sparse rows: route through `DMatrix::get` per lookup.
    Wide { data: &'a DMatrix, start: usize },
}

impl<'a> RowBlock<'a> {
    /// Blocks for batch traversal: wide CSR matrices stay sparse.
    fn new(rows: Rows<'a>) -> Self {
        Self::build(rows, Densify::UpTo(MAX_DENSIFY_COLS))
    }

    /// Blocks that are loaded one row at a time and always expose a dense row
    /// (for per-row algorithms such as TreeSHAP whose cost per row already
    /// scales with the feature count).
    pub(super) fn single_rows(rows: Rows<'a>) -> Self {
        Self::build(rows, Densify::Always)
    }

    fn build(rows: Rows<'a>, densify: Densify) -> Self {
        let view = |data, n_cols| RowBlock::View {
            data,
            n_cols,
            start: 0,
            lanes: Vec::new(),
        };
        let data = match rows {
            Rows::Dense { values, n_cols } => return view(values, n_cols),
            Rows::Matrix(data) => data,
        };
        let n_cols = data.n_cols();
        let dense = data.dense_rows();
        match dense.and_then(crate::data::DenseRows::contiguous) {
            Some(values) if data.missing().is_nan() => view(values, n_cols),
            _ if dense.is_none() && matches!(densify, Densify::UpTo(max) if n_cols > max) => {
                RowBlock::Wide { data, start: 0 }
            }
            _ => RowBlock::Scratch {
                source: data,
                n_cols,
                scratch: Vec::new(),
                lanes: Vec::new(),
                tail_start: 0,
            },
        }
    }

    /// Point the block at rows `start..start + rows`.
    pub(super) fn load(&mut self, start: usize, rows: usize) {
        self.load_with_slots(start, rows, None);
    }

    /// Load a prediction block, omitting unused dense feature/sign slots
    /// when the forest's cached plan is sparse enough. The ordinary lane
    /// layout and complete raw tail are retained for every walker.
    fn load_for_forest(&mut self, start: usize, rows: usize, forest: &CompactForest) {
        let slots = match self {
            RowBlock::View { n_cols, .. } => forest.selected_lane_slots(*n_cols),
            RowBlock::Scratch { source, n_cols, .. } if source.dense_rows().is_some() => {
                forest.selected_lane_slots(*n_cols)
            }
            RowBlock::Scratch { .. } | RowBlock::Wide { .. } => None,
        };
        self.load_with_slots(start, rows, slots);
    }

    fn load_with_slots(&mut self, start: usize, rows: usize, slots: Option<&[u32]>) {
        match self {
            RowBlock::Wide { start: s, .. } => *s = start,
            RowBlock::View {
                data,
                n_cols,
                start: s,
                lanes,
            } => {
                *s = start;
                let n_cols = *n_cols;
                if let Some(slots) = slots {
                    fill_selected_lanes(lanes, n_cols, rows, slots, f32::NAN, |r| {
                        &data[(start + r) * n_cols..]
                    });
                } else {
                    fill_lanes(
                        lanes,
                        &data[start * n_cols..(start + rows) * n_cols],
                        n_cols,
                    );
                }
            }
            RowBlock::Scratch {
                source,
                n_cols,
                scratch,
                lanes,
                tail_start,
            } => {
                let n_cols = *n_cols;
                let missing = source.missing();
                let groups = rows / LANES;
                *tail_start = groups * LANES;
                if let (Some(slots), Some(dense)) = (slots, source.dense_rows()) {
                    fill_selected_lanes(lanes, n_cols, rows, slots, missing, |r| {
                        dense.row(start + r)
                    });
                    scratch.clear();
                    for r in groups * LANES..rows {
                        scratch.extend(
                            dense
                                .row(start + r)
                                .iter()
                                .map(|&v| if v == missing { f32::NAN } else { v }),
                        );
                    }
                    return;
                }
                #[cfg(target_arch = "aarch64")]
                if missing.is_nan()
                    && let Some(dense) = source.dense_rows()
                {
                    lanes.resize(groups * FEATURE_LANES * n_cols, 0);
                    if crate::simd::stage_lanes(|r| dense.row(start + r), n_cols, lanes) {
                        scratch.clear();
                        for r in groups * LANES..rows {
                            scratch.extend_from_slice(dense.row(start + r));
                        }
                        return;
                    }
                }
                lanes.clear();
                lanes.resize(groups * FEATURE_LANES * n_cols, key(f32::NAN));
                scratch.clear();
                scratch.resize((rows - groups * LANES) * n_cols, f32::NAN);
                // Store feature `f` of block row `r` in its keyed lane slot
                // (the negated key follows `LANES` later) or its tail slot.
                let mut put = |r: usize, f: usize, v: f32| {
                    if r < groups * LANES {
                        let i =
                            (r / LANES) * FEATURE_LANES * n_cols + f * FEATURE_LANES + r % LANES;
                        lanes[i] = key(v);
                        lanes[i + LANES] = key(-v);
                    } else {
                        scratch[(r - groups * LANES) * n_cols + f] = v;
                    }
                };
                if let Some(dense) = source.dense_rows() {
                    for r in 0..rows {
                        for (f, &v) in dense.row(start + r).iter().enumerate() {
                            put(r, f, if v == missing { f32::NAN } else { v });
                        }
                    }
                } else if let Some(csr) = source.csr_rows() {
                    for r in 0..rows {
                        let (indices, values) = csr.row(start + r);
                        // Reverse order so the first occurrence of a duplicated
                        // column wins, matching `DMatrix::get`.
                        for (&index, &v) in indices.iter().zip(values).rev() {
                            let v = if crate::data::is_missing(v, missing) {
                                f32::NAN
                            } else {
                                v
                            };
                            put(r, index as usize, v);
                        }
                    }
                }
            }
        }
    }

    /// Loaded row `r` as a dense `NaN`-for-missing slice, or `None` for wide
    /// sparse blocks, which are never materialized. Scratch blocks only keep
    /// the tail rows (those past the last full [`LANES`] group) row-major.
    #[inline]
    pub(super) fn row(&self, r: usize) -> Option<&[f32]> {
        match self {
            RowBlock::View {
                data,
                n_cols,
                start,
                ..
            } => Some(&data[(start + r) * n_cols..(start + r + 1) * n_cols]),
            RowBlock::Scratch {
                n_cols,
                scratch,
                tail_start,
                ..
            } => {
                let i = r
                    .checked_sub(*tail_start)
                    .expect("row-major access to a lane-major scratch row");
                Some(&scratch[i * n_cols..(i + 1) * n_cols])
            }
            RowBlock::Wide { .. } => None,
        }
    }

    /// Value of feature `f` in loaded row `r`, `None` when missing.
    #[inline]
    fn get(&self, r: usize, f: u32) -> Option<f32> {
        let Some(row) = self.row(r) else {
            let RowBlock::Wide { data, start } = self else {
                unreachable!("only wide blocks lack dense rows")
            };
            return data.get(start + r, f as usize);
        };
        let v = row[f as usize];
        if v.is_nan() { None } else { Some(v) }
    }

    /// Original leaf ids of loaded row `r` in trees `0..out.len()`, written to
    /// `out[t]`.
    fn original_leaf_ids_for_row(&self, forest: &CompactForest, r: usize, out: &mut [u32]) {
        match self.row(r) {
            Some(row) => forest.original_leaf_ids_for_row(row, out),
            None => self.wide_row_leaves(forest, r, 0..out.len(), |t, leaf| {
                out[t] = forest.original_id(leaf);
            }),
        }
    }

    /// The wide sparse fallback of the per-row walks: `sink(t, leaf)` with
    /// loaded row `r`'s arena leaf in each tree of `trees`, features looked
    /// up one at a time.
    #[inline]
    fn wide_row_leaves(
        &self,
        forest: &CompactForest,
        r: usize,
        trees: std::ops::Range<usize>,
        mut sink: impl FnMut(usize, u32),
    ) {
        for t in trees {
            sink(t, forest.leaf_id_with(t, |f| self.get(r, f)));
        }
    }

    /// The wide sparse fallback of the block walks: `sink(r, leaf)` with the
    /// arena leaf of each of the first `rows` loaded rows in tree `t`.
    #[inline]
    fn wide_leaves(
        &self,
        forest: &CompactForest,
        t: usize,
        rows: usize,
        mut sink: impl FnMut(usize, u32),
    ) {
        for r in 0..rows {
            sink(r, forest.leaf_id_with(t, |f| self.get(r, f)));
        }
    }

    /// `out[scalar_tree_output(t, parallel, k)] += weight(t) * leaf_value(row
    /// r, tree t)` for the trees `trees` of loaded row `r`, where `parallel`
    /// is the model's `num_parallel_tree`.
    fn accumulate_row(
        &self,
        forest: &CompactForest,
        r: usize,
        trees: std::ops::Range<usize>,
        parallel: usize,
        weight: impl Fn(usize) -> f32,
        out: &mut [f32],
    ) {
        if let Some(row) = self.row(r) {
            forest.accumulate_row(row, trees, parallel, weight, out);
        } else {
            let k = out.len();
            self.wide_row_leaves(forest, r, trees, |t, leaf| {
                out[scalar_tree_output(t, parallel, k)] += weight(t) * forest.leaf_value(leaf);
            });
        }
    }

    /// `out[j] += weight(t) * leaf_vector(row r, tree t)[j]` for the
    /// vector-leaf trees `trees` of loaded row `r`.
    fn accumulate_row_vector(
        &self,
        forest: &CompactForest,
        r: usize,
        trees: std::ops::Range<usize>,
        weight: impl Fn(usize) -> f32,
        out: &mut [f32],
    ) {
        if let Some(row) = self.row(r) {
            forest.accumulate_row_vector(row, trees, weight, out);
        } else {
            let k = out.len();
            self.wide_row_leaves(forest, r, trees, |t, leaf| {
                let w = weight(t);
                for (o, &v) in out.iter_mut().zip(forest.leaf_vector(leaf, k)) {
                    *o += w * v;
                }
            });
        }
    }

    /// The first `rows` loaded rows as a [`LaneBlock`] for the batch kernels,
    /// or `None` for wide sparse blocks.
    #[inline]
    fn lane_block(&self, rows: usize) -> Option<LaneBlock<'_>> {
        let tail_start = rows / LANES * LANES;
        match self {
            RowBlock::View {
                data,
                n_cols,
                start,
                lanes,
            } => Some(LaneBlock {
                lanes,
                tail: &data[(start + tail_start) * n_cols..(start + rows) * n_cols],
                n_cols: *n_cols,
                rows,
            }),
            RowBlock::Scratch {
                n_cols,
                scratch,
                lanes,
                ..
            } => Some(LaneBlock {
                lanes,
                tail: &scratch[..(rows - tail_start) * n_cols],
                n_cols: *n_cols,
                rows,
            }),
            RowBlock::Wide { .. } => None,
        }
    }

    /// `out[r * stride] = original leaf id of row r` in tree `t` over the
    /// loaded rows.
    fn original_leaf_ids(
        &self,
        forest: &CompactForest,
        t: usize,
        rows: usize,
        out: &mut [u32],
        stride: usize,
    ) {
        if let Some(block) = self.lane_block(rows) {
            forest.original_leaf_ids(t, block, out, stride);
        } else {
            self.wide_leaves(forest, t, rows, |r, leaf| {
                out[r * stride] = forest.original_id(leaf);
            });
        }
    }

    /// `out[r * stride + j] += weight * leaf_vector(row r)[j]` (all `stride`
    /// outputs) in vector-leaf tree `t` over the loaded rows.
    fn accumulate_vector(
        &self,
        forest: &CompactForest,
        t: usize,
        rows: usize,
        weight: f32,
        out: &mut [f32],
        stride: usize,
    ) {
        if let Some(block) = self.lane_block(rows) {
            forest.accumulate_vector(t, block, stride, weight, out, stride);
        } else {
            self.wide_leaves(forest, t, rows, |r, leaf| {
                let dst = &mut out[r * stride..(r + 1) * stride];
                for (o, &v) in dst.iter_mut().zip(forest.leaf_vector(leaf, stride)) {
                    *o += weight * v;
                }
            });
        }
    }

    /// `out[r * stride] += weight * leaf_value(row r)` in tree `t` over the
    /// loaded rows.
    fn accumulate(
        &self,
        forest: &CompactForest,
        t: usize,
        rows: usize,
        weight: f32,
        out: &mut [f32],
        stride: usize,
    ) {
        if let Some(block) = self.lane_block(rows) {
            forest.accumulate(t, block, weight, out, stride);
        } else {
            self.wide_leaves(forest, t, rows, |r, leaf| {
                out[r * stride] += weight * forest.leaf_value(leaf);
            });
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::model::{ModelObjective, ModelSpec};
    use crate::tree::{ChildLeaf, RegTree, SplitRule};

    const COLS: usize = 257;

    fn sparse_tree(feature: u32, vector: bool, categorical: bool) -> RegTree {
        let mut tree = if vector {
            RegTree::with_vector_root(2, 1.0)
        } else {
            RegTree::with_root(1.0)
        };
        let split = if categorical {
            SplitRule::categorical(feature, &[0, 2, 3], false)
        } else {
            SplitRule::numeric(feature, 0.0, false)
        };
        let (l, r) = tree.expand(
            0,
            split,
            ChildLeaf::new(-0.3, 1.0),
            ChildLeaf::new(0.7, 1.0),
        );
        if vector {
            tree.set_leaf_vector(l, &[-0.3, 0.13]);
            tree.set_leaf_vector(r, &[0.7, -0.21]);
        }
        tree
    }

    fn sparse_model(vector: bool) -> BoostedModel {
        let outputs = if vector { 2 } else { 1 };
        let trees = [3, 251, 5, 253]
            .into_iter()
            .enumerate()
            .map(|(i, feature)| sparse_tree(feature, vector, i == 1))
            .collect();
        BoostedModel::from_parts(
            trees,
            vec![0.9, 0.3, 1.1, 0.7],
            vec![0.17; outputs],
            ModelSpec {
                objective: ModelObjective::new(Objective::default()).unwrap(),
                max_delta_step: 0.0,
                num_class: 0,
                n_outputs: outputs,
                n_targets: outputs,
                n_features: COLS,
            },
        )
    }

    #[test]
    fn row_margins_follow_weight_and_tree_changes() {
        let mut model = sparse_model(false);
        for i in 0..19 {
            model.push_tree_weighted(sparse_tree(i, false, false), 0.73);
        }
        // The initial model has a categorical split. Replace it with a
        // numeric one so the AArch64 preweighted layout applies.
        model.trees_mut()[1] = sparse_tree(251, false, false);
        model.set_best_iteration(Some(16));
        let row = [0.5; COLS];
        let check = |m: &BoostedModel| {
            let got = m.predict_margin_row(&row, Iterations::Best).unwrap();
            let mut expected = m.base_scores()[0];
            for (tree, weight) in m.trees().iter().zip(m.tree_weights()).take(17) {
                expected += weight * tree.predict_dense(&row);
            }
            assert_eq!(got.to_bits(), expected.to_bits());
            #[cfg(target_arch = "aarch64")]
            assert!(m.layouts.packed.get().unwrap().is_some());
            got
        };
        let first = check(&model);
        model.scale_tree_weight(5, 0.2);
        let scaled = check(&model);
        assert_ne!(first, scaled);
        model.trees_mut()[0] = RegTree::with_root(1.0);
        assert_ne!(scaled, check(&model));
    }

    fn assert_scalar_oracle(model: &BoostedModel, data: &DMatrix) {
        assert!(model.compact_forest().selected_lane_slots(COLS).is_some());
        let count = model.num_trees();
        let width = model.n_outputs();
        for range in [0..count, 1..count, 1..3, 0..0] {
            let mut expected = model.initial_margins(data.into());
            for r in 0..data.n_rows() {
                for t in range.clone() {
                    let tree = &model.trees[t];
                    let leaf = tree.leaf_id_with(|f| data.get(r, f as usize));
                    for (o, &v) in tree.leaf_vector(leaf).iter().enumerate() {
                        expected[r * width + o] += model.tree_weight(t) * v;
                    }
                }
            }
            let got = model.predict_margin(data, range).unwrap();
            assert_eq!(
                got.as_slice()
                    .iter()
                    .map(|v| v.to_bits())
                    .collect::<Vec<_>>(),
                expected.iter().map(|v| v.to_bits()).collect::<Vec<_>>()
            );
        }
        for end in [3, count] {
            let ids = model.predict_leaf(data, ..end).unwrap();
            for r in 0..data.n_rows() {
                for (t, tree) in model.trees[..end].iter().enumerate() {
                    assert_eq!(
                        ids.as_slice()[r * end + t] as usize,
                        tree.leaf_id_with(|f| data.get(r, f as usize))
                    );
                }
            }
        }
    }

    #[test]
    fn selected_staging_preserves_dense_sentinels_views_csr_and_vectors() {
        // Two whole prediction blocks and a tail. Odd widths and values
        // straddling zero exercise signs, missing values, and categories.
        let rows = 2 * PREDICT_BLOCK_ROWS + 1;
        let probes = [
            -0.0,
            0.0,
            -f32::from_bits(1),
            f32::from_bits(1),
            -2.0,
            2.0,
            3.0,
            3.5,
            f32::NAN,
        ];
        let values: Vec<f32> = (0..rows * COLS)
            .map(|i| probes[(i + i / COLS) % probes.len()])
            .collect();
        let dense = DMatrix::from_dense(&values, rows, COLS).unwrap();
        let sentinel_values: Vec<f32> = values
            .iter()
            .map(|&v| if v.is_nan() { -999.0 } else { v })
            .collect();
        let sentinel =
            DMatrix::from_dense_with_missing(&sentinel_values, rows, COLS, -999.0).unwrap();
        let row_map: Vec<usize> = (0..rows).map(|r| (r * 37) % rows).collect();
        let view = dense.select_rows(&row_map).unwrap();
        let sentinel_view = sentinel.select_rows(&row_map).unwrap();
        let mut indptr = vec![0];
        let mut indices = Vec::new();
        let mut stored = Vec::new();
        for row in values.as_chunks::<COLS>().0 {
            for (f, &v) in row.iter().enumerate() {
                if !v.is_nan() {
                    indices.push(f as u32);
                    stored.push(v);
                }
            }
            indptr.push(indices.len());
        }
        let csr = DMatrix::from_csr(indptr, indices, stored, COLS).unwrap();
        let csr_view = csr.select_rows(&row_map).unwrap();
        for vector in [false, true] {
            let model = sparse_model(vector);
            for data in [&dense, &sentinel, &view, &sentinel_view, &csr, &csr_view] {
                let base: Vec<f32> = (0..rows * model.n_outputs())
                    .map(|i| (i % 11) as f32 * 0.03 - 0.13)
                    .collect();
                assert_scalar_oracle(&model, &data.clone().with_base_margin(&base).unwrap());
                // Per-row consumers such as SHAP and compact prediction
                // still receive every feature, including unstaged ones.
                let mut block = RowBlock::single_rows(data.into());
                block.load(17, 1);
                for (f, &v) in block.row(0).unwrap().iter().enumerate() {
                    assert_eq!(v.to_bits(), data.get(17, f).unwrap_or(f32::NAN).to_bits());
                }
            }
            let borrowed = model.predict_margin_rows(&values, ..).unwrap();
            assert_eq!(borrowed, model.predict_margin(&dense, ..).unwrap());
        }
    }

    #[test]
    fn mapped_dense_keys_and_tail_match_a_packed_copy() {
        let n = 320;
        for width in [3, 4, 5, 17, 173] {
            let values: Vec<_> = (0..n * width)
                .map(|i| f32::from_bits((i as u32).wrapping_mul(2_654_435_761)))
                .map(|v| if v.is_finite() { v } else { f32::NAN })
                .collect();
            let matrix = DMatrix::from_dense(&values, n, width).unwrap();
            let map: Vec<_> = (0..n).map(|i| (i * 42) % n).collect();
            let view = matrix.select_rows(&map).unwrap();
            let packed: Vec<_> = map
                .iter()
                .flat_map(|&r| values[r * width..][..width].iter().copied())
                .collect();
            let mut block = RowBlock::new((&view).into());
            for len in [256, 17, 15, 16, 31, 255, 1] {
                block.load(7, len);
                let got = block.lane_block(len).unwrap();
                let (keys, tail) =
                    crate::tree::compact::split_lanes(&packed[7 * width..][..len * width], width);
                assert_eq!(got.lanes, keys);
                assert!(
                    got.tail
                        .iter()
                        .map(|v| v.to_bits())
                        .eq(tail.iter().map(|v| v.to_bits()))
                );
            }
        }
    }

    #[test]
    fn selected_staging_rebuilds_after_appending_and_replacing_trees() {
        let values: Vec<f32> = (0..33 * COLS).map(|i| (i % 7) as f32 - 3.0).collect();
        let data = DMatrix::from_dense(&values, 33, COLS).unwrap();
        let mut model = sparse_model(false);
        assert_scalar_oracle(&model, &data);
        model.push_tree_weighted(sparse_tree(255, false, false), 0.23);
        assert_scalar_oracle(&model, &data);
        model.trees_mut()[0] = sparse_tree(256, false, true);
        assert_scalar_oracle(&model, &data);
        let sliced = model.slice(1.., 1).unwrap();
        assert_scalar_oracle(&sliced, &data);
    }
}
