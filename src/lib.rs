//! # hessboost
//!
//! Fast, deterministic gradient boosting in Rust (with Python bindings).
//! hessboost provides multi-core tree building with runtime-detected NEON and AVX2
//! SIMD, strict parameter validation, reproducible models on any thread count, and
//! stable model storage. It supports modern extensions like conformal prediction,
//! explainable boosting machines (EBMs), distributional modeling, and tree-based
//! diffusion, alongside bidirectional XGBoost JSON/UBJSON model interchange.
//!
//! ## Quick start
//!
//! Build a [`DMatrix`], set [`TrainingParams`] with its builder, train with
//! [`train`] (or [`Trainer`] for eval sets, early stopping, custom hooks,
//! and continued training), then
//! [`predict`](model::BoostedModel::predict):
//!
//! ```
//! use hessboost::prelude::*;
//!
//! # fn main() -> Result<()> {
//! // 6 rows × 2 features, row-major, plus a label per row.
//! let x = [0.0, 0.0,  1.0, 0.0,  0.0, 1.0,  1.0, 1.0,  0.5, 0.5,  0.2, 0.9];
//! let y = [0.0,       1.0,       1.0,       0.0,       0.5,       0.7];
//! let dtrain = DMatrix::from_dense(&x, 6, 2)?.with_labels(&y)?;
//!
//! let params = TrainingParams::builder()
//!     .objective(Objective::SquaredError(RegLoss::default()))
//!     .tree_method(TreeMethod::Hist)
//!     .max_depth(3)
//!     .eta(0.1)
//!     .build()?;
//!
//! let model = train(&params, &dtrain, 50)?;
//! let preds = model.predict(&dtrain, Iterations::Best)?;
//! assert_eq!((preds.n_rows(), preds.width()), (6, 1)); // `[row][output]`
//!
//! model.save("model.bin", ModelFormat::Binary)?; // native format
//! # std::fs::remove_file("model.bin").ok();
//! # Ok(())
//! # }
//! ```
//!
//! [`prelude`] holds only this workflow's items (including
//! [`TreeMethod`](config::TreeMethod) and [`Objective`](objective::Objective));
//! everything else is imported from its module.
//!
//! ## Modules
//!
//! - [`config`]: [`TrainingParams`], builder, parameter enums.
//! - [`data`]: [`DMatrix`], [`MetaInfo`](data::MetaInfo), feature types,
//!   CSV/libsvm loaders, [`data::target_stats`].
//! - [`training`]: [`train`], [`Trainer`], [`cv`](training::cv),
//!   [`training::budget`], [`training::online`].
//! - [`model`]: [`BoostedModel`] (prediction, SHAP, importance, slicing,
//!   native and XGBoost JSON/UBJSON, LightGBM text import);
//!   [`model::compact`], [`model::uncertainty`].
//! - [`objective`]: [`Objective`](objective::Objective) and its parameter
//!   types, the `Loss` trait, `CustomLoss`, [`objective::distributional`]
//!   (`dist:*` objectives).
//! - [`metric`]: [`EvalMetric`](metric::EvalMetric) (the built-in metrics),
//!   the `Metric` trait, `CustomMetric`.
//! - [`competing_risks`]: discrete-time survival and cumulative incidence.
//! - [`conformal`]: split-conformal and conformalized-quantile intervals,
//!   and model-independent online score calibration ([`conformal::online`]).
//! - [`inference`]: Boulevard boosting's confidence and prediction intervals
//!   for `f(x)`, and a Boulevard EBM's shape-function bands.
//! - [`ebm`]: explainable boosting machines' terms and shape functions.
//! - [`diffusion`]: conditional diffusion and flow matching with GBDT score
//!   models, sampling a nonparametric `p(y | x)`.
//! - [`tree`]: [`RegTree`](tree::RegTree) and nodes, for model inspection.
//! - [`error`]: `HessboostError` and `Result`.
//!
//! ## What's here
//!
//! - **Boosters:** [`BoosterKind::GbTree`](config::BoosterKind::GbTree),
//!   [`BoosterKind::Dart`](config::BoosterKind::Dart),
//!   [`BoosterKind::GbLinear`](config::BoosterKind::GbLinear), boosted random
//!   forests (`num_parallel_tree`),
//!   [`BoosterKind::Boulevard`](config::BoosterKind::Boulevard), and
//!   [`BoosterKind::Ebm`](config::BoosterKind::Ebm).
//! - **Lifecycle:** continued training and `process_type=update` refresh
//!   ([`Trainer::init_model`](training::Trainer::init_model)), a per-round
//!   hook for progress, custom stopping, and cancellation
//!   ([`Trainer::on_round`](training::Trainer::on_round)), slicing
//!   ([`BoostedModel::slice`](model::BoostedModel::slice)), `iteration_range`
//!   prediction as Rust ranges (every prediction method's
//!   [`Iterations`](model::Iterations) argument).
//! - **Prediction:** of a [`DMatrix`], of borrowed dense rows without
//!   copying them ([`predict_rows`](model::BoostedModel::predict_rows)), and
//!   of one row without allocating
//!   ([`predict_row`](model::BoostedModel::predict_row),
//!   [`predict_row_into`](model::BoostedModel::predict_row_into)), bit for bit
//!   alike in every batch: each value (each row for softmax and the sorted
//!   quantiles) is transformed on its own, with XGBoost's scalar `expf`,
//!   sigmoid, and softmax
//!   ([`transform_margins_into`](model::BoostedModel::transform_margins_into)).
//!   On AArch64, NEON transposes dense rows into comparison keys for
//!   batch prediction and routes training rows through small numeric trees
//!   when their feature bins fit in bytes. The single-row methods can
//!   walk eight shallow numeric trees at once with packed splits and
//!   preweighted leaves, preserving the order of additions.
//!   What-if prediction of rows that differ from one base row in a few
//!   features, in one walk of each tree and bit for bit their rows'
//!   predictions ([`RowVariants`](model::RowVariants),
//!   [`predict_variants_into`](model::BoostedModel::predict_variants_into)),
//!   and sound margin bounds over a box of feature values
//!   ([`margin_bounds_into`](model::BoostedModel::margin_bounds_into)).
//!   Read-only model metadata: tree weights, the outputs each tree feeds,
//!   nodes, depths, and category sets, `gblinear` weights, and the
//!   model-shrinkage record
//!   ([`tree_weights`](model::BoostedModel::tree_weights),
//!   [`tree_outputs`](model::BoostedModel::tree_outputs),
//!   [`RegTree`](tree::RegTree), [`linear`](model::BoostedModel::linear),
//!   [`shrinkage`](model::BoostedModel::shrinkage)).
//! - **Tree methods:** `exact`, `hist`, `approx`; `depthwise`/`lossguide`
//!   growth; uniform or `gradient_based` row sampling; column sampling with
//!   optional per-feature weights
//!   ([`DMatrix::with_feature_weights`](data::DMatrix::with_feature_weights)).
//! - **Data sharing:** a matrix's copies with other metadata share its
//!   values, and those with its sample weights and feature types the
//!   `hist` index binned from them, built once for every training
//!   (concurrent ones included) and kept while in use or the latest asked
//!   for, until the values are freed; row selections are views of their
//!   source's values
//!   ([`DMatrix::select_rows`](data::DMatrix::select_rows)), binned by
//!   their own rows or by their source's cuts
//!   ([`ViewCuts`](data::ViewCuts)). A dense matrix can read a caller's
//!   buffer in place
//!   ([`DMatrix::from_dense_shared`](data::DMatrix::from_dense_shared);
//!   Python's `copy=False`), and a [`BinnedMatrix`](data::BinnedMatrix)
//!   keeps only a matrix's bins and metadata (XGBoost's `QuantileDMatrix`),
//!   training as the matrix does with `hist` growth and refusing what would
//!   read the values.
//! - **Objectives** ([`Objective`](objective::Objective), each with its
//!   parameters): regression (squared, squared-log, pseudo-Huber, smoothed
//!   absolute, quantile/expectile lists), exceedance probabilities over a
//!   threshold ladder (`reg:exceedance`: `P(y ≥ k_j)` per threshold, never
//!   increasing in `j`, optional `exceedance_weight` per output), binary (logistic, logitraw, hinge)
//!   and multiclass, counts, LambdaMART and XE-NDCG ranking, survival (`survival:cox`,
//!   `survival:aft` on censored bounds), plus custom losses
//!   ([`Objective::Custom`](objective::Objective::Custom), e.g. a
//!   [`CustomLoss`](objective::CustomLoss)). The quantile and absolute losses
//!   initialize at empirical quantiles, including the lower median for
//!   absolute error. Both can set every leaf to its rows' exact residual
//!   quantile instead of the surrogate's Newton step
//!   ([`LeafEstimation::Exact`](config::LeafEstimation::Exact)).
//!   Quantile training can use a compact smoothing kernel
//!   ([`QuantileKernel`](config::QuantileKernel)) or constrain vector leaves
//!   to keep raw quantiles ordered on the training rows
//!   ([`quantile_non_crossing`](config::TrainingParams::quantile_non_crossing)).
//! - **Multi-output:** label matrices
//!   ([`DMatrix::with_label_matrix`](data::DMatrix::with_label_matrix)), one
//!   tree per output or vector-leaf trees
//!   ([`MultiStrategy::MultiOutputTree`](config::MultiStrategy::MultiOutputTree)).
//! - **Metrics** ([`EvalMetric`](metric::EvalMetric), each with its own
//!   parameters): rmse, rmsle, mae, mape, mphe, logloss, error, auc, aucpr,
//!   mlogloss, merror, poisson/gamma/tweedie-nloglik, gamma-deviance, ndcg, map, pre,
//!   quantile, expectile, exceedance-logloss, exceedance-brier, exceedance-twcrps
//!   ([`metric::tail`] also reports calibration and capped conditional means), cox/aft-nloglik,
//!   interval-regression-accuracy, plus
//!   a custom hook ([`Trainer::custom_metric`](training::Trainer::custom_metric),
//!   reported after built-in metrics). XGBoost-compatible parameter dictionaries parse through
//!   [`TrainingParams::from_xgboost`](config::TrainingParams::from_xgboost):
//!   `@k` ranking cutoffs and `@rho` on tweedie-nloglik, other suffixes
//!   refused.
//! - **Modeling:** monotone and interaction constraints, native categorical
//!   splits, early stopping, feature importance, QuadratureTreeSHAP values
//!   and interactions
//!   ([`predict_contribs`](model::BoostedModel::predict_contribs) /
//!   [`predict_interactions`](model::BoostedModel::predict_interactions)),
//!   one model predicting several models' mean margin (bagging,
//!   [`BoostedModel::average`](model::BoostedModel::average)), which stays
//!   an average when refreshed on new rows (`process_type=update` divides
//!   the refreshed leaves by each tree's
//!   [`leaf_divisor`](tree::RegTree::leaf_divisor)).
//!   Online updates refuse averaged models; update the constituent models
//!   first, then average.
//! - **I/O:** libsvm/CSV loaders, native binary + JSON, XGBoost JSON and
//!   UBJSON import/export ([XGBoost interchange](model#xgboost-interchange)),
//!   LightGBM 4.x text model import
//!   ([`ModelFormat::LightgbmText`](model::ModelFormat::LightgbmText); see
//!   [LightGBM import](model#lightgbm-import)), all through one
//!   [`ModelFormat`](model::ModelFormat) with byte-level
//!   [`detect`](model::ModelFormat::detect)ion; models compiled into the
//!   binary with [`EmbeddedModel`](model::EmbeddedModel).
//! - **Validation:** cross-validation ([`cv`](training::cv)), custom,
//!   forward-chaining (time-ordered, purged by a row gap), or purged forward
//!   (timestamped rows, purged by each label window, in test blocks of the
//!   last decision times or starting at given times such as calendar
//!   periods, over every row or a row subset such as the labeled rows:
//!   [`Fold::purged_forward`](training::Fold::purged_forward),
//!   [`Fold::purged_forward_at`](training::Fold::purged_forward_at), and
//!   their `_rows` variants)
//!   [`Fold`](training::Fold)s with fold-mean or leakage-safe per-fold
//!   early stopping on a purged tail of each fold's training rows, the last
//!   share of their time span or row count
//!   ([`CrossValidation`](training::CrossValidation),
//!   [`CvStopping`](training::CvStopping),
//!   [`PurgedTail`](training::PurgedTail),
//!   [`TailCut`](training::TailCut)); each fold's round count and
//!   every row's out-of-fold margins
//!   ([`CvReport`](training::CvReport)); whole-query folds of
//!   ranking data; ordered target statistics fitted inside each fold
//!   ([`CrossValidation::target_stats`](training::CrossValidation::target_stats));
//!   continuing a model in every fold; refitting on every row at the
//!   chosen round count
//!   ([`CrossValidation::refit`](training::CrossValidation::refit)).
//! - **Advanced & experimental methods (opt-in):**
//!   - [`competing_risks`] fits a joint discrete-time model for mutually
//!     exclusive first events with right censoring;
//!   - split-conformal and conformalized-quantile intervals with
//!     finite-sample marginal coverage ([`conformal`]);
//!   - scalar/linear online score calibration with forecast-time receipts
//!     for ordered delayed feedback ([`conformal::online`]); its coverage
//!     assumptions differ from held-out split conformal;
//!   - asymmetric bands with per-horizon location shifts, block updates,
//!     missing labels and resumable pending forecasts ([`conformal::online::bands`]);
//!   - Boulevard boosting (Zhou & Hooker, JMLR 2022) and its dropout
//!     (BRAT-D) and parallel (BRAT-P) variants (Fang, Tan & Hooker, NeurIPS
//!     2025) with CLT-based confidence intervals for `f(x)`, prediction and
//!     reproduction intervals, an
//!     honest leaf refit, and exact or Nyström variance
//!     ([`BoosterKind::Boulevard`](config::BoosterKind::Boulevard),
//!     [`inference`]);
//!   - explainable boosting machines (GA²M: cyclic per-feature boosting,
//!     early-stopped outer bags, FAST pair terms, numerical and categorical
//!     terms; Lou et al., KDD 2012/2013, InterpretML)
//!     with per-term shape functions, and their Boulevard variant (Fang, Tan,
//!     Pipping & Hooker, AISTATS 2026) with confidence bands on every shape
//!     ([`BoosterKind::Ebm`](config::BoosterKind::Ebm), [`ebm`],
//!     [`EbmInference`](inference::EbmInference));
//!   - CatBoost-style ordered target statistics ([`data::target_stats`]);
//!   - split-group child constraints: a split only where both children
//!     hold rows of at least `min_child_groups` distinct groups, each row's
//!     group its independent unit of evidence (one symbol on one day, an
//!     episode), counted exactly over each node's sampled rows
//!     ([`min_child_groups`](config::TrainingParams::min_child_groups),
//!     [`DMatrix::with_split_groups`](data::DMatrix::with_split_groups));
//!   - LightGBM options `extra_trees`, `path_smooth`, `linear_tree` leaves
//!     ([`TrainingParams::extra_trees`](config::TrainingParams::extra_trees),
//!     [`path_smooth`](config::TrainingParams::path_smooth),
//!     [`linear_tree`](config::TrainingParams::linear_tree),
//!     [`LinearLeaves`](tree::LinearLeaves)), and linear leaves that clamp
//!     their inputs to the ranges they were fit on, so they stay flat
//!     beyond them ([`LinearTree::clamp`](config::LinearTree::clamp),
//!     `linear_clamp`);
//!   - LightGBM class-balanced bagging for binary classification
//!     ([`BalancedBagging`](config::BalancedBagging): `pos_bagging_fraction`,
//!     `neg_bagging_fraction`), in place of `subsample`;
//!   - LightGBM XE-NDCG ranking
//!     ([`Objective::RankXendcg`](objective::Objective::RankXendcg); its keyed
//!     per-round draws differ from LightGBM's random stream) and query-level
//!     bagging ([`QueryBagging`](config::QueryBagging), `bagging_by_query`);
//!   - CatBoost-style symmetric trees
//!     ([`GrowPolicy::Symmetric`](config::GrowPolicy::Symmetric)), routed by
//!     bit pattern in batch prediction;
//!   - *Boosted Trees on a Diet* reuse penalties
//!     (`toad_penalty_feature`, `toad_penalty_threshold`) and a bit-packed
//!     layout with bit-identical margins ([`model::compact`]);
//!   - LightGBM-style quantized gradients
//!     ([`QuantizedGrad`](config::QuantizedGrad), `use_quantized_grad`);
//!   - PerpetualBooster-style budget training: one `budget` instead of
//!     `eta`/depth/rounds ([`training::budget`]);
//!   - in-place row addition and deletion (incremental learning and machine
//!     unlearning) for trained hist models, exact or approximate, on
//!     row-weighted data and under row and column subsampling
//!     ([`training::online`]);
//!   - adaptive mixtures of scalar boosters or recorded predictions with
//!     delayed labels and multiple loss half-lives ([`model::adaptive`]);
//!   - distributional boosting (NGBoost / XGBoostLSS style): `dist:normal`,
//!     `dist:lognormal`, `dist:gamma`, `dist:poisson`, `dist:negbinomial`,
//!     `dist:student_t` (heavy-tailed location-scale with learned degrees of
//!     freedom) per-row distributions
//!     ([`predict_distribution`](model::BoostedModel::predict_distribution),
//!     [`objective::distributional`]), scored by `nll` / `crps`;
//!   - CatBoost's Stochastic Gradient Langevin Boosting and model shrinkage
//!     ([`langevin`](config::TrainingParams::langevin),
//!     [`model_shrink`](config::TrainingParams::model_shrink),
//!     [`posterior_sampling`](config::TrainingParams::posterior_sampling))
//!     with virtual ensembles: knowledge, data, and total uncertainty from
//!     one model's exactly rebuilt truncations
//!     ([`predict_uncertainty`](model::BoostedModel::predict_uncertainty),
//!     [`model::uncertainty`]);
//!   - nonparametric `p(y | x)` by tree-based conditional diffusion
//!     (Treeffuser) and flow matching (DiffGBM) for scalar or vector
//!     labels, sampled deterministically ([`diffusion`]);
//!   - ForestFlow / ForestDiffusion tabular generation and imputation
//!     ([`diffusion::forest`]);
//!   - native Metal on macOS 10.15+ (`metal` feature): bit-identical GPU
//!     prediction ([`to_gpu`](model::BoostedModel::to_gpu), ~3x faster at
//!     scale) and bit-identical GPU histograms
//!     ([`device`](config::TrainingParams::device) = `metal`; exact integer
//!     sums, CPU fallback outside their exact domain). Documented only in
//!     macOS builds with the feature (`cargo doc --features metal`);
//!     elsewhere [`backend::metal`] is a stub.
//!   - portable GPU support through wgpu (`wgpu` feature; Vulkan,
//!     Metal, DirectX 12): the same bit-identical prediction
//!     ([`to_wgpu`](model::BoostedModel::to_wgpu)) and histograms
//!     ([`device`](config::TrainingParams::device) = `wgpu`), runnable
//!     without a GPU on a software adapter such as Mesa's lavapipe
//!     ([`backend::wgpu`]).
//!   - NVIDIA CUDA on Linux (`cuda` feature): the same bit-identical
//!     prediction ([`to_cuda`](model::BoostedModel::to_cuda)) and training
//!     ([`device`](config::TrainingParams::device) = `cuda`/`cuda:<n>`;
//!     exact integer sums or the CPU's ordered `f64` sums, CPU fallback
//!     for the rest), with the driver loaded at run time; building the
//!     feature needs CUDA 13's headers and libclang, running it no CUDA
//!     toolkit ([`backend::cuda`]).
//!
//! `examples/` has one program per topic (`train_regression`,
//! `binary_classification`, `multiclass`, `ranking`, `rank_xendcg`, `shap`,
//! `model_io`, `custom_objective`, `constraints`, `conformal`,
//! `boulevard_inference`, `ebm`, `compact_model`, `distributional`,
//! `virtual_ensembles`, `tree_diffusion`, `forest_flow`, `budget`,
//! `balanced_bagging`, `online_update`, `ordered_target_stats`, `pfn_boost`,
//! `metal` with `--features metal` on macOS, `wgpu` with `--features wgpu`). Run one with
//! `cargo run --release --example binary_classification`.
//!
//! ## Compatibility notes
//!
//! While hessboost is a standalone library, it offers extensive compatibility with
//! XGBoost 3.5.0 configurations and models:
//! [`TrainingParams::from_xgboost`](config::TrainingParams::from_xgboost)
//! reads XGBoost `params` dictionaries (keys, aliases, and value spellings), and
//! unsupported settings are refused. Deterministic configurations reproduce XGBoost
//! predictions within `1e-4` (quantile cuts bit for bit), and imported XGBoost models
//! predict and explain identically. RNG-driven options (subsampling,
//! forests, DART) match in quality only — the random streams differ.
//! Categorical features use one-hot splits by default; set
//! [`max_cat_to_onehot`](config::TrainingParams::max_cat_to_onehot) to `4`
//! for the former partition threshold. XGBoost 3.5 uses `scale_pos_weight`
//! only for logistic objectives. hessboost retains positive-label weighting
//! for squared error and Gamma as an extension.
//! ### Not implemented
//!
//! - Distributed and external-memory training.
//! - `reg:normal`, `reg:squaredlog1perror`, and `multi_projection_ratio`.
//! - Serialization or out-of-order feedback for scalar/linear online score
//!   calibration, or general delayed/conditional coverage guarantees.
//! - Serialization of an [`OnlineModel`](training::online::OnlineModel)'s
//!   update state: `from_model` rebuilds it by replay, which under
//!   `subsample` cannot recover the row samples an approximate update kept.
//! - XGBoost options available at one setting only (so they are not
//!   [`TrainingParams`] fields; `from_xgboost` accepts exactly that
//!   setting): gblinear uses `updater = coord_descent`
//!   with `feature_selector = cyclic`; LambdaMART uses
//!   `lambdarank_pair_method = topk` (no `lambdarank_unbiased` or
//!   `ndcg_exp_gain`); DART has no `sample_type` or `normalize_type` (it
//!   samples uniformly and normalizes by `tree`); categorical splits use
//!   XGBoost's default `max_cat_threshold = 64`; and, writing no
//!   log output, hessboost takes `verbosity = 0` only.
//! - The metric `error@t` (XGBoost's classification threshold suffix)
//!   and the `-` variants of the ranking metrics
//!   (`ndcg-`, `ndcg@k-`, `map-`, `map@k-`); these names are refused.
//! - XGBoost import and export of gblinear models.
//! - gblinear on categorical features: refused, as XGBoost refuses it
//!   (type the column numerical to fit its codes as one weight).
//! - `scale_pos_weight = 0`: XGBoost's bound is `>= 0`; hessboost's
//!   [`RegLoss::new`](objective::RegLoss::new) needs a positive weight, so
//!   configurations and XGBoost files with `0` are refused.
//!
//! [`DMatrix`]: data::DMatrix
//! [`TrainingParams`]: config::TrainingParams
//! [`BoostedModel`]: model::BoostedModel
//! [`train`]: training::train
//! [`Trainer`]: training::Trainer
#![forbid(unsafe_op_in_unsafe_fn)]
#![warn(missing_docs)]

pub mod backend;
mod check;
pub mod competing_risks;
pub mod config;
pub mod conformal;
pub mod data;
pub mod diffusion;
pub mod ebm;
pub mod error;
pub mod inference;
pub mod metric;
pub mod model;
pub mod objective;
mod rng;
mod simd;
#[cfg(test)]
mod test_support;
pub mod training;
pub mod tree;
/// `1e-6` in `f64` arithmetic, where the crate compares against XGBoost's
/// `kRtEps` in double precision (the `f64` literal, not [`K_RT_EPS_F32`]
/// widened).
pub(crate) const K_RT_EPS: f64 = 1e-6;
/// XGBoost's `kRtEps` (`1e-6f`): the floor of sampling weights and near-zero sums.
pub(crate) const K_RT_EPS_F32: f32 = 1e-6;
/// The train-and-predict workflow in one import: `use hessboost::prelude::*;`.
///
/// Holds the data container, the parameters, the training entry points, the
/// model, the error types, and the types their everyday methods take:
/// [`TreeMethod`](config::TreeMethod) (for
/// [`TrainingParamsBuilder::tree_method`](config::TrainingParamsBuilder::tree_method)),
/// [`ImportanceType`](model::ImportanceType) (for
/// [`BoostedModel::feature_importance`](model::BoostedModel::feature_importance)),
/// [`Objective`](objective::Objective) (for
/// [`TrainingParamsBuilder::objective`](config::TrainingParamsBuilder::objective))
/// with [`RegLoss`](objective::RegLoss) (the parameter of its default
/// `reg:squarederror`), and [`EvalMetric`](metric::EvalMetric) (for
/// [`TrainingParamsBuilder::eval_metric`](config::TrainingParamsBuilder::eval_metric)).
/// Everything else (the other parameter enums, the other objectives' and
/// metrics' parameters, conformal intervals, ...) is imported from its module.
pub mod prelude {
    pub use crate::config::{TrainingParams, TreeMethod};
    pub use crate::data::DMatrix;
    pub use crate::error::{HessboostError, Result};
    pub use crate::metric::EvalMetric;
    pub use crate::model::{BoostedModel, ImportanceType, Iterations, ModelFormat};
    pub use crate::objective::{Objective, RegLoss};
    pub use crate::training::{Trainer, train};
}
/// Implementation details the crate's own benchmarks and parity tests
/// drive directly (histogram construction, tree growth, quantile cuts). Not
/// part of the public API: hidden from the docs and changed without notice.
#[doc(hidden)]
pub mod internals {
    #[cfg(all(target_os = "linux", feature = "cuda"))]
    pub use crate::backend::cuda::diagnostics::{NodeCounts, ScanDiagnostics};
    pub use crate::data::ghist::GHistIndex;
    pub use crate::data::quantile::HistCuts;
    pub use crate::tree::builder::HistTreeBuilder;
    pub use crate::tree::hist::{CpuBackend, HistogramBackend, zeroed};
    pub use crate::tree::sampler::ColumnSampler;
}
