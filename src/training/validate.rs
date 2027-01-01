//! Request validation: what training refuses before anything is built.

use super::eval::EvalSet;
use super::row_sampling::gradient_sampling;
use crate::config::{BoosterKind, Device, ProcessType, TrainingParams, TreeMethod};
use crate::data::{DMatrix, FeatureType, SketchedRows};
use crate::error::{HessboostError, Result};
use crate::model::BoostedModel;
use crate::objective::Loss;
use crate::training::multi_output;
use std::num::NonZeroUsize;

/// Check that a freshly trained model would load again. Arithmetic that
/// overflows `f32` (from extreme labels, weights, or margins) leaves
/// non-finite values the model formats refuse; report it when training
/// returns, not at load time.
pub(super) fn validate_trained_model(model: &BoostedModel) -> Result<()> {
    model.validate_structure().map_err(|e| {
        let reason = match e {
            HessboostError::ModelFormat(reason) => reason,
            other => other.to_string(),
        };
        HessboostError::model_format(format!("training produced an invalid model: {reason}"))
    })
}

/// Refuse `dtrain`'s feature weights on a training path that samples no
/// columns (`reason` names it): they only steer the tree builders' column
/// sampling.
pub(super) fn reject_feature_weights(dtrain: &DMatrix, reason: &'static str) -> Result<()> {
    if dtrain.feature_weights().is_some() {
        return Err(HessboostError::invalid_data("feature_weights", reason));
    }
    Ok(())
}

/// The checks [`Trainer::train`](super::Trainer::train) runs on `params` and `dtrain` before
/// anything is built (no eval sets, no early stopping), with the loss
/// `params` train: for callers that train on `dtrain` without going through
/// [`Trainer`](super::Trainer) and must refuse exactly what training refuses.
pub(super) fn validate_training_data(params: &TrainingParams, dtrain: &DMatrix) -> Result<()> {
    let objective = params.loss(dtrain.n_targets())?;
    validate_request(
        &TrainRequest {
            params,
            dtrain,
            evals: &[],
            early_stopping_rounds: None,
        },
        objective.as_ref(),
    )
}

/// Refuse what training on a binned matrix, whose index was cut with
/// `max_bin`, cannot run: anything that reads the feature values its bins
/// replaced. `hist` growth reads only the bins, and so do the options
/// copied below; every other field must keep its default
/// ([`TrainingParams::refuse_changes_from`] compares them all), so an
/// option added later is refused until it is vetted here. Continuing a
/// model (`continued`), whose trees route rows by feature value, is refused
/// too, and so is `device = cuda`, whose recovery from a device failure
/// recomputes the margins by value.
pub(super) fn validate_binned_request(
    params: &TrainingParams,
    max_bin: usize,
    continued: bool,
) -> Result<()> {
    if continued {
        return Err(HessboostError::incompatible_model(
            "init_model",
            "a binned matrix cannot continue a model: its trees route rows by feature value",
        ));
    }
    if params.max_bin != max_bin {
        return Err(HessboostError::invalid_param(
            "max_bin",
            format!(
                "the matrix was binned with max_bin = {max_bin}, which training must use, not {}",
                params.max_bin
            ),
        ));
    }
    if matches!(params.device, Device::Cuda { .. }) {
        return Err(HessboostError::invalid_param(
            "device",
            "a binned matrix does not train on CUDA, which recovers from a device failure by \
             routing rows by feature value",
        ));
    }
    let tree_method = match params.tree_method {
        method @ (TreeMethod::Hist | TreeMethod::Auto) => method,
        _ => TrainingParams::default().tree_method,
    };
    let supported = TrainingParams {
        nthread: params.nthread,
        seed: params.seed,
        device: params.device,
        objective: params.objective.clone(),
        base_score: params.base_score,
        eval_metric: params.eval_metric.clone(),
        eta: params.eta,
        gamma: params.gamma,
        max_depth: params.max_depth,
        max_leaves: params.max_leaves,
        min_child_weight: params.min_child_weight,
        min_child_groups: params.min_child_groups,
        max_delta_step: params.max_delta_step,
        subsample: params.subsample,
        colsample_bytree: params.colsample_bytree,
        colsample_bylevel: params.colsample_bylevel,
        colsample_bynode: params.colsample_bynode,
        lambda: params.lambda,
        alpha: params.alpha,
        tree_method,
        grow_policy: params.grow_policy,
        max_bin: params.max_bin,
        max_cat_to_onehot: params.max_cat_to_onehot,
        monotone_constraints: params.monotone_constraints.clone(),
        interaction_constraints: params.interaction_constraints.clone(),
        num_parallel_tree: params.num_parallel_tree,
        sampling_method: params.sampling_method,
        balanced_bagging: params.balanced_bagging,
        bagging_by_query: params.bagging_by_query,
        multi_strategy: params.multi_strategy,
        leaf_estimation: params.leaf_estimation,
        extra_trees: params.extra_trees,
        path_smooth: params.path_smooth,
        quantized: params.quantized,
        ..TrainingParams::default()
    };
    params.refuse_changes_from(
        &supported,
        "dtrain",
        "a binned matrix holds no feature values, which these options read",
    )
}

/// What [`validate_request`] checks: the training call's configuration and
/// data, before anything is built.
pub(super) struct TrainRequest<'a> {
    pub(super) params: &'a TrainingParams,
    pub(super) dtrain: &'a DMatrix,
    pub(super) evals: &'a [EvalSet<'a>],
    pub(super) early_stopping_rounds: Option<NonZeroUsize>,
}
/// Refuse a training call that cannot run: invalid parameters, early
/// stopping without eval sets, unlabeled or mismatched data, a constraint
/// on split groups the training matrix lacks, constraints naming missing
/// features, feature weights on a path that samples no columns, and
/// objective settings a saved model could not rebuild. The checks run, and
/// report their first refusal, in this order.
pub(super) fn validate_request(request: &TrainRequest, objective: &dyn Loss) -> Result<()> {
    let &TrainRequest {
        params,
        dtrain,
        evals,
        ..
    } = request;
    validate_setup(request, objective)?;
    validate_query_bagging(params, dtrain)?;
    if objective.requires_labels() && dtrain.labels().is_none() {
        return Err(HessboostError::EmptyDataset("train: dtrain has no labels"));
    }
    validate_balanced_bagging(params, dtrain)?;
    validate_split_groups(params, dtrain, objective)?;
    validate_datasets(objective, dtrain, evals)?;
    validate_constraints(params, dtrain.n_cols())?;
    validate_booster(request, objective)?;
    validate_shrinkage_margins(request)?;
    BoostedModel::check_iteration_size(objective.n_outputs(), params.num_parallel_tree)
}

/// The parameters themselves, the multi-output strategy for `objective`'s
/// outputs, and the early-stopping patience and its eval sets.
fn validate_setup(request: &TrainRequest, objective: &dyn Loss) -> Result<()> {
    let &TrainRequest {
        params,
        evals,
        early_stopping_rounds,
        ..
    } = request;
    params.validate()?;
    multi_output::validate(params, objective.n_outputs())?;
    if early_stopping_rounds.is_some() && evals.is_empty() {
        return Err(HessboostError::invalid_param(
            "early_stopping_rounds",
            "requires at least one evaluation dataset",
        ));
    }
    Ok(())
}

/// `min_child_groups` counts the training rows' split groups, so the
/// training matrix must have them. It counts them by the rows' bins, which
/// route every row it counts (those of nonzero Hessian) as its values do
/// only when the cuts were sketched from all of them. Under `hist`, a
/// [`ViewCuts::Source`](crate::data::ViewCuts::Source) view weighing rows
/// its source weighs zero breaks that. `approx` sketches each tree's cuts
/// from its gradients, except that a constant Hessian's first cuts serve
/// every tree: gradient-based sampling then trains later trees on rows the
/// first tree's sample left out, which those cuts never saw.
fn validate_split_groups(
    params: &TrainingParams,
    dtrain: &DMatrix,
    objective: &dyn Loss,
) -> Result<()> {
    if !params.split_groups_on() {
        return Ok(());
    }
    if dtrain.split_groups().is_none() {
        return Err(HessboostError::invalid_data(
            "split_groups",
            format!(
                "`min_child_groups = {}` requires split groups on the training dataset",
                params.min_child_groups
            ),
        ));
    }
    if params.tree_method == TreeMethod::Approx {
        if objective.const_hess() && gradient_sampling(params) {
            return Err(HessboostError::invalid_param(
                "min_child_groups",
                "under `tree_method = approx` with gradient-based sampling needs a Hessian \
                 that varies: a constant one's cuts are sketched once, from the first tree's \
                 sample, and later samples train on rows they never saw (use `tree_method = \
                 hist`)",
            ));
        }
    } else if dtrain.sketched_rows() == SketchedRows::Partial {
        return Err(HessboostError::invalid_data(
            "weights",
            "`min_child_groups` needs every weighted row in the cuts: this view with its \
             source's cuts weighs rows its source weighs zero",
        ));
    }
    Ok(())
}

/// Query bagging needs non-empty query groups covering `dtrain`.
fn validate_query_bagging(params: &TrainingParams, dtrain: &DMatrix) -> Result<()> {
    if params.bagging_by_query.is_none() {
        return Ok(());
    }
    let Some(group) = dtrain.group() else {
        return Err(HessboostError::invalid_data(
            "group_sizes",
            "`bagging_by_query` requires query group sizes on the training dataset",
        ));
    };
    if !group.partitions(dtrain.n_rows()) || group.iter_ranges().any(|(start, end)| start == end) {
        return Err(HessboostError::invalid_data(
            "group_sizes",
            "`bagging_by_query` requires non-empty query groups covering all training rows",
        ));
    }
    Ok(())
}

/// Class-balanced bagging needs one column of labels exactly 0 or 1.
fn validate_balanced_bagging(params: &TrainingParams, dtrain: &DMatrix) -> Result<()> {
    if params.balanced_bagging.is_none() {
        return Ok(());
    }
    if dtrain.n_targets() != 1 {
        return Err(HessboostError::invalid_data(
            "labels",
            "balanced bagging requires exactly one label column",
        ));
    }
    let labels = dtrain.labels().ok_or(HessboostError::EmptyDataset(
        "train: balanced bagging requires binary labels",
    ))?;
    if labels.iter().any(|&label| label != 0.0 && label != 1.0) {
        return Err(HessboostError::invalid_data(
            "labels",
            "balanced bagging requires labels exactly 0 or 1",
        ));
    }
    Ok(())
}

/// The monotone and interaction constraints name only features of the
/// training matrix's `n_features`.
fn validate_constraints(params: &TrainingParams, n_features: usize) -> Result<()> {
    if params.monotone_constraints.len() > n_features {
        return Err(HessboostError::invalid_param(
            "monotone_constraints",
            "contains more entries than the training matrix has features",
        ));
    }
    for group in &params.interaction_constraints {
        if group.is_empty() {
            return Err(HessboostError::invalid_param(
                "interaction_constraints",
                "constraint groups cannot be empty",
            ));
        }
        if let Some(&feature) = group.iter().find(|&&f| f as usize >= n_features) {
            return Err(HessboostError::FeatureOutOfBounds {
                index: feature as usize,
                num_features: n_features,
            });
        }
    }
    Ok(())
}

/// The booster- and process-specific refusals: feature weights where no
/// columns are sampled, categorical features (in the training matrix or an
/// eval set) under gblinear, as XGBoost refuses them, then Boulevard's and
/// the EBM's data requirements.
fn validate_booster(request: &TrainRequest, objective: &dyn Loss) -> Result<()> {
    let &TrainRequest { params, dtrain, .. } = request;
    if params.booster == BoosterKind::GbLinear {
        reject_feature_weights(dtrain, "gblinear does not sample columns")?;
        let dtrain_set = EvalSet {
            data: dtrain,
            name: "dtrain",
        };
        for set in std::iter::once(dtrain_set).chain(request.evals.iter().copied()) {
            if set.data.feature_types().contains(&FeatureType::Categorical) {
                return Err(HessboostError::invalid_data(
                    "feature_types",
                    "gblinear doesn't support categorical features",
                )
                .in_dataset(set.name));
            }
        }
    }
    if matches!(params.process_type, ProcessType::Update(_)) {
        reject_feature_weights(dtrain, "`process_type=update` does not sample columns")?;
    }
    if matches!(params.booster, BoosterKind::Boulevard(_)) {
        validate_boulevard_request(request, objective, "booster = boulevard")?;
    }
    if matches!(params.booster, BoosterKind::Ebm(_)) {
        validate_ebm_request(request, objective)?;
    }
    Ok(())
}

/// Model shrinkage multiplies the intercept-and-trees margin every
/// iteration; a per-row `base_margin` replaces the intercept and would be
/// shrunk with it in the caches but not in prediction (CatBoost refuses
/// baselines with shrinkage too, `options_helper.cpp`).
fn validate_shrinkage_margins(request: &TrainRequest) -> Result<()> {
    let &TrainRequest {
        params,
        dtrain,
        evals,
        ..
    } = request;
    if params.model_shrinkage_on()
        && let Some(name) = std::iter::once(EvalSet {
            data: dtrain,
            name: "dtrain",
        })
        .chain(evals.iter().copied())
        .find_map(|set| set.data.base_margin().map(|_| set.name))
    {
        return Err(HessboostError::invalid_data(
            "base_margin",
            "model shrinkage (`model_shrink_rate`) is not supported with a `base_margin`",
        )
        .in_dataset(name));
    }
    Ok(())
}

/// The data-dependent refusals of `booster = boulevard` (and, as `who`
/// names, of the Boulevard EBM): its inference ([`crate::inference`])
/// models one squared-error label column with equal noise per row, around
/// the intercept alone. Early stopping is refused too: the prediction
/// averages every round, so a `best_iteration` prefix of the trees is not a
/// Boulevard estimate.
fn validate_boulevard_request(
    request: &TrainRequest,
    objective: &dyn Loss,
    who: &str,
) -> Result<()> {
    let refuse = |name: &'static str, reason: &str| {
        Err(HessboostError::invalid_param(
            name,
            format!("`{who}`: {reason}"),
        ))
    };
    let refuse_data = |input: &'static str, reason: &str| {
        HessboostError::invalid_data(input, format!("`{who}`: {reason}"))
    };
    if request.early_stopping_rounds.is_some() {
        return refuse(
            "early_stopping_rounds",
            "the model averages every round, so it cannot stop at a best iteration",
        );
    }
    if objective.name() != "reg:squarederror" {
        return refuse(
            "objective",
            &format!("supports reg:squarederror only, got `{}`", objective.name()),
        );
    }
    let dtrain = request.dtrain;
    if dtrain.n_targets() != 1 || objective.n_outputs() != 1 {
        return Err(refuse_data(
            "labels",
            &format!("needs one label column, got {}", dtrain.n_targets()),
        ));
    }
    if dtrain
        .weights()
        .is_some_and(|w| w.iter().any(|&v| v != 1.0))
    {
        return Err(refuse_data(
            "weights",
            "row weights other than 1 are not supported",
        ));
    }
    let dtrain_set = EvalSet {
        data: dtrain,
        name: "dtrain",
    };
    for set in std::iter::once(dtrain_set).chain(request.evals.iter().copied()) {
        if set.data.base_margin().is_some() {
            return Err(
                refuse_data("base_margin", "base margins are not supported").in_dataset(set.name)
            );
        }
    }
    Ok(())
}

/// The data-dependent refusals of `booster = ebm`: one output, numerical
/// features, no feature weights or base margins (the terms and their
/// centering assume the intercept alone), and not both early-stopping
/// rules (`Trainer::early_stopping_rounds` and the per-bag
/// `ebm_early_stopping_rounds` would pick different models); with
/// `ebm_boulevard` also Boulevard's refusals (squared error, unit row
/// weights, no base margins, no early stopping).
fn validate_ebm_request(request: &TrainRequest, objective: &dyn Loss) -> Result<()> {
    let refuse = |name: &'static str, reason: &str| {
        Err(HessboostError::invalid_param(
            name,
            format!("`booster = ebm`: {reason}"),
        ))
    };
    let refuse_data = |input: &'static str, reason: &str| {
        Err(HessboostError::invalid_data(
            input,
            format!("`booster = ebm`: {reason}"),
        ))
    };
    if request.early_stopping_rounds.is_some()
        && request.params.ebm_settings().early_stopping().is_some()
    {
        return refuse(
            "early_stopping_rounds",
            "cannot be combined with `ebm_early_stopping_rounds`: the two stopping rules would \
             pick different models",
        );
    }
    if request.dtrain.n_targets() != 1 {
        return refuse_data(
            "labels",
            &format!("needs one label column, got {}", request.dtrain.n_targets()),
        );
    }
    if objective.n_outputs() != 1 {
        return refuse(
            "objective",
            &format!(
                "needs a single-output objective, got `{}`",
                objective.name()
            ),
        );
    }
    if request.dtrain.base_margin().is_some() {
        return refuse_data(
            "base_margin",
            "base margins are not supported: the terms and their centering assume the \
             intercept alone",
        );
    }
    if request.params.ebm_settings().early_stopping().is_some() && request.dtrain.group().is_some()
    {
        return refuse(
            "ebm_early_stopping_rounds",
            "early stopping scores each bag's held-out rows, which split the query groups; not \
             supported with query groups",
        );
    }
    super::ebm::validate_data(request.dtrain)?;
    if request.params.ebm_settings().boulevard() {
        validate_boulevard_request(request, objective, "ebm_boulevard")?;
    }
    Ok(())
}
/// What every dataset of a training run must match: the training matrix's
/// label columns and feature count, and the objective's output count (a
/// `base_margin`'s width).
#[derive(Clone, Copy)]
struct DatasetContract {
    targets: usize,
    features: usize,
    outputs: usize,
}

impl DatasetContract {
    /// The contract `dtrain` sets for training with `objective`.
    fn of(dtrain: &DMatrix, objective: &dyn Loss) -> Self {
        DatasetContract {
            targets: dtrain.n_targets(),
            features: dtrain.n_cols(),
            outputs: objective.n_outputs(),
        }
    }
}

/// Check `dtrain` and then every eval set, in order, against the contract
/// `dtrain` sets ([`validate_dataset`]).
pub(super) fn validate_datasets(
    objective: &dyn Loss,
    dtrain: &DMatrix,
    evals: &[EvalSet],
) -> Result<()> {
    let contract = DatasetContract::of(dtrain, objective);
    validate_dataset(objective, dtrain, contract, "dtrain")?;
    for set in evals {
        validate_dataset(objective, set.data, contract, set.name)?;
    }
    Ok(())
}

/// Shape and metadata checks for one dataset (named `name` in errors)
/// against `contract`, followed by the objective's own [`validate_info`]
/// label-domain checks.
///
/// [`validate_info`]: crate::objective::Loss::validate_info
fn validate_dataset(
    objective: &dyn Loss,
    data: &DMatrix,
    contract: DatasetContract,
    name: &str,
) -> Result<()> {
    let DatasetContract {
        targets: n_targets,
        features: n_features,
        outputs: n_out,
    } = contract;
    match data.labels() {
        None if objective.requires_labels() => {
            return Err(HessboostError::invalid_data(
                "labels",
                "missing; the objective needs labels",
            )
            .in_dataset(name));
        }
        None => {}
        Some(labels) => {
            let expected = data.n_rows().checked_mul(n_targets).ok_or_else(|| {
                HessboostError::invalid_data("labels", "expected length overflows usize")
            })?;
            if labels.len() != expected {
                return Err(HessboostError::dimension_mismatch(
                    "labels length (n_rows * training n_targets)",
                    expected,
                    labels.len(),
                ));
            }
        }
    }
    if data.n_cols() != n_features {
        return Err(HessboostError::dimension_mismatch(
            "dataset feature count",
            n_features,
            data.n_cols(),
        ));
    }
    if let Some(margin) = data.base_margin() {
        let expected = data.n_rows().checked_mul(n_out).ok_or_else(|| {
            HessboostError::invalid_data("base_margin", "expected length overflows usize")
        })?;
        if margin.len() != data.n_rows() && margin.len() != expected {
            return Err(HessboostError::dimension_mismatch(
                "base_margin length",
                expected,
                margin.len(),
            ));
        }
    }
    objective
        .validate_info(&data.info())
        .map_err(|error| error.in_dataset(name))
}
