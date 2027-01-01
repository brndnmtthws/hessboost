//! Native model formats: the binary format (a zstd-compressed container of
//! named sections) and native JSON round-trip every model feature bit for
//! bit; models saved by earlier versions in `tests/data/saved/<version>/`
//! keep loading with their recorded margins; and other container versions,
//! corrupt payloads, and inconsistent layouts are refused.
//!
//! Before a release that has no directory there yet, run
//! `cargo nextest run --test native_format --run-ignored only save_models_of_this_version`
//! and commit the files it writes. Directories of earlier versions are never
//! regenerated: they are what later versions must keep reading.
//!
//! The forest and diffusion JSON mirrors (`.hbff.json`, `.hbdm.json`) are the
//! corpus's bulk — a forest document is megabytes of pretty-printed JSON where
//! its binary form is under 100 KB — so they are stored as zstd frames,
//! `<name>.json.zst`. [`saved_bytes`] reads either form.
//!
//! A directory is kept only while it holds something this writer does not
//! reproduce. After `save_models_of_this_version` writes the new directory,
//! every older one whose files the current writer writes back unchanged (the
//! version its containers record aside) is deleted: the reader sees nothing
//! else in it. `git` still holds those files, so the working tree carries one
//! directory per distinguishable writer output rather than one per release.

use hessboost::config::{BoosterKind, Dart, LinearTree, MultiStrategy};
use hessboost::data::FeatureType;
use hessboost::diffusion::DiffusionFormat;
use hessboost::diffusion::forest::{ColumnKind, ForestModel, ForestParams, NoiseLevels};
use hessboost::diffusion::{
    DiffusionModel, DiffusionParams, Method, SampleOptions, ScoreConfig, Sde,
};
use hessboost::model::compact::CompactModel;
use hessboost::objective::distributional::{
    DistFamily, DistGradient, DistSplitDirection, Distributional,
};
use hessboost::objective::{Aft, AftDistribution, Expectiles, Multiclass, Quantiles};
use hessboost::prelude::*;
use serde_json::Value;
use std::path::{Path, PathBuf};

mod common;
use common::bits::bits;
use common::{four_features, labeled_dense};
const COLS: usize = 4;

#[test]
fn unknown_and_corrupt_native_payloads_are_refused() {
    let model = train(&base().build().unwrap(), &matrix(1), 3).unwrap();
    let bytes = model.encode(ModelFormat::Binary).unwrap();
    // The uncompressed container loads too; its version byte follows the
    // magic.
    let container = zstd::stream::decode_all(bytes.as_slice()).unwrap();
    assert_eq!(&container[..4], b"HBM\0");
    assert_eq!(
        bits(
            BoostedModel::decode(&container, ModelFormat::Binary)
                .unwrap()
                .predict(&matrix(1), Iterations::Best)
                .unwrap()
                .as_slice()
        ),
        bits(
            model
                .predict(&matrix(1), Iterations::Best)
                .unwrap()
                .as_slice()
        )
    );
    let with_version = |version: u8| {
        let mut bytes = container.clone();
        bytes[4] = version;
        bytes
    };
    // Every container version but the current one is refused, and so are
    // truncated payloads and headers, compressed or not.
    for corrupt in [
        with_version(0),
        with_version(1),
        with_version(2),
        with_version(4),
        with_version(255),
        bytes[..bytes.len() - 3].to_vec(),
        container[..container.len() - 3].to_vec(),
        container[..4].to_vec(),
    ] {
        let err = BoostedModel::decode(&corrupt, ModelFormat::Binary).unwrap_err();
        assert!(matches!(err, HessboostError::ModelFormat(_)), "{err}");
    }
}

/// The native JSON document of a tree-less single-output model; tests edit
/// its layout fields into inconsistent states.
fn empty_model_doc() -> Value {
    let model = train(&base().build().unwrap(), &matrix(1), 0).unwrap();
    serde_json::from_slice(&model.encode(ModelFormat::Json).unwrap()).unwrap()
}

fn load_doc(doc: &Value) -> hessboost::error::Result<BoostedModel> {
    BoostedModel::decode(doc.to_string(), ModelFormat::Json)
}

/// A trained four-round model's native JSON document.
fn trained_doc(params: &TrainingParams, data: &DMatrix) -> Value {
    let model = train(params, data, 4).unwrap();
    serde_json::from_slice(&model.encode(ModelFormat::Json).unwrap()).unwrap()
}

fn assert_refused(doc: &Value, what: &str) {
    let err = load_doc(doc).expect_err(what);
    assert!(
        matches!(
            err,
            HessboostError::Json(_) | HessboostError::ModelFormat(_)
        ),
        "{what}: {err}"
    );
}

/// Everything predictions depend on is required: a document missing it is
/// refused rather than filled in with a guess.
#[test]
fn incomplete_json_documents_are_refused() {
    let doc = trained_doc(&base().build().unwrap(), &matrix(1));
    for field in [
        "objective",
        "base_score",
        "num_class",
        "n_features",
        "n_outputs",
        "n_targets",
        "trees",
        "tree_weights",
        "num_parallel_tree",
        "linear",
    ] {
        let mut doc = doc.clone();
        doc.as_object_mut().unwrap().remove(field);
        assert_refused(&doc, field);
    }
    for field in ["nodes", "categories", "linear"] {
        let mut doc = doc.clone();
        doc["trees"][0].as_object_mut().unwrap().remove(field);
        assert_refused(&doc, field);
    }

    // Vector leaves: a multi-output model's trees must state their leaf
    // width (omitted, they would read as scalar trees), and a vector-leaf
    // tree must carry its leaf vectors.
    let vector = trained_doc(
        &base()
            .multi_strategy(MultiStrategy::MultiOutputTree)
            .build()
            .unwrap(),
        &matrix(3),
    );
    assert!(load_doc(&vector).unwrap().has_vector_leaves());
    for field in ["size_leaf_vector", "leaf_vectors"] {
        let mut doc = vector.clone();
        doc["trees"][0].as_object_mut().unwrap().remove(field);
        assert_refused(&doc, field);
    }
    // So must a scalar-leaf multi-output model's.
    let mut doc = trained_doc(&base().build().unwrap(), &matrix(2));
    doc["trees"][0]
        .as_object_mut()
        .unwrap()
        .remove("size_leaf_vector");
    assert_refused(&doc, "multi-target size_leaf_vector");

    // Linear leaves: a tree that has them must carry them, with all of
    // their parts (nothing else marks a linear-leaf tree), except their
    // input ranges: files written before clamping existed lack them, which
    // leaves the model unclamped (the writer states `null`).
    let linear = trained_doc(
        &base().linear_tree(LinearTree::default()).build().unwrap(),
        &matrix(1),
    );
    let tree = linear["trees"]
        .as_array()
        .unwrap()
        .iter()
        .position(|t| t["linear"].is_object())
        .expect("a tree with linear leaves");
    let parts: Vec<String> = linear["trees"][tree]["linear"]
        .as_object()
        .unwrap()
        .keys()
        .cloned()
        .collect();
    assert!(linear["trees"][tree]["linear"]["ranges"].is_null());
    let mut doc = linear.clone();
    doc["trees"][tree].as_object_mut().unwrap().remove("linear");
    assert_refused(&doc, "linear leaves");
    let binary = |doc: &Value| load_doc(doc).unwrap().encode(ModelFormat::Binary).unwrap();
    for part in &parts {
        let mut doc = linear.clone();
        doc["trees"][tree]["linear"]
            .as_object_mut()
            .unwrap()
            .remove(part);
        if part == "ranges" {
            assert_eq!(binary(&doc), binary(&linear));
        } else {
            assert_refused(&doc, part);
        }
    }
}

/// The `objective_params` a model of `objective` stores when every
/// parameter keeps its default: a default `reg:squarederror` model's record
/// with the two defaults that depend on the objective, XGBoost's
/// `max_delta_step = 0.7` for `count:poisson` and the family of `dist:*`.
fn default_objective_params(objective: &str) -> Value {
    let mut defaults = empty_model_doc()["objective_params"].clone();
    assert_eq!(defaults["max_delta_step"], 0.0);
    assert!(defaults["distribution"].is_null());
    if objective == "count:poisson" {
        defaults["max_delta_step"] = 0.7.into();
    }
    defaults["distribution"] = serde_json::to_value(DistFamily::from_objective(objective)).unwrap();
    defaults
}

/// Remove what the loader fills in: the objective parameters equal to the
/// recorded objective's defaults (the whole block when all are), and the
/// leaf-vector fields of scalar trees (`size_leaf_vector` only in a
/// single-output model). Returns how many objective parameters were
/// removed.
fn strip_defaults(doc: &mut Value) -> usize {
    let single_output = doc["n_outputs"] == 1;
    let defaults = default_objective_params(doc["objective"].as_str().unwrap());
    let params = doc["objective_params"].as_object_mut().unwrap();
    let before = params.len();
    params.retain(|key, value| defaults[key] != *value);
    let removed = before - params.len();
    if params.is_empty() {
        doc.as_object_mut().unwrap().remove("objective_params");
    }
    for tree in doc["trees"].as_array_mut().unwrap() {
        let tree = tree.as_object_mut().unwrap();
        if tree["size_leaf_vector"] == 0 {
            tree.remove("leaf_vectors");
            if single_output {
                tree.remove("size_leaf_vector");
            }
        }
    }
    removed
}

/// Hand-written documents may leave out default objective parameters and
/// scalar trees' leaf-vector fields: the loader takes each missing parameter from
/// the recorded objective's defaults (`max_delta_step = 0.7` for
/// `count:poisson`, the distribution family of `dist:*`), so the model
/// reloads bit for bit.
#[test]
fn json_documents_may_omit_defaults() {
    let (x, _) = train_data(1);
    let n = x.len() / COLS;
    let counts: Vec<f32> = (0..n).map(|i| ((i * 7) % 9) as f32).collect();
    let cases = [
        ("reg:squarederror", base().build().unwrap(), matrix(1)),
        (
            "count:poisson",
            base()
                .objective(Objective::Poisson)
                .max_delta_step(hessboost::config::MaxDeltaStep::Bounded(0.7))
                .build()
                .unwrap(),
            labeled_dense(&x, COLS, &counts),
        ),
        (
            "reg:quantileerror",
            base()
                .objective(Objective::Quantile(
                    Quantiles::new([0.1, 0.5, 0.9]).unwrap(),
                ))
                .build()
                .unwrap(),
            matrix(1),
        ),
        (
            "dist:normal",
            base()
                .objective(Objective::Dist(Distributional::new(DistFamily::Normal)))
                .build()
                .unwrap(),
            matrix(1),
        ),
    ];
    for (name, params, data) in cases {
        let model = train(&params, &data, 4).unwrap();
        let mut doc: Value =
            serde_json::from_slice(&model.encode(ModelFormat::Json).unwrap()).unwrap();
        let removed = strip_defaults(&mut doc);
        let quantiles = name == "reg:quantileerror";
        // Every parameter but the configured alphas was a default.
        assert_eq!(removed, if quantiles { 11 } else { 12 }, "{name}");
        assert!(doc["trees"][0].get("leaf_vectors").is_none(), "{name}");

        let restored = load_doc(&doc).unwrap();
        assert_eq!(restored.objective(), model.objective(), "{name}");
        assert_eq!(
            restored.encode(ModelFormat::Binary).unwrap(),
            model.encode(ModelFormat::Binary).unwrap(),
            "{name}"
        );
        assert_eq!(
            bits(
                restored
                    .predict(&data, Iterations::Best)
                    .unwrap()
                    .as_slice()
            ),
            bits(model.predict(&data, Iterations::Best).unwrap().as_slice()),
            "{name}"
        );
        // Saving writes every field again.
        let rewritten: Value =
            serde_json::from_slice(&restored.encode(ModelFormat::Json).unwrap()).unwrap();
        assert_eq!(
            rewritten,
            serde_json::from_slice::<Value>(&model.encode(ModelFormat::Json).unwrap()).unwrap(),
            "{name}"
        );

        if quantiles {
            // The alphas decide the outputs: without them the default (none)
            // does not fit the three stored outputs.
            doc.as_object_mut().unwrap().remove("objective_params");
            assert_refused(&doc, "quantile_alpha");
        }
    }
}

#[test]
fn overflowing_tree_layout_is_refused() {
    // Two outputs × 2^63 parallel trees overflows `usize`: the layout must be
    // refused, not panic or wrap to zero trees per iteration (after which
    // round counts would divide by zero).
    let mut doc = empty_model_doc();
    doc["n_outputs"] = 2.into();
    doc["n_targets"] = 2.into();
    doc["base_score"] = serde_json::json!([0.0, 0.0]);
    assert!(load_doc(&doc).is_ok());
    doc["num_parallel_tree"] = (1u64 << 63).into();
    for best_iteration in [Value::Null, 0.into()] {
        doc["best_iteration"] = best_iteration;
        assert!(matches!(
            load_doc(&doc),
            Err(HessboostError::ModelFormat(_))
        ));
    }
}

#[test]
fn objective_width_must_match_the_stored_outputs() {
    // A two-alpha objective needs two outputs: on a one-output layout it
    // would transform consecutive prediction rows as if they were one row.
    for (objective, key) in [
        ("reg:expectileerror", "expectile_alpha"),
        ("reg:quantileerror", "quantile_alpha"),
    ] {
        let mut doc = empty_model_doc();
        doc["objective"] = objective.into();
        doc["objective_params"][key] = serde_json::json!([0.2, 0.8]);
        let err = load_doc(&doc).unwrap_err();
        assert!(matches!(err, HessboostError::ModelFormat(_)), "{err}");
        // The matching layout loads.
        doc["n_outputs"] = 2.into();
        doc["base_score"] = serde_json::json!([0.0, 0.0]);
        let model = load_doc(&doc).unwrap();
        assert_eq!(model.n_outputs(), 2);
    }
}

/// A saved model's JSON document.
fn saved_doc(name: &str) -> Value {
    let path = saved_dir("0.2.0").join(format!("{name}.json"));
    serde_json::from_str(&std::fs::read_to_string(path).unwrap()).unwrap()
}

/// Loading refuses what the XGBoost importer or training would refuse, so a
/// loaded model exports and re-imports.
#[test]
fn documents_other_readers_refuse_are_refused() {
    let mut doc = empty_model_doc();
    doc["objective"] = "binary:logistic".into();
    assert!(load_doc(&doc).is_ok());
    doc["objective_params"]["scale_pos_weight"] = 0.into();
    assert!(matches!(
        load_doc(&doc),
        Err(HessboostError::ModelFormat(_))
    ));

    // XGBoost requires at least one category per categorical split.
    let mut doc = saved_doc("categorical_splits");
    assert!(load_doc(&doc).is_ok());
    let node = &mut doc["trees"][0]["nodes"][0];
    assert_eq!(node["is_categorical"], true);
    node["cat_end"] = node["cat_begin"].clone();
    assert!(matches!(
        load_doc(&doc),
        Err(HessboostError::ModelFormat(_))
    ));
    // Scalar trees export the sets of categorical leaves too.
    let mut doc = saved_doc("categorical_splits");
    let nodes = doc["trees"][0]["nodes"].as_array_mut().unwrap();
    let leaf = nodes.iter_mut().find(|n| n["left"] == -1).unwrap();
    leaf["is_categorical"] = true.into();
    assert!(matches!(
        load_doc(&doc),
        Err(HessboostError::ModelFormat(_))
    ));

    // The distribution family follows from the objective name.
    let mut doc = saved_doc("dist_normal");
    assert!(load_doc(&doc).is_ok());
    for family in [Value::Null, "gamma".into()] {
        doc["objective_params"]["distribution"] = family;
        assert!(matches!(
            load_doc(&doc),
            Err(HessboostError::ModelFormat(_))
        ));
    }
}

#[test]
fn training_refuses_to_return_a_model_that_would_not_load() {
    // `f32::MAX` row weights overflow the weighted gradient sums, leaving
    // non-finite covers and gains that the model formats refuse.
    let (x, _) = train_data(1);
    let n = x.len() / COLS;
    let y: Vec<f32> = (0..n).map(|i| (i % 7) as f32).collect();
    let data = DMatrix::from_dense(&x, n, COLS)
        .unwrap()
        .with_labels(&y)
        .unwrap()
        .with_weights(&vec![f32::MAX; n])
        .unwrap();
    let err = train(&base().build().unwrap(), &data, 2).unwrap_err();
    assert!(matches!(err, HessboostError::ModelFormat(_)), "{err}");
}

/// `(x, y)` with `k` label columns: 160 [`four_features`] rows.
fn train_data(k: usize) -> (Vec<f32>, Vec<f32>) {
    const N: usize = 160;
    let mut x = Vec::with_capacity(N * COLS);
    let mut y = Vec::with_capacity(N * k);
    for i in 0..N {
        let row = four_features(i);
        let [a, b, c, _] = row;
        x.extend(row);
        for t in 0..k {
            y.push(2.0 * a - b + t as f32 * c + 0.1);
        }
    }
    (x, y)
}

fn matrix(k: usize) -> DMatrix {
    let (x, y) = train_data(k);
    let n = x.len() / COLS;
    let data = DMatrix::from_dense(&x, n, COLS).unwrap();
    if k == 1 {
        data.with_labels(&y).unwrap()
    } else {
        data.with_label_matrix(&y, k).unwrap()
    }
}

fn base() -> hessboost::config::TrainingParamsBuilder {
    TrainingParams::builder()
        .tree_method(TreeMethod::Hist)
        .max_depth(3)
        .nthread(1)
        .seed(11)
}

/// Whether a trained model exercises the feature its case names.
type Has = fn(&BoostedModel) -> bool;

/// Whether a model stores DART tree weights other than `1.0`.
fn has_dart_weights(model: &BoostedModel) -> bool {
    let doc: Value = serde_json::from_slice(&model.encode(ModelFormat::Json).unwrap()).unwrap();
    doc["tree_weights"]
        .as_array()
        .unwrap()
        .iter()
        .any(|w| w.as_f64() != Some(1.0))
}

/// One trained model per stored model feature, with the data it is
/// evaluated on. The data (built from [`four_features`]) must never change:
/// the margins saved under `tests/data/saved/` were recorded on it.
fn feature_models() -> Vec<(&'static str, BoostedModel, DMatrix, Has)> {
    let (x, _) = train_data(1);
    let n = x.len() / COLS;
    let classes: Vec<f32> = (0..n).map(|i| (i % 3) as f32).collect();
    let lower: Vec<f32> = (0..n).map(|i| 1.0 + (i % 5) as f32).collect();
    let upper: Vec<f32> = lower
        .iter()
        .enumerate()
        .map(|(i, &l)| if i % 4 == 0 { f32::INFINITY } else { l })
        .collect();
    let aft = DMatrix::from_dense(&x, n, COLS)
        .unwrap()
        .with_label_bounds(&lower, &upper)
        .unwrap();
    let softmax = labeled_dense(&x, COLS, &classes);
    let counts: Vec<f32> = (0..n).map(|i| ((i * 7) % 9) as f32).collect();
    let negbinomial = labeled_dense(&x, COLS, &counts);
    // Column 0 holds category codes `0..5` whose effect is not monotone.
    let mut cat_x = x.clone();
    let mut cat_y = Vec::with_capacity(n);
    for i in 0..n {
        cat_x[i * COLS] = (i % 5) as f32;
        cat_y.push([0.0, 2.0, -1.0, 3.0, 1.0][i % 5] + cat_x[i * COLS + 1]);
    }
    let mut types = vec![FeatureType::Numerical; COLS];
    types[0] = FeatureType::Categorical;
    let categorical = labeled_dense(&cat_x, COLS, &cat_y)
        .with_feature_types(&types)
        .unwrap();
    let cases: Vec<(&str, TrainingParams, DMatrix, Has)> = vec![
        (
            "dart",
            base()
                .booster(BoosterKind::Dart(
                    Dart::builder().rate_drop(0.5).build().unwrap(),
                ))
                .build()
                .unwrap(),
            matrix(1),
            has_dart_weights,
        ),
        (
            "gblinear",
            base().booster(BoosterKind::GbLinear).build().unwrap(),
            matrix(1),
            |m| m.num_trees() == 0,
        ),
        (
            "categorical splits",
            base().build().unwrap(),
            categorical,
            |m| {
                m.trees()
                    .iter()
                    .any(|t| t.nodes().iter().any(|node| node.is_categorical))
            },
        ),
        (
            "vector leaves",
            base()
                .multi_strategy(MultiStrategy::MultiOutputTree)
                .build()
                .unwrap(),
            matrix(3),
            |m| m.has_vector_leaves(),
        ),
        (
            "linear leaves",
            base().linear_tree(LinearTree::default()).build().unwrap(),
            matrix(1),
            |m| m.trees().iter().any(|t| t.linear_leaves().is_some()),
        ),
        (
            "multiclass forest",
            base()
                .objective(Objective::Softprob(Multiclass::new(3).unwrap()))
                .num_parallel_tree(3)
                .subsample(0.7)
                .colsample_bynode(0.6)
                .build()
                .unwrap(),
            softmax,
            |m| m.num_parallel_tree() == 3 && m.trees_per_iteration() == 9,
        ),
        ("multi-target", base().build().unwrap(), matrix(2), |m| {
            m.n_targets() == 2 && m.n_outputs() == 2
        }),
        (
            "quantiles",
            base()
                .objective(Objective::Quantile(
                    Quantiles::new([0.1, 0.5, 0.9]).unwrap(),
                ))
                .build()
                .unwrap(),
            matrix(1),
            |m| m.n_outputs() == 3,
        ),
        (
            "expectiles",
            base()
                .objective(Objective::Expectile(Expectiles::new([0.2, 0.8]).unwrap()))
                .build()
                .unwrap(),
            matrix(1),
            |m| m.n_outputs() == 2,
        ),
        (
            "aft",
            base()
                .objective(Objective::Aft(
                    Aft::new(AftDistribution::Logistic, 0.7).unwrap(),
                ))
                .build()
                .unwrap(),
            aft,
            |m| {
                matches!(m.objective().built_in(), Some(Objective::Aft(a))
                    if a.distribution() == AftDistribution::Logistic)
            },
        ),
        (
            "dist:normal",
            base()
                .objective(Objective::Dist(
                    Distributional::new(DistFamily::Normal).with_gradient(DistGradient::Hessian),
                ))
                .build()
                .unwrap(),
            matrix(1),
            |m| {
                matches!(m.objective().built_in(), Some(Objective::Dist(d))
                    if d.family() == DistFamily::Normal && d.gradient() == DistGradient::Hessian)
                    && m.n_outputs() == 2
                    && !m.has_vector_leaves()
            },
        ),
        (
            "dist:normal vector leaves",
            base()
                .objective(Objective::Dist(
                    Distributional::new(DistFamily::Normal)
                        .with_split_direction(DistSplitDirection::Cyclic),
                ))
                .multi_strategy(MultiStrategy::MultiOutputTree)
                .build()
                .unwrap(),
            matrix(1),
            |m| {
                matches!(m.objective().built_in(), Some(Objective::Dist(d))
                    if d.family() == DistFamily::Normal
                        && d.split_direction() == Some(DistSplitDirection::Cyclic))
                    && m.has_vector_leaves()
            },
        ),
        (
            "dist:negbinomial",
            base()
                .objective(Objective::Dist(Distributional::new(
                    DistFamily::NegativeBinomial,
                )))
                .build()
                .unwrap(),
            negbinomial,
            |m| {
                m.objective().built_in().and_then(Objective::dist_family)
                    == Some(DistFamily::NegativeBinomial)
            },
        ),
    ];
    let mut models: Vec<(&str, BoostedModel, DMatrix, Has)> = cases
        .into_iter()
        .map(|(name, params, data, has)| (name, train(&params, &data, 4).unwrap(), data, has))
        .collect();
    // A stored early-stopping iteration selects the trees `predict` uses.
    let plain = train(&base().build().unwrap(), &matrix(1), 4).unwrap();
    let mut doc: Value = serde_json::from_slice(&plain.encode(ModelFormat::Json).unwrap()).unwrap();
    doc["best_iteration"] = 1.into();
    let stopped = BoostedModel::decode(doc.to_string(), ModelFormat::Json).unwrap();
    models.push(("early stopping", stopped, matrix(1), |m| {
        m.best_iteration() == Some(1)
    }));
    models
}

#[test]
fn native_formats_round_trip_every_model_feature() {
    for (name, model, data, has_feature) in feature_models() {
        assert!(has_feature(&model), "{name}: feature not exercised");
        let bytes = model.encode(ModelFormat::Binary).unwrap();
        let from_binary = BoostedModel::decode(&bytes, ModelFormat::Binary).unwrap();
        assert_eq!(
            from_binary.encode(ModelFormat::Binary).unwrap(),
            bytes,
            "{name}: binary"
        );
        let from_json =
            BoostedModel::decode(model.encode(ModelFormat::Json).unwrap(), ModelFormat::Json)
                .unwrap();
        assert_eq!(
            from_json.encode(ModelFormat::Binary).unwrap(),
            bytes,
            "{name}: JSON"
        );
        let expected = bits(model.predict(&data, Iterations::Best).unwrap().as_slice());
        for restored in [&from_binary, &from_json] {
            assert_eq!(
                bits(
                    restored
                        .predict(&data, Iterations::Best)
                        .unwrap()
                        .as_slice()
                ),
                expected,
                "{name}"
            );
            assert_eq!(restored.n_outputs(), model.n_outputs(), "{name}");
            assert_eq!(restored.best_iteration(), model.best_iteration(), "{name}");
            assert_eq!(restored.n_targets(), model.n_targets(), "{name}");
            assert_eq!(
                restored.num_parallel_tree(),
                model.num_parallel_tree(),
                "{name}"
            );
            assert_eq!(
                restored.has_vector_leaves(),
                model.has_vector_leaves(),
                "{name}"
            );
            assert_eq!(restored.objective(), model.objective(), "{name}");
        }
    }
}

/// Where the models saved by hessboost release `version` live.
fn saved_dir(version: &str) -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("tests/data/saved")
        .join(version)
}

/// The zstd level a compacted fixture is written at: the maximum, since these
/// bytes are committed once and read back by every later release.
const MIRROR_LEVEL: i32 = 19;

/// Where a compacted fixture is stored: `a.hbdm.json` → `a.hbdm.json.zst`.
fn compacted(path: &Path) -> PathBuf {
    let extension = path
        .extension()
        .and_then(|extension| extension.to_str())
        .unwrap_or_default();
    path.with_extension(format!("{extension}.zst"))
}

/// A saved fixture's bytes: the file itself, or the zstd frame a compacted
/// one is stored as (see the module docs). `None` when neither exists.
fn saved_bytes(path: &Path) -> Option<Vec<u8>> {
    std::fs::read(path)
        .ok()
        .or_else(|| zstd::stream::decode_all(std::fs::File::open(compacted(path)).ok()?).ok())
}

/// Write a JSON mirror compacted, as [`saved_bytes`] reads it back.
fn save_mirror(path: &Path, json: &[u8]) {
    let frame = zstd::stream::encode_all(json, MIRROR_LEVEL).unwrap();
    std::fs::write(compacted(path), frame).unwrap();
}

/// A saved fixture's bytes as the reader sees them: a container re-encoded by
/// this writer (the version it records is provenance, not content), a JSON
/// mirror decompressed, anything else as stored. `None` when it cannot be read.
fn readable_bytes(path: &Path) -> Option<Vec<u8>> {
    let bytes = std::fs::read(path).ok()?;
    match path.extension().and_then(|extension| extension.to_str()) {
        Some("bin") => BoostedModel::decode(&bytes, ModelFormat::Binary)
            .and_then(|model| model.encode(ModelFormat::Binary))
            .ok(),
        Some("hbdm") => DiffusionModel::decode(&bytes, DiffusionFormat::Binary)
            .and_then(|model| model.encode(DiffusionFormat::Binary))
            .ok(),
        Some("hbff") => ForestModel::decode(&bytes, DiffusionFormat::Binary)
            .and_then(|model| model.encode(DiffusionFormat::Binary))
            .ok(),
        Some("zst") => zstd::stream::decode_all(bytes.as_slice()).ok(),
        _ => Some(bytes),
    }
}

/// Whether `written`'s files are everything `stored` says: the same case set,
/// and each file the writer produces from the stored one. Such a directory
/// holds nothing a later release needs to keep reading, so the saver drops it.
fn reproduced_by_this_writer(stored: &Path, written: &Path) -> bool {
    let (Ok(stored_entries), Ok(written_entries)) =
        (std::fs::read_dir(stored), std::fs::read_dir(written))
    else {
        return false;
    };
    let names = |entries: std::fs::ReadDir| -> Vec<String> {
        entries
            .map(|entry| entry.unwrap().file_name().to_string_lossy().into_owned())
            .collect()
    };
    let (mut stored_names, mut written_names) = (names(stored_entries), names(written_entries));
    stored_names.sort();
    written_names.sort();
    if stored_names != written_names {
        return false;
    }
    written_names.iter().all(|name| {
        matches!(
            (
                readable_bytes(&stored.join(name)),
                readable_bytes(&written.join(name))
            ),
            (Some(stored_bytes), Some(written_bytes)) if stored_bytes == written_bytes
        )
    })
}

/// A file-name form of a [`feature_models`] case name.
fn slug(name: &str) -> String {
    name.chars()
        .map(|c| if c.is_ascii_alphanumeric() { c } else { '_' })
        .collect()
}

fn margin_bytes(margins: &[f32]) -> Vec<u8> {
    margins.iter().flat_map(|m| m.to_le_bytes()).collect()
}

/// Every model saved by an earlier (or this) version loads from each format
/// it was saved in and reproduces the margins recorded when it was saved.
#[test]
fn saved_models_keep_loading_with_their_margins() {
    let root = saved_dir("");
    let mut versions: Vec<PathBuf> = std::fs::read_dir(&root)
        .unwrap()
        .map(|entry| entry.unwrap().path())
        .collect();
    versions.sort();
    assert!(
        !versions.is_empty(),
        "no saved models under {}",
        root.display()
    );
    let cases = feature_models();
    for dir in versions {
        for (name, _, data, _) in &cases {
            let file = |ext: &str| dir.join(format!("{}.{ext}", slug(name)));
            let expected = std::fs::read(file("margins")).unwrap();
            let binary = BoostedModel::load(file("bin"), ModelFormat::Binary).unwrap();
            let json = BoostedModel::load(file("json"), ModelFormat::Json).unwrap();
            for (format, model) in [("bin", binary), ("json", json)] {
                let margins = margin_bytes(
                    model
                        .predict_margin(data, Iterations::Best)
                        .unwrap()
                        .as_slice(),
                );
                assert!(margins == expected, "{}: {name} ({format})", dir.display());
            }
            if file("hbtd").exists() {
                let compact = CompactModel::load(file("hbtd")).unwrap();
                let margins = margin_bytes(compact.predict_margin(data).unwrap().as_slice());
                assert!(margins == expected, "{}: {name} (compact)", dir.display());
            }
        }
        // Diffusion models came after 0.2.0: the directories that hold them
        // hold every case.
        for (name, case) in diffusion_models() {
            let file = |ext: &str| dir.join(format!("{}.{ext}", slug(name)));
            if !file("hbdm").exists() {
                continue;
            }
            let expected = std::fs::read(file("hbdm.probe")).unwrap();
            let binary = DiffusionModel::load(file("hbdm"), DiffusionFormat::Binary).unwrap();
            let json = DiffusionModel::decode(
                saved_bytes(&file("hbdm.json")).expect("a saved hbdm.json"),
                DiffusionFormat::Json,
            )
            .unwrap();
            for (format, model) in [("hbdm", binary), ("hbdm.json", json)] {
                assert_eq!(model.method(), case.method(), "{name} ({format})");
                let margins = regressor_margins(&model);
                assert!(margins == expected, "{}: {name} ({format})", dir.display());
                assert!(
                    model
                        .sample(&matrix(1), 2, &SampleOptions::seeded(0))
                        .is_ok(),
                    "{name} ({format})"
                );
            }
        }
        // Forest models likewise, from the release that introduced them.
        for (name, case) in forest_models() {
            let file = |ext: &str| dir.join(format!("{}.{ext}", slug(name)));
            if !file("hbff").exists() {
                continue;
            }
            let expected = std::fs::read(file("hbff.probe")).unwrap();
            let binary = ForestModel::load(file("hbff"), DiffusionFormat::Binary).unwrap();
            let json = ForestModel::decode(
                saved_bytes(&file("hbff.json")).expect("a saved hbff.json"),
                DiffusionFormat::Json,
            )
            .unwrap();
            for (format, model) in [("hbff", binary), ("hbff.json", json)] {
                assert_eq!(model.method(), case.method(), "{name} ({format})");
                assert_eq!(model.classes(), case.classes(), "{name} ({format})");
                let margins = forest_margins(&model);
                assert!(margins == expected, "{}: {name} ({format})", dir.display());
                assert!(model.sample(2, 0).is_ok(), "{name} ({format})");
            }
        }
    }
}

/// Re-saving every saved model reproduces what its writer stored:
///
/// - each `BoostedModel`, loaded from its `.bin` and from its `.json`,
///   re-saves the `.json` document member for member (members a later writer
///   adds, at any depth, are `null`, and none may be dropped; see
///   [`adds_only_nulls`]) and, where a `.hbtd` was
///   saved, the compact bytes exactly, from every version;
/// - the native binary containers (`.bin`, `.hbdm`, `.hbff`) re-save byte
///   for byte from this version's directory: they record their writer's
///   version, so earlier versions' files differ in that record.
#[test]
fn saved_models_re_save_byte_identically() {
    let mut versions = 0;
    for dir in std::fs::read_dir(saved_dir("")).unwrap() {
        let dir = dir.unwrap().path();
        let current = dir.file_name().unwrap() == env!("CARGO_PKG_VERSION");
        let mut checked = 0;
        for entry in std::fs::read_dir(&dir).unwrap() {
            let path = entry.unwrap().path();
            let what = path.display();
            let stored = std::fs::read(&path).unwrap();
            match path.extension().and_then(|e| e.to_str()) {
                Some("bin") => {
                    let json_path = path.with_extension("json");
                    let json = std::fs::read_to_string(&json_path).unwrap();
                    let saved_json: Value = serde_json::from_str(&json).unwrap();
                    let saved_json = saved_json.as_object().unwrap();
                    let hbtd = std::fs::read(path.with_extension("hbtd")).ok();
                    let from_bin = BoostedModel::decode(&stored, ModelFormat::Binary).unwrap();
                    let from_json = BoostedModel::decode(&json, ModelFormat::Json).unwrap();
                    for (source, model) in [("bin", from_bin), ("json", from_json)] {
                        if current {
                            let bytes = model.encode(ModelFormat::Binary).unwrap();
                            assert!(bytes == stored, "{what}: {source} re-saved as bin");
                        }
                        let resaved: Value =
                            serde_json::from_slice(&model.encode(ModelFormat::Json).unwrap())
                                .unwrap();
                        let resaved = resaved.as_object().unwrap();
                        for key in saved_json.keys() {
                            assert!(resaved.contains_key(key), "{what}: {source} drops `{key}`");
                        }
                        for (key, value) in resaved {
                            let saved = saved_json.get(key).unwrap_or(&Value::Null);
                            assert!(
                                adds_only_nulls(value, saved),
                                "{what}: {source} re-saves `{key}`"
                            );
                        }
                        if let Some(hbtd) = &hbtd {
                            let compact = model.to_compact_bytes().unwrap();
                            assert!(compact == *hbtd, "{what}: {source} re-saved as compact");
                        }
                    }
                }
                Some("hbdm") if current => {
                    let resaved = DiffusionModel::decode(&stored, DiffusionFormat::Binary)
                        .unwrap()
                        .encode(DiffusionFormat::Binary)
                        .unwrap();
                    assert!(resaved == stored, "{what} re-saves differently");
                }
                Some("hbff") if current => {
                    let resaved = ForestModel::decode(&stored, DiffusionFormat::Binary)
                        .unwrap()
                        .encode(DiffusionFormat::Binary)
                        .unwrap();
                    assert!(resaved == stored, "{what} re-saves differently");
                }
                _ => continue,
            }
            checked += 1;
        }
        assert!(checked > 0, "no saved models under {}", dir.display());
        versions += 1;
    }
    assert!(versions > 0, "no saved model versions");
}

/// Whether `resaved` is `saved` with nothing but `null` members added, at
/// any depth (a tree's `linear.ranges`, a model's `shrinkage`): what a later
/// writer may add to an earlier writer's document.
fn adds_only_nulls(resaved: &Value, saved: &Value) -> bool {
    match (resaved, saved) {
        (Value::Object(resaved), Value::Object(saved)) => {
            saved.keys().all(|key| resaved.contains_key(key))
                && resaved.iter().all(|(key, value)| match saved.get(key) {
                    Some(saved) => adds_only_nulls(value, saved),
                    None => value.is_null(),
                })
        }
        (Value::Array(resaved), Value::Array(saved)) => {
            resaved.len() == saved.len()
                && resaved
                    .iter()
                    .zip(saved)
                    .all(|(resaved, saved)| adds_only_nulls(resaved, saved))
        }
        _ => resaved == saved,
    }
}

/// Write this version's saved models (see the module docs), then drop the
/// older directories this writer reproduces in full. Refuses to overwrite a
/// version's existing directory.
#[test]
#[ignore = "run once per release, then commit tests/data/saved/<version>"]
fn save_models_of_this_version() {
    let dir = saved_dir(env!("CARGO_PKG_VERSION"));
    assert!(
        !dir.exists(),
        "{} exists; saved models of a version are never rewritten",
        dir.display()
    );
    std::fs::create_dir_all(&dir).unwrap();
    for (name, model, data, _) in feature_models() {
        let file = |ext: &str| dir.join(format!("{}.{ext}", slug(name)));
        model.save(file("bin"), ModelFormat::Binary).unwrap();
        model.save(file("json"), ModelFormat::Json).unwrap();
        if let Ok(compact) = model.to_compact() {
            compact.save(file("hbtd")).unwrap();
        }
        let margins = model.predict_margin(&data, Iterations::Best).unwrap();
        std::fs::write(file("margins"), margin_bytes(margins.as_slice())).unwrap();
    }
    for (name, model) in diffusion_models() {
        let file = |ext: &str| dir.join(format!("{}.{ext}", slug(name)));
        model.save(file("hbdm"), DiffusionFormat::Binary).unwrap();
        save_mirror(
            &file("hbdm.json"),
            &model.encode(DiffusionFormat::Json).unwrap(),
        );
        std::fs::write(file("hbdm.probe"), regressor_margins(&model)).unwrap();
    }
    for (name, model) in forest_models() {
        let file = |ext: &str| dir.join(format!("{}.{ext}", slug(name)));
        model.save(file("hbff"), DiffusionFormat::Binary).unwrap();
        save_mirror(
            &file("hbff.json"),
            &model.encode(DiffusionFormat::Json).unwrap(),
        );
        std::fs::write(file("hbff.probe"), forest_margins(&model)).unwrap();
    }
    for entry in std::fs::read_dir(saved_dir("")).unwrap() {
        let older = entry.unwrap().path();
        if older == dir || !reproduced_by_this_writer(&older, &dir) {
            continue;
        }
        println!(
            "{} holds nothing this writer does not write back; removing it",
            older.display()
        );
        std::fs::remove_dir_all(&older).unwrap();
    }
}

/// One small diffusion model per method, as saved in the corpus.
fn diffusion_models() -> Vec<(&'static str, DiffusionModel)> {
    let tiny = |mut params: DiffusionParams| {
        params.n_repeats = std::num::NonZeroUsize::new(2).unwrap();
        params.num_boost_round = std::num::NonZeroUsize::new(4).unwrap();
        params.early_stopping = None;
        params.training.nthread = std::num::NonZeroUsize::new(1);
        if let Some(r) = &mut params.residualizer {
            r.num_boost_round = std::num::NonZeroUsize::new(3).unwrap();
        }
        params
    };
    let mut vp = ScoreConfig::treeffuser();
    vp.sde = Sde::VariancePreserving {
        beta_min: 0.1,
        beta_max: 20.0,
    };
    let mut treeffuser_vp = tiny(DiffusionParams::treeffuser());
    treeffuser_vp.method = Method::Score(vp);
    [
        ("diffusion score", tiny(DiffusionParams::default()), 1),
        ("diffusion treeffuser vp", treeffuser_vp, 2),
        (
            "diffusion flow matching",
            tiny(DiffusionParams::flow_matching()),
            1,
        ),
    ]
    .into_iter()
    .map(|(name, params, k)| (name, DiffusionModel::fit(&params, &matrix(k)).unwrap()))
    .collect()
}

/// The margins of a diffusion model's regressor on a fixed probe, as bytes:
/// prediction is plain arithmetic, so they match bit for bit on every
/// platform (samples pass through `ln`/`exp`, which need not).
/// Saved as `.hbdm.probe`, not `.margins`: every `.margins` file names a
/// GBDT saved as `.bin` and `.json`, which the Python bindings check.
fn regressor_margins(model: &DiffusionModel) -> Vec<u8> {
    let regressor = model.regressor();
    let cols = regressor.n_features();
    let x: Vec<f32> = (0..16 * cols)
        .map(|i| ((i * 37) % 101) as f32 / 25.0 - 2.0)
        .collect();
    let probe = DMatrix::from_dense(&x, 16, cols).unwrap();
    margin_bytes(
        regressor
            .predict_margin(&probe, Iterations::Best)
            .unwrap()
            .as_slice(),
    )
}

/// One small forest model per structure, as saved in the corpus: an
/// unconditional flow model with a categorical column (one multi-output GBDT
/// per level) and a class-conditional diffusion model with missing values
/// (one GBDT per level and column).
fn forest_models() -> Vec<(&'static str, ForestModel)> {
    let tiny = |mut params: ForestParams, kinds: Option<Vec<ColumnKind>>| {
        params.n_t = NoiseLevels::new(3).unwrap();
        params.duplicate_k = std::num::NonZeroUsize::new(2).unwrap();
        params.num_boost_round = std::num::NonZeroUsize::new(3).unwrap();
        params.training.nthread = std::num::NonZeroUsize::new(1);
        params.column_kinds = kinds;
        params
    };
    let n = 160;
    let complete: Vec<f32> = (0..n)
        .flat_map(|i| {
            let [a, b, c, _] = four_features(i);
            [a, b, c, (i % 3) as f32]
        })
        .collect();
    let with_missing: Vec<f32> = (0..n).flat_map(four_features).collect();
    let classes: Vec<f32> = (0..n).map(|i| (i % 2) as f32).collect();
    let mut kinds = vec![ColumnKind::Continuous; COLS];
    kinds[3] = ColumnKind::Categorical;
    let flow = ForestModel::fit(
        &tiny(ForestParams::default(), Some(kinds)),
        &DMatrix::from_dense(&complete, n, COLS).unwrap(),
    )
    .unwrap();
    let diffusion = ForestModel::fit(
        &tiny(ForestParams::forest_diffusion(), None),
        &DMatrix::from_dense(&with_missing, n, COLS)
            .unwrap()
            .with_labels(&classes)
            .unwrap(),
    )
    .unwrap();
    vec![("forest flow", flow), ("forest diffusion", diffusion)]
}

/// Every GBDT's margins on a fixed probe, as bytes (plain arithmetic, so
/// bit for bit on every platform).
/// Saved as `.hbff.probe`, not `.margins` (see [`regressor_margins`]).
fn forest_margins(model: &ForestModel) -> Vec<u8> {
    let mut out = Vec::new();
    for gbdt in model.gbdts() {
        let cols = gbdt.n_features();
        let x: Vec<f32> = (0..8 * cols)
            .map(|i| ((i * 37) % 101) as f32 / 50.0 - 1.0)
            .collect();
        let probe = DMatrix::from_dense(&x, 8, cols).unwrap();
        out.extend(margin_bytes(
            gbdt.predict_margin(&probe, Iterations::Best)
                .unwrap()
                .as_slice(),
        ));
    }
    out
}
