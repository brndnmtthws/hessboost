//! Row predictions allocate no heap memory: once a model's first prediction
//! has laid out its trees, predicting a row through every row method of
//! every model kind, and transforming its margins, allocates nothing. The
//! test has its own binary because it installs a counting global allocator.

use hessboost::model::RowVariants;
use hessboost::prelude::*;
use hessboost::tree::{Node, RegTree};
use serde_json::{Value, json};
use std::alloc::{GlobalAlloc, Layout, System};
use std::cell::Cell;

/// Features the row walk keys on the stack: a model splitting on a later
/// one keys values as the walk reads them.
const STACK_KEYED_FEATURES: usize = 512;

/// The system allocator, counting the calling thread's allocations.
struct Counting;

thread_local! {
    static ALLOCATIONS: Cell<usize> = const { Cell::new(0) };
}

// SAFETY: every call forwards to `System` unchanged; the counter is a
// const-initialized thread-local without a destructor, so touching it never
// allocates or fails.
unsafe impl GlobalAlloc for Counting {
    unsafe fn alloc(&self, layout: Layout) -> *mut u8 {
        ALLOCATIONS.with(|count| count.set(count.get() + 1));
        // SAFETY: the caller's contract for `alloc` is `System.alloc`'s.
        unsafe { System.alloc(layout) }
    }

    unsafe fn dealloc(&self, ptr: *mut u8, layout: Layout) {
        // SAFETY: `ptr` came from `System.alloc` with `layout`.
        unsafe { System.dealloc(ptr, layout) }
    }
}

#[global_allocator]
static GLOBAL: Counting = Counting;

/// The allocations `f` makes on this thread.
fn allocations(f: impl FnOnce()) -> usize {
    let before = ALLOCATIONS.with(Cell::get);
    f();
    ALLOCATIONS.with(Cell::get) - before
}

/// One model kind: its parameters, feature count, and class count (`0` for
/// a continuous label).
struct Kind {
    name: &'static str,
    params: Vec<(&'static str, Value)>,
    n_cols: usize,
    classes: usize,
}

fn model(kind: &Kind) -> (BoostedModel, Vec<f32>) {
    let (n_cols, classes) = (kind.n_cols, kind.classes);
    let n = 300;
    let x: Vec<f32> = (0..n * n_cols)
        .map(|i| {
            if i % 7 == 3 {
                f32::NAN
            } else {
                ((i * 37) % 101) as f32 / 25.0
            }
        })
        .collect();
    let y: Vec<f32> = x
        .chunks(n_cols)
        .map(|row| {
            let v = row.iter().filter(|v| !v.is_nan()).sum::<f32>();
            if classes > 0 {
                (v as usize % classes) as f32
            } else {
                v
            }
        })
        .collect();
    let dtrain = DMatrix::from_dense(&x, n, n_cols)
        .unwrap()
        .with_labels(&y)
        .unwrap();
    let params = TrainingParams::from_xgboost(kind.params.iter().cloned()).unwrap();
    (train(&params, &dtrain, 20).unwrap(), x)
}

#[test]
fn row_predictions_allocate_nothing() {
    let kind = |name, params, n_cols, classes| Kind {
        name,
        params,
        n_cols,
        classes,
    };
    let kinds = [
        kind("squared error", vec![], 8, 0),
        kind("shallow numeric", vec![("max_depth", json!(4))], 173, 0),
        kind("wide rows", vec![("max_depth", json!(3))], 400, 0),
        kind(
            "rows wider than the stack keys",
            vec![("max_depth", json!(3))],
            600,
            0,
        ),
        kind(
            "deep trees",
            vec![("max_depth", json!(12)), ("min_child_weight", json!(0))],
            8,
            0,
        ),
        kind(
            "dart",
            vec![("booster", json!("dart")), ("rate_drop", json!(0.3))],
            8,
            0,
        ),
        kind(
            "softmax, 70 classes",
            vec![
                ("objective", json!("multi:softmax")),
                ("num_class", json!(70)),
                ("max_depth", json!(2)),
            ],
            8,
            70,
        ),
        kind(
            "softprob, vector leaves",
            vec![
                ("objective", json!("multi:softprob")),
                ("num_class", json!(3)),
                ("multi_strategy", json!("multi_output_tree")),
            ],
            8,
            3,
        ),
        kind(
            "quantiles",
            vec![
                ("objective", json!("reg:quantileerror")),
                ("quantile_alpha", json!([0.2, 0.8])),
            ],
            8,
            0,
        ),
        kind("linear leaves", vec![("linear_tree", json!(true))], 8, 0),
        kind(
            "model shrinkage",
            vec![("model_shrink_rate", json!(0.1))],
            8,
            0,
        ),
    ];
    for kind in &kinds {
        let (model, x) = model(kind);
        let (name, n_cols) = (kind.name, kind.n_cols);
        let row = &x[n_cols..2 * n_cols];
        if n_cols > STACK_KEYED_FEATURES {
            // The row walk keys this case's values as it reads them only
            // if a split reads a feature past the stack-keyed ones.
            let past = |n: &Node| !n.is_leaf() && n.split_feature as usize >= STACK_KEYED_FEATURES;
            let mut nodes = model.trees().iter().flat_map(RegTree::nodes);
            assert!(nodes.any(past), "{name}: no split past the stack keys");
        }
        let mut margins = vec![0.0; model.n_outputs()];
        let mut values = vec![0.0; model.prediction_width()];
        // The first prediction lays out the trees and the transform.
        model
            .predict_row_into(row, Iterations::Best, &mut values)
            .unwrap();
        let single = model.n_outputs() == 1;
        // 70 variants of features 0 and 2 (two chunks), every 5th missing.
        let varied: Vec<f32> = (0..140)
            .map(|i| {
                if i % 5 == 1 {
                    f32::NAN
                } else {
                    (i % 13) as f32 / 3.0
                }
            })
            .collect();
        let variants = RowVariants::new(row, &[0, 2], &varied).unwrap();
        let mut variant_margins = vec![0.0; 70 * model.n_outputs()];
        let mut variant_values = vec![0.0; 70 * model.prediction_width()];
        let linear_leaves = model.trees().iter().any(|t| t.linear_leaves().is_some());
        let (lower, upper): (Vec<f32>, Vec<f32>) = row
            .iter()
            .map(|&v| {
                if v.is_nan() {
                    (v, v)
                } else {
                    (v - 1.0, v + 1.0)
                }
            })
            .unzip();
        let (mut low, mut high) = (margins.clone(), margins.clone());
        let count = allocations(|| {
            for _ in 0..3 {
                model
                    .predict_margin_row_into(row, Iterations::Best, &mut margins)
                    .unwrap();
                model
                    .predict_row_into(row, Iterations::Best, &mut values)
                    .unwrap();
                model.transform_margins_into(&margins, &mut values).unwrap();
                if single {
                    let margin = model.predict_margin_row(row, ..).unwrap();
                    model.predict_row(row, ..).unwrap();
                    model.transform_margin(margin).unwrap();
                }
                model
                    .predict_margin_variants_into(&variants, .., &mut variant_margins)
                    .unwrap();
                model
                    .predict_variants_into(&variants, Iterations::Best, &mut variant_values)
                    .unwrap();
                if !linear_leaves {
                    model
                        .margin_bounds_into(&lower, &upper, .., &mut low, &mut high)
                        .unwrap();
                }
            }
        });
        assert_eq!(count, 0, "{name}");
    }
}
