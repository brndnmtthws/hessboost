//! Two-quantile daily forecasting comparison. See `scripts/README.md` for inputs.

use hessboost::config::MultiStrategy;
use hessboost::config::QuantileKernel::{Epanechnikov, Logistic, Uniform};
use hessboost::objective::Quantiles;
use hessboost::prelude::*;
use serde_json::json;
use std::io::BufRead;
use std::time::Instant;

const ROUNDS: usize = 100;
const COLS: usize = 10;
const LEVELS: [f64; 2] = [0.1, 0.9];

fn median(values: &mut [f64]) -> f64 {
    values.sort_by(f64::total_cmp);
    values[values.len() / 2]
}

fn loss(y: f32, row: &[f32]) -> f64 {
    LEVELS
        .iter()
        .zip(row)
        .map(|(&alpha, &q)| {
            let r = f64::from(y) - f64::from(q);
            r * if r < 0. { alpha - 1. } else { alpha }
        })
        .sum::<f64>()
        / 2.
}

fn main() -> std::result::Result<(), Box<dyn std::error::Error>> {
    let mut levels = Vec::new();
    for line in std::io::stdin().lock().lines() {
        let v: f64 = line?.trim().parse()?;
        if !v.is_finite() || v <= 0. {
            return Err("expected positive finite closes".into());
        }
        levels.push(v);
    }
    if levels.len() < 200 {
        return Err("supply at least 200 closes in chronological order".into());
    }
    let changes: Vec<_> = levels
        .windows(2)
        .map(|p| (100. * (p[1].ln() - p[0].ln())) as f32)
        .collect();
    let mut x = Vec::new();
    let mut y = Vec::new();
    for window in changes.windows(21) {
        x.extend_from_slice(&window[12..20]);
        for n in [5, 20] {
            x.push((window[20 - n..20].iter().map(|r| r * r).sum::<f32>() / n as f32).sqrt());
        }
        y.push(window[20]);
    }
    let split = y.len() * 4 / 5;
    let train_rows = split - 1;
    let d = DMatrix::from_dense(&x[..train_rows * COLS], train_rows, COLS)?
        .with_labels(&y[..train_rows])?;
    let features = &x[split * COLS..];
    let labels = &y[split..];
    let test = DMatrix::from_dense(features, labels.len(), COLS)?;
    let cases = [
        ("scalar", Logistic, false),
        ("vector", Logistic, false),
        ("uniform", Uniform, false),
        ("quadratic", Epanechnikov, false),
        ("uniform_ordered", Uniform, true),
    ];
    let mut timings = [[0.; 5]; 5];
    let mut latency = timings;
    let mut results = Vec::new();
    // Untimed warmup, then rotate which case goes first on each repeat.
    for repeat in 0..=5 {
        for i in 0..cases.len() {
            let j = (i + repeat) % cases.len();
            let (name, kernel, ordered) = cases[j];
            let p = TrainingParams::builder()
                .objective(Objective::Quantile(Quantiles::new(LEVELS)?))
                .max_depth(4)
                .eta(0.1)
                .seed(17)
                .multi_strategy(if name == "scalar" {
                    MultiStrategy::OneOutputPerTree
                } else {
                    MultiStrategy::MultiOutputTree
                })
                .quantile_kernel(kernel)
                .quantile_non_crossing(ordered)
                .build()?;
            let start = Instant::now();
            let model = train(&p, &d, ROUNDS)?;
            let elapsed = start.elapsed().as_secs_f64();
            let mut out = [0.; 2];
            model.predict_row_into(&features[..COLS], .., &mut out)?;
            let start = Instant::now();
            for row in features.as_chunks::<COLS>().0 {
                model.predict_row_into(row, .., &mut out)?;
                std::hint::black_box(out);
            }
            let per_row = start.elapsed().as_secs_f64() * 1e9 / labels.len() as f64;
            if repeat == 0 {
                results.push(model);
            } else {
                timings[j][repeat - 1] = elapsed;
                latency[j][repeat - 1] = per_row;
            }
        }
    }
    for (j, model) in results.iter().enumerate() {
        let raw = model.predict_margin(&test, ..)?;
        let predicted = model.predict(&test, ..)?;
        let (mut crossed, mut covered) = (0usize, 0usize);
        let (mut sorted, mut clamped, mut accepted) = (0., 0., 0.);
        for ((row, q), &target) in raw.rows().zip(predicted.rows()).zip(labels) {
            sorted += loss(target, q);
            covered += usize::from(q[0] <= target && target <= q[1]);
            clamped += loss(target, &[row[0], row[1].max(row[0])]);
            if row[0] > row[1] {
                crossed += 1;
            } else {
                accepted += loss(target, row);
            }
        }
        let n = labels.len() as f64;
        let abstain_pinball = if crossed == labels.len() {
            None
        } else {
            Some(accepted / (labels.len() - crossed) as f64)
        };
        println!(
            "{}",
            json!({
                "case": cases[j].0, "train_rows":train_rows, "test_rows":labels.len(),
                "seconds":median(&mut timings[j]), "row_ns":median(&mut latency[j]),
                "trees":model.trees().len(), "bytes":model.encode(ModelFormat::Binary)?.len(),
                "pinball":sorted/n, "coverage":covered as f64/n, "crossings":crossed,
                "clamp_pinball":clamped/n, "abstain_pinball":abstain_pinball
            })
        );
    }
    Ok(())
}
