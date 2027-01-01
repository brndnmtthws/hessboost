mod common;

use common::{invalid_data, invalid_param};
use hessboost::config::{MultiStrategy, QuantileKernel};
use hessboost::objective::Quantiles;
use hessboost::prelude::*;

fn params(kernel: QuantileKernel) -> Result<TrainingParams> {
    TrainingParams::builder()
        // Closely spaced levels make the unconstrained control cross.
        .objective(Objective::Quantile(Quantiles::new([0.47, 0.5, 0.53])?))
        .quantile_kernel(kernel)
        .multi_strategy(MultiStrategy::MultiOutputTree)
        .quantile_non_crossing(true)
        .max_depth(3)
        .eta(0.8)
        .subsample(0.65)
        .build()
}

#[test]
fn constrained_prefixes_are_ordered_including_unsampled_and_zero_weight_rows() -> Result<()> {
    let x: Vec<f32> = (0..600).map(|i| (i % 57) as f32).collect();
    let y: Vec<_> = x
        .iter()
        .enumerate()
        .map(|(i, &v)| v.sin() + 0.2 * (i % 11) as f32)
        .collect();
    let weights: Vec<_> = (0..600).map(|i| if i % 7 == 0 { 0. } else { 1. }).collect();
    let d = DMatrix::from_dense(&x, x.len(), 1)?
        .with_labels(&y)?
        .with_weights(&weights)?;
    for kernel in [
        QuantileKernel::Logistic,
        QuantileKernel::Uniform,
        QuantileKernel::Epanechnikov,
    ] {
        let mut p = params(kernel)?;
        assert_eq!(TrainingParams::from_xgboost(p.to_xgboost()?)?, p);
        p.nthread = std::num::NonZeroUsize::new(1);
        let fit = train(&p, &d, 24)?;
        for k in 1..=24 {
            let raw = fit.predict_margin(&d, ..k)?;
            assert!(raw.rows().all(<[f32]>::is_sorted));
            assert_eq!(raw.as_slice(), fit.predict(&d, ..k)?.as_slice());
        }
        p.nthread = std::num::NonZeroUsize::new(3);
        let bytes = fit.encode(ModelFormat::Binary)?;
        assert_eq!(bytes, train(&p, &d, 24)?.encode(ModelFormat::Binary)?);
        let loaded = BoostedModel::decode(&bytes, ModelFormat::Binary)?;
        assert_eq!(
            fit.predict(&d, ..)?.as_slice(),
            loaded.predict(&d, ..)?.as_slice()
        );
        p.quantile_non_crossing = false;
        let free = train(&p, &d, 24)?;
        assert!((1..=24).any(|k| {
            free.predict_margin(&d, ..k)
                .unwrap()
                .rows()
                .any(|row| !row.is_sorted())
        }));
    }
    Ok(())
}

#[test]
fn constraint_refuses_wrong_layout_and_crossed_initial_margins() -> Result<()> {
    let mut p = params(QuantileKernel::Uniform)?;
    let d = DMatrix::from_dense(&[0., 1.], 2, 1)?
        .with_labels(&[0., 1.])?
        .with_base_margin(&[0., 0., 0., 1., -1., 0.])?;
    assert_eq!(invalid_data(train(&p, &d, 1)), ("base_margin", None));
    p.multi_strategy = MultiStrategy::OneOutputPerTree;
    assert_eq!(invalid_param(p.validate()), "quantile_non_crossing");
    assert_eq!(
        invalid_param(
            TrainingParams::builder()
                .quantile_kernel(QuantileKernel::Uniform)
                .build()
        ),
        "quantile_kernel"
    );
    Ok(())
}
