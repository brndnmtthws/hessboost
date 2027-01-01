mod common;

use common::{incompatible_model, invalid_data, invalid_param};
use hessboost::competing_risks::{
    CompetingRisks,
    Observation::{Censored, Event},
};
use hessboost::objective::Multiclass;
use hessboost::prelude::*;

fn params() -> Result<TrainingParams> {
    TrainingParams::builder()
        .objective(Objective::Softprob(Multiclass::new(3)?))
        .max_depth(3)
        .build()
}

#[test]
fn exposure_matches_explicit_design_including_censor_and_event_ties() -> Result<()> {
    let x = DMatrix::from_dense(&[0., 1., 2., -1., 4., 5.], 6, 1)?
        .with_weights(&[1., 2., 3., 4., 5., 6.])?
        .with_split_groups(&[1, 2, 3, 4, 5, 6])?;
    let obs = [
        Event { time: 1., cause: 0 },
        Censored { time: 1. },
        Censored { time: 0.9 },
        Event {
            time: 1.01,
            cause: 1,
        },
        Censored { time: 1.99 },
        Event { time: 4., cause: 1 },
    ];
    let mut p = params()?;
    p.min_child_groups = 2;
    let fit = CompetingRisks::fit(&p, &x, &obs, &[1., 2.], 10)?;
    let explicit = DMatrix::from_dense(
        &[0., 0., 1., 0., -1., 0., -1., 1., 4., 0., 5., 0., 5., 1.],
        7,
        2,
    )?
    .with_labels(&[1., 0., 0., 2., 0., 0., 0.])?
    .with_weights(&[1., 2., 4., 4., 5., 6., 6.])?
    .with_split_groups(&[1, 2, 4, 4, 5, 6, 6])?;
    let expected = train(&p, &explicit, 10)?;
    let bytes = fit.model().encode(ModelFormat::Binary)?;
    assert_eq!(bytes, expected.encode(ModelFormat::Binary)?);
    let loaded = CompetingRisks::from_model(
        BoostedModel::decode(bytes, ModelFormat::Binary)?,
        fit.endpoints(),
    )?;
    assert_eq!(
        fit.predict_row(&[1.], ..3)?,
        loaded.predict_row(&[1.], ..3)?
    );
    Ok(())
}

#[test]
fn uniform_hazards_are_compounded_over_survival() -> Result<()> {
    let x = DMatrix::from_dense(&[0., 0., 0.], 3, 1)?;
    let obs = [Censored { time: 3. }; 3];
    let mut p = params()?;
    p.base_score = Some(0.5);
    let fit = CompetingRisks::fit(&p, &x, &obs, &[1., 2., 3.], 1)?;
    let curve = fit.predict_row(&[0.], ..0)?;
    for (j, point) in curve.iter().enumerate() {
        let mass = 3f64.powi(-(j as i32 + 1));
        assert!((point.survival - mass).abs() < 1e-14);
        for i in 0..2 {
            assert!((point.probability[i] - mass).abs() < 1e-14);
            assert!((point.incidence[i] - (1. - mass) * 0.5).abs() < 1e-14);
        }
    }
    Ok(())
}

#[test]
fn learns_cause_and_timing_and_conserves_probability() -> Result<()> {
    let values: Vec<_> = (0..512).map(|i| (i % 2) as f32).collect();
    let x = DMatrix::from_dense(&values, values.len(), 1)?;
    let obs: Vec<_> = (0..512)
        .map(|i| match i % 8 {
            6 | 7 => Censored { time: 3. },
            0 | 2 | 4 => Event { time: 1., cause: 0 },
            _ => Event { time: 3., cause: 1 },
        })
        .collect();
    let fit = CompetingRisks::fit(&params()?, &x, &obs, &[1., 2., 3.], 40)?;
    let early = fit.predict_row(&[0.], ..)?;
    let late = fit.predict_row(&[1.], ..)?;
    assert!(early[0].incidence[0] > 0.65);
    assert!(late[1].survival > 0.9 && late[2].probability[1] > 0.65);
    for curve in [early, late] {
        for point in &curve {
            assert!((point.survival + point.incidence.iter().sum::<f64>() - 1.).abs() < 1e-12);
        }
        for pair in curve.windows(2) {
            assert!(pair[0].survival >= pair[1].survival);
            for cause in 0..2 {
                assert!(pair[0].incidence[cause] <= pair[1].incidence[cause]);
            }
        }
    }
    Ok(())
}

#[test]
fn malformed_observations_and_unsupported_requests_are_refused() -> Result<()> {
    let x = DMatrix::from_dense(&[0.], 1, 1)?;
    let p = params()?;
    let fit = |obs| CompetingRisks::fit(&p, &x, &[obs], &[1.], 1);
    assert_eq!(
        invalid_data(fit(Event { time: 0., cause: 0 })),
        ("time", None)
    );
    assert_eq!(
        invalid_data(fit(Event { time: 1., cause: 2 })),
        ("cause", None)
    );
    assert_eq!(
        invalid_data(fit(Censored { time: f64::NAN })),
        ("time", None)
    );
    assert_eq!(
        invalid_data(fit(Censored { time: 0.5 })),
        ("observations", None)
    );
    let obs = [Censored { time: 2. }];
    assert_eq!(
        invalid_param(CompetingRisks::fit(&p, &x, &obs, &[1., 1.], 1)),
        "endpoints"
    );
    assert_eq!(
        invalid_param(CompetingRisks::fit(
            &TrainingParams::default(),
            &x,
            &obs,
            &[1.],
            1
        )),
        "objective"
    );
    assert!(matches!(
        CompetingRisks::fit(&p, &x, &[], &[1.], 1),
        Err(HessboostError::DimensionMismatch {
            what: "observations",
            expected: 1,
            got: 0
        })
    ));
    let labeled = x.with_labels(&[1.])?;
    assert_eq!(
        invalid_data(CompetingRisks::fit(&p, &labeled, &obs, &[1.], 1)),
        ("labels", None)
    );
    assert_eq!(
        incompatible_model(CompetingRisks::from_model(
            train(&TrainingParams::default(), &labeled, 1)?,
            &[1.]
        )),
        "model"
    );
    Ok(())
}
