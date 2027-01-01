mod common;

use common::{invalid_data, invalid_param};
use hessboost::model::adaptive::{AdaptiveEnsemble, Score};
use hessboost::prelude::*;

#[test]
fn mixes_normalized_timescales_and_tracks_a_change() -> Result<()> {
    let mut mix = AdaptiveEnsemble::new(2, Score::Squared, 2.0, &[1.0, 2.0])?;
    let mut first = mix.combine(&[0.0, 2.0])?;
    mix.update(&mut first, 0.0)?;
    let weight = |step: f64| 1.0 / (1.0 + (-8.0 * step).exp());
    let expected = f64::midpoint(weight(0.5), weight(1.0 - 0.5f64.sqrt()));
    assert!((mix.weights()[0] - expected).abs() < 1e-14);
    for label in [0.0; 20].into_iter().chain([2.0; 20]) {
        let mut issued = mix.combine(&[0.0, 2.0])?;
        mix.update(&mut issued, label)?;
    }
    assert!(mix.weights()[1] > 0.99);
    assert_eq!(first.value(), 1.0);
    Ok(())
}

#[test]
fn delayed_replay_matches_separately_fitted_models() -> Result<()> {
    let data = DMatrix::from_dense(&[0., 1., 2.], 3, 1)?.with_labels(&[1., 2., 4.])?;
    let params = TrainingParams::default();
    let models = vec![train(&params, &data, 1)?, train(&params, &data, 7)?];
    let recorded = |row| {
        models
            .iter()
            .map(|m| m.predict_row(&[row], ..))
            .collect::<Result<Vec<_>>>()
    };
    let rows = [recorded(1.)?, recorded(2.)?];
    let mut live = AdaptiveEnsemble::from_models(models, Score::Pinball(0.9), 2., &[2.])?;
    let mut replay = AdaptiveEnsemble::new(2, Score::Pinball(0.9), 2., &[2.])?;
    let mut a = live.predict_row(&[1.])?;
    let mut b = live.predict_row(&[2.])?;
    for (issued, recorded, label) in [(&mut b, &rows[1], 4.), (&mut a, &rows[0], 2.)] {
        let mut offline = replay.combine(recorded)?;
        assert_eq!(issued.members(), offline.members());
        live.update(issued, label)?;
        replay.update(&mut offline, label)?;
        assert_eq!(live.weights(), replay.weights());
    }
    assert_ne!(live.weights(), [0.5, 0.5]);
    Ok(())
}

#[test]
fn invalid_feedback_is_atomic_and_extreme_losses_are_stable() -> Result<()> {
    let new = || AdaptiveEnsemble::new(2, Score::Squared, f64::MAX, &[1.]);
    let mut mix = new()?;
    let mut f = mix.combine(&[f32::MAX, -f32::MAX])?;
    assert_eq!(invalid_param(new()?.update(&mut f, 1.)), "forecast");
    assert_eq!(invalid_data(mix.update(&mut f, f32::NAN)), ("label", None));
    assert_eq!(mix.weights(), [0.5, 0.5]);
    mix.update(&mut f, f32::MAX)?;
    assert_eq!(invalid_param(mix.update(&mut f, -f32::MAX)), "forecast");
    assert_eq!(mix.weights(), [1., 0.]);
    assert!(matches!(
        mix.combine(&[1.]),
        Err(HessboostError::DimensionMismatch {
            what: "members",
            expected: 2,
            got: 1,
        })
    ));
    assert_eq!(
        invalid_data(mix.combine(&[f32::NAN, 0.])),
        ("members", None)
    );
    assert_eq!(
        invalid_param(AdaptiveEnsemble::new(2, Score::Absolute, 1., &[0.])),
        "half_lives"
    );
    assert_eq!(
        invalid_param(AdaptiveEnsemble::new(2, Score::Pinball(1.), 1., &[1.])),
        "alpha"
    );
    Ok(())
}
