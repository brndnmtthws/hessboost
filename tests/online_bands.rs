mod common;

use common::{invalid_data, invalid_param};
use hessboost::conformal::online::bands::{BandCalibrator, BandParams, Corrections};
use hessboost::error::{HessboostError, Result};

fn tracker(stream: u64) -> Result<BandCalibrator> {
    BandCalibrator::new(
        stream,
        &[
            BandParams::new(0.25, 0.125, 1., 2., 0.5)?,
            BandParams::new(0.125, 0.25, 0.5, 1., 0.)?,
        ],
    )
}

#[test]
fn one_step_per_block_and_separate_horizons() -> Result<()> {
    let mut c = tracker(7)?;
    let a = c.predict(0, 0., 1., 2.)?;
    let b = c.predict(0, 0., 1., 2.)?;
    let m = c.predict(0, 0., 1., 2.)?;
    let d = c.predict(1, 0., 1., 2.)?;
    c.update_block(&[(b, Some(4.)), (m, None), (a, Some(2.))])?;
    let state = c.corrections(0)?;
    assert_eq!((state.bias, state.lower, state.upper), (1., -0.25, 0.75));
    assert_eq!(c.corrections(1)?, Corrections::default());
    let next = c.predict(0, 0., 1., 2.)?;
    assert_eq!(next.point(), 2.);
    assert_eq!((next.interval().lower, next.interval().upper), (1.25, 3.75));
    c.update(d, Some(-2.))?;
    let other = c.corrections(1)?;
    assert_eq!((other.bias, other.lower, other.upper), (0., 0.4375, -0.25));
    assert_eq!(c.corrections(0)?, state);
    Ok(())
}

#[test]
fn checkpoint_resumes_with_original_bounds_and_receipts() -> Result<()> {
    let mut original = tracker(1)?;
    let a = original.predict(0, 0., 1., 2.)?;
    let b = original.predict(0, 0., 1., 2.)?;
    let missing = original.predict(1, 0., 1., 2.)?;
    original.update(b, Some(5.1))?;
    let mut restored = BandCalibrator::decode(&original.encode()?)?;
    assert_eq!(restored.pending().collect::<Vec<_>>(), [a, missing]);
    for c in [&mut original, &mut restored] {
        // Three is above the issued upper bound but below the new one.
        c.update(a, Some(3.))?;
        assert_eq!(c.corrections(0)?.upper, 3.5);
        c.update(missing, None)?;
        assert_eq!(c.corrections(1)?, Corrections::default());
        assert_eq!(c.predict(1, 0., 1., 2.)?.index(), 3);
    }
    assert_eq!(restored.encode()?, original.encode()?);
    Ok(())
}

#[test]
fn errors_keep_every_pending_forecast_and_correction() -> Result<()> {
    let mut c = tracker(1)?;
    let a = c.predict(0, 0., 1., 2.)?;
    let b = c.predict(1, 0., 1., 2.)?;
    let other = tracker(2)?.predict(0, 0., 1., 2.)?;
    let before = c.encode()?;
    for bad in [a, b, other] {
        assert_eq!(
            invalid_param(c.update_block(&[(a, Some(3.)), (bad, None)])),
            "forecast"
        );
    }
    assert_eq!(invalid_data(c.update(a, Some(f64::NAN))), ("label", None));
    assert_eq!(invalid_data(c.predict(0, 2., 1., 0.)), ("band", None));
    assert_eq!(before, c.encode()?);
    c.update(a, None)?;
    assert_eq!(invalid_param(c.update(a, Some(1.))), "forecast");
    Ok(())
}

#[test]
fn malformed_checkpoints_are_refused() -> Result<()> {
    let mut c = tracker(1)?;
    c.predict(1, 0., 1., 2.)?;
    let value: serde_json::Value = serde_json::from_slice(&c.encode()?)?;
    for (path, bad) in [
        ("/version", 2),
        ("/next", 0),
        ("/pending/0/horizon", 2),
        ("/pending/0/stream", 2),
        ("/horizons/0/params/bias_rate", 2),
    ] {
        let mut corrupt = value.clone();
        *corrupt.pointer_mut(path).unwrap() = bad.into();
        assert!(matches!(
            BandCalibrator::decode(&serde_json::to_vec(&corrupt)?),
            Err(HessboostError::ModelFormat(_) | HessboostError::Json(_))
        ));
    }
    let mut duplicate = value.clone();
    duplicate["pending"]
        .as_array_mut()
        .unwrap()
        .push(value["pending"][0].clone());
    assert!(matches!(
        BandCalibrator::decode(&serde_json::to_vec(&duplicate)?),
        Err(HessboostError::ModelFormat(_))
    ));
    Ok(())
}
