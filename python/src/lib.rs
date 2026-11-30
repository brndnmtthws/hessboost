//! Native extension module behind the `hessboost` Python package.
//!
//! Everything here is private to the package: the public API is the
//! pure-Python layer in `python/hessboost/`, which converts user inputs
//! (numpy arrays of any dtype and layout, pandas frames, scipy sparse
//! matrices) into the C-contiguous `float32` arrays these functions borrow,
//! and wraps the results. Every computation is hessboost's own; this crate
//! converts arguments and results and releases the GIL around the work.
//!
//! Two distributions ship this module: `hessboost` as `hessboost._native`
//! (without CUDA) and `hessboost-runtime-cuda` as
//! `_hessboost_runtime_cuda._native` (with the `cuda` feature). The package
//! imports it as `hessboost._hessboost`, which loads the CUDA runtime's when
//! it is installed; the classes' `module` is that name.
//!
//! The module declares free-threading support (`gil_used = false`): its one
//! `unsafe` block reads a read-only numpy buffer in place (`borrowed`,
//! behind `DMatrix(copy=False)`, whose caller keeps that buffer unchanged),
//! and every class is `frozen`. Its only global state is the rayon pool
//! native work runs on (`pool`), which a forked child rebuilds.
//! Models and matrices are immutable and shared read-only between threads;
//! the Python layer swaps whole objects rather than mutating them. The
//! exceptions, `OnlineModel` and `OnlineCalibrator`, update in place under
//! mutexes. Online-model access during an update fails fast; short online
//! calibration calls serialize while detached and refuse inherited state
//! in a forked child before touching its mutex.

mod booster;
mod borrowed;
mod codec;
mod compact;
mod conformal;
mod data;
mod diffusion;
mod dist;
mod ebm;
mod errors;
mod forest;
mod gpu;
mod inference;
mod info;
mod online;
mod params;
mod pool;
mod target_stats;
mod train;

use pyo3::prelude::*;
use pyo3::types::PyDict;

#[pymodule(name = "_native", gil_used = false)]
fn native(m: &Bound<'_, PyModule>) -> PyResult<()> {
    // A forked child moves to a thread pool of its own (POSIX only).
    let os = m.py().import("os")?;
    if os.hasattr("register_at_fork")? {
        let hooks = PyDict::new(m.py());
        hooks.set_item("after_in_child", wrap_pyfunction!(pool::after_fork, m)?)?;
        os.call_method("register_at_fork", (), Some(&hooks))?;
    }
    m.add_class::<data::DMatrix>()?;
    m.add_class::<data::BinnedMatrix>()?;
    m.add_class::<params::Params>()?;
    m.add_class::<booster::Booster>()?;
    m.add_class::<compact::CompactModel>()?;
    m.add_class::<dist::Distributions>()?;
    m.add_class::<gpu::GpuModel>()?;
    m.add_class::<conformal::SplitConformal>()?;
    m.add_class::<conformal::ConformalizedQuantile>()?;
    m.add_class::<conformal::OnlineCalibrator>()?;
    m.add_class::<conformal::CalibrationForecast>()?;
    m.add_class::<online::OnlineModel>()?;
    m.add_class::<online::OnlineParams>()?;
    m.add_class::<inference::BoulevardInference>()?;
    m.add_function(wrap_pyfunction!(inference::honest_refit, m)?)?;
    m.add_class::<ebm::TermShape>()?;
    m.add_class::<ebm::EbmInference>()?;
    m.add_function(wrap_pyfunction!(ebm::shape_functions, m)?)?;
    m.add_class::<diffusion::DiffusionParams>()?;
    m.add_class::<diffusion::DiffusionModel>()?;
    m.add_class::<forest::ForestParams>()?;
    m.add_class::<forest::ForestModel>()?;
    m.add_class::<target_stats::OrderedTargetEncoder>()?;
    m.add_class::<target_stats::FittedTargetEncoder>()?;
    m.add_class::<train::CvReport>()?;
    m.add_function(wrap_pyfunction!(train::train, m)?)?;
    m.add_function(wrap_pyfunction!(train::train_with_budget, m)?)?;
    m.add_function(wrap_pyfunction!(train::cross_validate, m)?)?;
    m.add_function(wrap_pyfunction!(train::check_purged_tail, m)?)?;
    m.add_function(wrap_pyfunction!(train::purged_tail_split, m)?)?;
    m.add_function(wrap_pyfunction!(train::k_fold, m)?)?;
    m.add_function(wrap_pyfunction!(train::forward_chaining, m)?)?;
    m.add_function(wrap_pyfunction!(train::purged_forward, m)?)?;
    m.add_function(wrap_pyfunction!(train::purged_forward_at, m)?)?;
    m.add_function(wrap_pyfunction!(diffusion::samples_mean, m)?)?;
    m.add_function(wrap_pyfunction!(diffusion::samples_quantiles, m)?)?;
    m.add_function(wrap_pyfunction!(diffusion::samples_crps, m)?)?;
    Ok(())
}
