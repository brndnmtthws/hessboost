//! Special functions for the distributional objectives, in `f64`: log-gamma,
//! digamma/trigamma (with cancellation-free large-argument forms, and the
//! half-shift differences the Student-t likelihood needs),
//! regularized incomplete gamma and beta functions, and the standard normal
//! CDF and quantile. Also [`erf_glibc`], glibc's `erf`, which the AFT
//! objective's normal CDF uses to match XGBoost on Linux.
//!
//! Accuracy targets are close to double precision for moderate arguments:
//! the Stirling/asymptotic series are used from `x >= 10` (truncation error
//! below `1e-14` relative), the incomplete functions use the series and
//! Lentz continued fractions of *Numerical Recipes* to a relative tolerance
//! of `1e-15` (with Temme's uniform asymptotic expansion for shapes from
//! `1e4`, where the series would need `O(sqrt(a))` terms), log-gamma
//! differences of large arguments are formed from the Stirling series
//! without subtracting the large values, and the normal quantile refines
//! Acklam's rational approximation with one Halley step.

use std::f64::consts::PI;

/// `ln(2π) / 2`.
pub(super) const HALF_LN_2PI: f64 = 0.918_938_533_204_672_8;
/// Convergence tolerance of the series and continued fractions.
const EPS: f64 = 1e-15;
/// Lentz's guard against a zero denominator.
const FPMIN: f64 = 1e-300;
/// Iteration cap of the series / continued fractions. They converge in
/// `O(sqrt(a))` steps, so this only bounds pathological arguments.
const MAX_ITER: usize = 1_000_000;
/// Arguments from which the asymptotic series replace the recurrences.
const ASYMPTOTIC_FROM: f64 = 10.0;
/// Shapes from which the incomplete gamma functions use Temme's expansion:
/// its first omitted term, `c₃(η) a⁻³`, is below `1e-14` relative to the
/// retained ones there.
const TEMME_FROM: f64 = 1e4;

/// Taylor coefficients in `η` of Temme's `c₀(η)`, `c₁(η)`, `c₂(η)` (DLMF
/// §8.12; convergent for `|η| < 2√π`), evaluated for `|η| < 1`.
#[allow(
    clippy::excessive_precision,
    clippy::unreadable_literal,
    reason = "computed series coefficients"
)]
const TEMME_C0: [f64; 27] = [
    -0.33333333333333333,
    0.083333333333333333,
    -0.014814814814814815,
    0.0011574074074074074,
    0.0003527336860670194,
    -0.00017875514403292181,
    3.9192631785224378e-5,
    -2.1854485106799922e-6,
    -1.85406221071516e-6,
    8.296711340953086e-7,
    -1.7665952736826079e-7,
    6.7078535434014986e-9,
    1.0261809784240308e-8,
    -4.3820360184533532e-9,
    9.1476995822367902e-10,
    -2.551419399494625e-11,
    -5.8307721325504251e-11,
    2.4361948020667416e-11,
    -5.0276692801141756e-12,
    1.1004392031956135e-13,
    3.3717632624009854e-13,
    -1.3923887224181621e-13,
    2.8534893807047443e-14,
    -5.1391118342425726e-16,
    -1.9752288294349443e-15,
    8.0995211567045613e-16,
    -1.6522531216398162e-16,
];
#[allow(
    clippy::excessive_precision,
    clippy::unreadable_literal,
    reason = "computed series coefficients"
)]
const TEMME_C1: [f64; 23] = [
    -0.0018518518518518519,
    -0.0034722222222222222,
    0.0026455026455026455,
    -0.00099022633744855967,
    0.00020576131687242798,
    -4.0187757201646091e-7,
    -1.8098550334489978e-5,
    7.6491609160811101e-6,
    -1.6120900894563446e-6,
    4.6471278028074343e-9,
    1.378633446915721e-7,
    -5.752545603517705e-8,
    1.1951628599778147e-8,
    -1.7543241719747648e-11,
    -1.0091543710600413e-9,
    4.1627929918425826e-10,
    -8.5639070264929806e-11,
    6.0672151016047586e-14,
    7.1624989648114854e-12,
    -2.9331866437714371e-12,
    5.9966963656836887e-13,
    -2.1671786527323314e-16,
    -4.9783399723692616e-14,
];
#[allow(
    clippy::excessive_precision,
    clippy::unreadable_literal,
    reason = "computed series coefficients"
)]
const TEMME_C2: [f64; 19] = [
    0.0041335978835978836,
    -0.0026813271604938272,
    0.00077160493827160494,
    2.0093878600823045e-6,
    -0.00010736653226365161,
    5.2923448829120125e-5,
    -1.2760635188618728e-5,
    3.4235787340961381e-8,
    1.3721957309062933e-6,
    -6.298992138380055e-7,
    1.4280614206064242e-7,
    -2.0477098421990866e-10,
    -1.4092529910867521e-8,
    6.228974084922022e-9,
    -1.3670488396617113e-9,
    9.4283561590146782e-13,
    1.2872252400089318e-10,
    -5.5645956134363321e-11,
    1.1975935546366981e-11,
];

/// Lanczos coefficients (`g = 7`, `n = 9`).
#[allow(
    clippy::excessive_precision,
    clippy::unreadable_literal,
    reason = "published Lanczos coefficients"
)]
const LANCZOS: [f64; 9] = [
    0.999_999_999_999_809_93,
    676.520_368_121_885_1,
    -1_259.139_216_722_402_8,
    771.323_428_777_653_13,
    -176.615_029_162_140_59,
    12.507_343_278_686_905,
    -0.138_571_095_265_720_12,
    9.984_369_578_019_571_6e-6,
    1.505_632_735_149_311_6e-7,
];

/// `ln Γ(x)` for `x > 0` (`+∞` at `0`, `NaN` below).
pub(crate) fn ln_gamma(x: f64) -> f64 {
    if x.is_nan() || x < 0.0 {
        return f64::NAN;
    }
    if x == 0.0 {
        return f64::INFINITY;
    }
    if x < 0.5 {
        // Reflection: Γ(x)Γ(1 - x) = π / sin(πx).
        return (PI / (PI * x).sin()).ln() - ln_gamma(1.0 - x);
    }
    if x >= ASYMPTOTIC_FROM {
        return (x - 0.5) * x.ln() - x + HALF_LN_2PI + stirling_series(x);
    }
    let x = x - 1.0;
    let mut a = LANCZOS[0];
    for (i, &c) in LANCZOS.iter().enumerate().skip(1) {
        a += c / (x + i as f64);
    }
    let t = x + 7.5;
    HALF_LN_2PI + (x + 0.5) * t.ln() - t + a.ln()
}

/// `ln Γ(x) - [(x - 1/2) ln x - x + ln(2π)/2]`, the Stirling series
/// (`x >= 10`).
fn stirling_series(x: f64) -> f64 {
    let inv = 1.0 / x;
    let inv2 = inv * inv;
    inv * (1.0 / 12.0
        - inv2
            * (1.0 / 360.0
                - inv2
                    * (1.0 / 1260.0
                        - inv2
                            * (1.0 / 1680.0 - inv2 * (1.0 / 1188.0 - inv2 * (691.0 / 360_360.0))))))
}

/// `ln Γ(x + d) - ln Γ(x)` for `x > 0`, `d >= 0`. From `x >= 10` it is
/// formed from the Stirling series as
/// `(x - 1/2) ln(1 + d/x) + d ln(x + d) - d` plus the series difference,
/// so it keeps its precision when both log-gammas are large and nearly
/// equal (large `x`, small `d`).
pub(crate) fn ln_gamma_ratio(x: f64, d: f64) -> f64 {
    if x >= ASYMPTOTIC_FROM {
        let s = x + d;
        (x - 0.5) * (d / x).ln_1p() + d * s.ln() - d + (stirling_series(s) - stirling_series(x))
    } else {
        ln_gamma(x + d) - ln_gamma(x)
    }
}

/// `t - 1 - ln t` for `t > 0`, accurate in relative terms near `t = 1`
/// (where it is `(t - 1)²/2 + ...`) and without losing `ln t` far from it.
pub(crate) fn log_gap(t: f64) -> f64 {
    if (0.5..=2.0).contains(&t) {
        // `t - 1` is exact here.
        log1p_gap(t - 1.0)
    } else {
        t - 1.0 - t.ln()
    }
}

/// `u - ln(1 + u)` for `u` in `[-1/2, 1]`, accurate in relative terms near
/// `u = 0`, where `u - ln_1p(u)` would lose `log10(1/|u|)` digits: with
/// `s = u/(2 + u)` (`|s| <= 1/3`), `ln(1 + u) = 2 atanh s` and
/// `u - ln(1 + u) = 2s²/(1 - s) - 2s Σ_{k>=1} s^{2k}/(2k + 1)`.
fn log1p_gap(u: f64) -> f64 {
    let s = u / (2.0 + u);
    let s2 = s * s;
    let (mut term, mut sum) = (1.0, 0.0);
    for k in 1..=20 {
        term *= s2;
        sum += term / f64::from(2 * k + 1);
        if term <= EPS * s2 {
            break;
        }
    }
    2.0 * s2 / (1.0 - s) - 2.0 * s * sum
}

/// `ψ(x) - ln x` from the asymptotic series (`x >= 10`).
fn digamma_minus_log_asymptotic(x: f64) -> f64 {
    let inv = 1.0 / x;
    let inv2 = inv * inv;
    -0.5 * inv
        - inv2
            * (1.0 / 12.0
                - inv2
                    * (1.0 / 120.0
                        - inv2
                            * (1.0 / 252.0
                                - inv2
                                    * (1.0 / 240.0
                                        - inv2 * (1.0 / 132.0 - inv2 * (691.0 / 32760.0))))))
}

/// The digamma function `ψ(x) = d/dx ln Γ(x)` for `x > 0`.
fn digamma(x: f64) -> f64 {
    if x.is_nan() || x <= 0.0 {
        return f64::NAN;
    }
    let (mut x, mut acc) = (x, 0.0);
    while x < ASYMPTOTIC_FROM {
        acc -= 1.0 / x;
        x += 1.0;
    }
    acc + x.ln() + digamma_minus_log_asymptotic(x)
}

/// `ψ(x) - ln x` for `x > 0`, without the cancellation of the difference
/// at large `x` (where both terms grow like `ln x` but the difference is
/// `-1/(2x) + O(x⁻²)`).
pub(crate) fn digamma_minus_log(x: f64) -> f64 {
    if x >= ASYMPTOTIC_FROM {
        digamma_minus_log_asymptotic(x)
    } else {
        digamma(x) - x.ln()
    }
}

/// `ψ'(x) - 1/x` from the asymptotic series (`x >= 10`).
fn trigamma_minus_inv_asymptotic(x: f64) -> f64 {
    let inv = 1.0 / x;
    let inv2 = inv * inv;
    inv2 * (0.5
        + inv
            * (1.0 / 6.0
                - inv2
                    * (1.0 / 30.0
                        - inv2
                            * (1.0 / 42.0
                                - inv2
                                    * (1.0 / 30.0
                                        - inv2
                                            * (5.0 / 66.0
                                                - inv2 * (691.0 / 2730.0 - inv2 * (7.0 / 6.0))))))))
}

/// The trigamma function `ψ'(x)` for `x > 0`.
fn trigamma(x: f64) -> f64 {
    if x.is_nan() || x <= 0.0 {
        return f64::NAN;
    }
    let (mut x, mut acc) = (x, 0.0);
    while x < ASYMPTOTIC_FROM {
        acc += 1.0 / (x * x);
        x += 1.0;
    }
    acc + 1.0 / x + trigamma_minus_inv_asymptotic(x)
}

/// `ψ'(x) - 1/x` for `x > 0`, without cancellation at large `x` (where the
/// difference is `1/(2x²) + O(x⁻³)`).
pub(crate) fn trigamma_minus_inv(x: f64) -> f64 {
    if x >= ASYMPTOTIC_FROM {
        trigamma_minus_inv_asymptotic(x)
    } else {
        trigamma(x) - 1.0 / x
    }
}

/// `u - ln(1 + u)` for `u > -1`, accurate in relative terms near `u = 0`
/// (the series of `log1p_gap` on `[-1/2, 1]`, the direct difference
/// outside, where it does not cancel).
pub(crate) fn ln1p_gap(u: f64) -> f64 {
    if (-0.5..=1.0).contains(&u) {
        log1p_gap(u)
    } else {
        u - u.ln_1p()
    }
}

/// `ln(1 + q) - q/(1 + q)` for `q >= 0`, accurate in relative terms near
/// `q = 0` (where it is `q²/2 + ...`): with `v = -q/(1 + q)` it is
/// `v - ln(1 + v)`, taken from [`ln1p_gap`] for `q <= 1`.
pub(crate) fn ln1p_minus_ratio(q: f64) -> f64 {
    if q <= 1.0 {
        ln1p_gap(-q / (1.0 + q))
    } else {
        q.ln_1p() - q / (1.0 + q)
    }
}

/// `T_k = (4^k - 1) B_{2k}` for `k = 1..=12` (`B` the Bernoulli numbers;
/// `|T_k|` is half the Genocchi number `G_{2k}`): the coefficients of the
/// asymptotic series of `ψ(x) - ψ(x + 1/2)` and `ψ'(x) - ψ'(x + 1/2)` in
/// `ν = 2x`.
const HALF_SHIFT_SERIES: [f64; 12] = [
    0.5,
    -0.5,
    1.5,
    -8.5,
    77.5,
    -1_036.5,
    19_113.5,
    -464_784.5,
    14_410_309.5,
    -554_826_452.5,
    25_971_640_865.5,
    -1_452_575_521_240.5,
];
/// `ν` from which [`half_digamma_gap`] and [`half_trigamma_gap`] use their
/// series (twelve terms there are below `1e-16` relative); smaller `ν`
/// are shifted up by the recurrences in steps of 2.
const HALF_SHIFT_FROM: f64 = 20.0;

/// `ψ(ν/2) - ψ((ν + 1)/2) + 1/ν` for `ν > 0`, twice the derivative of
/// `ln Γ(ν/2) - ln Γ((ν + 1)/2) + ln(ν)/2` (the Student-t normalization).
/// Both digamma differences cancel to `-1/(2ν²)` at large `ν`, so it is
/// the series `-Σ_k T_k / (k ν^{2k})` from `ν = 20`, reached from below by
/// `E(ν) = E(ν + 2) - 2/(ν (ν + 1) (ν + 2))` (all terms negative).
pub(crate) fn half_digamma_gap(nu: f64) -> f64 {
    let (mut x, mut acc) = (nu, 0.0);
    while x < HALF_SHIFT_FROM {
        acc -= 2.0 / (x * (x + 1.0) * (x + 2.0));
        x += 2.0;
    }
    let inv2 = 1.0 / (x * x);
    let series = HALF_SHIFT_SERIES
        .iter()
        .enumerate()
        .rev()
        .fold(0.0, |sum, (i, &t)| sum * inv2 + t / (i + 1) as f64);
    acc - series * inv2
}

/// `R(ν) = [ψ'(ν/2) - ψ'((ν + 1)/2)]/4 - (ν + 3)/(2ν(ν + 1)²)` for
/// `ν > 0`. It is the Student-t information on `ν` at fixed orthogonal
/// scale (`(ν - 1)² R(ν)` that of the margin `κ = ln(ν - 1)`); the two
/// terms cancel to `3/(2ν⁴)` at large `ν`, so it is
/// `(3ν + 1)/(2ν³(ν + 1)²) + Σ_{k>=2} T_k ν^{-2k-1}` from `ν = 20`,
/// reached from below by
/// `R(ν) = R(ν + 2) + 6(2ν + 3)/(ν²(ν + 1)(ν + 2)(ν + 3)²)` (all terms
/// positive).
pub(crate) fn half_trigamma_gap(nu: f64) -> f64 {
    let (mut x, mut acc) = (nu, 0.0);
    while x < HALF_SHIFT_FROM {
        acc += 6.0 * (2.0 * x + 3.0) / (x * x * (x + 1.0) * (x + 2.0) * (x + 3.0).powi(2));
        x += 2.0;
    }
    let inv = 1.0 / x;
    let inv2 = inv * inv;
    let series = HALF_SHIFT_SERIES[1..]
        .iter()
        .rev()
        .fold(0.0, |sum, &t| sum * inv2 + t);
    acc + (3.0 * x + 1.0) / (2.0 * x.powi(3) * (x + 1.0).powi(2)) + series * inv.powi(5)
}

/// `[ln Γ(b) - ln Γ(a)]/(b - a)` for nearby `a, b > 0`: the mean of `ψ`
/// over `[a, b]` by three-point Gauss–Legendre (error below `1e-15` for
/// `|b - a| <= 0.005` from `a = 1/2`).
fn ln_gamma_slope(a: f64, b: f64) -> f64 {
    // √(3/5) / 2: the outer nodes' offset from the midpoint of [0, 1].
    const HALF_SPREAD: f64 = 0.387_298_334_620_741_7;
    let at = |t: f64| digamma(a + t * (b - a));
    (5.0 * (at(0.5 - HALF_SPREAD) + at(0.5 + HALF_SPREAD)) + 8.0 * at(0.5)) / 18.0
}

/// `Λ(ν)/(ν - 1)` for `ν > 1/2`, with
/// `Λ(ν) = ln Γ((ν + 1)/2) - ln Γ(ν/2) - ln Γ(ν) + ln Γ(ν - 1/2)`, which
/// vanishes at `ν = 1` (the Student-t CRPS constant). Within `0.01` of
/// `ν = 1` it is half the difference of the divided differences of
/// `ln Γ` over `[ν/2, ν - 1/2]` and `[(ν + 1)/2, ν]` (both of width
/// `(ν - 1)/2`), so it stays exact through `ν = 1` (where it is `-ln 2`).
pub(crate) fn half_ln_gamma_slope(nu: f64) -> f64 {
    if (nu - 1.0).abs() < 0.01 {
        0.5 * (ln_gamma_slope(0.5 * nu, nu - 0.5) - ln_gamma_slope(f64::midpoint(nu, 1.0), nu))
    } else {
        (ln_gamma_ratio(0.5 * nu, 0.5) - ln_gamma_ratio(nu - 0.5, 0.5)) / (nu - 1.0)
    }
}

/// `μ = x/a - 1` and `x/a - 1 - ln(x/a)` from `x - a`, which is exact near
/// `x = a` (so the gap keeps its precision where it is `μ²/2`).
fn shape_gap(a: f64, x: f64) -> (f64, f64) {
    let mu = (x - a) / a;
    let gap = if (-0.5..=1.0).contains(&mu) {
        log1p_gap(mu)
    } else {
        log_gap(x / a)
    };
    (mu, gap)
}

/// `ln(x^a e^-x / Γ(a))`, the log of the incomplete gamma prefactor (and of
/// `x` times the unit-rate Gamma(`a`) density at `x`). From `a >= 10` it is
/// `-a (x/a - 1 - ln(x/a)) + ln(a/(2π))/2 - σ(a)` with the Stirling series
/// `σ`, instead of the difference of `a ln x` and `ln Γ(a)`, which lose
/// all precision for large shapes.
pub(crate) fn ln_gamma_prefactor(a: f64, x: f64) -> f64 {
    if a >= ASYMPTOTIC_FROM {
        -a * shape_gap(a, x).1 + 0.5 * a.ln() - HALF_LN_2PI - stirling_series(a)
    } else {
        a * x.ln() - x - ln_gamma(a)
    }
}

/// `x^a e^-x / Γ(a)`, the common prefactor of the incomplete gamma forms.
pub(crate) fn gamma_prefactor(a: f64, x: f64) -> f64 {
    ln_gamma_prefactor(a, x).exp()
}

/// `(P(a, x), Q(a, x))` from Temme's uniform asymptotic expansion (DLMF
/// §8.12): `Q = erfc(η √(a/2))/2 + R`, `P = erfc(-η √(a/2))/2 - R` with
/// `η = sign(x - a) √(2(λ - 1 - ln λ))`, `λ = x/a`, and
/// `R = e^{-aη²/2} / √(2πa) Σ_{k<3} c_k(η) a^{-k}`. Uniform in `x`, so it
/// needs no iteration however large `a` is (`a >= 1e4`). From `|η| = 1`
/// on, `e^{-aη²/2} <= e^{-5000}` underflows: `R` vanishes and the `erfc`
/// terms saturate, so the `c_k` are only needed (as Taylor series) inside.
fn gamma_temme(a: f64, x: f64) -> (f64, f64) {
    let (mu, gap) = shape_gap(a, x);
    let eta = (2.0 * gap).sqrt().copysign(mu);
    let r = if eta.abs() < 1.0 {
        let poly = |c: &[f64]| c.iter().rev().fold(0.0, |acc, &v| acc * eta + v);
        let series = poly(&TEMME_C0) + (poly(&TEMME_C1) + poly(&TEMME_C2) / a) / a;
        (-a * gap).exp() / (2.0 * PI * a).sqrt() * series
    } else {
        0.0
    };
    let t = eta * (0.5 * a).sqrt();
    (
        (0.5 * erfc(-t) - r).clamp(0.0, 1.0),
        (0.5 * erfc(t) + r).clamp(0.0, 1.0),
    )
}

/// Series for `P(a, x)`, valid (fast) for `x < a + 1`.
fn gamma_p_series(a: f64, x: f64) -> f64 {
    let mut ap = a;
    let mut del = 1.0 / a;
    let mut sum = del;
    for _ in 0..MAX_ITER {
        ap += 1.0;
        del *= x / ap;
        sum += del;
        if del.abs() < sum.abs() * EPS {
            break;
        }
    }
    sum * gamma_prefactor(a, x)
}

/// Lentz's guard: `v`, or [`FPMIN`] where `v` is (nearly) zero.
fn nonzero(v: f64) -> f64 {
    if v.abs() < FPMIN { FPMIN } else { v }
}

/// Continued fraction for `Q(a, x)` over its prefactor `x^a e^-x / Γ(a)`,
/// valid (fast) for `x >= a + 1`.
fn gamma_q_fraction(a: f64, x: f64) -> f64 {
    let mut b = x + 1.0 - a;
    let mut c = 1.0 / FPMIN;
    let mut d = 1.0 / b;
    let mut h = d;
    for i in 1..MAX_ITER {
        let i = i as f64;
        let an = -i * (i - a);
        b += 2.0;
        d = 1.0 / nonzero(an * d + b);
        c = nonzero(b + an / c);
        let del = d * c;
        h *= del;
        if (del - 1.0).abs() < EPS {
            break;
        }
    }
    h
}

/// Regularized lower incomplete gamma `P(a, x) = γ(a, x) / Γ(a)`, `a > 0`.
pub(crate) fn gamma_p(a: f64, x: f64) -> f64 {
    if x.is_nan() || a.is_nan() || a <= 0.0 {
        return f64::NAN;
    }
    if x <= 0.0 {
        0.0
    } else if x == f64::INFINITY {
        1.0
    } else if a >= TEMME_FROM {
        gamma_temme(a, x).0
    } else if x < a + 1.0 {
        gamma_p_series(a, x)
    } else {
        1.0 - gamma_prefactor(a, x) * gamma_q_fraction(a, x)
    }
}

/// Regularized upper incomplete gamma `Q(a, x) = 1 - P(a, x)`, computed
/// directly in the upper tail so it keeps its relative precision there.
pub(crate) fn gamma_q(a: f64, x: f64) -> f64 {
    if x.is_nan() || a.is_nan() || a <= 0.0 {
        return f64::NAN;
    }
    if x <= 0.0 {
        1.0
    } else if x == f64::INFINITY {
        0.0
    } else if a >= TEMME_FROM {
        gamma_temme(a, x).1
    } else if x < a + 1.0 {
        1.0 - gamma_p_series(a, x)
    } else {
        gamma_prefactor(a, x) * gamma_q_fraction(a, x)
    }
}

/// Lentz continued fraction of the incomplete beta function.
fn beta_fraction(a: f64, b: f64, x: f64) -> f64 {
    let qab = a + b;
    let qap = a + 1.0;
    let qam = a - 1.0;
    let mut c = 1.0;
    let mut d = 1.0 / nonzero(1.0 - qab * x / qap);
    let mut h = d;
    // One Lentz step with coefficient `aa`, returning its factor of `h`.
    let mut step = |aa: f64| {
        d = 1.0 / nonzero(1.0 + aa * d);
        c = nonzero(1.0 + aa / c);
        d * c
    };
    for m in 1..MAX_ITER {
        let m = m as f64;
        let m2 = 2.0 * m;
        h *= step(m * (b - m) * x / ((qam + m2) * (a + m2)));
        let del = step(-(a + m) * (qab + m) * x / ((a + m2) * (qap + m2)));
        h *= del;
        if (del - 1.0).abs() < EPS {
            break;
        }
    }
    h
}

/// Regularized incomplete beta `I_x(a, b)` for `a, b > 0`, `x` in `[0, 1]`,
/// with `y = 1 - x` supplied by the caller (so `ln x` and `ln(1 - x)` keep
/// their precision when either is near 1). The normalization
/// `ln Γ(a + b) - ln Γ(a) - ln Γ(b)` is formed as a log-gamma ratio of the
/// larger parameter, which stays accurate when one parameter is huge and
/// the other small (negative binomials near their Poisson limit).
pub(crate) fn beta_inc(a: f64, b: f64, x: f64, y: f64) -> f64 {
    if !(a > 0.0 && b > 0.0) || x.is_nan() || y.is_nan() {
        return f64::NAN;
    }
    if x <= 0.0 {
        return 0.0;
    }
    if y <= 0.0 {
        return 1.0;
    }
    let (big, small) = if a >= b { (a, b) } else { (b, a) };
    let ln_x = if x > 0.5 { (-y).ln_1p() } else { x.ln() };
    let ln_y = if y > 0.5 { (-x).ln_1p() } else { y.ln() };
    let front = (ln_gamma_ratio(big, small) - ln_gamma(small) + a * ln_x + b * ln_y).exp();
    if x < (a + 1.0) / (a + b + 2.0) {
        front * beta_fraction(a, b, x) / a
    } else {
        1.0 - front * beta_fraction(b, a, y) / b
    }
}

/// Complementary error function `erfc(x) = Q(1/2, x²)` for `x >= 0`, keeping
/// relative precision far into the upper tail.
fn erfc(x: f64) -> f64 {
    if x >= 0.0 {
        gamma_q(0.5, x * x)
    } else {
        1.0 + gamma_p(0.5, x * x)
    }
}

/// Standard normal density.
pub(crate) fn norm_pdf(z: f64) -> f64 {
    (-0.5 * z * z - HALF_LN_2PI).exp()
}

/// Standard normal CDF `Φ(z)`, accurate in relative terms in the lower tail.
pub(crate) fn norm_cdf(z: f64) -> f64 {
    0.5 * erfc(-z * std::f64::consts::FRAC_1_SQRT_2)
}

/// `ln Φ(z)`, keeping its relative precision where `Φ(z)` underflows: in
/// the lower tail, where `Φ(z) = Q(1/2, z²/2)/2` takes the continued
/// fraction (`z²/2 >= 3/2`), as the log prefactor plus the log of the
/// fraction; above zero as `ln(1 - Φ(-z))`.
pub(crate) fn ln_norm_cdf(z: f64) -> f64 {
    let s = -z * std::f64::consts::FRAC_1_SQRT_2;
    let x = s * s;
    if s > 0.0 && x >= 1.5 {
        if x == f64::INFINITY {
            return f64::NEG_INFINITY;
        }
        ln_gamma_prefactor(0.5, x) + gamma_q_fraction(0.5, x).ln() - std::f64::consts::LN_2
    } else if z > 0.0 {
        (-norm_cdf(-z)).ln_1p()
    } else {
        norm_cdf(z).ln()
    }
}

/// Standard normal quantile `Φ⁻¹(p)`: Acklam's rational approximation
/// (relative error below `1.2e-9`) refined by one Halley step on `Φ`.
/// `-∞` at `p = 0`, `+∞` at `p = 1`, `NaN` outside `[0, 1]`.
#[allow(
    clippy::excessive_precision,
    clippy::unreadable_literal,
    reason = "published coefficients"
)]
pub(crate) fn norm_ppf(p: f64) -> f64 {
    const A: [f64; 6] = [
        -3.969683028665376e+01,
        2.209460984245205e+02,
        -2.759285104469687e+02,
        1.383577518672690e+02,
        -3.066479806614716e+01,
        2.506628277459239e+00,
    ];
    const B: [f64; 5] = [
        -5.447609879822406e+01,
        1.615858368580409e+02,
        -1.556989798598866e+02,
        6.680131188771972e+01,
        -1.328068155288572e+01,
    ];
    const C: [f64; 6] = [
        -7.784894002430293e-03,
        -3.223964580411365e-01,
        -2.400758277161838e+00,
        -2.549732539343734e+00,
        4.374664141464968e+00,
        2.938163982698783e+00,
    ];
    const D: [f64; 4] = [
        7.784695709041462e-03,
        3.224671290700398e-01,
        2.445134137142996e+00,
        3.754408661907416e+00,
    ];
    const P_LOW: f64 = 0.02425;
    if p.is_nan() || !(0.0..=1.0).contains(&p) {
        return f64::NAN;
    }
    if p == 0.0 {
        return f64::NEG_INFINITY;
    }
    if p == 1.0 {
        return f64::INFINITY;
    }
    let tail = |q: f64| {
        let q = (-2.0 * q.ln()).sqrt();
        (((((C[0] * q + C[1]) * q + C[2]) * q + C[3]) * q + C[4]) * q + C[5])
            / ((((D[0] * q + D[1]) * q + D[2]) * q + D[3]) * q + 1.0)
    };
    let x = if p < P_LOW {
        tail(p)
    } else if p <= 1.0 - P_LOW {
        let q = p - 0.5;
        let r = q * q;
        (((((A[0] * r + A[1]) * r + A[2]) * r + A[3]) * r + A[4]) * r + A[5]) * q
            / (((((B[0] * r + B[1]) * r + B[2]) * r + B[3]) * r + B[4]) * r + 1.0)
    } else {
        -tail(1.0 - p)
    };
    // One Halley step on `e = Φ(x) - p`, evaluated in the upper half as
    // `(1 - p) - Φ(-x)`, which keeps its precision there.
    let e = if p > 0.5 {
        (1.0 - p) - norm_cdf(-x)
    } else {
        norm_cdf(x) - p
    };
    let u = e / norm_pdf(x);
    x - u / (1.0 + 0.5 * x * u)
}

// `erf` below is ported from glibc 2.41's sysdeps/ieee754/dbl-64/s_erf.c,
// whose notice follows verbatim:
//
// /* @(#)s_erf.c 5.1 93/09/24 */
// /*
//  * ====================================================
//  * Copyright (C) 1993 by Sun Microsystems, Inc. All rights reserved.
//  *
//  * Developed at SunPro, a Sun Microsystems, Inc. business.
//  * Permission to use, copy, modify, and distribute this
//  * software is freely granted, provided that this notice
//  * is preserved.
//  * ====================================================
//  */
// /* Modified by Naohiko Shimizu/Tokai University, Japan 1997/08/25,
//    for performance improvement on pipelined processors.
// */
/// The error function, ported from glibc's `s_erf.c` (Sun fdlibm with
/// glibc's polynomial evaluation order), the `erf` XGBoost's normal CDF
/// calls on Linux. Each `a + b * c` is a fused multiply-add, as GCC
/// contracts it: bit-identical to glibc 2.41 on aarch64, within 1 ulp of
/// the unfused evaluation elsewhere.
#[allow(
    clippy::excessive_precision,
    reason = "fdlibm's published coefficients"
)]
pub(crate) fn erf_glibc(x: f64) -> f64 {
    const ERX: f64 = 8.450_629_115_104_675_292_97e-01;
    const EFX: f64 = 1.283_791_670_955_125_852_83e-01;
    const PP0: f64 = 1.283_791_670_955_125_585_61e-01;
    const PP1: f64 = -3.250_421_072_470_014_993_70e-01;
    const PP2: f64 = -2.848_174_957_559_851_047_66e-02;
    const PP3: f64 = -5.770_270_296_489_441_591_57e-03;
    const PP4: f64 = -2.376_301_665_665_016_260_84e-05;
    const QQ1: f64 = 3.979_172_239_591_553_528_19e-01;
    const QQ2: f64 = 6.502_224_998_876_729_444_85e-02;
    const QQ3: f64 = 5.081_306_281_875_765_627_76e-03;
    const QQ4: f64 = 1.324_947_380_043_216_445_26e-04;
    const QQ5: f64 = -3.960_228_278_775_368_123_20e-06;
    const PA0: f64 = -2.362_118_560_752_659_440_77e-03;
    const PA1: f64 = 4.148_561_186_837_483_316_66e-01;
    const PA2: f64 = -3.722_078_760_357_013_238_47e-01;
    const PA3: f64 = 3.183_466_199_011_617_536_74e-01;
    const PA4: f64 = -1.108_946_942_823_966_774_76e-01;
    const PA5: f64 = 3.547_830_432_561_823_593_71e-02;
    const PA6: f64 = -2.166_375_594_868_790_843_00e-03;
    const QA1: f64 = 1.064_208_804_008_442_282_86e-01;
    const QA2: f64 = 5.403_979_177_021_710_489_37e-01;
    const QA3: f64 = 7.182_865_441_419_626_628_68e-02;
    const QA4: f64 = 1.261_712_198_087_616_421_12e-01;
    const QA5: f64 = 1.363_708_391_202_905_073_62e-02;
    const QA6: f64 = 1.198_449_984_679_910_741_70e-02;
    const RA0: f64 = -9.864_944_034_847_148_227_05e-03;
    const RA1: f64 = -6.938_585_727_071_817_643_72e-01;
    const RA2: f64 = -1.055_862_622_532_329_098_14e+01;
    const RA3: f64 = -6.237_533_245_032_600_603_96e+01;
    const RA4: f64 = -1.623_966_694_625_734_703_55e+02;
    const RA5: f64 = -1.846_050_929_067_110_359_94e+02;
    const RA6: f64 = -8.128_743_550_630_659_342_46e+01;
    const RA7: f64 = -9.814_329_344_169_145_485_92e+00;
    const SA1: f64 = 1.965_127_166_743_925_712_92e+01;
    const SA2: f64 = 1.376_577_541_435_190_426_00e+02;
    const SA3: f64 = 4.345_658_774_752_292_288_21e+02;
    const SA4: f64 = 6.453_872_717_332_678_803_36e+02;
    const SA5: f64 = 4.290_081_400_275_678_333_86e+02;
    const SA6: f64 = 1.086_350_055_417_794_351_34e+02;
    const SA7: f64 = 6.570_249_770_319_281_701_35e+00;
    const SA8: f64 = -6.042_441_521_485_809_874_38e-02;
    const RB0: f64 = -9.864_942_924_700_099_285_97e-03;
    const RB1: f64 = -7.992_832_376_805_230_065_74e-01;
    const RB2: f64 = -1.775_795_491_775_475_198_89e+01;
    const RB3: f64 = -1.606_363_848_558_219_160_62e+02;
    const RB4: f64 = -6.375_664_433_683_896_277_22e+02;
    const RB5: f64 = -1.025_095_131_611_077_249_54e+03;
    const RB6: f64 = -4.835_191_916_086_513_970_19e+02;
    const SB1: f64 = 3.033_806_074_348_245_829_24e+01;
    const SB2: f64 = 3.257_925_129_965_739_188_26e+02;
    const SB3: f64 = 1.536_729_586_084_436_959_94e+03;
    const SB4: f64 = 3.199_858_219_508_595_539_08e+03;
    const SB5: f64 = 2.553_050_406_433_164_425_83e+03;
    const SB6: f64 = 4.745_285_412_069_553_672_15e+02;
    const SB7: f64 = -2.244_095_244_658_581_833_62e+01;
    const TINY: f64 = 1e-300;

    let hx = (x.to_bits() >> 32) as u32;
    let negative = hx >> 31 != 0;
    let ix = hx & 0x7fff_ffff;
    if ix >= 0x7ff0_0000 {
        // erf(nan) = nan, erf(+-inf) = +-1.
        return if negative { -1.0 } else { 1.0 } + 1.0 / x;
    }
    if ix < 0x3feb_0000 {
        // |x| < 0.84375
        if ix < 0x3e30_0000 {
            // |x| < 2^-28
            if ix < 0x0080_0000 {
                return 0.0625 * (16.0 * x + (16.0 * EFX) * x);
            }
            return EFX.mul_add(x, x);
        }
        let z = x * x;
        let r1 = z.mul_add(PP1, PP0);
        let z2 = z * z;
        let r2 = z.mul_add(PP3, PP2);
        let z4 = z2 * z2;
        let s1 = z.mul_add(QQ1, 1.0);
        let s2 = z.mul_add(QQ3, QQ2);
        let s3 = z.mul_add(QQ5, QQ4);
        let r = z4.mul_add(PP4, z2.mul_add(r2, r1));
        let s = z4.mul_add(s3, z2.mul_add(s2, s1));
        return x.mul_add(r / s, x);
    }
    if ix < 0x3ff4_0000 {
        // 0.84375 <= |x| < 1.25
        let s = x.abs() - 1.0;
        let p1 = s.mul_add(PA1, PA0);
        let s2 = s * s;
        let q1 = s.mul_add(QA1, 1.0);
        let s4 = s2 * s2;
        let p2 = s.mul_add(PA3, PA2);
        let s6 = s4 * s2;
        let q2 = s.mul_add(QA3, QA2);
        let p3 = s.mul_add(PA5, PA4);
        let q3 = s.mul_add(QA5, QA4);
        let p = s6.mul_add(PA6, s4.mul_add(p3, s2.mul_add(p2, p1)));
        let q = s6.mul_add(QA6, s4.mul_add(q3, s2.mul_add(q2, q1)));
        return if negative { -ERX - p / q } else { ERX + p / q };
    }
    if ix >= 0x4018_0000 {
        // |x| >= 6
        return if negative { TINY - 1.0 } else { 1.0 - TINY };
    }
    let ax = x.abs();
    let s = 1.0 / (ax * ax);
    let (r, big_s) = if ix < 0x4006_db6e {
        // |x| < 1/0.35
        let r1 = s.mul_add(RA1, RA0);
        let s2 = s * s;
        let t1 = s.mul_add(SA1, 1.0);
        let s4 = s2 * s2;
        let r2 = s.mul_add(RA3, RA2);
        let s6 = s4 * s2;
        let t2 = s.mul_add(SA3, SA2);
        let s8 = s4 * s4;
        let r3 = s.mul_add(RA5, RA4);
        let t3 = s.mul_add(SA5, SA4);
        let r4 = s.mul_add(RA7, RA6);
        let t4 = s.mul_add(SA7, SA6);
        (
            s6.mul_add(r4, s4.mul_add(r3, s2.mul_add(r2, r1))),
            s8.mul_add(SA8, s6.mul_add(t4, s4.mul_add(t3, s2.mul_add(t2, t1)))),
        )
    } else {
        // |x| >= 1/0.35
        let r1 = s.mul_add(RB1, RB0);
        let s2 = s * s;
        let t1 = s.mul_add(SB1, 1.0);
        let s4 = s2 * s2;
        let r2 = s.mul_add(RB3, RB2);
        let s6 = s4 * s2;
        let t2 = s.mul_add(SB3, SB2);
        let r3 = s.mul_add(RB5, RB4);
        let t3 = s.mul_add(SB5, SB4);
        let t4 = s.mul_add(SB7, SB6);
        (
            s6.mul_add(RB6, s4.mul_add(r3, s2.mul_add(r2, r1))),
            s6.mul_add(t4, s4.mul_add(t3, s2.mul_add(t2, t1))),
        )
    };
    let z = f64::from_bits(ax.to_bits() & 0xffff_ffff_0000_0000);
    let r = (-z).mul_add(z, -0.5625).exp() * (z - ax).mul_add(z + ax, r / big_s).exp();
    if negative { r / ax - 1.0 } else { 1.0 - r / ax }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn close(a: f64, b: f64, rel: f64) -> bool {
        (a - b).abs() <= rel * b.abs().max(1e-300)
    }

    #[test]
    fn ln_gamma_matches_factorials_and_half_integers() {
        let mut fact = 1.0f64;
        for n in 1..30 {
            // Γ(n + 1) = n!
            fact *= f64::from(n);
            assert!(close(ln_gamma(f64::from(n) + 1.0), fact.ln(), 1e-14), "{n}");
        }
        // Γ(1/2) = √π, Γ(3/2) = √π / 2, Γ(10.5) = 1133278.3889487855.
        assert!(close(ln_gamma(0.5), PI.sqrt().ln(), 1e-14));
        assert!(close(ln_gamma(1.5), (PI.sqrt() / 2.0).ln(), 1e-13));
        assert!(close(
            ln_gamma(10.5),
            1_133_278.388_948_785_5_f64.ln(),
            1e-14
        ));
        assert!(ln_gamma(1.0).abs() < 1e-15 && ln_gamma(2.0).abs() < 1e-15);
        assert!(close(ln_gamma(1e-3), 6.907_178_885_383_853, 1e-13));
    }

    #[test]
    fn digamma_and_trigamma_match_reference_values() {
        // ψ(1) = -γ, ψ(1/2) = -γ - 2 ln 2, ψ'(1) = π²/6, ψ'(1/2) = π²/2.
        let euler = std::f64::consts::EULER_GAMMA;
        assert!(close(digamma(1.0), -euler, 1e-14));
        assert!(close(digamma(0.5), -euler - 2.0 * 2f64.ln(), 1e-14));
        assert!(close(trigamma(1.0), PI * PI / 6.0, 1e-14));
        assert!(close(trigamma(0.5), PI * PI / 2.0, 1e-14));
        // Both sides of the switch to the asymptotic series agree with the
        // recurrences ψ(x+1) = ψ(x) + 1/x, ψ'(x+1) = ψ'(x) - 1/x².
        for x in [9.3, 9.9, 9.99, 25.0] {
            assert!(close(digamma(x + 1.0), digamma(x) + 1.0 / x, 1e-14), "{x}");
            assert!(
                close(trigamma(x + 1.0), trigamma(x) - 1.0 / (x * x), 1e-13),
                "{x}"
            );
        }
        // The cancellation-free forms at large arguments.
        let x = 1e12;
        assert!(close(
            digamma_minus_log(x),
            -0.5 / x - 1.0 / (12.0 * x * x),
            1e-12
        ));
        assert!(close(trigamma_minus_inv(x), 0.5 / (x * x), 1e-11));
        assert!(close(
            digamma_minus_log(3.0),
            digamma(3.0) - 3f64.ln(),
            1e-15
        ));
    }

    /// The half-shift digamma and trigamma differences across the switch
    /// to their series, near zero, and where the plain differences cancel
    /// completely (mpmath, 80 digits). `E(1/2) = 2 - π`.
    #[test]
    fn half_shift_gaps_match_reference_values() {
        for (nu, e, r) in [
            (1e-10, -9_999_999_998.613_707, 9.999_999_998_5e19),
            (0.5, 2.0 - PI, 2.108_306_821_153_320_7),
            (3.0, -0.052_961_027_786_557_285, 0.009_967_033_424_113_219),
            (19.5, -0.001_313_204_360_096_675_2, 9.371_229_382_003_072e-6),
            (20.5, -0.001_188_359_117_076_558, 7.710_012_740_041_578e-6),
            (1e6, -4.999_999_999_997_5e-13, 1.499_997_000_003_5e-24),
        ] {
            assert!(close(half_digamma_gap(nu), e, 1e-14), "E({nu})");
            assert!(close(half_trigamma_gap(nu), r, 1e-14), "R({nu})");
        }
        for (nu, m) in [
            (0.6, -2.276_851_193_116_833),
            (0.995, -0.699_368_721_021_364_6),
            (1.0, -std::f64::consts::LN_2),
            (1.003, -0.689_464_915_904_384_5),
            (2.0, -0.241_564_475_270_490_44),
            (7.0, -0.054_317_214_211_996_45),
        ] {
            let got = half_ln_gamma_slope(nu);
            assert!(close(got, m, 1e-13), "M({nu}) = {got}");
        }
        // ln(1 + q) - q/(1 + q) ≈ q²/2 - 2q³/3 near zero.
        let q = 1e-9;
        assert!(close(
            ln1p_minus_ratio(q),
            0.5 * q * q - 2.0 * q * q * q / 3.0,
            1e-12
        ));
        assert!(close(ln1p_minus_ratio(3.0), 4f64.ln() - 0.75, 1e-15));
    }

    #[test]
    fn incomplete_gamma_matches_closed_forms() {
        // P(1, x) = 1 - e^-x; P(1/2, x²) = erf(x); Q(n, x) = e^-x Σ_{k<n} x^k/k!.
        for x in [1e-3, 0.3, 1.0, 2.5, 10.0, 40.0] {
            assert!(close(gamma_p(1.0, x), -(-x).exp_m1(), 1e-14), "{x}");
            assert!(close(gamma_q(1.0, x), (-x).exp(), 1e-13), "{x}");
            let mut term = 1.0;
            let mut sum = 1.0;
            for k in 1..4 {
                term *= x / f64::from(k);
                sum += term;
            }
            assert!(close(gamma_q(4.0, x), (-x).exp() * sum, 1e-13), "{x}");
        }
        assert!(close(gamma_p(0.5, 1.0), 0.842_700_792_949_714_9, 1e-14));
        assert_eq!(gamma_p(2.0, 0.0), 0.0);
        assert_eq!(gamma_q(2.0, f64::INFINITY), 0.0);
    }

    /// Shapes up to the log-link bound `e^30`: the series must converge
    /// within its iteration cap (not stop short at `P(a, a) ≈ 0.118`), and
    /// the prefactor must keep its precision despite the cancellation in
    /// `a ln x - ln Γ(a)`. References by mpmath (quadrature of the density
    /// at 40 digits for `a = e^30`, `gammainc` otherwise).
    #[test]
    fn incomplete_gamma_converges_for_huge_shapes() {
        let a = 30f64.exp();
        assert!(close(gamma_p(a, a), 0.500_000_040_679_123_1, 1e-12));
        assert!(close(gamma_q(a, a), 0.499_999_959_320_876_9, 1e-12));
        // 5 standard deviations below, 7 above (x rounded as here).
        let (lo, hi) = (a - 5.0 * a.sqrt(), a + 7.0 * a.sqrt());
        assert!(close(gamma_p(a, lo), 2.866_479_331_517_756_6e-7, 1e-8));
        assert!(close(gamma_q(a, hi), 1.279_857_253_582_386_7e-12, 1e-8));
        // The Poisson CDF at a large rate: P(Y <= 1e12 | λ = 1e12).
        assert!(close(
            gamma_q(1e12 + 1.0, 1e12),
            0.500_000_265_961_520_3,
            1e-12
        ));
        // Around the switch to the expansion, into the far tails.
        assert!(close(gamma_p(1e4, 9e3), 2.073_299_202_433_928e-25, 1e-11));
        assert!(close(
            gamma_q(1e4, 1.2e4),
            3.327_202_492_345_161_5e-79,
            1e-11
        ));
        assert!(close(gamma_p(2e4, 19_900.0), 0.240_115_607_185_431, 1e-12));
        assert!(close(
            gamma_q(5e4, 51_000.0),
            4.411_939_255_120_306e-6,
            1e-11
        ));
        assert_eq!(gamma_p(1e5, 5e4), 0.0);
        assert_eq!(gamma_q(1e5, 5e4), 1.0);
    }

    #[test]
    fn log_gamma_ratio_and_log_gap_keep_their_precision() {
        // Γ(x + 1)/Γ(x) = x, Γ(x + 3)/Γ(x) = x(x + 1)(x + 2), also where
        // ln Γ(x) ≈ 3e14 would swamp a subtraction.
        for x in [12.5, 1e6, 1e13] {
            assert!(close(ln_gamma_ratio(x, 1.0), x.ln(), 1e-14), "{x}");
            let rising = (x * (x + 1.0) * (x + 2.0)).ln();
            assert!(close(ln_gamma_ratio(x, 3.0), rising, 1e-14), "{x}");
        }
        assert_eq!(ln_gamma_ratio(1e13, 0.0), 0.0);
        // t - 1 - ln t: near 1 (≈ (t - 1)²/2) and far below, where t - 1
        // rounds to -1 (mpmath references).
        let t = 1.0 + 2f64.powi(-26);
        assert!(close(log_gap(t), 1.110_223_013_596_081_7e-16, 1e-14));
        assert!(close(log_gap(1e-20), 45.051_701_859_880_914, 1e-15));
        assert!(close(log_gap(1e20), 1e20, 1e-15));
    }

    #[test]
    fn incomplete_beta_matches_closed_forms() {
        // I_x(a, 1) = x^a; I_x(1, b) = 1 - (1 - x)^b; I_x(2, 2) = 3x² - 2x³.
        for x in [1e-4, 0.1, 0.5, 0.9, 0.999] {
            let y = 1.0 - x;
            assert!(close(beta_inc(2.5, 1.0, x, y), x.powf(2.5), 1e-13), "{x}");
            assert!(
                close(beta_inc(1.0, 3.5, x, y), 1.0 - y.powf(3.5), 1e-13),
                "{x}"
            );
            assert!(
                close(
                    beta_inc(2.0, 2.0, x, y),
                    3.0 * x * x - 2.0 * x * x * x,
                    1e-13
                ),
                "{x}"
            );
        }
    }

    #[test]
    fn normal_cdf_and_quantile_round_trip() {
        assert!(close(norm_cdf(0.0), 0.5, 1e-15));
        assert!(close(norm_cdf(1.959_963_984_540_054), 0.975, 1e-14));
        // Φ(-10) = 7.619853024160527e-24: relative precision in the tail.
        assert!(close(norm_cdf(-10.0), 7.619_853_024_160_527e-24, 1e-12));
        for p in [1e-300, 1e-12, 1e-4, 0.02, 0.3, 0.5, 0.77, 0.975, 1.0 - 1e-9] {
            let z = norm_ppf(p);
            let back = if p > 0.5 {
                1.0 - norm_cdf(-z)
            } else {
                norm_cdf(z)
            };
            assert!(close(back, p, 1e-12), "{p}: {z} -> {back}");
        }
        assert_eq!(norm_ppf(0.0), f64::NEG_INFINITY);
        assert_eq!(norm_ppf(1.0), f64::INFINITY);
        assert!(norm_ppf(1.5).is_nan());
    }

    /// `ln Φ(z)` from far below the smallest double (`Φ(-1000) ≈ e^-500008`)
    /// to near one (mpmath `log(ncdf(z))`, 60 digits).
    #[test]
    fn log_normal_cdf_keeps_its_precision_in_both_tails() {
        for (z, reference) in [
            (-1000.0, -500_007.826_694_812_16),
            (-300.0, -45_006.622_732_118_66),
            (-38.890_872_965_260_115, -760.830_358_195_908_2),
            (-10.0, -53.231_285_150_512_47),
            (-5.0, -15.064_998_393_988_725),
            (-1.7, -3.110_796_097_552_481_3),
            (-1.0, -1.841_021_645_009_263_6),
            (0.0, -std::f64::consts::LN_2),
            (0.5, -0.368_946_415_288_656_4),
            (3.0, -0.001_350_809_964_748_193_8),
            (10.0, -7.619_853_024_160_525e-24),
        ] {
            let got = ln_norm_cdf(z);
            assert!(close(got, reference, 1e-12), "{z}: {got} vs {reference}");
        }
        assert_eq!(ln_norm_cdf(f64::NEG_INFINITY), f64::NEG_INFINITY);
        assert_eq!(ln_norm_cdf(f64::INFINITY), 0.0);
    }

    #[test]
    fn erf_glibc_matches_reference_values() {
        // Values of erf from the defining integral (Abramowitz & Stegun 7.1),
        // one per branch of the rational approximation.
        for (x, want) in [
            (1e-10, 1.128_379_167_095_512_6e-10),
            (0.5, 0.520_499_877_813_046_5),
            (1.0, 0.842_700_792_949_714_9),
            (2.0, 0.995_322_265_018_952_7),
            (3.5, 0.999_999_256_901_627_7),
            (7.0, 1.0),
        ] {
            approx::assert_relative_eq!(erf_glibc(x), want, max_relative = 2e-16);
            approx::assert_relative_eq!(erf_glibc(-x), -want, max_relative = 2e-16);
        }
        assert_eq!(erf_glibc(f64::INFINITY), 1.0);
        assert!(erf_glibc(f64::NAN).is_nan());
    }
}
