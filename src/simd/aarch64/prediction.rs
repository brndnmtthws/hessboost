//! Batch prediction over dense rows and routing by bins during training.

use crate::simd::ByteSplit;
use crate::tree::compact::{FEATURE_LANES, LANES};
use std::arch::aarch64::{
    float32x4_t, uint32x4_t, vandq_u32, vceqq_f32, vcgtzq_f32, vcltzq_f32, vdupq_n_u32, veorq_u32,
    vld1q_f32, vorrq_u32, vreinterpretq_u32_f32, vst1q_u32, vzip1q_f32, vzip2q_f32,
};
use std::arch::aarch64::{
    vbslq_u8, vceqq_u8, vcltq_u8, vcombine_u8, vdup_n_u8, vdupq_n_u8, vld1_u8, vld1q_u8, vorrq_u8,
    vst1q_u8, vtstq_u8,
};

/// `compact::key(v)` and `compact::key(-v)` together. Both signs of zero
/// take the positive key, and both keys of a NaN are zero.
#[target_feature(enable = "neon")]
fn pair(v: float32x4_t) -> (uint32x4_t, uint32x4_t) {
    let positive = vorrq_u32(vreinterpretq_u32_f32(v), vdupq_n_u32(1 << 31));
    let valid = vceqq_f32(v, v);
    (
        vandq_u32(valid, veorq_u32(vcltzq_f32(v), positive)),
        vandq_u32(valid, veorq_u32(vcgtzq_f32(v), positive)),
    )
}

/// A 4×4 transpose lets us load and store contiguous vectors in both
/// layouts, with no intermediate key buffer.
#[target_feature(enable = "neon")]
pub(in crate::simd) fn stage_lanes<'a>(
    row: impl Fn(usize) -> &'a [f32],
    n_cols: usize,
    lanes: &mut [u32],
) {
    const _: () = assert!(LANES == 16 && FEATURE_LANES == 32);
    assert!(n_cols >= 4);
    let groups = lanes
        .as_chunks_mut::<FEATURE_LANES>()
        .0
        .chunks_exact_mut(n_cols);
    for (g, dst) in groups.enumerate() {
        for j in (0..LANES).step_by(4) {
            let src = [0, 1, 2, 3].map(|i| &row(g * LANES + j + i)[..n_cols]);
            // For a short last tile redo up to three features, keeping
            // all four loads inside their rows even at the right edge.
            for f in (0..n_cols).step_by(4) {
                let f = f.min(n_cols - 4);
                // SAFETY: four consecutive rows starting at j, four
                // consecutive features starting at f, within the group.
                let [a, b, c, d] = src.map(|r| unsafe { vld1q_f32(r.as_ptr().add(f)) });
                let ac0 = vzip1q_f32(a, c);
                let ac1 = vzip2q_f32(a, c);
                let bd0 = vzip1q_f32(b, d);
                let bd1 = vzip2q_f32(b, d);
                let transposed = [
                    vzip1q_f32(ac0, bd0),
                    vzip2q_f32(ac0, bd0),
                    vzip1q_f32(ac1, bd1),
                    vzip2q_f32(ac1, bd1),
                ];
                for (keys, values) in dst[f..f + 4].iter_mut().zip(transposed) {
                    let (pos, neg) = pair(values);
                    // SAFETY: j..j+4 is within each half of this feature.
                    unsafe {
                        vst1q_u32(keys.as_mut_ptr().add(j), pos);
                        vst1q_u32(keys.as_mut_ptr().add(LANES + j), neg);
                    }
                }
            }
        }
    }
}

/// Advance the rows currently at `split.id` to their child. The bitmap is
/// expanded 16 bits at a time, one mask byte for each lane.
#[target_feature(enable = "neon")]
pub(in crate::simd) fn route_bytes(
    split: ByteSplit,
    bins: &[u8],
    missing: Option<&[u64]>,
    ids: &mut [u8],
) {
    let id = vdupq_n_u8(split.id);
    let left = vdupq_n_u8(split.left);
    let right = vdupq_n_u8(split.right);
    let limit = vdupq_n_u8(split.limit as u8);
    // A cut after bin 255 sends every present value left.
    let all_left = vdupq_n_u8(if split.limit > 255 { 255 } else { 0 });
    let default_left = vdupq_n_u8(if split.default_left { 255 } else { 0 });
    let bits = [1u8, 2, 4, 8, 16, 32, 64, 128];
    // SAFETY: `bits` has eight bytes; each half tests the same bit positions.
    let mask = unsafe { vld1_u8(bits.as_ptr()) };
    let mask = vcombine_u8(mask, mask);
    for (w, (group, values)) in ids
        .as_chunks_mut::<64>()
        .0
        .iter_mut()
        .zip(bins.as_chunks::<64>().0)
        .enumerate()
    {
        let word = missing.map(|m| m[w]);
        for j in 0..4 {
            // SAFETY: each load/store covers 16 bytes in its 64-byte array.
            unsafe {
                let ptr = group.as_mut_ptr().add(j * 16);
                let current = vld1q_u8(ptr);
                let value = vld1q_u8(values.as_ptr().add(j * 16));
                let mut below = vorrq_u8(vcltq_u8(value, limit), all_left);
                if let Some(word) = word {
                    let block = word >> (16 * j);
                    let bytes = vcombine_u8(vdup_n_u8(block as u8), vdup_n_u8((block >> 8) as u8));
                    below = vbslq_u8(vtstq_u8(bytes, mask), default_left, below);
                }
                let child = vbslq_u8(below, left, right);
                vst1q_u8(ptr, vbslq_u8(vceqq_u8(current, id), child, current));
            }
        }
    }
}
