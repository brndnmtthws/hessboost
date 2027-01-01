//! Blocked histograms over a sample of the features of a wide matrix.

use super::walk::selected_slices;
use crate::data::ghist::{ColumnSet, GHistIndex, missing_bit};
use crate::objective::GradPair;
use crate::tree::gain::GradStats;
use rayon::prelude::*;

/// A column gather reads a bin and possibly a bitmap bit per selected
/// feature, even when the entry is missing. Prefer the row sweep for narrow
/// matrices, samples close to the number of stored entries, and nodes
/// scattered so thinly that much of each column cache line goes unused.
pub(super) fn applies(ghist: &GHistIndex, rows: &[u32], features: &[u32]) -> bool {
    ghist.n_cols() >= 16
        && rows.len() >= ghist.n_rows().div_ceil(32)
        && features.len().saturating_mul(3).div_ceil(2)
            <= ghist.row_ptr()[ghist.n_rows()] / ghist.n_rows()
}

/// One worker owns each selected feature for the whole build. Finish a
/// partial for each fixed block before adding it to the running total, just
/// as `accumulate_blocks` does when it builds all features together.
pub(super) fn build(
    ghist: &GHistIndex,
    set: ColumnSet<'_, u8>,
    rows: &[u32],
    gpair: &[GradPair],
    out: &mut [GradStats],
    features: &[u32],
    grain: usize,
) {
    let mut selected = selected_slices(ghist, out, features);
    // Share each gradient across up to four columns, with smaller groups
    // when necessary to keep the workers busy.
    let width = (selected.len() / rayon::current_num_threads()).clamp(1, 4);
    selected
        .par_chunks_mut(width)
        .for_each(|group| match group {
            [a, b, c, d] => sweep(set, rows, gpair, grain, [a, b, c, d]),
            [a, b, c] => sweep(set, rows, gpair, grain, [a, b, c]),
            [a, b] => sweep(set, rows, gpair, grain, [a, b]),
            [a] => sweep(set, rows, gpair, grain, [a]),
            _ => unreachable!("groups of one to four features"),
        });
}

/// Up to four features share the gather and widening of each gradient. With a
/// missing bitmap, shift every present bin up one: `Column` stores zero
/// for missing entries, so they all land in the unused first bucket.
fn sweep<const K: usize>(
    set: ColumnSet<'_, u8>,
    rows: &[u32],
    gpair: &[GradPair],
    grain: usize,
    mut group: [&mut (usize, &mut [GradStats]); K],
) {
    let columns = group.each_ref().map(|(f, _)| set.column(*f));
    let offset = usize::from(columns[0].missing.is_some());
    let mut partial = [[GradStats::default(); 257]; K];
    for (i, block) in rows.chunks(grain).enumerate() {
        if i != 0 {
            for j in 0..K {
                partial[j][..offset + group[j].1.len()].fill(GradStats::default());
            }
        }
        if columns[0].missing.is_some() {
            let missing = columns.map(|c| c.missing.unwrap_or_default());
            for &r in block {
                let r = r as usize;
                let value = GradStats::from_pair(gpair[r]);
                for j in 0..K {
                    let bin =
                        usize::from(columns[j].bins[r]) + usize::from(!missing_bit(missing[j], r));
                    partial[j][bin].add(value);
                }
            }
        } else {
            for &r in block {
                let r = r as usize;
                let value = GradStats::from_pair(gpair[r]);
                for j in 0..K {
                    partial[j][usize::from(columns[j].bins[r])].add(value);
                }
            }
        }
        for ((_, slice), bins) in group.iter_mut().zip(&partial) {
            let bins = &bins[offset..];
            if i == 0 {
                slice.copy_from_slice(&bins[..slice.len()]);
            } else {
                for (total, &value) in slice.iter_mut().zip(bins) {
                    total.add(value);
                }
            }
        }
    }
}
