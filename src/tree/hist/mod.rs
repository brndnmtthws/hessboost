//! Gradient-histogram construction backends.
//!
//! The [`HistogramBackend`] trait is the single seam a future GPU implementation
//! plugs into: everything above it (the histogram tree builder) is
//! backend-agnostic. The CPU backend uses `rayon` to split the work by
//! feature or into fixed blocks of rows whose partial histograms it reduces
//! in block order, so every histogram is independent of the thread count,
//! and provides the *subtraction trick* (`sibling = parent − child`) that
//! halves histogram construction cost.

pub(crate) mod quantized;
mod sampled;
mod walk;

use crate::data::ghist::{Columns, GHistIndex};
use crate::objective::GradPair;
use crate::tree::gain::{GradStats, RegParams};
use rayon::prelude::*;
#[cfg(all(target_os = "linux", feature = "cuda"))]
use walk::by_features_scoped;
use walk::{Bucket, RowValue, SweepRows, accumulate, by_features, contiguous_range};

/// A gradient histogram: one [`GradStats`] bucket per global bin.
pub type Histogram = Vec<GradStats>;

/// Construct a fresh zeroed histogram of the given length.
pub fn zeroed(total_bins: usize) -> Histogram {
    vec![GradStats::default(); total_bins]
}

/// Turn `parent` into the sibling histogram `parent − child` in place. Reusing
/// the parent's buffer avoids allocating and writing a third histogram.
pub fn subtract_in_place(parent: &mut [GradStats], child: &[GradStats]) {
    debug_assert_eq!(parent.len(), child.len());
    for (p, c) in parent.iter_mut().zip(child) {
        *p = p.sub(*c);
    }
}

/// Split a flat histogram of `stride` entries per global bin into each
/// feature's disjoint bin range, in feature order: `(first_bin, slice)`.
pub(crate) fn feature_slices<'a, T>(
    ghist: &GHistIndex,
    hist: &'a mut [T],
    stride: usize,
) -> Vec<(usize, &'a mut [T])> {
    let cuts = ghist.cuts();
    let mut slices = Vec::with_capacity(ghist.n_cols());
    let mut rest = hist;
    let mut next = 0;
    for f in 0..ghist.n_cols() {
        let (fs, fe) = cuts.feature_bins(f);
        assert_eq!(
            fs, next,
            "feature bin ranges must be contiguous and ordered"
        );
        let (head, tail) = rest.split_at_mut((fe - fs) * stride);
        slices.push((fs, head));
        rest = tail;
        next = fe;
    }
    assert!(
        rest.is_empty(),
        "feature bin ranges must cover the histogram"
    );
    slices
}

/// Backend that builds and combines gradient histograms.
///
/// Sibling histograms reuse the parent buffer via the free `subtract_in_place`;
/// there is intentionally no `subtract` hook (a three-slice method would only
/// add an allocation).
pub trait HistogramBackend: Send + Sync {
    /// Accumulate the gradients of `rows` into `out` (length = total bins).
    /// `out` is overwritten (not added to).
    fn build(&self, ghist: &GHistIndex, rows: &[u32], gpair: &[GradPair], out: &mut [GradStats]);

    /// Build the bins of the sorted, unique `features` tree pool. Other bins
    /// may be left untouched; callers must never read them. The default
    /// builds every bin, preserving compatibility with other backends.
    fn build_features(
        &self,
        ghist: &GHistIndex,
        rows: &[u32],
        gpair: &[GradPair],
        out: &mut [GradStats],
        _features: &[u32],
    ) {
        self.build(ghist, rows, gpair, out);
    }

    /// Announce the gradient slice the following [`build`](Self::build) calls
    /// of this tree will read. Called once per tree, before any `build`.
    /// Backends that stage the gradients (a GPU) upload them here; the
    /// default does nothing.
    fn prepare(&self, _ghist: &GHistIndex, _gpair: &[GradPair]) {}

    /// The device-resident row engine of a backend that keeps a tree's
    /// rows on its device (a GPU), letting the hist builder partition and
    /// build whole levels there. `None` (the default): the builder keeps
    /// rows on the host and calls [`build`](Self::build) per node.
    fn row_engine(&self) -> Option<&dyn RowEngine> {
        None
    }
}

/// A node's rows as a [`RowEngine`] keeps them: `len` ascending row ids at
/// `offset` of the engine's row buffer; `contiguous` when they are one run
/// of consecutive rows (which, on a column-major index, chooses the CPU's
/// order: [`sum_order`]).
///
/// Only an engine issues segments: [`RowEngine::begin_tree`] the root, and
/// [`RowEngine::partition`] the two children of each segment it consumes.
/// A segment is neither `Copy` nor `Clone`, and [`RowEngine::add_leaf_values`]
/// consumes the leaves', so the segments a caller holds never overlap: no
/// two splits partition one row, and no two leaves add to one margin. Each
/// carries its tree's stamp, so one from a tree the engine has since
/// replaced is refused.
#[derive(Debug, PartialEq, Eq)]
pub struct Segment {
    offset: usize,
    len: usize,
    contiguous: bool,
    tree: u64,
}

#[cfg_attr(
    not(all(target_os = "linux", feature = "cuda")),
    allow(
        dead_code,
        reason = "only the CUDA row engine issues and reads segments"
    )
)]
impl Segment {
    /// A segment of tree `tree`'s rows (row engines only).
    pub(crate) fn issue(offset: usize, len: usize, contiguous: bool, tree: u64) -> Self {
        Self {
            offset,
            len,
            contiguous,
            tree,
        }
    }

    /// The first row's position in the engine's row buffer.
    pub(crate) fn offset(&self) -> usize {
        self.offset
    }

    /// The number of rows.
    pub(crate) fn len(&self) -> usize {
        self.len
    }

    /// Whether the rows are one run of consecutive rows.
    pub(crate) fn contiguous(&self) -> bool {
        self.contiguous
    }

    /// The stamp of the tree the segment belongs to.
    pub(crate) fn tree(&self) -> u64 {
        self.tree
    }
}

/// Where a split sends a row's present bin of the split feature; a missing
/// value follows the split's `default_left`.
#[derive(Debug, Clone, Copy)]
#[cfg_attr(
    not(all(target_os = "linux", feature = "cuda")),
    allow(dead_code, reason = "only the CUDA row engine reads the rule")
)]
pub enum RowRule<'a> {
    /// Feature-local bins below the limit go left.
    Below(u32),
    /// `left[local bin]`: a categorical split's per-bin direction.
    Table(&'a [bool]),
}

/// One node to partition: its rows (consumed) and how its split routes
/// them.
#[derive(Debug)]
#[cfg_attr(
    not(all(target_os = "linux", feature = "cuda")),
    allow(dead_code, reason = "only the CUDA row engine reads the split")
)]
pub struct RowSplit<'a> {
    pub(crate) seg: Segment,
    pub(crate) feature: u32,
    pub(crate) rule: RowRule<'a>,
    pub(crate) default_left: bool,
}

/// A partitioned node: the left child holds the segment's first rows, the
/// right child the rest, both in ascending order, each segment recording
/// whether its rows are a run of consecutive rows.
#[derive(Debug, PartialEq, Eq)]
pub struct Partitioned {
    pub(crate) left: Segment,
    pub(crate) right: Segment,
}

/// Device-resident tree growth ([`HistogramBackend::row_engine`]): a tree's
/// rows live in one device buffer, each node a [`Segment`] of it, and the
/// builder partitions and builds histograms a whole level at a time. Every
/// histogram equals [`CpuBackend::build`]'s of the same rows bit for bit,
/// and partitions are stable, so the tree is the host builder's.
///
/// Every method returns `None` when the device does not run the call (it
/// refused it, an allocation did not fit, or the device failed); the
/// builder then regrows the tree on the host (or, when the device also
/// holds the gradients, the trainer redoes the round on the host).
pub trait RowEngine: Sync {
    /// Start a tree over `rows` (ascending, distinct; refused otherwise),
    /// with the gradients staged ([`HistogramBackend::prepare`], or
    /// [`Self::gradients`]): the root's segment. Segments of earlier trees
    /// are refused from then on.
    fn begin_tree(&self, ghist: &GHistIndex, rows: &[u32]) -> Option<Segment>;

    /// The statistics of `seg`'s rows (`rows`, their host copy), the host
    /// `sum_rows`'s row-order chain bit for bit: summed on the device in
    /// integers when the sum is exact, else on the host from `gpair` (the
    /// host copy of the staged gradients, `None` when only the device has
    /// them).
    fn root_total(
        &self,
        gpair: Option<&[GradPair]>,
        rows: &[u32],
        seg: &Segment,
    ) -> Option<GradStats>;

    /// Partition each split's segment in place (stable), in one batch,
    /// consuming the segments: the children replace them.
    fn partition(&self, ghist: &GHistIndex, splits: Vec<RowSplit<'_>>) -> Option<Vec<Partitioned>>;

    /// The histograms of the nodes, in one batch. `gpair` is the host copy
    /// of the staged gradients, `None` when only the device has them.
    fn histograms(
        &self,
        ghist: &GHistIndex,
        gpair: Option<&[GradPair]>,
        nodes: &[&Segment],
    ) -> Option<Vec<Histogram>>;

    /// The row ids of each segment.
    fn rows(&self, segs: &[&Segment]) -> Option<Vec<Vec<u32>>>;

    /// Start a margin run, invalidating any cached labels and weights.
    fn load_margins(&self, margins: &[f32]) -> Option<()>;

    /// Stage `loss`'s gradients of the device margins for the next tree,
    /// exactly as the host computes them: whether they are all finite (a
    /// tree with non-finite gradients, or rows the device cannot reproduce,
    /// must grow on the host). Labels and weights must stay immutable
    /// until the next [`Self::load_margins`] call.
    fn gradients(&self, loss: DeviceLoss, labels: &[f32], weights: Option<&[f32]>) -> Option<bool>;

    /// Add each leaf's value to the device margins of its rows, consuming
    /// the leaves' segments.
    fn add_leaf_values(&self, leaves: Vec<(Segment, f32)>) -> Option<()>;

    /// Copy the device margins into `out`.
    fn read_margins(&self, out: &mut [f32]) -> Option<()>;

    /// Reserve `slots` device histograms for resident growth (histograms
    /// built, subtracted, and searched where they are): `Some(false)`, with
    /// nothing reserved, when they do not fit.
    fn reserve_hists(&self, ghist: &GHistIndex, slots: usize) -> Option<bool>;

    /// Build each `(segment, slot)` node's histogram into its slot, then
    /// turn each `(parent, built)` pair's parent slot into the sibling
    /// `parent - built` ([`subtract_in_place`]). `gpair` as for
    /// [`Self::histograms`].
    fn build_resident(
        &self,
        ghist: &GHistIndex,
        gpair: Option<&[GradPair]>,
        nodes: &[(&Segment, HistSlot)],
        siblings: &[(HistSlot, HistSlot)],
    ) -> Option<()>;

    /// Search each request's numeric and categorical features on its slot's
    /// histogram, retaining the host's feature-order merge and tie rule.
    /// Only one winning split per node crosses the device boundary. A
    /// non-total categorical comparison or NaN score requests host replay.
    fn scan_resident(
        &self,
        ghist: &GHistIndex,
        reg: &RegParams,
        requests: &[ScanRequest<'_>],
    ) -> Option<Vec<NodeScan>>;

    /// A slot's histogram, read back.
    fn read_hist(&self, slot: HistSlot) -> Option<Histogram>;
}

/// A [`RowEngine`] histogram slot.
pub type HistSlot = u32;

/// One node's split search on the device: its histogram's slot, statistics,
/// `root_gain`, monotone bounds and categorical split threshold, and
/// the features to scan, each with its monotone direction.
#[derive(Debug, Clone, Copy)]
pub struct ScanRequest<'a> {
    pub slot: HistSlot,
    pub total: GradStats,
    pub root_gain: f64,
    pub constrained: bool,
    pub max_cat_to_onehot: u32,
    pub lower: f32,
    pub upper: f32,
    pub features: &'a [(u32, i8)],
}

/// Why a resident search needs the CPU's sequential semantics.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ScanFallback {
    /// A numeric candidate's score is NaN.
    NumericScore,
    /// A categorical weight is non-finite. NaN makes the comparator
    /// non-total; infinite keys conservatively use the same host replay.
    CategoricalOrder,
    /// A categorical candidate's score is NaN.
    CategoricalScore,
}

/// One node's device split search, after its feature-order merge.
#[derive(Debug, Clone, PartialEq)]
pub enum NodeScan {
    /// No candidate improves on the initial zero loss change.
    Empty,
    /// Replay the node on the CPU, preserving non-total comparisons.
    Replay(ScanFallback),
    /// The winning numeric feature and that pass's accumulated statistics.
    Numeric {
        feature: u32,
        loss_chg: f32,
        backward: bool,
        offset: u32,
        acc: GradStats,
    },
    /// The winning categorical feature, already in the tree's orientation
    /// (XGBoost's children swapped), with ascending category values.
    Categorical {
        feature: u32,
        loss_chg: f32,
        default_left: bool,
        left: GradStats,
        right: GradStats,
        categories: Vec<u32>,
    },
}

/// A loss whose gradients a [`RowEngine`] computes from its margins with
/// the host's bits.
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum DeviceLoss {
    /// `reg:squarederror`.
    SquaredError { scale_pos_weight: f32 },
    /// `reg:logistic`, `binary:logistic`, `binary:logitraw`: the host's
    /// vector kernel over `split.rows`, its scalar path (on the host) after.
    Logistic {
        scale_pos_weight: f32,
        min_hess: f32,
        split: crate::simd::VectorSplit,
    },
}

/// Multi-core CPU histogram backend.
///
/// Each bin's `f64` sum is a function of the rows alone, never of the
/// thread count, so the serial and parallel builds agree bit for bit. A node
/// below 8,192 rows, and a dense index's contiguous row range or
/// any subset of a dense index of at most 2^18 rows,
/// add each bin's rows in ascending order: the plain chain XGBoost's
/// single-threaded build forms. Every other node (a sparse index, or a row
/// subset of a larger dense one) sums fixed blocks of about 4,096 rows,
/// each in row order from zero, and adds
/// the block partials to the first block's in block order. Outside the
/// range where `f64` sums are exact (`backend/exact_sum.rs`) that can round
/// differently from the chain, which XGBoost's threaded build does too
/// (its per-thread buffers are reduced in thread order); inside it every
/// grouping gives the chain's sum.
///
/// A tree that samples columns can build just its selected features. For
/// blocked sums on wide matrices with byte-sized local bins, each worker
/// reduces its features' blocks in order, including on matrices with missing
/// entries. This avoids a full histogram per worker and a barrier per wave.
#[derive(Debug, Clone, Copy, Default)]
pub struct CpuBackend;

/// Rows per block of the blocked build, and per task of the quantized one:
/// enough to amortize a partial histogram's zeroing and reduction.
const ROWS_PER_TASK: usize = 4096;
/// Nodes below this many rows are one block (built as a single chain).
const PARALLEL_THRESHOLD: usize = 2 * ROWS_PER_TASK;
/// Bins per task when the partial histograms are summed.
const REDUCE_BINS: usize = 2048;
/// Datasets up to this many rows gather row subsets feature by feature: the
/// gradients (8 bytes a row) then fit a core's 2 MiB L2.
const GATHER_MAX_ROWS: usize = 1 << 18;

/// The order in which [`CpuBackend`] adds each bin's rows ([`sum_order`]).
/// A device backend reproducing the CPU's `f64` sums bit for bit follows it.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum SumOrder {
    /// One chain in ascending row order, from `+0.0`.
    Chain,
    /// `rows.chunks(grain)`, each chained in row order from `+0.0`; the bin
    /// is the first chunk's partial plus every later one in chunk order.
    /// The chunk count is `rows.len().div_ceil(grain)`, which falls below
    /// `rows.len() / ROWS_PER_TASK` past about 16.8M rows: count chunks from
    /// `grain`, never from the row count.
    Blocked {
        /// Rows per chunk (the last one shorter).
        grain: usize,
    },
}

/// The order [`CpuBackend::build`] sums a node of `len` rows in, on an
/// index of `index_rows` rows that is `dense` ([`GHistIndex::is_dense`]:
/// its feature columns are swept by feature); `contiguous`: the node's rows
/// are one ascending range. A node below [`PARALLEL_THRESHOLD`] rows, or
/// one a dense index's columns are swept for by feature (a contiguous
/// range, or any subset of an index of at most [`GATHER_MAX_ROWS`] rows),
/// is one chain; any other node sums `len / ROWS_PER_TASK` equal blocks.
pub(crate) fn sum_order(dense: bool, index_rows: usize, len: usize, contiguous: bool) -> SumOrder {
    if len < PARALLEL_THRESHOLD || dense && (contiguous || index_rows <= GATHER_MAX_ROWS) {
        return SumOrder::Chain;
    }
    let blocks = len / ROWS_PER_TASK;
    SumOrder::Blocked {
        grain: len.div_ceil(blocks),
    }
}

/// The feature columns the unrestricted build sweeps: a dense index's.
fn dense_columns(ghist: &GHistIndex) -> Option<Columns<'_>> {
    ghist.columns().filter(|_| ghist.is_dense())
}

#[cfg(all(target_os = "linux", feature = "cuda"))]
impl CpuBackend {
    /// [`CpuBackend::build`]'s histogram, bit for bit, without entering
    /// Rayon: CUDA's fallback runs under its state lock, which pool work
    /// stealing could re-enter. A chained node of a dense index is swept
    /// by feature on up to `threads` scoped threads (one per
    /// [`PARALLEL_THRESHOLD`] rows); anything else runs on the caller.
    pub(crate) fn build_locked(
        ghist: &GHistIndex,
        rows: &[u32],
        gpair: &[GradPair],
        out: &mut [GradStats],
        threads: usize,
    ) {
        out.fill(GradStats::default());
        let columns = dense_columns(ghist);
        let range = columns
            .as_ref()
            .filter(|_| rows.len() >= PARALLEL_THRESHOLD)
            .and_then(|_| contiguous_range(rows));
        let order = sum_order(
            ghist.is_dense(),
            ghist.n_rows(),
            rows.len(),
            range.is_some(),
        );
        let threads = threads.min(rows.len() / PARALLEL_THRESHOLD);
        match (order, columns) {
            (SumOrder::Chain, Some(columns)) if threads > 1 => {
                let rows = match range {
                    Some(range) => SweepRows::Range(range),
                    None => SweepRows::Subset(rows),
                };
                by_features_scoped(ghist, columns, &rows, gpair, out, threads);
            }
            (SumOrder::Chain, _) => accumulate(ghist, rows, gpair, out),
            (SumOrder::Blocked { grain }, _) => {
                let mut chunks = rows.chunks(grain);
                accumulate(ghist, chunks.next().unwrap_or(&[]), gpair, out);
                let mut partial = zeroed(out.len());
                for chunk in chunks {
                    partial.fill(GradStats::default());
                    accumulate(ghist, chunk, gpair, &mut partial);
                    for (total, value) in out.iter_mut().zip(&partial) {
                        total.add(*value);
                    }
                }
            }
        }
    }
}

impl HistogramBackend for CpuBackend {
    fn build_features(
        &self,
        ghist: &GHistIndex,
        rows: &[u32],
        gpair: &[GradPair],
        out: &mut [GradStats],
        features: &[u32],
    ) {
        let Some(columns) = ghist.columns().filter(|_| features.len() < ghist.n_cols()) else {
            self.build(ghist, rows, gpair, out);
            return;
        };
        let dense = ghist.is_dense();
        let range = if dense { contiguous_range(rows) } else { None };
        let order = sum_order(dense, ghist.n_rows(), rows.len(), range.is_some());
        match (order, columns) {
            (SumOrder::Chain, _) if dense => {
                let rows = range.map_or(SweepRows::Subset(rows), SweepRows::Range);
                walk::by_selected_features(ghist, columns, &rows, gpair, out, features);
            }
            (SumOrder::Blocked { grain }, Columns::U8(set))
                if sampled::applies(ghist, rows, features) =>
            {
                sampled::build(ghist, set, rows, gpair, out, features, grain);
            }
            _ => self.build(ghist, rows, gpair, out),
        }
    }

    fn build(&self, ghist: &GHistIndex, rows: &[u32], gpair: &[GradPair], out: &mut [GradStats]) {
        if rows.len() < PARALLEL_THRESHOLD {
            out.fill(GradStats::default());
            accumulate(ghist, rows, gpair, out);
            return;
        }
        let threads = rayon::current_num_threads();
        let columns = dense_columns(ghist);
        let range = columns.as_ref().and_then(|_| contiguous_range(rows));
        let order = sum_order(
            ghist.is_dense(),
            ghist.n_rows(),
            rows.len(),
            range.is_some(),
        );
        if let SumOrder::Blocked { grain } = order {
            accumulate_blocks(ghist, rows, gpair, out, grain, threads);
            return;
        }
        // The feature sweeps below are chains in row order, as is
        // `accumulate`, which runs them serially.
        let Some(columns) = columns.filter(|_| threads > 1) else {
            out.fill(GradStats::default());
            accumulate(ghist, rows, gpair, out);
            return;
        };

        // A dense index's contiguous row range is split by feature. Any
        // other row subset of a small enough dense index is gathered the
        // same way: every feature group re-reads the gradients, so this
        // pays only while they stay in a core's cache.
        let rows = match range {
            Some(range) => SweepRows::Range(range),
            None => SweepRows::Subset(rows),
        };
        by_features(ghist, columns, &rows, gpair, out, threads);
    }
}

/// The blocked build of [`CpuBackend`] ([`SumOrder::Blocked`]): `rows` (at
/// least [`PARALLEL_THRESHOLD`]) split into `rows.chunks(grain)`, each
/// accumulated from zero into a
/// partial histogram, and `out` = the first partial plus every later one in
/// block order. The blocks depend only on the row count; `threads` only
/// sets how many are built at once (in waves, each reduced into `out`
/// before the next), which bounds the partials held to one per thread.
fn accumulate_blocks(
    ghist: &GHistIndex,
    rows: &[u32],
    gpair: &[GradPair],
    out: &mut [GradStats],
    grain: usize,
    threads: usize,
) {
    let total = out.len();
    let blocks = rows.len().div_ceil(grain);
    let wave = threads.clamp(1, blocks);
    let mut partials: Vec<Histogram> = Vec::with_capacity(wave);
    for (w, wave_rows) in rows.chunks(grain * wave).enumerate() {
        let built = wave_rows.len().div_ceil(grain);
        if w == 0 {
            // Each task allocates (and zeroes) its own partial.
            wave_rows
                .par_chunks(grain)
                .map(|block| {
                    let mut partial = zeroed(total);
                    accumulate(ghist, block, gpair, &mut partial);
                    partial
                })
                .collect_into_vec(&mut partials);
        } else {
            partials
                .par_iter_mut()
                .zip(wave_rows.par_chunks(grain))
                .for_each(|(partial, block)| {
                    partial.fill(GradStats::default());
                    accumulate(ghist, block, gpair, partial);
                });
        }
        // Split by bin range, which keeps each bin's block order while
        // using every worker.
        let (head, rest) = partials[..built].split_at(usize::from(w == 0));
        out.par_chunks_mut(REDUCE_BINS)
            .enumerate()
            .for_each(|(i, out)| {
                let start = i * REDUCE_BINS;
                let end = start + out.len();
                if let [first] = head {
                    out.copy_from_slice(&first[start..end]);
                }
                for partial in rest {
                    for (o, p) in out.iter_mut().zip(&partial[start..end]) {
                        o.add(*p);
                    }
                }
            });
    }
}

impl Bucket for GradStats {
    #[inline(always)]
    fn push(&mut self, value: GradStats) {
        self.add(value);
    }
}

impl RowValue<GradStats> for GradPair {
    #[inline(always)]
    fn value(self) -> GradStats {
        GradStats::from_pair(self)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::data::DMatrix;
    use crate::data::ghist::Bins;
    use crate::data::quantile::HistCuts;

    fn check_selected(
        ghist: &GHistIndex,
        rows: &[u32],
        gpair: &[GradPair],
        features: &[u32],
        restricted: bool,
    ) {
        let pool = |threads| {
            rayon::ThreadPoolBuilder::new()
                .num_threads(threads)
                .build()
                .unwrap()
        };
        let mut expected = zeroed(ghist.total_bins());
        pool(1).install(|| CpuBackend.build(ghist, rows, gpair, &mut expected));
        let sentinel = GradStats::new(123.0, -456.0);
        if restricted {
            for f in 0..ghist.n_cols() {
                if !features.contains(&(f as u32)) {
                    let (start, end) = ghist.cuts().feature_bins(f);
                    expected[start..end].fill(sentinel);
                }
            }
        }
        for threads in [1, 3, 4] {
            let mut got = vec![sentinel; ghist.total_bins()];
            pool(threads).install(|| {
                CpuBackend.build_features(ghist, rows, gpair, &mut got, features);
            });
            for (i, (actual, want)) in got.iter().zip(&expected).enumerate() {
                assert_eq!(
                    (actual.grad.to_bits(), actual.hess.to_bits()),
                    (want.grad.to_bits(), want.hess.to_bits()),
                    "n={} rows={} threads={threads} bin={i}",
                    ghist.n_rows(),
                    rows.len()
                );
            }
        }
    }

    /// Restricted column sweeps keep the full backend's exact bits, including
    /// NaNs, cancellation, subset rows, and the large-index blocked fallback.
    #[test]
    fn selected_features_match_full_histogram_bits() {
        let features = [1, 3];
        for (n, max_bin) in [
            (PARALLEL_THRESHOLD + 19, 32),
            (PARALLEL_THRESHOLD + 19, 512),
            (GATHER_MAX_ROWS + 1, 32),
        ] {
            let data = DMatrix::from_dense(
                &(0..n * 5).map(|i| (i % 1009) as f32).collect::<Vec<_>>(),
                n,
                5,
            )
            .unwrap();
            let ghist = GHistIndex::from_dmatrix(&data, HistCuts::from_dmatrix(&data, max_bin));
            let mut gpair: Vec<_> = (0..n)
                .map(|i| {
                    let scale = 2f32.powi((i % 61) as i32 - 30);
                    GradPair::new(if i % 2 == 0 { scale } else { -scale }, scale)
                })
                .collect();
            gpair[11].grad = f32::from_bits(0x7fc0_1234);
            gpair[17].grad = -0.0;
            let all: Vec<_> = (0..n as u32).collect();
            let subset: Vec<_> = all.iter().copied().filter(|r| r % 3 != 1).collect();
            for rows in [
                all.as_slice(),
                subset.as_slice(),
                &all[..0],
                &all[..127],
                &[3, 1, 3, 2],
            ] {
                let restricted = sum_order(true, n, rows.len(), contiguous_range(rows).is_some())
                    == SumOrder::Chain;
                check_selected(&ghist, rows, &gpair, &features, restricted);
            }
        }
    }

    #[test]
    fn selected_features_support_sparse_and_default_backends() {
        struct DefaultBackend;
        impl HistogramBackend for DefaultBackend {
            fn build(
                &self,
                ghist: &GHistIndex,
                rows: &[u32],
                gpair: &[GradPair],
                out: &mut [GradStats],
            ) {
                CpuBackend.build(ghist, rows, gpair, out);
            }
        }
        let n = PARALLEL_THRESHOLD + 1;
        let ghist = sparse_index(&(0..n).map(|i| (i % 7) as f32).collect::<Vec<_>>());
        let rows: Vec<_> = (0..n as u32).collect();
        let gpair = vec![GradPair::new(1.0, 2.0); n];
        let mut expected = zeroed(ghist.total_bins());
        CpuBackend.build(&ghist, &rows, &gpair, &mut expected);
        for backend in [&CpuBackend as &dyn HistogramBackend, &DefaultBackend] {
            let mut got = zeroed(ghist.total_bins());
            backend.build_features(&ghist, &rows, &gpair, &mut got, &[0]);
            for (a, b) in got.iter().zip(&expected) {
                assert_eq!(
                    (a.grad.to_bits(), a.hess.to_bits()),
                    (b.grad.to_bits(), b.hess.to_bits())
                );
            }
        }
    }

    /// Compare the restricted feature sweep to the unrestricted row-block
    /// build. Exercise both ends of the byte range, a missing whole column,
    /// a partial last group of features and a short final block of rows.
    #[test]
    fn sampled_blocks_match_full_histogram_bits() {
        let features = [0, 1, 3, 5, 8, 9, 11, 13, 15];
        for missing in [true, false] {
            let n = if missing { 32_001 } else { GATHER_MAX_ROWS + 1 };
            let x = (0..n * 16)
                .map(|i| {
                    let (r, f) = (i / 16, i % 16);
                    if missing && (f == 3 || (r + f) % 19 == 0) {
                        f32::NAN
                    } else if f == 0 {
                        0.0
                    } else {
                        (r % 256) as f32
                    }
                })
                .collect();
            let data = DMatrix::from_dense_vec(x, n, 16).unwrap();
            let ghist = GHistIndex::from_dmatrix(&data, HistCuts::from_dmatrix(&data, 256));
            let rows: Vec<_> = (0..n as u32).filter(|r| r % 5 != 1).collect();
            let mut gpair: Vec<_> = (0..n)
                .map(|r| {
                    let scale = 2f32.powi((r * 37 % 61) as i32 - 30);
                    GradPair::new(if r % 3 == 0 { scale } else { -scale }, scale)
                })
                .collect();
            gpair[37].grad = f32::from_bits(0x7fc0_1234);
            check_selected(&ghist, &rows, &gpair, &features, true);
        }
    }

    #[test]
    fn subtraction_identity() {
        // parent = left + right, so parent - left = right.
        let total = 8;
        let mut parent = zeroed(total);
        let mut left = zeroed(total);
        let mut right = zeroed(total);
        for i in 0..total {
            left[i] = GradStats::new(i as f64, 1.0);
            right[i] = GradStats::new(-(i as f64) * 0.5, 2.0);
            parent[i] = GradStats::new(left[i].grad + right[i].grad, left[i].hess + right[i].hess);
        }
        let mut out = parent.clone();
        subtract_in_place(&mut out, &left);
        for i in 0..total {
            assert!((out[i].grad - right[i].grad).abs() < 1e-12);
            assert!((out[i].hess - right[i].hess).abs() < 1e-12);
        }
    }

    /// Row-major reference independent of `accumulate`: every bin receives
    /// its rows in ascending order, which is the order both the row sweep and
    /// the column sweep must reproduce bit for bit.
    fn row_order_reference(ghist: &GHistIndex, rows: &[u32], gpair: &[GradPair]) -> Histogram {
        assert!(ghist.is_dense(), "dense index");
        let stride = ghist.n_cols();
        let mut h = zeroed(ghist.total_bins());
        for &r in rows {
            let r = r as usize;
            let g = GradStats::from_pair(gpair[r]);
            for f in 0..stride {
                let bin = match ghist.bins() {
                    Bins::U16(b) => b[r * stride + f] as usize,
                    Bins::U32(b) => b[r * stride + f] as usize,
                };
                h[bin].add(g);
            }
        }
        h
    }

    #[test]
    fn column_and_row_sweeps_match_reference_bit_for_bit() {
        let (n, f) = (3 * PARALLEL_THRESHOLD + 129, 7);
        let x: Vec<f32> = (0..n * f)
            .map(|i| ((i * 2_654_435_761_usize) % 1009) as f32 / 7.0)
            .collect();
        let data = DMatrix::from_dense(&x, n, f).unwrap();
        let cuts = HistCuts::from_dmatrix(&data, 64);
        let ghist = GHistIndex::from_dmatrix(&data, cuts);
        assert!(
            ghist.is_dense() && ghist.columns().is_some(),
            "dense index keeps its columns"
        );
        let gpair: Vec<GradPair> = (0..n)
            .map(|i| {
                GradPair::new(
                    ((i * 7919) % 1237) as f32 / 331.0 - 1.9,
                    0.25 + (i % 5) as f32,
                )
            })
            .collect();
        let bits = |h: &Histogram| -> Vec<(u64, u64)> {
            h.iter()
                .map(|s| (s.grad.to_bits(), s.hess.to_bits()))
                .collect()
        };
        let all: Vec<u32> = (0..n as u32).collect();
        let subset: Vec<u32> = (0..n as u32).filter(|r| r % 3 != 1).collect();
        let offset: Vec<u32> = (1000..(1000 + PARALLEL_THRESHOLD) as u32).collect();
        assert!(contiguous_range(&all).is_some() && contiguous_range(&offset).is_some());
        assert!(contiguous_range(&subset).is_none());
        assert!(contiguous_range(&[2, 0, 1]).is_none() && contiguous_range(&[5, 5]).is_none());
        for rows in [&all, &subset, &offset] {
            let expect = bits(&row_order_reference(&ghist, rows, &gpair));
            for threads in [1, 4] {
                let mut out = zeroed(ghist.total_bins());
                rayon::ThreadPoolBuilder::new()
                    .num_threads(threads)
                    .build()
                    .unwrap()
                    .install(|| CpuBackend.build(&ghist, rows, &gpair, &mut out));
                assert_eq!(bits(&out), expect, "rows={} threads={threads}", rows.len());
            }
        }
    }

    /// A sparse index of `n` rows holding only feature 0 (of 3), binned from
    /// `x`.
    fn sparse_index(x: &[f32]) -> GHistIndex {
        let n = x.len();
        let data = DMatrix::from_csr((0..=n).collect(), vec![0; n], x.to_vec(), 3).unwrap();
        let cuts = HistCuts::from_dmatrix(&data, 256);
        let ghist = GHistIndex::from_dmatrix(&data, cuts);
        assert!(
            !ghist.is_dense() && ghist.columns().is_none(),
            "a third full: rows only"
        );
        ghist
    }

    fn build_on(
        threads: usize,
        ghist: &GHistIndex,
        rows: &[u32],
        gpair: &[GradPair],
    ) -> Vec<(f64, f64)> {
        let mut out = zeroed(ghist.total_bins());
        rayon::ThreadPoolBuilder::new()
            .num_threads(threads)
            .build()
            .unwrap()
            .install(|| CpuBackend.build(ghist, rows, gpair, &mut out));
        out.iter().map(|s| (s.grad, s.hess)).collect()
    }

    /// `sum_order` is the order `CpuBackend::build` follows: rows below the
    /// threshold, and nodes swept by feature, chain; the rest are blocked.
    #[test]
    fn sum_order_describes_the_build() {
        let big = GATHER_MAX_ROWS + 1;
        let blocked = SumOrder::Blocked {
            grain: PARALLEL_THRESHOLD.div_ceil(2),
        };
        assert_eq!(
            sum_order(false, big, PARALLEL_THRESHOLD - 1, false),
            SumOrder::Chain
        );
        assert_eq!(sum_order(false, big, PARALLEL_THRESHOLD, true), blocked);
        assert_eq!(
            sum_order(true, big, PARALLEL_THRESHOLD, true),
            SumOrder::Chain
        );
        assert_eq!(sum_order(true, big, PARALLEL_THRESHOLD, false), blocked);
        assert_eq!(
            sum_order(true, GATHER_MAX_ROWS, PARALLEL_THRESHOLD, false),
            SumOrder::Chain
        );
        assert_eq!(
            sum_order(false, big, 6 * ROWS_PER_TASK + 123, false),
            SumOrder::Blocked {
                grain: (6 * ROWS_PER_TASK + 123).div_ceil(6)
            }
        );
    }

    /// CUDA's locked fallback gives `CpuBackend::build`'s bits for chained
    /// (dense) and blocked (sparse) nodes, with and without a NaN, on one
    /// thread and on several.
    #[cfg(all(target_os = "linux", feature = "cuda"))]
    #[test]
    fn locked_build_matches_the_parallel_build() {
        let n = 6 * ROWS_PER_TASK + 123;
        let dense = {
            let x: Vec<f32> = (0..n * 3).map(|i| (i % 13) as f32).collect();
            let data = DMatrix::from_dense(&x, n, 3).unwrap();
            GHistIndex::from_dmatrix(&data, HistCuts::from_dmatrix(&data, 16))
        };
        let sparse = sparse_index(&(0..n).map(|i| (i % 7) as f32).collect::<Vec<_>>());
        let all: Vec<u32> = (0..n as u32).collect();
        let subset: Vec<u32> = (0..n as u32).filter(|r| r % 11 != 3).collect();
        for nonfinite in [false, true] {
            let mut gpair: Vec<GradPair> = (0..n)
                .map(|i| {
                    let scale = 2f32.powi((i * 37 % 61) as i32 - 30);
                    GradPair::new(((i * 7919) % 1237) as f32 / 331.0 * scale - 1.0, scale)
                })
                .collect();
            if nonfinite {
                gpair[31].grad = f32::NAN;
            }
            for ghist in [&dense, &sparse] {
                for (rows, threads) in [&all, &subset, &all[..PARALLEL_THRESHOLD - 1]]
                    .into_iter()
                    .flat_map(|rows| [(rows, 1), (rows, 4)])
                {
                    let mut serial = zeroed(ghist.total_bins());
                    CpuBackend::build_locked(ghist, rows, &gpair, &mut serial, threads);
                    let serial: Vec<_> = serial
                        .iter()
                        .map(|s| (s.grad.to_bits(), s.hess.to_bits()))
                        .collect();
                    let parallel: Vec<_> = build_on(4, ghist, rows, &gpair)
                        .iter()
                        .map(|&(g, h)| (g.to_bits(), h.to_bits()))
                        .collect();
                    assert_eq!(
                        serial,
                        parallel,
                        "rows={} threads={threads} nonfinite={nonfinite}",
                        rows.len()
                    );
                }
            }
        }
    }

    /// The reported case: 8,192 sparse rows in one bin, gradients `2^54` at
    /// row 0, `-2^54` at row 4096, `1` at row 4097. The row-order chain sums
    /// to `1`; the two blocks of 4,096 rows sum to `2^54` and
    /// `-2^54 + 1 = -2^54` (rounded), so `0`. Every thread count, one
    /// included, builds the blocks.
    #[test]
    fn histograms_do_not_depend_on_the_thread_count() {
        let n = 2 * ROWS_PER_TASK;
        let ghist = sparse_index(&vec![1.0; n]);
        assert_eq!(
            ghist.cuts().feature_bins(0),
            (0, 1),
            "feature 0 has one bin"
        );
        let mut gpair = vec![GradPair::new(0.0, 1.0); n];
        gpair[0].grad = 2f32.powi(54);
        gpair[4096].grad = -(2f32.powi(54));
        gpair[4097].grad = 1.0;
        let rows: Vec<u32> = (0..n as u32).collect();
        for threads in [1, 2, 4, 8] {
            let hist = build_on(threads, &ghist, &rows, &gpair);
            assert_eq!(hist[0], (0.0, n as f64), "{threads} threads");
            assert!(
                hist[1..].iter().all(|&b| b == (0.0, 0.0)),
                "{threads} threads"
            );
        }
    }

    /// The blocked build over several waves (five blocks, built two or
    /// three at a time) equals an independent block-order reference for
    /// every thread count, on gradients spanning enough exponents that the
    /// grouping shows in the low bits.
    #[test]
    fn blocked_build_matches_the_block_order_reference() {
        let n = 6 * ROWS_PER_TASK + 123;
        let x: Vec<f32> = (0..n).map(|i| (i % 7) as f32).collect();
        let ghist = sparse_index(&x);
        let gpair: Vec<GradPair> = (0..n)
            .map(|i| {
                let scale = 2f32.powi((i * 37 % 61) as i32 - 30);
                GradPair::new(((i * 7919) % 1237) as f32 / 331.0 * scale - 1.0, scale)
            })
            .collect();
        let rows: Vec<u32> = (0..n as u32).filter(|r| r % 11 != 3).collect();
        let grain = rows.len().div_ceil(rows.len() / ROWS_PER_TASK);
        let mut expect = zeroed(ghist.total_bins());
        for block in rows.chunks(grain) {
            let mut partial = zeroed(ghist.total_bins());
            for &r in block {
                let bin = match ghist.bins() {
                    Bins::U16(b) => usize::from(b[ghist.row_ptr()[r as usize]]),
                    Bins::U32(b) => b[ghist.row_ptr()[r as usize]] as usize,
                };
                partial[bin].add(GradStats::from_pair(gpair[r as usize]));
            }
            for (e, p) in expect.iter_mut().zip(&partial) {
                e.add(*p);
            }
        }
        let expect: Vec<(f64, f64)> = expect.iter().map(|s| (s.grad, s.hess)).collect();
        let chain: Vec<(f64, f64)> = {
            let mut h = zeroed(ghist.total_bins());
            accumulate(&ghist, &rows, &gpair, &mut h);
            h.iter().map(|s| (s.grad, s.hess)).collect()
        };
        assert_ne!(expect, chain, "the case must separate the groupings");
        for threads in [1, 2, 3, 8] {
            assert_eq!(
                build_on(threads, &ghist, &rows, &gpair),
                expect,
                "{threads} threads"
            );
        }
    }
}
