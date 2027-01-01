//! Prediction-optimized tree layout.
//!
//! [`RegTree`] keeps every node attribute (gain, cover, categorical ranges) in
//! a 40-byte node, and traversal branches on the split outcome. For batch
//! prediction that is dominated by branch mispredictions: split directions are
//! data dependent and essentially unpredictable, so each level costs a pipeline
//! flush. [`CompactForest`] re-lays every tree of an ensemble out for a
//! branch-free walk, in one shared node arena:
//!
//! - nodes are renumbered breadth-first so the two children of a node are
//!   adjacent, letting the step compute `next = left + (go_right as u32)`
//!   arithmetically. Child indices are absolute within the arena, so lanes
//!   walking different trees share one base pointer.
//! - every numeric split is expressed as one ordered compare `v' > cond'` that
//!   is false for missing values (`NaN`): a split whose missing values go left
//!   stores `cond' = next_below(cond)` (so `v > cond'` is `v >= cond`), and a
//!   split whose missing values go right stores the children mirrored with
//!   `cond' = -cond` and reads the negated feature value (`-v > -cond` is
//!   `v < cond`).
//! - values and thresholds are compared as monotone unsigned integer
//!   [`key`]s, which keeps the whole step in integer registers: load, load,
//!   compare, add. A missing value's key is `0`, below every real key, so it
//!   never compares greater. Batch rows are stored as keys of `v` and of `-v`
//!   side by side ([`FEATURE_LANES`] per feature), and a mirrored node simply
//!   addresses the negated half, so no per-step sign flip is needed.
//! - leaves store `cond' = +inf` and point at themselves, so a walk can run a
//!   fixed number of steps (the tree depth) without testing for termination.
//!   Several rows (or, for a single row, several trees) are walked in lockstep
//!   so their dependent load chains overlap.
//!
//! Leaf ids are arena indices, and [`CompactForest::original_id`] maps them back
//! to [`RegTree`] node ids for `predict_leaf`.
//!
//! A vector-leaf tree's leaves store, instead of their value's bits, the offset
//! of their weight vector in a shared arena ([`CompactForest::accumulate_vector`]);
//! the walk itself is unchanged.
//!
//! Symmetric trees (one split per level) are additionally indexed by
//! [`SymmetricTables`], whose bit-pattern walk replaces the per-node walk for
//! full lane groups and reaches the same arena leaves.
//! For other shallow numeric trees, [`shallow`] can select between both
//! subtrees' values across a full group in parallel.
//!
//! The single-row methods walk shallow numeric trees as complete binary
//! trees (see [`row`]), with this arena for the trees that layout cannot hold.

mod row;
mod shallow;

#[cfg(target_arch = "aarch64")]
pub(crate) use row::PackedForest;
pub(crate) use row::{RowForest, RowWalk};

use crate::tree::oblivious::{ArenaNode, SymmetricTables};
use crate::tree::{Node, RegTree, in_category_set, scalar_tree_output};
use std::mem::MaybeUninit;
use std::sync::OnceLock;

/// Rows (or trees) walked in lockstep by the fixed-depth kernel.
pub(crate) const LANES: usize = 16;
/// Key slots per feature in a lane group: the [`LANES`] keys of `v` followed
/// by the [`LANES`] keys of `-v`.
pub(crate) const FEATURE_LANES: usize = 2 * LANES;

/// Deeper trees than this fall back to the early-exit walk: the fixed-depth
/// kernel would spend most steps parked on already-reached leaves.
const MAX_FIXED_DEPTH: u32 = 16;

/// Largest feature index whose `slot` encoding fits a `u32`: the mirrored
/// variant stores `feature * FEATURE_LANES + LANES`, so anything larger
/// would wrap and address another feature's keys.
const MAX_SLOT_FEATURE: u32 = u32::MAX / FEATURE_LANES as u32;
const SIGN: u32 = 1 << 31;

/// Monotone unsigned key of an `f32`: `key(a) > key(b)` iff `a > b` for
/// non-`NaN` inputs (`-0.0` and `+0.0` share a key), and every `NaN` maps to
/// `0`, strictly below `key(-inf)`, so a missing value never compares greater
/// than a threshold.
#[inline(always)]
pub(crate) fn key(v: f32) -> u32 {
    // `-0.0 + 0.0` is `+0.0`; every other value is unchanged.
    let bits = (v + 0.0).to_bits();
    // Negative: complement all bits (reverses their order below zero).
    // Non-negative: set the sign bit (places them above every negative).
    let key = bits ^ ((((bits as i32) >> 31) as u32) | SIGN);
    // `NaN` masks to `0` without a branch.
    key & u32::from(!v.is_nan()).wrapping_neg()
}

/// Inverse of [`key`] up to the `NaN` payload and the sign of zero.
#[inline(always)]
fn unkey(key: u32) -> f32 {
    f32::from_bits(if key & SIGN != 0 { key ^ SIGN } else { !key })
}

/// Transpose the full [`LANES`]-row groups of the row-major `rows` into
/// `lanes` as `[group][feature][lane]` keys of `v` and of `-v`
/// ([`FEATURE_LANES`] per feature), so a lane's key sits at a fixed
/// immediate offset from the node's slot.
pub(crate) fn fill_lanes(lanes: &mut Vec<u32>, rows: &[f32], n_cols: usize) {
    const TILE: usize = 32;
    let groups = rows.len() / n_cols / LANES;
    // Every slot is written below, so only slots the buffer gains are zeroed.
    lanes.resize(groups * FEATURE_LANES * n_cols, 0);
    if groups == 0 {
        return;
    }
    #[cfg(target_arch = "aarch64")]
    if crate::simd::stage_lanes(|r| &rows[r * n_cols..], n_cols, lanes) {
        return;
    }
    // Narrow groups already fit comfortably in L1. Keep their existing
    // staging path rather than paying the tile loop's extra bounds work.
    if n_cols <= 64 {
        // One row's keys of `v` and of `-v`, formed with contiguous (vector)
        // arithmetic before they are scattered to their lane slots.
        let mut keyed = vec![0u32; 2 * n_cols];
        let dst_groups = lanes.chunks_exact_mut(FEATURE_LANES * n_cols);
        for (dst, src) in dst_groups.zip(rows.chunks_exact(LANES * n_cols)) {
            for (j, row) in src.chunks_exact(n_cols).enumerate() {
                let (pos, neg) = keyed.split_at_mut(n_cols);
                for ((p, q), &v) in pos.iter_mut().zip(neg.iter_mut()).zip(row) {
                    (*p, *q) = (key(v), key(-v));
                }
                for ((keys, &p), &q) in dst
                    .as_chunks_mut::<FEATURE_LANES>()
                    .0
                    .iter_mut()
                    .zip(&*pos)
                    .zip(&*neg)
                {
                    keys[j] = p;
                    keys[LANES + j] = q;
                }
            }
        }
        return;
    }
    // Keep a tile's 4 KiB of destination keys hot while its sixteen rows
    // scatter into it. A feature-wide scatter repeatedly streams over a
    // group larger than L1 for wide inputs. The bounded scratch also avoids
    // allocating a new row of keys for every prediction block.
    let mut keyed = [0u32; 2 * TILE];
    let dst_groups = lanes.chunks_exact_mut(FEATURE_LANES * n_cols);
    for (dst, src) in dst_groups.zip(rows.chunks_exact(LANES * n_cols)) {
        for (tile, dst) in dst.chunks_mut(FEATURE_LANES * TILE).enumerate() {
            let first = tile * TILE;
            let width = dst.len() / FEATURE_LANES;
            for (j, row) in src.chunks_exact(n_cols).enumerate() {
                // Form both signs with contiguous arithmetic, before the
                // scatter, so the compiler can still vectorize keying.
                let (pos, neg) = keyed.split_at_mut(TILE);
                for ((p, q), &v) in pos[..width]
                    .iter_mut()
                    .zip(&mut neg[..width])
                    .zip(&row[first..first + width])
                {
                    (*p, *q) = (key(v), key(-v));
                }
                for ((keys, &p), &q) in dst
                    .as_chunks_mut::<FEATURE_LANES>()
                    .0
                    .iter_mut()
                    .zip(&pos[..width])
                    .zip(&neg[..width])
                {
                    keys[j] = p;
                    keys[LANES + j] = q;
                }
            }
        }
    }
}

/// Stage only the feature/sign slots a forest reads, retaining the ordinary
/// lane layout. Every selected slot is overwritten; the others remain stale
/// and must not be read by that forest. New slots are initialized, and the
/// selection includes slot zero, which fixed-depth leaf self-loops read.
pub(crate) fn fill_selected_lanes<'a>(
    lanes: &mut Vec<u32>,
    n_cols: usize,
    n_rows: usize,
    slots: &[u32],
    missing: f32,
    row: impl Fn(usize) -> &'a [f32],
) {
    let groups = n_rows / LANES;
    lanes.resize(groups * FEATURE_LANES * n_cols, 0);
    for (g, dst) in lanes.chunks_exact_mut(FEATURE_LANES * n_cols).enumerate() {
        // Resolve a view's row map once per group. Gather the values
        // before keying so the comparisons and stores vectorize.
        let rows: [_; LANES] = std::array::from_fn(|i| &row(g * LANES + i)[..n_cols]);
        for &slot in slots {
            let slot = slot as usize;
            let feature = slot / FEATURE_LANES;
            let mask = if slot & LANES == 0 { 0 } else { SIGN };
            let values = rows.map(|r| r[feature]);
            let keys = values.map(|v| {
                if v == missing {
                    0
                } else {
                    key(f32::from_bits(v.to_bits() ^ mask))
                }
            });
            dst[slot..slot + LANES].copy_from_slice(&keys);
        }
    }
}

/// Row-major rows -> (keyed lane-major full groups, row-major tail), the
/// layout the batch kernels consume.
#[cfg(test)]
pub(crate) fn split_lanes(rows: &[f32], n_cols: usize) -> (Vec<u32>, &[f32]) {
    let mut lanes = Vec::new();
    fill_lanes(&mut lanes, rows, n_cols);
    let groups = rows.len() / n_cols / LANES;
    (lanes, &rows[groups * LANES * n_cols..])
}

/// `key` of a leaf (`+inf`): no real key is greater, so a leaf always selects
/// `left`, which points at itself.
const LEAF_KEY: u32 = 0xFF80_0000;
const _: () = assert!(LEAF_KEY == f32::INFINITY.to_bits() | SIGN);

// `slot_key` reads `slot` and `key` as one little-endian `u64` on x86-64.
#[cfg(target_arch = "x86_64")]
const _: () = assert!(
    std::mem::size_of::<CNode>() == 16
        && std::mem::offset_of!(CNode, slot) == 0
        && std::mem::offset_of!(CNode, key) == 4
);
/// `aux` bit marking a set-membership split. `key` holds `cat_begin` and
/// `aux >> CAT_END_SHIFT` holds `cat_end`. Numeric `aux` is `0`, so this bit
/// distinguishes them.
const CATEGORICAL: u32 = 1;
/// `aux` bit (categorical nodes): missing values go left.
const CAT_DEFAULT_LEFT: u32 = 2;
const CAT_END_SHIFT: u32 = 2;

#[derive(Debug, Clone, Copy)]
#[repr(C)]
struct CNode {
    /// Key slot of the split feature within a lane group:
    /// `feature * FEATURE_LANES`, plus `LANES` for a mirrored numeric node
    /// that reads the negated value. Kept unmasked: the row load depends on it.
    slot: u32,
    /// [`key`] of the numeric threshold in the "go right when greater" form
    /// ([`LEAF_KEY`] for a leaf). For categorical nodes it holds `cat_begin`.
    key: u32,
    /// Arena index of the child selected when the compare is false. The other
    /// child is `left + 1`. A leaf points at itself.
    left: u32,
    /// Numeric node: `0`. Leaf: the leaf value's bits, or for a vector-leaf
    /// tree the offset of its weight vector in `leaf_vectors`. Categorical:
    /// [`CATEGORICAL`], [`CAT_DEFAULT_LEFT`], and the set end.
    aux: u32,
}

impl CNode {
    #[inline(always)]
    fn feature(&self) -> usize {
        self.slot as usize / FEATURE_LANES
    }

    /// Sign mask a raw value is `XORed` with before keying: `SIGN` for a
    /// mirrored numeric node, `0` otherwise.
    #[inline(always)]
    fn negate_mask(&self) -> u32 {
        (self.slot & LANES as u32) << (31 - LANES.trailing_zeros())
    }
}

/// Largest finite value strictly below `c`, so that `v > next_below(c)` is
/// exactly `v >= c` for every non-`NaN` `v`.
fn next_below(c: f32) -> f32 {
    debug_assert!(c.is_finite());
    if c > 0.0 {
        f32::from_bits(c.to_bits() - 1)
    } else if c == 0.0 {
        -f32::from_bits(1)
    } else {
        f32::from_bits(c.to_bits() + 1)
    }
}

/// A numeric split in the walks' "second child when greater" form (see the
/// module docs).
#[derive(Debug, Clone, Copy)]
struct NumericTest {
    /// [`key`] of the threshold the (sign-adjusted) value is compared with.
    key: u32,
    /// Whether the split reads the negated value: its missing values go
    /// right, so its children are stored mirrored.
    mirrored: bool,
}

impl NumericTest {
    fn of(n: &Node) -> Self {
        if n.default_left {
            // go right iff v >= cond  <=>  v > next_below(cond)
            NumericTest {
                key: key(next_below(n.split_cond)),
                mirrored: false,
            }
        } else {
            // go left iff v < cond  <=>  -v > -cond
            NumericTest {
                key: key(-n.split_cond),
                mirrored: true,
            }
        }
    }

    /// `n`'s children as `(first, second)`: the one a false compare (and
    /// a missing value) selects, then the one a true compare selects.
    fn children(self, n: &Node) -> (i32, i32) {
        if self.mirrored {
            (n.right, n.left)
        } else {
            (n.left, n.right)
        }
    }
}

/// Per-tree summary of the arena region a tree occupies.
#[derive(Debug, Clone, Copy)]
struct TreeMeta {
    /// Arena index of the root.
    root: u32,
    depth: u32,
    has_categorical: bool,
    /// Largest split feature index (0 for a single leaf).
    max_feature: u32,
}

impl TreeMeta {
    /// Whether the fixed-depth lockstep kernel applies to this tree.
    #[inline]
    fn lockstep_ok(&self) -> bool {
        !self.has_categorical && self.depth <= MAX_FIXED_DEPTH
    }

    /// Check once that every split feature of this tree indexes a row of
    /// `n_cols` values, so the kernels may load `row[feature]` unchecked.
    #[inline]
    fn check_width(&self, n_cols: usize) {
        assert!(
            (self.max_feature as usize) < n_cols,
            "row has {n_cols} features but the tree splits on feature {}",
            self.max_feature
        );
    }
}

/// A tree's nodes in arena (breadth-first) order: children are pushed as
/// an adjacent pair, the `false` child (missing values' destination) first.
struct BreadthFirst {
    /// Source node ids in arena order.
    order: Vec<u32>,
    /// Arena id of each source node.
    new_id: Vec<u32>,
    /// Depth of each source node (root 0).
    depth_of: Vec<u32>,
}

impl BreadthFirst {
    /// The order of `src`'s nodes in an arena whose first node is `base`.
    fn of(src: &[Node], base: u32) -> Self {
        let mut order: Vec<u32> = Vec::with_capacity(src.len());
        let mut new_id = vec![u32::MAX; src.len()];
        let mut depth_of = vec![0u32; src.len()];
        order.push(0);
        new_id[0] = base;
        let mut i = 0;
        while i < order.len() {
            let old = order[i] as usize;
            let n = &src[old];
            if !n.is_leaf() {
                // Numeric splits whose missing values go right are stored
                // mirrored; categorical nodes keep (left, right).
                let (first, second) = if n.default_left || n.is_categorical {
                    (n.left, n.right)
                } else {
                    (n.right, n.left)
                };
                for child in [first as usize, second as usize] {
                    new_id[child] = base + order.len() as u32;
                    depth_of[child] = depth_of[old] + 1;
                    order.push(child as u32);
                }
            }
            i += 1;
        }
        BreadthFirst {
            order,
            new_id,
            depth_of,
        }
    }
}

/// Keys (two per feature) [`CompactForest::walk_row`] keeps on the stack;
/// a wider row is keyed value by value as the walk reads it.
const INLINE_KEYS: usize = 256;

/// One row's keys for a single-row walk: `[key(v), key(-v)]` for each of
/// the row's first `features` features, made on the stack by the first
/// [`Self::get`] (a walk that never reads them never makes them), when the
/// walk asked for them and they fit in `N`. Without them, every step keys
/// the value it reads, so a walk never allocates.
pub(crate) struct RowKeys<'r, const N: usize> {
    row: &'r [f32],
    /// The number of keys (`2 * features`), or `None` for a walk that keys
    /// each value as a step reads it.
    len: Option<usize>,
    made: bool,
    keys: [MaybeUninit<u32>; N],
}

impl<'r, const N: usize> RowKeys<'r, N> {
    /// The keys of `row`'s first `features` features (at most all of them),
    /// made on the stack if `stack` and they fit in `N`.
    #[inline(always)]
    pub(crate) fn new(row: &'r [f32], features: usize, stack: bool) -> Self {
        let len = 2 * features.min(row.len());
        RowKeys {
            row,
            len: (stack && len <= N).then_some(len),
            made: false,
            keys: [MaybeUninit::uninit(); N],
        }
    }

    /// The row the keys are of.
    #[inline(always)]
    pub(crate) fn row(&self) -> &'r [f32] {
        self.row
    }

    /// The keys, made on the first call; `None` for a walk that keys each
    /// value as a step reads it.
    #[inline(always)]
    pub(crate) fn get(&mut self) -> Option<&[u32]> {
        let len = self.len?;
        if !self.made {
            self.make(len);
        }
        let keys = &self.keys[..len];
        // SAFETY: `make` wrote every element of `keys`, and
        // `MaybeUninit<u32>` has `u32`'s layout.
        Some(unsafe { &*(std::ptr::from_ref::<[MaybeUninit<u32>]>(keys) as *const [u32]) })
    }

    /// Write the first `len` keys: `len / 2` pairs, at most `row.len()`
    /// (`new`). Once per walk, so kept out of the steps' code.
    #[cold]
    #[inline(never)]
    fn make(&mut self, len: usize) {
        let (pairs, _) = self.keys[..len].as_chunks_mut::<2>();
        for (pair, &v) in pairs.iter_mut().zip(self.row) {
            // Form both keys from one magnitude. Complement the negative
            // key only, so both signs of zero get the positive key. The
            // two masks vectorize with an interleaved store.
            let positive = v.to_bits() | SIGN;
            let valid = u32::from(!v.is_nan()).wrapping_neg();
            pair[0].write((positive ^ u32::from(v < 0.0).wrapping_neg()) & valid);
            pair[1].write((positive ^ u32::from(v > 0.0).wrapping_neg()) & valid);
        }
        self.made = true;
    }
}

/// A block of dense rows as the batch kernels consume it: the full
/// [`LANES`]-row groups keyed lane-major (see [`fill_lanes`]) and the
/// remaining `rows % LANES` rows raw.
#[derive(Debug, Clone, Copy)]
pub(crate) struct LaneBlock<'a> {
    /// The full groups, `[group][feature][lane]` as [`key`]s of `v` then of
    /// `-v` ([`FEATURE_LANES`] per feature, `n_cols * FEATURE_LANES` per
    /// group). Every slot read by the paired forest must be current;
    /// selective staging leaves the other, initialized slots stale.
    pub(crate) lanes: &'a [u32],
    /// The remaining rows, row-major with stride `n_cols` (`NaN` = missing).
    pub(crate) tail: &'a [f32],
    /// Features per row.
    pub(crate) n_cols: usize,
    /// Rows in the block: the groups' plus the tail's.
    pub(crate) rows: usize,
}

/// An ensemble of [`RegTree`]s re-laid out for prediction. See the module docs.
#[derive(Debug, Clone)]
pub(crate) struct CompactForest {
    nodes: Vec<CNode>,
    /// Arena index → original [`RegTree`] node id within its tree.
    orig_id: Vec<u32>,
    /// Every tree's category pool, concatenated, so node ranges are absolute.
    categories: Vec<u32>,
    /// Every vector-leaf tree's leaf weight vectors, concatenated.
    leaf_vectors: Vec<f32>,
    trees: Vec<TreeMeta>,
    symmetric: SymmetricTables,
    /// Sorted, unique feature/sign slots read by any node, including leaf
    /// self-loops. Built only for wide dense batch staging, not the row,
    /// sparse, or GPU paths. Kept with the arena so rebuilding it also
    /// rebuilds the plan; iteration subranges use the same superset safely.
    lane_slots: OnceLock<Vec<u32>>,
}

/// The forest's raw buffers for GPU upload: the node arena as bytes (each
/// [`CNode`](super::compact) is `repr(C)` of four `u32`s), the category pool,
/// the vector-leaf weight pool, and each tree's root index. Only the GPU
/// backends read them.
#[cfg(any(
    all(target_os = "macos", feature = "metal"),
    feature = "wgpu",
    all(target_os = "linux", feature = "cuda")
))]
pub(crate) struct GpuForestParts<'a> {
    /// Node arena, 16 bytes per node.
    pub(crate) nodes: &'a [u8],
    /// Every tree's category pool, concatenated.
    pub(crate) categories: &'a [u32],
    /// Every vector-leaf tree's weight vectors, concatenated.
    pub(crate) leaf_vectors: &'a [f32],
    /// Arena root index of each tree.
    pub(crate) roots: Vec<u32>,
}

/// The forest's node arena in the GPU's compact 8-byte encoding, when every
/// tree fits it (see [`CompactForest::gpu_arena8`]). Two `u32`s per node:
///
/// - `key`: the numeric threshold itself for an internal node (as `f32`
///   bits, so the walk compares floats), the leaf value's bits for a leaf;
/// - `packed`: `child | feature << 15 | MIRRORED | LEAF`, where `child` is
///   the arena-relative index of the child taken when the compare is false
///   (the other child is `child + 1`), `feature` the split feature, and
///   `MIRRORED` marks a node that reads the negated value. A leaf stores the
///   `LEAF` bit and no child.
///
/// Half the bytes of the CPU arena is worth having on a GPU because
/// prediction is bound by the cache lines a warp's scattered node loads
/// touch: 16 nodes share a line instead of 8, which halves the traffic at
/// the deeper levels of a tree, where a warp's rows spread over most of the
/// level. The Metal and CUDA backends use it.
#[cfg(any(
    all(target_os = "macos", feature = "metal"),
    all(target_os = "linux", feature = "cuda")
))]
pub(crate) struct GpuArena8 {
    /// The `key` and `packed` words, node after node.
    pub(crate) words: Vec<u32>,
    /// Each tree's first node index in the arena (its root).
    pub(crate) roots: Vec<u32>,
}

/// Leaf marker of [`GpuArena8::words`]'s `packed` word.
#[cfg(any(
    all(target_os = "macos", feature = "metal"),
    all(target_os = "linux", feature = "cuda")
))]
const GPU8_LEAF: u32 = 1 << 31;
/// Mirrored-value marker of [`GpuArena8::words`]'s `packed` word (the
/// [mirrored slot](LANES) bit of the CPU encoding, transposed).
#[cfg(any(
    all(target_os = "macos", feature = "metal"),
    all(target_os = "linux", feature = "cuda")
))]
const GPU8_MIRROR: u32 = 1 << 30;
/// Bits of the `packed` word's child and feature fields.
#[cfg(any(
    all(target_os = "macos", feature = "metal"),
    all(target_os = "linux", feature = "cuda")
))]
const GPU8_BITS: u32 = 15;
#[cfg(any(
    all(target_os = "macos", feature = "metal"),
    all(target_os = "linux", feature = "cuda")
))]
const GPU8_MASK: u32 = (1 << GPU8_BITS) - 1;

impl CompactForest {
    /// The node arena in the 8-byte encoding ([`GpuArena8`]), or `None` when
    /// a tree does not fit it: a categorical split (the category set needs
    /// the wide encoding), a `NaN` threshold (its key differs from the value
    /// under a float compare), a tree of more than `2^15 - 1` nodes, a used
    /// feature index at or past `2^15`, or the caller's `excluded` test
    /// (`true` for a tree the caller cannot use, such as a vector-leaf one).
    ///
    /// The encoding is exact for what it covers — a numeric node needs its
    /// threshold key, its feature, its mirrored flag, and one child index —
    /// so a model that fits predicts identically through either arena.
    #[cfg(any(
        all(target_os = "macos", feature = "metal"),
        all(target_os = "linux", feature = "cuda")
    ))]
    pub(crate) fn gpu_arena8(&self, mut excluded: impl FnMut(usize) -> bool) -> Option<GpuArena8> {
        let mut arena = GpuArena8 {
            words: Vec::with_capacity(self.nodes.len() * 2),
            roots: Vec::with_capacity(self.trees.len()),
        };
        for (t, meta) in self.trees.iter().enumerate() {
            let end = self
                .trees
                .get(t + 1)
                .map_or(self.nodes.len(), |next| next.root as usize);
            let count = end - meta.root as usize;
            if excluded(t)
                || meta.has_categorical
                || count > GPU8_MASK as usize
                || meta.max_feature > GPU8_MASK
            {
                return None;
            }
            // The narrow arena packs the trees in the same order, so a
            // tree's first node index is its node count so far.
            arena.roots.push((arena.words.len() / 2) as u32);
            for (local, node) in self.nodes[meta.root as usize..end].iter().enumerate() {
                let id = meta.root + local as u32;
                if Self::is_leaf(node, id) {
                    arena.words.push(node.aux);
                    arena.words.push(GPU8_LEAF);
                } else {
                    // A threshold whose key is `0` is a `NaN` (the only value
                    // that keys there): the key walk sends every value right
                    // of it, while the float walk's `v > NaN` is false for
                    // every value. The wide arena is the one whose walk the
                    // CPU's own test compares against, so such a node keeps
                    // the model on it.
                    if node.key == 0 {
                        return None;
                    }
                    let mirrored = if node.slot & LANES as u32 != 0 {
                        GPU8_MIRROR
                    } else {
                        0
                    };
                    let feature = node.slot / FEATURE_LANES as u32;
                    // The threshold itself, so the GPU walk compares floats
                    // instead of rebuilding `key` per node ([`unkey`]).
                    arena.words.push(unkey(node.key).to_bits());
                    arena
                        .words
                        .push((node.left - meta.root) | (feature << GPU8_BITS) | mirrored);
                }
            }
        }
        Some(arena)
    }

    pub(crate) fn from_trees(trees: &[RegTree]) -> Self {
        let total: usize = trees.iter().map(RegTree::num_nodes).sum();
        let mut forest = CompactForest {
            nodes: Vec::with_capacity(total),
            orig_id: Vec::with_capacity(total),
            categories: Vec::new(),
            leaf_vectors: Vec::new(),
            trees: Vec::with_capacity(trees.len()),
            symmetric: SymmetricTables::default(),
            lane_slots: OnceLock::new(),
        };
        for tree in trees {
            forest.push_tree(tree);
        }
        forest
    }

    /// Selective staging is worthwhile only for wide rows with a sparse
    /// set of used feature/sign slots. Keep the contiguous, vectorizable
    /// tiled path when more than a quarter of the two-sign slots are used.
    /// The comparison divides the width rather than multiplying the slot
    /// count, avoiding overflow even for unusually wide matrices.
    pub(crate) fn selected_lane_slots(&self, n_cols: usize) -> Option<&[u32]> {
        if n_cols <= 64 {
            return None;
        }
        let slots = self.lane_slots.get_or_init(|| self.collect_lane_slots());
        (slots.len() <= n_cols / 2).then_some(slots.as_slice())
    }

    /// Words for a packed feature/sign bitmap, when its temporary allocation
    /// fits the old node-slot vector's size rounded to one word. Each bit
    /// represents `slot / LANES`, so a word covers 32 features, both signs.
    /// The tree summaries bound the span without another node scan. A huge
    /// feature id in a small forest instead keeps the sparse sort fallback.
    fn lane_slot_bitmap_words(&self) -> Option<usize> {
        let max_feature = self.trees.iter().map(|tree| tree.max_feature).max()? as usize;
        let words = max_feature / (u64::BITS as usize / 2) + 1;
        (words <= self.nodes.len().div_ceil(2)).then_some(words)
    }

    /// Collect the exact, sorted node slots without sorting a copy of every
    /// node when the feature-id span is reasonably dense. Numeric signs,
    /// categorical positive slots, and leaf slot zero share the same bitmap.
    fn collect_lane_slots(&self) -> Vec<u32> {
        let Some(words) = self.lane_slot_bitmap_words() else {
            let mut slots: Vec<u32> = self.nodes.iter().map(|node| node.slot).collect();
            slots.sort_unstable();
            slots.dedup();
            slots.shrink_to_fit();
            return slots;
        };
        let mut used = vec![0u64; words];
        for node in &self.nodes {
            let bit = node.slot as usize / LANES;
            used[bit / u64::BITS as usize] |= 1 << (bit % u64::BITS as usize);
        }
        let count = used.iter().map(|word| word.count_ones() as usize).sum();
        let mut slots = Vec::with_capacity(count);
        for (word, mut bits) in used.into_iter().enumerate() {
            while bits != 0 {
                let bit = word * u64::BITS as usize + bits.trailing_zeros() as usize;
                // Every set bit came from a node's original encoded slot.
                // MAX_SLOT_FEATURE ensures reconstructing it fits u32 (and
                // usize even on a 32-bit target).
                slots.push((bit * LANES) as u32);
                bits &= bits - 1;
            }
        }
        slots
    }

    fn push_tree(&mut self, tree: &RegTree) {
        let base = self.nodes.len() as u32;
        let cat_base = self.categories.len() as u32;
        self.categories.extend_from_slice(tree.categories());
        let layout = BreadthFirst::of(tree.nodes(), base);
        let mut meta = TreeMeta {
            root: base,
            depth: 0,
            has_categorical: false,
            max_feature: 0,
        };
        for &old in &layout.order {
            meta.depth = meta.depth.max(layout.depth_of[old as usize]);
            let node = self.encode_node(tree, old as usize, &layout.new_id, cat_base, &mut meta);
            self.nodes.push(node);
            self.orig_id.push(old);
        }
        assert!(
            meta.max_feature <= MAX_SLOT_FEATURE,
            "feature index {} does not fit the compact split encoding",
            meta.max_feature
        );
        self.trees.push(meta);
        let nodes = &self.nodes;
        self.symmetric.push(base, |id| {
            let node = &nodes[id as usize];
            if Self::is_leaf(node, id) {
                ArenaNode::Leaf(f32::from_bits(node.aux))
            } else if node.aux & CATEGORICAL != 0 {
                ArenaNode::Other
            } else {
                ArenaNode::Numeric {
                    slot: node.slot,
                    key: node.key,
                    first: node.left,
                }
            }
        });
    }

    /// The arena node of `tree`'s node `old`, whose children sit at
    /// `new_id` (a leaf's vector is appended to the pool), recording its
    /// split in `meta`.
    fn encode_node(
        &mut self,
        tree: &RegTree,
        old: usize,
        new_id: &[u32],
        cat_base: u32,
        meta: &mut TreeMeta,
    ) -> CNode {
        let n = &tree.nodes()[old];
        let id = self.nodes.len() as u32;
        if n.is_leaf() {
            let aux = if tree.is_vector_leaf() {
                let offset = u32::try_from(self.leaf_vectors.len())
                    .expect("leaf vectors exceed the compact encoding");
                self.leaf_vectors.extend_from_slice(tree.leaf_vector(old));
                offset
            } else {
                n.leaf_value.to_bits()
            };
            return CNode {
                slot: 0,
                key: LEAF_KEY,
                left: id,
                aux,
            };
        }
        meta.max_feature = meta.max_feature.max(n.split_feature);
        if n.is_categorical {
            meta.has_categorical = true;
            let (begin, end) = (cat_base + n.cat_begin, cat_base + n.cat_end);
            assert!(
                end < (1 << (32 - CAT_END_SHIFT)),
                "categorical set range does not fit the compact encoding"
            );
            let mut aux = CATEGORICAL | (end << CAT_END_SHIFT);
            if n.default_left {
                aux |= CAT_DEFAULT_LEFT;
            }
            CNode {
                slot: n.split_feature * FEATURE_LANES as u32,
                key: begin,
                left: new_id[n.left as usize],
                aux,
            }
        } else {
            let test = NumericTest::of(n);
            let (first, _) = test.children(n);
            let mirror = if test.mirrored { LANES as u32 } else { 0 };
            CNode {
                slot: n.split_feature * FEATURE_LANES as u32 + mirror,
                key: test.key,
                left: new_id[first as usize],
                aux: 0,
            }
        }
    }

    /// Weight vector (`k` outputs) of vector-leaf arena node `id`.
    #[inline]
    pub(crate) fn leaf_vector(&self, id: u32, k: usize) -> &[f32] {
        let offset = self.nodes[id as usize].aux as usize;
        &self.leaf_vectors[offset..offset + k]
    }

    /// Whether tree `t` is walked by bit pattern ([`SymmetricTables`]).
    #[cfg(test)]
    pub(crate) fn is_symmetric(&self, t: usize) -> bool {
        self.symmetric.get(t).is_some()
    }

    /// Leaf value of arena node `id` (must be a leaf).
    #[inline]
    pub(crate) fn leaf_value(&self, id: u32) -> f32 {
        f32::from_bits(self.nodes[id as usize].aux)
    }

    /// Original [`RegTree`] node id (within its tree) of arena node `id`.
    #[inline]
    pub(crate) fn original_id(&self, id: u32) -> u32 {
        self.orig_id[id as usize]
    }

    /// The forest's GPU-upload parts (see [`GpuForestParts`]).
    #[cfg(any(
        all(target_os = "macos", feature = "metal"),
        feature = "wgpu",
        all(target_os = "linux", feature = "cuda")
    ))]
    pub(crate) fn gpu_parts(&self) -> GpuForestParts<'_> {
        // SAFETY: `CNode` is `repr(C)` with four `u32` fields and no padding
        // (asserted by the layout tests), so the arena is exactly
        // `nodes.len() * 16` bytes of plain data.
        let nodes = unsafe {
            std::slice::from_raw_parts(
                self.nodes.as_ptr().cast::<u8>(),
                self.nodes.len() * std::mem::size_of::<CNode>(),
            )
        };
        GpuForestParts {
            nodes,
            categories: &self.categories,
            leaf_vectors: &self.leaf_vectors,
            roots: self.trees.iter().map(|t| t.root).collect(),
        }
    }

    /// Leaves point at themselves. Children are laid out after their parent,
    /// so no internal node does. (A leaf's key is also [`LEAF_KEY`], but an
    /// internal `+inf` threshold shares that key, so it is not the test.)
    #[inline]
    fn is_leaf(node: &CNode, nid: u32) -> bool {
        node.left == nid
    }

    /// Whether `v` (non-missing) belongs to the categorical node's left set.
    #[inline]
    fn in_left_set(&self, node: &CNode, v: f32) -> bool {
        let begin = node.key as usize;
        let end = (node.aux >> CAT_END_SHIFT) as usize;
        in_category_set(&self.categories[begin..end], v)
    }

    /// Child of internal `node` selected by raw value `v` (`NaN` = missing).
    /// Handles numeric and categorical splits.
    #[inline]
    fn next(&self, node: &CNode, v: f32) -> u32 {
        if node.aux & CATEGORICAL != 0 {
            let go_left = if v.is_nan() {
                node.aux & CAT_DEFAULT_LEFT != 0
            } else {
                self.in_left_set(node, v)
            };
            node.left + u32::from(!go_left)
        } else {
            let v = f32::from_bits(v.to_bits() ^ node.negate_mask());
            Self::next_numeric(node, key(v)) as u32
        }
    }

    /// [`Self::next`] for a numeric node given the key of the (already
    /// sign-adjusted) feature value: one unsigned compare and a
    /// branch-free increment ([`crate::simd::step_if_greater`]; see the
    /// module docs for the encoding). Leaves yield themselves. The result is
    /// `usize`: with `u32` lane state LLVM emits a ~3x slower loop on aarch64.
    #[inline(always)]
    fn next_numeric(node: &CNode, key: u32) -> usize {
        crate::simd::step_if_greater(node.left as usize, key, node.key)
    }

    /// `(slot, key)` of a node. On x86-64 the lockstep kernel is bound by
    /// load-port throughput, so both fields are fetched with one 64-bit load
    /// (a load per lane and level saved). Other architectures, which were
    /// tuned with plain field loads, keep them.
    #[inline(always)]
    fn slot_key(node: &CNode) -> (usize, u32) {
        #[cfg(target_arch = "x86_64")]
        {
            // SAFETY: `CNode` is `repr(C)` with `slot` then `key` as its first
            // eight bytes (asserted above), x86-64 is little-endian, and an
            // unaligned read through a valid reference is sound.
            let packed = unsafe {
                std::ptr::from_ref::<CNode>(node)
                    .cast::<u64>()
                    .read_unaligned()
            };
            (packed as u32 as usize, (packed >> 32) as u32)
        }
        #[cfg(not(target_arch = "x86_64"))]
        {
            (node.slot as usize, node.key)
        }
    }

    /// Early-exit walk of a single row through tree `t`.
    #[inline]
    pub(crate) fn leaf_id(&self, t: usize, row: &[f32]) -> u32 {
        self.leaf_id_with(t, |f| Some(row[f as usize]))
    }

    /// Early-exit walk through an accessor (`None` = missing), for rows that
    /// are not materialized densely.
    #[inline]
    pub(crate) fn leaf_id_with(&self, t: usize, get: impl Fn(u32) -> Option<f32>) -> u32 {
        let mut nid = self.trees[t].root;
        loop {
            let node = &self.nodes[nid as usize];
            if Self::is_leaf(node, nid) {
                return nid;
            }
            let v = get(node.feature() as u32).unwrap_or(f32::NAN);
            nid = self.next(node, v);
        }
    }

    /// Early-exit walk of one lane of a key group through tree `t`:
    /// `grp[node.slot + lane]` is the lane's key for the node's feature and
    /// sign. Categorical nodes recover the value from the unsigned half.
    #[inline]
    fn leaf_id_keyed(&self, t: usize, grp: &[u32], lane: usize) -> u32 {
        let mut nid = self.trees[t].root;
        loop {
            let node = &self.nodes[nid as usize];
            if Self::is_leaf(node, nid) {
                return nid;
            }
            nid = if node.aux & CATEGORICAL != 0 {
                self.next(node, unkey(grp[node.slot as usize + lane]))
            } else {
                Self::next_numeric(node, grp[node.slot as usize + lane]) as u32
            };
        }
    }

    /// Walk the rows of `block` through tree `t` and call `sink(r, leaf)`
    /// with each row's arena leaf id, in row order. The full [`LANES`]-row
    /// groups come from the keyed lanes, so a lane's key sits at a fixed
    /// immediate offset from the node's slot; the remaining rows come from
    /// the raw tail.
    #[inline(always)]
    fn walk_block(&self, t: usize, block: LaneBlock<'_>, mut sink: impl FnMut(usize, u32)) {
        let LaneBlock {
            lanes,
            tail,
            n_cols,
            rows,
        } = block;
        let groups = rows / LANES;
        let group_len = FEATURE_LANES * n_cols;
        assert!(
            lanes.len() >= groups * group_len && tail.len() >= (rows - groups * LANES) * n_cols,
            "row block holds fewer rows than requested"
        );
        let meta = self.trees[t];
        if let Some(symmetric) = self.symmetric.get(t) {
            meta.check_width(n_cols);
            symmetric.walk(lanes, groups, group_len, &mut sink);
        } else if meta.lockstep_ok() {
            meta.check_width(n_cols);
            let nodes = &self.nodes[..];
            let root = meta.root as usize;
            for g in 0..groups {
                let grp = &lanes[g * group_len..(g + 1) * group_len];
                let mut nid = [root; LANES];
                for _ in 0..meta.depth {
                    // Fully unrolled so the lane states live in registers; a
                    // rolled loop keeps them on the stack and serializes on
                    // the store-to-load round trip.
                    macro_rules! lane {
                        ($($j:literal)*) => {$(
                            // SAFETY: `nid[j]` is always an arena node id (the
                            // root, then children produced by
                            // `next_numeric`), `check_width` verified every
                            // split feature < n_cols, and `grp` holds n_cols
                            // features of FEATURE_LANES keys.
                            let node = unsafe { nodes.get_unchecked(nid[$j]) };
                            let (slot, key) = Self::slot_key(node);
                            // SAFETY: see above; `slot + j` indexes that
                            // feature's FEATURE_LANES keys.
                            let k = unsafe { *grp.get_unchecked(slot + $j) };
                            nid[$j] = crate::simd::step_if_greater(node.left as usize, k, key);
                        )*};
                    }
                    lane!(0 1 2 3 4 5 6 7 8 9 10 11 12 13 14 15);
                }
                for (j, &id) in nid.iter().enumerate() {
                    sink(g * LANES + j, id as u32);
                }
            }
        } else {
            for g in 0..groups {
                let grp = &lanes[g * group_len..(g + 1) * group_len];
                for j in 0..LANES {
                    sink(g * LANES + j, self.leaf_id_keyed(t, grp, j));
                }
            }
        }
        for (i, row) in tail
            .chunks_exact(n_cols)
            .take(rows - groups * LANES)
            .enumerate()
        {
            sink(groups * LANES + i, self.leaf_id(t, row));
        }
    }

    /// `out[r * stride] = original leaf id of row r` in tree `t` for the rows
    /// of `block`.
    pub(crate) fn original_leaf_ids(
        &self,
        t: usize,
        block: LaneBlock<'_>,
        out: &mut [u32],
        stride: usize,
    ) {
        let rows = block.rows;
        assert!(rows == 0 || out.len() > (rows - 1) * stride);
        let orig = &self.orig_id[..];
        self.walk_block(t, block, |r, leaf| {
            // SAFETY: `r < rows` (asserted above against `out`) and `leaf` is
            // an arena node id produced by the walk.
            unsafe {
                *out.get_unchecked_mut(r * stride) = *orig.get_unchecked(leaf as usize);
            }
        });
    }

    /// `out[r * stride] += weight * leaf_value(row r)` in tree `t` for the
    /// rows of `block`.
    pub(crate) fn accumulate(
        &self,
        t: usize,
        block: LaneBlock<'_>,
        weight: f32,
        out: &mut [f32],
        stride: usize,
    ) {
        let LaneBlock {
            lanes,
            tail,
            n_cols,
            rows,
        } = block;
        assert!(rows == 0 || out.len() > (rows - 1) * stride);
        let meta = self.trees[t];
        let symmetric = self.symmetric.get(t);
        if symmetric.is_some() || stride == 1 && shallow::applies(meta, rows) {
            let groups = rows / LANES;
            assert!(
                lanes.len() >= groups * FEATURE_LANES * n_cols
                    && tail.len() >= (rows - groups * LANES) * n_cols,
                "row block holds fewer rows than requested"
            );
            if let Some(symmetric) = symmetric {
                meta.check_width(n_cols);
                symmetric.accumulate(lanes, groups, FEATURE_LANES * n_cols, weight, out, stride);
            } else {
                shallow::accumulate(
                    &self.nodes,
                    meta,
                    lanes,
                    FEATURE_LANES * n_cols,
                    weight,
                    &mut out[..groups * LANES],
                );
            }
            for (i, row) in tail
                .chunks_exact(n_cols)
                .take(rows - groups * LANES)
                .enumerate()
            {
                out[(groups * LANES + i) * stride] +=
                    weight * self.leaf_value(self.leaf_id(t, row));
            }
            return;
        }
        let nodes = &self.nodes[..];
        self.walk_block(t, block, |r, leaf| {
            // SAFETY: `r < rows` (asserted above against `out`) and `leaf` is
            // an arena node id produced by the walk.
            unsafe {
                *out.get_unchecked_mut(r * stride) +=
                    weight * f32::from_bits(nodes.get_unchecked(leaf as usize).aux);
            }
        });
    }

    /// `out[r * stride + j] += weight * leaf_vector(row r)[j]` for `j < k` in
    /// vector-leaf tree `t`, over the rows of `block`.
    pub(crate) fn accumulate_vector(
        &self,
        t: usize,
        block: LaneBlock<'_>,
        k: usize,
        weight: f32,
        out: &mut [f32],
        stride: usize,
    ) {
        assert!(k <= stride && out.len() >= block.rows * stride);
        self.walk_block(t, block, |r, leaf| {
            let dst = &mut out[r * stride..r * stride + k];
            for (o, &w) in dst.iter_mut().zip(self.leaf_vector(leaf, k)) {
                *o += weight * w;
            }
        });
    }

    /// `out[j] += weight(t) * leaf_vector(row, tree t)[j]` for the vector-leaf
    /// trees `trees` of one dense `row` (`out` holds one value per output).
    pub(crate) fn accumulate_row_vector(
        &self,
        row: &[f32],
        trees: std::ops::Range<usize>,
        weight: impl Fn(usize) -> f32,
        out: &mut [f32],
    ) {
        let k = out.len();
        self.walk_row(row, trees, |t, leaf| {
            let w = weight(t);
            for (o, &v) in out.iter_mut().zip(self.leaf_vector(leaf, k)) {
                *o += w * v;
            }
        });
    }

    /// Walk one dense `row` through trees `trees` and call `sink(t, leaf)`
    /// with each tree's arena leaf id, in tree order. Trees are walked
    /// [`LANES`] at a time in lockstep, so a single instance still overlaps its
    /// dependent load chains (the batch kernel overlaps rows instead). A row
    /// of up to `INLINE_KEYS / 2` features walking a lockstep group is keyed
    /// once on the stack, `[feature][sign]`, so a node's slot maps to its key
    /// by a shift; a wider row keys each value a step reads, so the walk never
    /// allocates.
    #[inline(always)]
    pub(crate) fn walk_row(
        &self,
        row: &[f32],
        trees: std::ops::Range<usize>,
        sink: impl FnMut(usize, u32),
    ) {
        let mut keys = RowKeys::<INLINE_KEYS>::new(row, row.len(), trees.len() >= LANES);
        self.walk_row_keyed(&mut keys, trees, sink);
    }

    /// [`Self::walk_row`] of `keys`' row with those keys, which a lockstep
    /// group reads (made on its first read) and which must cover every
    /// feature its trees split on (the walk checks); without them, a step
    /// keys the value it reads.
    #[inline(always)]
    pub(crate) fn walk_row_keyed<const N: usize>(
        &self,
        keys: &mut RowKeys<'_, N>,
        trees: std::ops::Range<usize>,
        mut sink: impl FnMut(usize, u32),
    ) {
        let row = keys.row();
        assert!(trees.end <= self.trees.len());
        let begin = trees.start;
        let groups = trees.len() / LANES;
        let full = begin + groups * LANES;
        for g in 0..groups {
            let first = begin + g * LANES;
            let group = &self.trees[first..first + LANES];
            if !group.iter().all(TreeMeta::lockstep_ok) {
                for j in 0..LANES {
                    sink(first + j, self.leaf_id(first + j, row));
                }
                continue;
            }
            for meta in group {
                meta.check_width(row.len());
            }
            let leaves = if let Some(keys) = keys.get() {
                for meta in group {
                    meta.check_width(keys.len() / 2);
                }
                // SAFETY: `check_width` ran for every tree in the group
                // against the keyed features, and `keys` holds two keys per
                // feature, indexed by `slot / LANES`.
                self.lockstep_leaves(group, |node| unsafe {
                    *keys.get_unchecked(node.slot as usize / LANES)
                })
            } else {
                // SAFETY: `check_width` ran for every tree in the group, so
                // every split feature indexes `row`. The sign flip is `-v`.
                self.lockstep_leaves(group, |node| unsafe {
                    let v = *row.get_unchecked(node.feature());
                    key(f32::from_bits(v.to_bits() ^ node.negate_mask()))
                })
            };
            for (j, &id) in leaves.iter().enumerate() {
                sink(first + j, id as u32);
            }
        }
        for t in full..trees.end {
            sink(t, self.leaf_id(t, row));
        }
    }

    /// The arena leaves one row reaches in the [`LANES`] lockstep trees
    /// `group` (every tree [`TreeMeta::lockstep_ok`] and width-checked), with
    /// `key_of(node)` the row's key for a numeric node's feature and sign.
    #[inline(always)]
    fn lockstep_leaves(
        &self,
        group: &[TreeMeta],
        key_of: impl Fn(&CNode) -> u32,
    ) -> [usize; LANES] {
        let nodes = &self.nodes[..];
        let mut nid = [0usize; LANES];
        let mut depth = 0u32;
        for (n, meta) in nid.iter_mut().zip(group) {
            *n = meta.root as usize;
            depth = depth.max(meta.depth);
        }
        for _ in 0..depth {
            macro_rules! lane {
                ($($j:literal)*) => {$(
                    // SAFETY: as in `walk_block`: `nid[j]` is always an arena
                    // node id (the root, then children `next_numeric`
                    // produced).
                    let node = unsafe { nodes.get_unchecked(nid[$j]) };
                    nid[$j] = Self::next_numeric(node, key_of(node));
                )*};
            }
            lane!(0 1 2 3 4 5 6 7 8 9 10 11 12 13 14 15);
        }
        nid
    }

    /// Original leaf ids of one dense `row` in trees `0..out.len()`, written
    /// to `out[t]`.
    pub(crate) fn original_leaf_ids_for_row(&self, row: &[f32], out: &mut [u32]) {
        self.walk_row(row, 0..out.len(), |t, leaf| out[t] = self.original_id(leaf));
    }

    /// `out[scalar_tree_output(t, parallel, k)] += weight(t) * leaf_value(row,
    /// tree t)` for the trees `trees` of one dense `row`, where
    /// `k = out.len()` and `parallel` is the number of consecutive trees per
    /// output (`num_parallel_tree`).
    pub(crate) fn accumulate_row(
        &self,
        row: &[f32],
        trees: std::ops::Range<usize>,
        parallel: usize,
        weight: impl Fn(usize) -> f32,
        out: &mut [f32],
    ) {
        let k = out.len();
        self.walk_row(row, trees, |t, leaf| {
            out[scalar_tree_output(t, parallel, k)] += weight(t) * self.leaf_value(leaf);
        });
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::tree::{ChildLeaf, SplitRule};

    /// Manual isolated staging benchmark; run only in release mode.
    /// The destination keeps its allocation, as prediction's block worker does.
    #[test]
    #[ignore = "manual fill_lanes timing; do not run alongside other CPU work"]
    fn profile_fill_lanes() {
        use std::hint::black_box;
        use std::time::Instant;

        let iterations: u32 = std::env::var("HESSBOOST_LANES_ITERS")
            .map_or(Ok(1000), |value| value.parse())
            .expect("HESSBOOST_LANES_ITERS must be a positive integer");
        assert!(iterations > 0);
        for columns in [30, 256, 1024] {
            let rows: Vec<f32> = (0..256 * columns)
                .map(|i| {
                    if i % 37 == 0 {
                        f32::NAN
                    } else {
                        (i % 1009) as f32 * 0.001 - 0.5
                    }
                })
                .collect();
            let mut lanes = Vec::new();
            fill_lanes(&mut lanes, &rows, columns);
            let reference = lanes.clone();
            let mut seconds = Vec::new();
            for _ in 0..7 {
                let start = Instant::now();
                for _ in 0..iterations {
                    fill_lanes(black_box(&mut lanes), black_box(&rows), columns);
                    black_box(&lanes);
                }
                seconds.push(start.elapsed().as_secs_f64() / f64::from(iterations));
                assert_eq!(lanes, reference);
            }
            println!(
                "{}",
                serde_json::json!({
                    "operation": "fill_lanes", "rows": 256, "columns": columns,
                    "iterations": iterations, "seconds_per_call": seconds,
                    "destination_capacity": lanes.capacity(),
                })
            );
        }
    }

    #[test]
    fn row_keys_match_both_scalar_signs() {
        let mut row = [0.0; 173];
        for (i, v) in row.iter_mut().enumerate() {
            *v = f32::from_bits((i as u32).wrapping_mul(2_654_435_761));
        }
        row[..8].copy_from_slice(&[
            -0.0,
            0.0,
            f32::NAN,
            f32::from_bits(0xff80_0001),
            f32::INFINITY,
            f32::NEG_INFINITY,
            f32::from_bits(1),
            -f32::from_bits(1),
        ]);
        let mut keys = RowKeys::<512>::new(&row, row.len(), true);
        for (&v, pair) in row.iter().zip(keys.get().unwrap().as_chunks::<2>().0) {
            assert_eq!(*pair, [key(v), key(-v)]);
        }
    }

    #[test]
    fn tiled_lanes_match_scalar_keys_across_boundaries() {
        let probes = [
            f32::NEG_INFINITY,
            -f32::MAX,
            -f32::MIN_POSITIVE,
            -f32::from_bits(1),
            -0.0,
            0.0,
            f32::from_bits(1),
            f32::MIN_POSITIVE,
            f32::MAX,
            f32::INFINITY,
            f32::NAN,
            f32::from_bits(0xFFC0_1234),
            f32::from_bits(0x7F80_0001),
        ];
        // Retain the same destination across growing and shrinking blocks:
        // stale scratch or destination values must not leak into a new tile.
        let mut lanes = vec![u32::MAX; 4096];
        for n_cols in [1, 15, 16, 17, 30, 31, 32, 33, 63, 64, 65, 256, 1024] {
            for n_rows in [0, 1, 15, 16, 17, 31, 32, 33, 256, 257, 16] {
                let rows: Vec<f32> = (0..n_rows * n_cols)
                    .map(|i| {
                        if i % 2 == 0 {
                            probes[(i / 2 + n_rows + n_cols) % probes.len()]
                        } else {
                            f32::from_bits((i as u32).wrapping_mul(2_654_435_761))
                        }
                    })
                    .collect();
                fill_lanes(&mut lanes, &rows, n_cols);
                let groups = n_rows / LANES;
                assert_eq!(lanes.len(), groups * FEATURE_LANES * n_cols);
                for g in 0..groups {
                    for feature in 0..n_cols {
                        for lane in 0..LANES {
                            let value = rows[(g * LANES + lane) * n_cols + feature];
                            let slot = (g * n_cols + feature) * FEATURE_LANES + lane;
                            assert_eq!(lanes[slot], key(value));
                            assert_eq!(lanes[slot + LANES], key(-value));
                        }
                    }
                }
            }
        }
    }

    #[test]
    fn selected_lanes_match_scalar_walks_and_reuse() {
        let probes = [
            f32::NEG_INFINITY,
            -f32::MAX,
            -f32::MIN_POSITIVE,
            -f32::from_bits(1),
            -0.0,
            0.0,
            f32::from_bits(1),
            f32::MIN_POSITIVE,
            1.0,
            2.0,
            3.0,
            3.5,
            f32::MAX,
            f32::INFINITY,
            f32::NAN,
            f32::from_bits(0xFFC0_1234),
            f32::from_bits(0x7F80_0001),
        ];
        // Poison unused slots and retain the destination across different
        // forests, widths, block sizes, values, and sign selections. Only
        // selected slots may be read, even by parked leaf self-loops.
        let mut lanes = vec![u32::MAX; 4096];
        for n_cols in [65, 256, 1024] {
            let mut trees = vec![RegTree::with_root(1.0)];
            for default_left in [false, true] {
                let mut numeric = RegTree::with_root(1.0);
                let (l, _) = numeric.expand(
                    0,
                    SplitRule::numeric(n_cols as u32 - 2, 0.0, default_left),
                    ChildLeaf::new(-1.0, 1.0),
                    ChildLeaf::new(1.0, 1.0),
                );
                numeric.expand(
                    l,
                    SplitRule::numeric(3, f32::MIN_POSITIVE, !default_left),
                    ChildLeaf::new(-0.3, 1.0),
                    ChildLeaf::new(0.7, 1.0),
                );
                trees.push(numeric);
                let mut categorical = RegTree::with_root(1.0);
                categorical.expand(
                    0,
                    SplitRule::categorical(n_cols as u32 - 1, &[0, 2, 3], default_left),
                    ChildLeaf::new(-0.7, 1.0),
                    ChildLeaf::new(0.3, 1.0),
                );
                trees.push(categorical);
            }
            // A symmetric tree reads its level slots outside the ordinary
            // per-node walker; use a feature/sign no other tree reads.
            let mut symmetric = RegTree::with_root(1.0);
            let children = symmetric.expand(
                0,
                SplitRule::numeric(5, 0.0, false),
                ChildLeaf::new(0.0, 1.0),
                ChildLeaf::new(0.0, 1.0),
            );
            for child in [children.0, children.1] {
                symmetric.expand(
                    child,
                    SplitRule::numeric(7, 1.0, true),
                    ChildLeaf::new(-0.1, 1.0),
                    ChildLeaf::new(0.9, 1.0),
                );
            }
            trees.push(symmetric);
            let symmetric_index = trees.len() - 1;
            // Deep, asymmetric trees take the early-exit keyed walker.
            let mut deep = RegTree::with_root(1.0);
            let mut node = 0;
            for level in 0..=MAX_FIXED_DEPTH {
                node = deep
                    .expand(
                        node,
                        SplitRule::numeric(11, level as f32 - 8.0, level % 2 == 0),
                        ChildLeaf::new(-0.13, 1.0),
                        ChildLeaf::new(0.23, 1.0),
                    )
                    .0;
            }
            trees.push(deep);
            let forest = CompactForest::from_trees(&trees);
            assert!(forest.is_symmetric(symmetric_index));
            assert!(!forest.trees[trees.len() - 1].lockstep_ok());
            let slots = forest.selected_lane_slots(n_cols).unwrap();
            assert_eq!(slots[0], 0, "include the leaf self-loop's slot");
            assert!(slots.windows(2).all(|pair| pair[0] < pair[1]));
            let cat_slot = (n_cols as u32 - 1) * FEATURE_LANES as u32;
            assert!(slots.contains(&cat_slot));
            assert!(!slots.contains(&(cat_slot + LANES as u32)));
            assert!(forest.selected_lane_slots(64).is_none());
            for n_rows in [0, 1, 15, 16, 17, 31, 32, 33, 256, 257, 16] {
                let values: Vec<f32> = (0..n_rows * n_cols)
                    .map(|i| probes[(i + i / n_cols + n_rows) % probes.len()])
                    .collect();
                fill_selected_lanes(&mut lanes, n_cols, n_rows, slots, f32::NAN, |r| {
                    &values[r * n_cols..]
                });
                let groups = n_rows / LANES;
                assert_eq!(lanes.len(), groups * FEATURE_LANES * n_cols);
                for (g, group) in lanes.chunks_exact(FEATURE_LANES * n_cols).enumerate() {
                    for &slot in slots {
                        let slot = slot as usize;
                        for lane in 0..LANES {
                            let value = values[(g * LANES + lane) * n_cols + slot / FEATURE_LANES];
                            let value = if slot & LANES == 0 { value } else { -value };
                            assert_eq!(group[slot + lane], key(value));
                        }
                    }
                }
                let block = LaneBlock {
                    lanes: &lanes,
                    tail: &values[groups * LANES * n_cols..],
                    n_cols,
                    rows: n_rows,
                };
                for (t, tree) in trees.iter().enumerate() {
                    let mut ids = vec![u32::MAX; n_rows];
                    let mut margins = vec![0.17; n_rows];
                    forest.original_leaf_ids(t, block, &mut ids, 1);
                    forest.accumulate(t, block, -0.37, &mut margins, 1);
                    for (r, row) in values.chunks_exact(n_cols).enumerate() {
                        let leaf = tree.leaf_id_dense(row, f32::NAN);
                        assert_eq!(ids[r] as usize, leaf);
                        assert_eq!(
                            margins[r].to_bits(),
                            (0.17 + -0.37 * tree.node(leaf).leaf_value).to_bits()
                        );
                    }
                }
            }
        }
    }

    #[test]
    fn selected_lane_slots_keep_dense_usage_on_the_tiled_path() {
        let stump = |feature| {
            let mut tree = RegTree::with_root(1.0);
            tree.expand(
                0,
                SplitRule::numeric(feature, 0.0, true),
                ChildLeaf::new(-1.0, 1.0),
                ChildLeaf::new(1.0, 1.0),
            );
            tree
        };
        // Thirty-one positive split slots plus the leaf self-loop: the
        // largest selected plan at 65 columns, but never at 64 columns.
        let mut trees: Vec<RegTree> = (1..32).map(stump).collect();
        let forest = CompactForest::from_trees(&trees);
        assert!(forest.lane_slots.get().is_none());
        assert!(forest.selected_lane_slots(64).is_none());
        assert!(
            forest.lane_slots.get().is_none(),
            "narrow rows never build a plan"
        );
        assert!(forest.selected_lane_slots(65).is_some());
        assert_eq!(forest.lane_slots.get().unwrap().len(), 32);
        trees.push(stump(32));
        let forest = CompactForest::from_trees(&trees);
        assert!(forest.selected_lane_slots(65).is_none());
        assert_eq!(forest.lane_slots.get().unwrap().len(), 33);
        assert!(forest.selected_lane_slots(66).is_some());
    }

    #[test]
    fn selected_lane_slot_discovery_matches_sorted_nodes() {
        let stump = |feature, default_left, categorical| {
            let mut tree = RegTree::with_root(1.0);
            let split = if categorical {
                SplitRule::categorical(feature, &[1, 3], default_left)
            } else {
                SplitRule::numeric(feature, 0.0, default_left)
            };
            tree.expand(
                0,
                split,
                ChildLeaf::new(-1.0, 1.0),
                ChildLeaf::new(1.0, 1.0),
            );
            tree
        };
        // Feature/sign pairs straddle every kind of bitmap word boundary;
        // repeat them heavily, as a deep forest does, without growing span.
        let mut repeated = Vec::new();
        for _ in 0..16 {
            for feature in [0, 1, 31, 32, 33, 63, 64, 127, 255, 256, 511, 1023] {
                repeated.push(stump(feature, true, false));
                repeated.push(stump(feature, false, false));
                repeated.push(stump(feature, false, true));
            }
        }
        for (trees, bitmap) in [
            (Vec::new(), false),
            (vec![RegTree::with_root(1.0); 64], true),
            (repeated, true),
            // Two words fit the three-node vector's rounded byte budget;
            // three words do not. Both paths must match the sorted oracle.
            (vec![stump(63, false, false)], true),
            (vec![stump(64, false, false)], false),
            (
                vec![
                    stump(MAX_SLOT_FEATURE, false, false),
                    stump(MAX_SLOT_FEATURE, false, true),
                    stump(1, true, false),
                ],
                false,
            ),
        ] {
            let forest = CompactForest::from_trees(&trees);
            assert_eq!(forest.lane_slot_bitmap_words().is_some(), bitmap);
            if let Some(words) = forest.lane_slot_bitmap_words() {
                assert!(words <= forest.nodes.len().div_ceil(2));
            }
            let mut expected: Vec<u32> = forest.nodes.iter().map(|node| node.slot).collect();
            expected.sort_unstable();
            expected.dedup();
            assert_eq!(forest.collect_lane_slots(), expected);
            if !trees.is_empty() {
                assert_eq!(expected[0], 0, "retain the leaf self-loop's slot");
            }
        }
    }

    fn tree() -> RegTree {
        // Root splits on f0 < 0.5 (missing left); left child splits on f1 < 2
        // (missing right) into leaves -1 / 1; right child is leaf 5.
        let mut t = RegTree::with_root(1.0);
        let (l, _r) = t.expand(
            0,
            SplitRule::numeric(0, 0.5, true),
            ChildLeaf::new(0.0, 1.0),
            ChildLeaf::new(5.0, 1.0),
        );
        t.expand(
            l,
            SplitRule::numeric(1, 2.0, false),
            ChildLeaf::new(-1.0, 1.0),
            ChildLeaf::new(1.0, 1.0),
        );
        t
    }

    #[test]
    fn matches_reference_walk() {
        let t = tree();
        let f = CompactForest::from_trees(std::slice::from_ref(&t));
        assert_eq!(f.trees[0].depth, 2);
        let rows: Vec<[f32; 2]> = vec![
            [0.1, 1.0],
            [0.1, 3.0],
            [0.9, 0.0],
            [f32::NAN, 1.0],
            [f32::NAN, f32::NAN],
            [0.1, f32::NAN],
        ];
        let flat: Vec<f32> = rows.iter().flatten().copied().collect();
        let mut out = vec![0u32; rows.len()];
        let block = LaneBlock {
            lanes: &[],
            tail: &flat,
            n_cols: 2,
            rows: rows.len(),
        };
        f.original_leaf_ids(0, block, &mut out, 1);
        for (r, row) in rows.iter().enumerate() {
            let want = t.leaf_id_dense(row, f32::NAN);
            assert_eq!(out[r] as usize, want, "row {r}");
            let leaf = f.leaf_id(0, row);
            assert_eq!(f.original_id(leaf) as usize, want);
            assert_eq!(f.leaf_value(leaf), t.node(want).leaf_value);
        }
    }

    #[test]
    fn lockstep_matches_scalar_on_full_blocks() {
        let t = tree();
        let f = CompactForest::from_trees(&[t]);
        let n = 3 * LANES + 5;
        let block: Vec<f32> = (0..n * 2)
            .map(|i| {
                if i % 7 == 0 {
                    f32::NAN
                } else {
                    (i % 5) as f32 * 0.3
                }
            })
            .collect();
        let (lanes, tail) = split_lanes(&block, 2);
        let mut ids = vec![0u32; n * 3];
        let rows = LaneBlock {
            lanes: &lanes,
            tail,
            n_cols: 2,
            rows: n,
        };
        f.original_leaf_ids(0, rows, &mut ids[1..], 3);
        let mut acc = vec![0.5f32; n * 2];
        f.accumulate(0, rows, 2.0, &mut acc, 2);
        for r in 0..n {
            let leaf = f.leaf_id(0, &block[r * 2..r * 2 + 2]);
            assert_eq!(ids[r * 3 + 1], f.original_id(leaf));
            assert_eq!(acc[r * 2], 0.5 + 2.0 * f.leaf_value(leaf));
            assert_eq!(acc[r * 2 + 1], 0.5);
        }
    }

    #[test]
    fn tree_lockstep_matches_per_tree_walk() {
        // 2 full lane groups plus a remainder, with a categorical tree forcing
        // one group onto the fallback path.
        let mut trees: Vec<RegTree> = (0..2 * LANES + 3)
            .map(|i| {
                let mut t = RegTree::with_root(1.0);
                let (l, _r) = t.expand(
                    0,
                    SplitRule::numeric(i as u32 % 3, 0.1 * i as f32, i % 2 == 0),
                    ChildLeaf::new(0.0, 1.0),
                    ChildLeaf::new(1.0, 1.0),
                );
                t.expand(
                    l,
                    SplitRule::numeric(1, 0.5, i % 4 == 0),
                    ChildLeaf::new(-1.0, 1.0),
                    ChildLeaf::new(2.0, 1.0),
                );
                t
            })
            .collect();
        let mut cat = RegTree::with_root(1.0);
        cat.expand(
            0,
            SplitRule::categorical(2, &[1, 3], false),
            ChildLeaf::new(-1.0, 1.0),
            ChildLeaf::new(1.0, 1.0),
        );
        trees[LANES + 1] = cat;
        let f = CompactForest::from_trees(&trees);
        let row = [0.7f32, f32::NAN, 3.0];
        let mut out = vec![0u32; trees.len()];
        f.original_leaf_ids_for_row(&row, &mut out);
        // An offset range shifts the lockstep groups off the lane boundary;
        // pairs of consecutive trees share an output (`parallel = 2`).
        let mut acc = vec![0.25f32; 3];
        f.accumulate_row(&row, 3..trees.len(), 2, |t| 1.0 + t as f32, &mut acc);
        let mut want_acc = vec![0.25f32; 3];
        for (t, tree) in trees.iter().enumerate() {
            let want = tree.leaf_id_dense(&row, f32::NAN);
            assert_eq!(out[t] as usize, want, "tree {t}");
            if t >= 3 {
                want_acc[(t / 2) % 3] += (1.0 + t as f32) * tree.node(want).leaf_value;
            }
        }
        assert_eq!(acc, want_acc);
    }

    #[test]
    fn categorical_membership() {
        for default_left in [true, false] {
            let mut t = RegTree::with_root(1.0);
            t.expand(
                0,
                SplitRule::categorical(0, &[2, 5], default_left),
                ChildLeaf::new(-1.0, 1.0),
                ChildLeaf::new(1.0, 1.0),
            );
            // A preceding tree with its own categories shifts the pool.
            let mut first = RegTree::with_root(1.0);
            first.expand(
                0,
                SplitRule::categorical(0, &[9], true),
                ChildLeaf::new(0.0, 1.0),
                ChildLeaf::new(0.0, 1.0),
            );
            let f = CompactForest::from_trees(&[first, t.clone()]);
            assert!(f.trees[1].has_categorical);
            for v in [0.0f32, 2.0, 5.0, 7.0, f32::NAN] {
                let want = t.leaf_id_dense(&[v], f32::NAN);
                let got = f.leaf_id(1, &[v]);
                assert_eq!(f.original_id(got) as usize, want, "v={v} dl={default_left}");
                assert_eq!(f.leaf_value(got), t.node(want).leaf_value);
            }
        }
    }

    /// The 8-byte arena takes ordinary numeric trees and refuses one whose
    /// threshold is `NaN`: its key is `0`, where the walk's float compare
    /// (`v > NaN`, false for everything) would disagree with the CPU's key
    /// compare (`key_of(v) > 0`, true for everything but a missing value).
    #[cfg(any(
        all(target_os = "macos", feature = "metal"),
        all(target_os = "linux", feature = "cuda")
    ))]
    #[test]
    fn arena8_keeps_nan_thresholds_on_the_wide_arena() {
        let mut ordinary = RegTree::with_root(1.0);
        let (l, r) = ordinary.expand(
            0,
            SplitRule::numeric(0, 1.5, false),
            ChildLeaf::new(0.0, 1.0),
            ChildLeaf::new(1.0, 1.0),
        );
        ordinary.expand(
            l,
            SplitRule::numeric(1, -1.5, true),
            ChildLeaf::new(2.0, 1.0),
            ChildLeaf::new(3.0, 1.0),
        );
        ordinary.expand(
            r,
            SplitRule::numeric(1, 0.0, true),
            ChildLeaf::new(4.0, 1.0),
            ChildLeaf::new(5.0, 1.0),
        );
        let arena = CompactForest::from_trees(&[ordinary])
            .gpu_arena8(|_| false)
            .expect("an ordinary numeric tree fits the 8-byte arena");
        assert_eq!(arena.roots, vec![0]);
        assert_eq!(arena.words.len() / 2, 7, "every node is uploaded");

        let mut nan = RegTree::with_root(1.0);
        let (l, r) = nan.expand(
            0,
            SplitRule::numeric(0, f32::NAN, false),
            ChildLeaf::new(0.0, 1.0),
            ChildLeaf::new(1.0, 1.0),
        );
        nan.expand(
            l,
            SplitRule::numeric(1, 1.0, true),
            ChildLeaf::new(2.0, 1.0),
            ChildLeaf::new(3.0, 1.0),
        );
        nan.expand(
            r,
            SplitRule::numeric(1, 2.0, true),
            ChildLeaf::new(4.0, 1.0),
            ChildLeaf::new(5.0, 1.0),
        );
        assert!(
            CompactForest::from_trees(&[nan])
                .gpu_arena8(|_| false)
                .is_none(),
            "a NaN threshold must keep the wide arena"
        );
    }

    #[test]
    fn keys_order_like_floats_and_isolate_missing() {
        let values = [
            f32::NEG_INFINITY,
            -f32::MAX,
            -1.5,
            -f32::MIN_POSITIVE,
            -0.0,
            0.0,
            f32::from_bits(1),
            2.0,
            f32::MAX,
            f32::INFINITY,
        ];
        for (i, &a) in values.iter().enumerate() {
            for &b in &values[i..] {
                assert_eq!(key(a) > key(b), a > b, "{a} vs {b}");
                assert_eq!(key(a) == key(b), a == b, "{a} vs {b}");
            }
            // The GPU's 8-byte walk stores `unkey`s and compares floats, so
            // the recovered values must order exactly as the keys do.
            for &b in &values {
                assert_eq!(
                    unkey(key(a)) > unkey(key(b)),
                    key(a) > key(b),
                    "{a} vs {b} after unkey"
                );
            }
            // A missing value is unordered against every threshold, so the
            // walk's `>` takes the left child, exactly as key `0` does.
            assert!(f32::NAN.partial_cmp(&unkey(key(a))).is_none(), "missing");
            assert!(key(a) > key(f32::NAN), "{a} must key above missing");
            assert!((key(f32::NAN) <= key(a)), "missing never compares greater");
            assert!(unkey(key(a)) == a, "{a} round trip");
        }
        assert_eq!(key(f32::NAN), 0);
        assert_eq!(key(-f32::NAN), 0);
        assert!(unkey(0).is_nan());
        assert_eq!(key(f32::INFINITY), LEAF_KEY);
    }

    #[test]
    fn boundary_values_match_reference_in_every_path() {
        // Thresholds at zero, negative, and large magnitudes, with both
        // missing directions, so mirrored nodes read negated keys and ties at
        // the threshold are exercised from both sides.
        let mut trees = Vec::new();
        for (cond, default_left) in [
            (0.0f32, true),
            (0.0, false),
            (-1.5, true),
            (-1.5, false),
            (f32::MAX, true),
            (-f32::MAX, false),
            (f32::MIN_POSITIVE, false),
        ] {
            let mut t = RegTree::with_root(1.0);
            let (l, r) = t.expand(
                0,
                SplitRule::numeric(0, cond, default_left),
                ChildLeaf::new(0.0, 1.0),
                ChildLeaf::new(0.0, 1.0),
            );
            t.expand(
                l,
                SplitRule::numeric(1, cond, !default_left),
                ChildLeaf::new(-1.0, 1.0),
                ChildLeaf::new(1.0, 1.0),
            );
            t.expand(
                r,
                SplitRule::numeric(1, -cond, default_left),
                ChildLeaf::new(2.0, 1.0),
                ChildLeaf::new(3.0, 1.0),
            );
            trees.push(t);
        }
        let f = CompactForest::from_trees(&trees);
        let probes = [
            f32::NEG_INFINITY,
            -f32::MAX,
            -1.5,
            -f32::from_bits(f32::MIN_POSITIVE.to_bits() + 1),
            -f32::MIN_POSITIVE,
            -0.0,
            0.0,
            f32::MIN_POSITIVE,
            1.5,
            f32::MAX,
            f32::INFINITY,
            f32::NAN,
        ];
        // Every (f0, f1) pair plus one odd row, so the block has full lane
        // groups and a tail.
        let mut rows: Vec<f32> = vec![0.5, -0.5];
        for &a in &probes {
            for &b in &probes {
                rows.extend_from_slice(&[a, b]);
            }
        }
        let n = rows.len() / 2;
        assert!(!n.is_multiple_of(LANES), "layout must exercise a tail");
        let (lanes, tail) = split_lanes(&rows, 2);
        let block = LaneBlock {
            lanes: &lanes,
            tail,
            n_cols: 2,
            rows: n,
        };
        for (t, tree) in trees.iter().enumerate() {
            let mut ids = vec![0u32; n];
            f.original_leaf_ids(t, block, &mut ids, 1);
            for r in 0..n {
                let row = &rows[r * 2..r * 2 + 2];
                let want = tree.leaf_id_dense(row, f32::NAN);
                assert_eq!(ids[r] as usize, want, "tree {t} row {row:?} (block)");
                let leaf = f.leaf_id(t, row);
                assert_eq!(f.original_id(leaf) as usize, want, "tree {t} row {row:?}");
                let mut per_tree = vec![0u32; trees.len()];
                f.original_leaf_ids_for_row(row, &mut per_tree);
                assert_eq!(per_tree[t] as usize, want, "tree {t} row {row:?} (row)");
            }
        }
    }

    #[test]
    fn infinite_mirrored_threshold_is_not_mistaken_for_a_leaf() {
        // `v < -inf` with missing values right is stored as `-v > +inf`, whose
        // key equals a leaf's; the early-exit walkers must still descend.
        let mut t = RegTree::with_root(1.0);
        t.expand(
            0,
            SplitRule::numeric(0, f32::NEG_INFINITY, false),
            ChildLeaf::new(-1.0, 1.0),
            ChildLeaf::new(1.0, 1.0),
        );
        let f = CompactForest::from_trees(std::slice::from_ref(&t));
        for v in [f32::NEG_INFINITY, -1.0, 0.0, 1.0, f32::INFINITY, f32::NAN] {
            let want = t.leaf_id_dense(&[v], f32::NAN);
            assert_eq!(f.original_id(f.leaf_id(0, &[v])) as usize, want, "v={v}");
            let mut out = [0u32];
            f.original_leaf_ids_for_row(&[v], &mut out);
            assert_eq!(out[0] as usize, want, "v={v} (row)");
        }
    }
}
