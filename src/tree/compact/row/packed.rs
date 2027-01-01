//! AArch64 single-row walk for shallow numeric ensembles. Store eight
//! complete trees level by level. At level `d` the nodes of tree `j`
//! occupy `j * 2^d .. (j + 1) * 2^d`. The child in the next level is
//! `2 * index + decision`, including the transition to the leaf array.
//! One load gives both the threshold and the slot of the row key. The
//! low half indexes the key with `uxtw`, the high half is compared with
//! a shift in the `cmp` instruction. The compare's carry is the decision.
//!
//! Store each `weight * leaf` once. The row sum still starts from the
//! intercept and adds the requested trees in order, including a partial
//! first or last group. A full depth-four tree costs 184 bytes here
//! versus 154 in the general row layout.

use super::{CHUNK, INLINE_KEYS, MAX_PADDING, NumericTest, RowKeys, depth_within};
use crate::tree::RegTree;
use std::ops::Range;

const LEVELS: usize = 4;
const MAX_NODES: usize = (1 << (LEVELS + 1)) - 1;

/// The single-row layout for an unshrunk, single-output forest.
#[derive(Debug, Clone)]
pub(crate) struct PackedForest {
    depth: usize,
    features: usize,
    splits: Vec<u64>,
    leaves: Vec<f32>,
}

impl PackedForest {
    /// Require a single depth specialization for the whole walk. Bound
    /// the padding, including any unused lanes of the last group, by the
    /// number of nodes in the source trees.
    pub(crate) fn new(trees: &[RegTree], weight: impl Fn(usize) -> f32) -> Option<Self> {
        if trees.len() < CHUNK {
            return None;
        }
        let mut depth = 0;
        let mut features = 0;
        let mut nodes = 0;
        for tree in trees {
            if tree.is_vector_leaf()
                || tree.linear_leaves().is_some()
                || tree.num_nodes() > MAX_NODES
            {
                return None;
            }
            depth = depth.max(depth_within(tree, 0, LEVELS)?);
            nodes += tree.num_nodes();
            for n in tree.nodes().iter().filter(|n| !n.is_leaf()) {
                if n.is_categorical || n.split_feature as usize >= INLINE_KEYS / 2 {
                    return None;
                }
                features = features.max(n.split_feature as usize + 1);
            }
        }
        let stride = 1 << depth;
        let padded = trees.len().next_multiple_of(CHUNK);
        if depth == 0 || padded * (2 * stride - 1) > MAX_PADDING * nodes {
            return None;
        }
        let mut layout = Self {
            depth,
            features,
            splits: vec![0; padded * (stride - 1)],
            leaves: vec![0.; padded * stride],
        };
        for (i, tree) in trees.iter().enumerate() {
            layout.place(tree, weight(i), 0, i / CHUNK * CHUNK, i % CHUNK, 0);
        }
        Some(layout)
    }

    fn place(
        &mut self,
        tree: &RegTree,
        weight: f32,
        id: usize,
        first: usize,
        lane: usize,
        level: usize,
    ) {
        let n = tree.node(id);
        let stride = 1 << self.depth;
        if n.is_leaf() {
            // All descendants hold the same value: the zero splits below
            // this leaf (slot zero) can take either direction.
            let count = stride >> level;
            let start = first * stride + lane * count;
            self.leaves[start..start + count].fill(weight * n.leaf_value);
            return;
        }
        let test = NumericTest::of(n);
        let slot = 2 * n.split_feature + u32::from(test.mirrored);
        // Key > threshold iff key >= threshold + 1. Even key(+inf)
        // leaves space for this increment.
        let at = first * (stride - 1) + ((1 << level) - 1) * CHUNK + lane;
        self.splits[at] = (u64::from(test.key + 1) << 32) | u64::from(slot);
        let (a, b) = test.children(n);
        self.place(tree, weight, a as usize, first, lane * 2, level + 1);
        self.place(tree, weight, b as usize, first, lane * 2 + 1, level + 1);
    }

    /// `range` is in trees, after resolving the iteration range.
    pub(crate) fn margin(&self, row: &[f32], range: Range<usize>, base: f32) -> f32 {
        if range.is_empty() {
            return base;
        }
        assert!(row.len() >= self.features);
        let mut storage = RowKeys::<INLINE_KEYS>::new(row, self.features, true);
        let keys = storage.get().expect("packed features fit on the stack");
        match self.depth {
            1 => self.walk_depth::<1>(keys, range, base),
            2 => self.walk_depth::<2>(keys, range, base),
            3 => self.walk_depth::<3>(keys, range, base),
            4 => self.walk_depth::<4>(keys, range, base),
            _ => unreachable!(),
        }
    }

    #[inline(always)]
    fn walk_depth<const D: usize>(&self, keys: &[u32], range: Range<usize>, mut sum: f32) -> f32 {
        assert_eq!(keys.len(), 2 * self.features);
        let stride = 1 << D;
        for g in range.start / CHUNK..range.end.div_ceil(CHUNK) {
            let first = g * CHUNK;
            let splits = &self.splits[first * (stride - 1)..][..CHUNK * (stride - 1)];
            let leaves = &self.leaves[first * stride..][..CHUNK * stride];
            let mut at: [usize; CHUNK] = std::array::from_fn(|j| j);
            for d in 0..D {
                let start = ((1 << d) - 1) * CHUNK;
                for a in &mut at {
                    // SAFETY: index j starts at j; doubling and adding a bit
                    // keeps it within level d's CHUNK * 2^d entries. `new`
                    // checked every split feature against the keyed width.
                    let (split, v) = unsafe {
                        let split = *splits.get_unchecked(start + *a);
                        (split, *keys.get_unchecked(split as u32 as usize))
                    };
                    *a = child(*a, split, v);
                }
            }
            // SAFETY: after D steps each index is in its tree's stride.
            let values = at.map(|i| unsafe { *leaves.get_unchecked(i) });
            if first < range.start || first + CHUNK > range.end {
                for t in first.max(range.start)..(first + CHUNK).min(range.end) {
                    sum += values[t - first];
                }
            } else {
                for v in values {
                    sum += v;
                }
            }
        }
        sum
    }
}

/// `2 * index + (key >= (split >> 32))`. Keep each dependent step to
/// two instructions, without extracting the threshold into a register.
#[inline(always)]
fn child(index: usize, split: u64, key: u32) -> usize {
    let child: usize;
    // SAFETY: register-only unsigned compare and add with carry.
    unsafe {
        std::arch::asm!(
            "cmp {key}, {split}, lsr #32",
            "adc {child}, {index}, {index}",
            key = in(reg) u64::from(key), split = in(reg) split,
            index = in(reg) index, child = lateout(reg) child,
            options(pure, nomem, nostack),
        );
    }
    child
}
