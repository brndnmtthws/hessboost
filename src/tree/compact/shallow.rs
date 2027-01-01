//! Evaluate the two subtrees of each shallow numeric split across a group
//! of rows, then select their results lane by lane. The comparisons read
//! contiguous keys and are independent, so they vectorize. The extra reads
//! outweigh this advantage as depth increases.

use super::{CNode, CompactForest, FEATURE_LANES, LANES, TreeMeta};

/// The larger the tree, the more groups it takes to amortize loading
/// every split and leaf into a complete tree for this block.
pub(super) fn applies(meta: TreeMeta, rows: usize) -> bool {
    !meta.has_categorical
        && match meta.depth {
            1 | 2 => rows >= LANES,
            3 => rows >= 2 * LANES,
            4 => rows >= 8 * LANES,
            _ => false,
        }
}

trait Subtree {
    fn load(nodes: &[CNode], id: u32) -> Self;
    fn values(&self, group: &[[u32; LANES]]) -> [f32; LANES];
}

impl Subtree for f32 {
    #[inline(always)]
    fn load(nodes: &[CNode], id: u32) -> Self {
        f32::from_bits(nodes[id as usize].aux)
    }

    #[inline(always)]
    fn values(&self, _: &[[u32; LANES]]) -> [f32; LANES] {
        [*self; LANES]
    }
}

struct Split<T> {
    slot: u32,
    key: u32,
    first: T,
    second: T,
}

impl<T: Subtree> Subtree for Split<T> {
    #[inline(always)]
    fn load(nodes: &[CNode], id: u32) -> Self {
        let node = &nodes[id as usize];
        // A leaf above the last level repeats on both sides.
        let second = node.left + u32::from(!CompactForest::is_leaf(node, id));
        Self {
            slot: node.slot,
            key: node.key,
            first: T::load(nodes, node.left),
            second: T::load(nodes, second),
        }
    }

    #[inline(always)]
    fn values(&self, group: &[[u32; LANES]]) -> [f32; LANES] {
        let mut a = self.first.values(group);
        let b = self.second.values(group);
        // SAFETY: `accumulate` checks the tree's maximum
        // feature against the group width before loading the tree. Each
        // numeric slot addresses one full run of LANES keys of that
        // feature; a repeated leaf reads slot zero.
        let keys = unsafe { group.get_unchecked(self.slot as usize / LANES) };
        for j in 0..LANES {
            a[j] = if keys[j] > self.key { b[j] } else { a[j] };
        }
        a
    }
}

fn add<T: Subtree>(tree: &T, lanes: &[u32], group_len: usize, weight: f32, out: &mut [f32]) {
    for (group, dst) in lanes
        .chunks_exact(group_len)
        .zip(out.as_chunks_mut::<LANES>().0)
    {
        let values = tree.values(group.as_chunks::<LANES>().0);
        for j in 0..LANES {
            dst[j] += weight * values[j];
        }
    }
}

pub(super) fn accumulate(
    nodes: &[CNode],
    meta: TreeMeta,
    lanes: &[u32],
    group_len: usize,
    weight: f32,
    out: &mut [f32],
) {
    type One = Split<f32>;
    type Two = Split<One>;
    type Three = Split<Two>;
    type Four = Split<Three>;
    meta.check_width(group_len / FEATURE_LANES);
    let root = meta.root;
    match meta.depth {
        1 => add(&One::load(nodes, root), lanes, group_len, weight, out),
        2 => add(&Two::load(nodes, root), lanes, group_len, weight, out),
        3 => add(&Three::load(nodes, root), lanes, group_len, weight, out),
        4 => add(&Four::load(nodes, root), lanes, group_len, weight, out),
        _ => unreachable!(),
    }
}
