#[cfg(not(feature = "std"))]
use alloc::vec::Vec;
use core::mem::MaybeUninit;
use core::slice;

use plonky2_maybe_rayon::*;
use serde::{Deserialize, Serialize};

use crate::hash::hash_types::{HashOut, RichField};
use crate::hash::merkle_proofs::MerkleProof;
use crate::iop::challenger::Challenger;
use crate::plonk::config::{GenericHashOut, Hasher};
use crate::util::log2_strict;

/// The Merkle cap of height `h` of a Merkle tree is the `h`-th layer (from the root) of the tree.
/// It can be used in place of the root to verify Merkle paths, which are `h` elements shorter.
#[derive(Clone, Debug, Serialize, Deserialize, Eq, PartialEq)]
#[serde(bound = "")]
// TODO: Change H to GenericHashOut<F>, since this only cares about the hash, not the hasher.
pub struct MerkleCap<F: RichField, H: Hasher<F>>(pub Vec<H::Hash>);

impl<F: RichField, H: Hasher<F>> Default for MerkleCap<F, H> {
    fn default() -> Self {
        Self(Vec::new())
    }
}

impl<F: RichField, H: Hasher<F>> MerkleCap<F, H> {
    pub fn len(&self) -> usize {
        self.0.len()
    }

    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }

    pub fn height(&self) -> usize {
        log2_strict(self.len())
    }

    pub fn flatten(&self) -> Vec<F> {
        self.0.iter().flat_map(|&h| h.to_vec()).collect()
    }

    pub fn digest(&self) -> HashOut<F> {
        let mut challenger = Challenger::<F, H>::new();
        challenger.observe_element(F::from_canonical_usize(self.len()));
        challenger.observe_cap(self);
        challenger.get_hash()
    }
}

#[derive(Clone, Debug, Eq, PartialEq)]
pub struct MerkleTree<F: RichField, H: Hasher<F>> {
    /// The data in the leaves of the Merkle tree.
    pub leaves: Vec<Vec<F>>,

    /// The digests in the tree. Consists of `cap.len()` sub-trees, each corresponding to one
    /// element in `cap`. Each subtree is contiguous and located at
    /// `digests[digests.len() / cap.len() * i..digests.len() / cap.len() * (i + 1)]`.
    /// Within each subtree, siblings are stored next to each other. The layout is,
    /// left_child_subtree || left_child_digest || right_child_digest || right_child_subtree, where
    /// left_child_digest and right_child_digest are H::Hash and left_child_subtree and
    /// right_child_subtree recurse. Observe that the digest of a node is stored by its _parent_.
    /// Consequently, the digests of the roots are not stored here (they can be found in `cap`).
    pub digests: Vec<H::Hash>,

    /// The Merkle cap.
    pub cap: MerkleCap<F, H>,
}

impl<F: RichField, H: Hasher<F>> Default for MerkleTree<F, H> {
    fn default() -> Self {
        Self {
            leaves: Vec::new(),
            digests: Vec::new(),
            cap: MerkleCap::default(),
        }
    }
}

pub(crate) fn capacity_up_to_mut<T>(v: &mut Vec<T>, len: usize) -> &mut [MaybeUninit<T>] {
    assert!(v.capacity() >= len);
    let v_ptr = v.as_mut_ptr().cast::<MaybeUninit<T>>();
    unsafe {
        // SAFETY: `v_ptr` is a valid pointer to a buffer of length at least `len`. Upon return, the
        // lifetime will be bound to that of `v`. The underlying memory will not be deallocated as
        // we hold the sole mutable reference to `v`. The contents of the slice may be
        // uninitialized, but the `MaybeUninit` makes it safe.
        slice::from_raw_parts_mut(v_ptr, len)
    }
}

/// Subtrees with at most this many leaves hash with a plain serial recursion;
/// below this size the rayon `join` task-spawn overhead outweighs the work.
const SUBTREE_PARALLEL_CUTOFF: usize = 1 << 6;

pub(crate) fn fill_subtree<F: RichField, H: Hasher<F>>(
    digests_buf: &mut [MaybeUninit<H::Hash>],
    leaves: &[Vec<F>],
) -> H::Hash {
    assert_eq!(leaves.len(), digests_buf.len() / 2 + 1);
    if leaves.len() <= SUBTREE_PARALLEL_CUTOFF {
        fill_subtrees_serial::<F, H>(digests_buf, leaves, leaves.len())[0]
    } else {
        // Layout is: left recursive output || left child digest
        //             || right child digest || right recursive output.
        // Split `digests_buf` into the two recursive outputs (slices) and two child digests
        // (references).
        let (left_digests_buf, right_digests_buf) = digests_buf.split_at_mut(digests_buf.len() / 2);
        let (left_digest_mem, left_digests_buf) = left_digests_buf.split_last_mut().unwrap();
        let (right_digest_mem, right_digests_buf) = right_digests_buf.split_first_mut().unwrap();
        // Split `leaves` between both children.
        let (left_leaves, right_leaves) = leaves.split_at(leaves.len() / 2);

        let (left_digest, right_digest) = plonky2_maybe_rayon::join(
            || fill_subtree::<F, H>(left_digests_buf, left_leaves),
            || fill_subtree::<F, H>(right_digests_buf, right_leaves),
        );

        left_digest_mem.write(left_digest);
        right_digest_mem.write(right_digest);
        H::two_to_one(left_digest, right_digest)
    }
}

/// Serial twin of `fill_subtree` for neighbouring subtrees of `subtree_leaves_len` leaves each:
/// same buffer layout and digests, one root per subtree. Hashes level by level across all the
/// subtrees, so the hasher can batch even when each subtree is tiny.
fn fill_subtrees_serial<F: RichField, H: Hasher<F>>(
    digests_buf: &mut [MaybeUninit<H::Hash>],
    leaves: &[Vec<F>],
    subtree_leaves_len: usize,
) -> Vec<H::Hash> {
    let subtree_digests_len = 2 * (subtree_leaves_len - 1);
    let mut level = H::hash_or_noop_batch(leaves);
    // The callers mark the buffers as initialized, so a hasher that returns too few digests must
    // not get past this function.
    assert_eq!(level.len(), leaves.len());
    for height in 0..log2_strict(subtree_leaves_len) {
        let subtree_pairs = subtree_leaves_len >> (height + 1);
        for (i, pair) in level.as_chunks::<2>().0.iter().enumerate() {
            let (subtree, pair_index) = (i / subtree_pairs, i % subtree_pairs);
            // Same position as `siblings_index` in `merkle_tree_prove`, times two.
            let left = subtree * subtree_digests_len
                + 2 * ((pair_index << (height + 1)) + (1 << height) - 1);
            digests_buf[left].write(pair[0]);
            digests_buf[left + 1].write(pair[1]);
        }
        level = H::two_to_one_batch(&level);
        assert_eq!(level.len(), leaves.len() >> (height + 1));
    }
    level
}

pub(crate) fn fill_digests_buf<F: RichField, H: Hasher<F>>(
    digests_buf: &mut [MaybeUninit<H::Hash>],
    cap_buf: &mut [MaybeUninit<H::Hash>],
    leaves: &[Vec<F>],
    cap_height: usize,
) {
    // Special case of a tree that's all cap. The usual case will panic because we'll try to split
    // an empty slice into chunks of `0`. (We would not need this if there was a way to split into
    // `blah` chunks as opposed to chunks _of_ `blah`.)
    if digests_buf.is_empty() {
        debug_assert_eq!(cap_buf.len(), leaves.len());
        cap_buf
            .par_iter_mut()
            .zip(leaves)
            .for_each(|(cap_buf, leaf)| {
                cap_buf.write(H::hash_or_noop(leaf));
            });
        return;
    }

    let subtree_digests_len = digests_buf.len() >> cap_height;
    let subtree_leaves_len = leaves.len() >> cap_height;
    if subtree_leaves_len < SUBTREE_PARALLEL_CUTOFF {
        let subtrees = SUBTREE_PARALLEL_CUTOFF / subtree_leaves_len;
        digests_buf
            .par_chunks_mut(subtrees * subtree_digests_len)
            .zip(cap_buf.par_chunks_mut(subtrees))
            .zip(leaves.par_chunks(SUBTREE_PARALLEL_CUTOFF))
            .for_each(|((digests, roots_buf), leaves)| {
                let roots = fill_subtrees_serial::<F, H>(digests, leaves, subtree_leaves_len);
                for (root_buf, root) in roots_buf.iter_mut().zip(roots) {
                    root_buf.write(root);
                }
            });
        return;
    }

    let digests_chunks = digests_buf.par_chunks_exact_mut(subtree_digests_len);
    let leaves_chunks = leaves.par_chunks_exact(subtree_leaves_len);
    assert_eq!(digests_chunks.len(), cap_buf.len());
    assert_eq!(digests_chunks.len(), leaves_chunks.len());
    digests_chunks.zip(cap_buf).zip(leaves_chunks).for_each(
        |((subtree_digests, subtree_cap), subtree_leaves)| {
            // We have `1 << cap_height` sub-trees, one for each entry in `cap`. They are totally
            // independent, so we schedule one task for each. `digests_buf` and `leaves` are split
            // into `1 << cap_height` slices, one for each sub-tree.
            subtree_cap.write(fill_subtree::<F, H>(subtree_digests, subtree_leaves));
        },
    );
}

pub(crate) fn merkle_tree_prove<F: RichField, H: Hasher<F>>(
    leaf_index: usize,
    leaves_len: usize,
    cap_height: usize,
    digests: &[H::Hash],
) -> Vec<H::Hash> {
    let num_layers = log2_strict(leaves_len) - cap_height;
    debug_assert_eq!(leaf_index >> (cap_height + num_layers), 0);

    let digest_len = 2 * (leaves_len - (1 << cap_height));
    assert_eq!(digest_len, digests.len());

    let digest_tree: &[H::Hash] = {
        let tree_index = leaf_index >> num_layers;
        let tree_len = digest_len >> cap_height;
        &digests[tree_len * tree_index..tree_len * (tree_index + 1)]
    };

    // Mask out high bits to get the index within the sub-tree.
    let mut pair_index = leaf_index & ((1 << num_layers) - 1);
    (0..num_layers)
        .map(|i| {
            let parity = pair_index & 1;
            pair_index >>= 1;

            // The layers' data is interleaved as follows:
            // [layer 0, layer 1, layer 0, layer 2, layer 0, layer 1, layer 0, layer 3, ...].
            // Each of the above is a pair of siblings.
            // `pair_index` is the index of the pair within layer `i`.
            // The index of that the pair within `digests` is
            // `pair_index * 2 ** (i + 1) + (2 ** i - 1)`.
            let siblings_index = (pair_index << (i + 1)) + (1 << i) - 1;
            // We have an index for the _pair_, but we want the index of the _sibling_.
            // Double the pair index to get the index of the left sibling. Conditionally add `1`
            // if we are to retrieve the right sibling.
            let sibling_index = 2 * siblings_index + (1 - parity);
            digest_tree[sibling_index]
        })
        .collect()
}

impl<F: RichField, H: Hasher<F>> MerkleTree<F, H> {
    pub fn new(leaves: Vec<Vec<F>>, cap_height: usize) -> Self {
        let log2_leaves_len = log2_strict(leaves.len());
        assert!(
            cap_height <= log2_leaves_len,
            "cap_height={cap_height} should be at most log2(leaves.len())={log2_leaves_len}"
        );

        let num_digests = 2 * (leaves.len() - (1 << cap_height));
        let mut digests = Vec::with_capacity(num_digests);

        let len_cap = 1 << cap_height;
        let mut cap = Vec::with_capacity(len_cap);

        let digests_buf = capacity_up_to_mut(&mut digests, num_digests);
        let cap_buf = capacity_up_to_mut(&mut cap, len_cap);
        fill_digests_buf::<F, H>(digests_buf, cap_buf, &leaves[..], cap_height);

        unsafe {
            // SAFETY: `fill_digests_buf` and `cap` initialized the spare capacity up to
            // `num_digests` and `len_cap`, resp.
            digests.set_len(num_digests);
            cap.set_len(len_cap);
        }

        Self {
            leaves,
            digests,
            cap: MerkleCap(cap),
        }
    }

    pub fn get(&self, i: usize) -> &[F] {
        &self.leaves[i]
    }

    /// Create a Merkle proof from a leaf index.
    pub fn prove(&self, leaf_index: usize) -> MerkleProof<F, H> {
        let cap_height = log2_strict(self.cap.len());
        let siblings =
            merkle_tree_prove::<F, H>(leaf_index, self.leaves.len(), cap_height, &self.digests);

        MerkleProof { siblings }
    }
}

#[cfg(test)]
pub(crate) mod tests {
    use anyhow::Result;

    use super::*;
    use crate::field::extension::Extendable;
    use crate::hash::merkle_proofs::verify_merkle_proof_to_cap;
    use crate::plonk::config::{GenericConfig, PoseidonGoldilocksConfig};

    pub(crate) fn random_data<F: RichField>(n: usize, k: usize) -> Vec<Vec<F>> {
        (0..n).map(|_| F::rand_vec(k)).collect()
    }

    fn verify_all_leaves<
        F: RichField + Extendable<D>,
        C: GenericConfig<D, F = F>,
        const D: usize,
    >(
        leaves: Vec<Vec<F>>,
        cap_height: usize,
    ) -> Result<()> {
        let tree = MerkleTree::<F, C::Hasher>::new(leaves.clone(), cap_height);
        for (i, leaf) in leaves.into_iter().enumerate() {
            let proof = tree.prove(i);
            verify_merkle_proof_to_cap(leaf, i, &tree.cap, &proof)?;
        }
        Ok(())
    }

    /// Every tree shape against one built with scalar hashes only, straight from the layout that
    /// `MerkleTree::digests` documents.
    #[test]
    fn digests_match_scalar_recursion() {
        type H = <PoseidonGoldilocksConfig as GenericConfig<2>>::Hasher;
        type F = <PoseidonGoldilocksConfig as GenericConfig<2>>::F;
        type Digest = <H as Hasher<F>>::Hash;

        fn subtree(leaves: &[Vec<F>]) -> (Vec<Digest>, Digest) {
            if leaves.len() == 1 {
                return (vec![], H::hash_or_noop(&leaves[0]));
            }
            let (left, right) = leaves.split_at(leaves.len() / 2);
            let ((mut digests, left), (right_digests, right)) = (subtree(left), subtree(right));
            digests.extend([left, right]);
            digests.extend(right_digests);
            (digests, H::two_to_one(left, right))
        }

        for log_n in 0..=9 {
            for cap_height in 0..=log_n {
                for width in [3, 8, 13] {
                    let leaves = random_data::<F>(1 << log_n, width);
                    let tree = MerkleTree::<F, H>::new(leaves.clone(), cap_height);
                    let (digests, cap): (Vec<_>, Vec<_>) = leaves
                        .chunks(leaves.len() >> cap_height)
                        .map(subtree)
                        .unzip();
                    assert_eq!(
                        tree.digests,
                        digests.concat(),
                        "{log_n} {cap_height} {width}"
                    );
                    assert_eq!(tree.cap.0, cap, "{log_n} {cap_height} {width}");
                }
            }
        }
    }

    #[test]
    #[should_panic]
    fn test_cap_height_too_big() {
        const D: usize = 2;
        type C = PoseidonGoldilocksConfig;
        type F = <C as GenericConfig<D>>::F;

        let log_n = 8;
        let cap_height = log_n + 1; // Should panic if `cap_height > len_n`.

        let leaves = random_data::<F>(1 << log_n, 7);
        let _ = MerkleTree::<F, <C as GenericConfig<D>>::Hasher>::new(leaves, cap_height);
    }

    #[test]
    fn test_cap_height_eq_log2_len() -> Result<()> {
        const D: usize = 2;
        type C = PoseidonGoldilocksConfig;
        type F = <C as GenericConfig<D>>::F;

        let log_n = 8;
        let n = 1 << log_n;
        let leaves = random_data::<F>(n, 7);

        verify_all_leaves::<F, C, D>(leaves, log_n)?;

        Ok(())
    }

    #[test]
    fn test_merkle_trees() -> Result<()> {
        const D: usize = 2;
        type C = PoseidonGoldilocksConfig;
        type F = <C as GenericConfig<D>>::F;

        let log_n = 8;
        let n = 1 << log_n;
        let leaves = random_data::<F>(n, 7);

        verify_all_leaves::<F, C, D>(leaves, 1)?;

        Ok(())
    }
}

#[cfg(test)]
mod cutoff_tests {
    use super::*;
    use crate::field::goldilocks_field::GoldilocksField;
    use crate::field::types::Field;
    use crate::hash::poseidon::PoseidonHash;

    fn full_parallel_reference<F: RichField, H: Hasher<F>>(
        digests_buf: &mut [MaybeUninit<H::Hash>],
        leaves: &[Vec<F>],
    ) -> H::Hash {
        assert_eq!(leaves.len(), digests_buf.len() / 2 + 1);
        if digests_buf.is_empty() {
            // Base case: single leaf
            H::hash_or_noop(&leaves[0])
        } else {
            // Layout is: left recursive output || left child digest
            //             || right child digest || right recursive output.
            // Split `digests_buf` into the two recursive outputs (slices) and two child digests
            // (references).
            let (left_digests_buf, right_digests_buf) =
                digests_buf.split_at_mut(digests_buf.len() / 2);
            let (left_digest_mem, left_digests_buf) = left_digests_buf.split_last_mut().unwrap();
            let (right_digest_mem, right_digests_buf) =
                right_digests_buf.split_first_mut().unwrap();
            // Split `leaves` between both children.
            let (left_leaves, right_leaves) = leaves.split_at(leaves.len() / 2);

            let (left_digest, right_digest) = plonky2_maybe_rayon::join(
                || full_parallel_reference::<F, H>(left_digests_buf, left_leaves),
                || full_parallel_reference::<F, H>(right_digests_buf, right_leaves),
            );

            left_digest_mem.write(left_digest);
            right_digest_mem.write(right_digest);
            H::two_to_one(left_digest, right_digest)
        }
    }

    #[test]
    fn cutoff_preserves_digests_and_initializes_every_slot() {
        type F = crate::field::goldilocks_field::GoldilocksField;
        type H = crate::hash::poseidon::PoseidonHash;
        for lg_n in 0..=9 {
            let n = 1usize << lg_n;
            for width in [0, 1, 4, 7, 12] {
                let leaves: Vec<Vec<F>> = (0..n)
                    .map(|i| {
                        (0..width)
                            .map(|j| F::from_canonical_usize(i * 17 + j))
                            .collect()
                    })
                    .collect();
                let mut expected = vec![MaybeUninit::new(H::hash_no_pad(&[])); 2 * (n - 1)];
                let mut actual = vec![MaybeUninit::new(H::hash_no_pad(&[F::ONE])); 2 * (n - 1)];
                let expected_root = full_parallel_reference::<F, H>(&mut expected, &leaves);
                let actual_root = fill_subtree::<F, H>(&mut actual, &leaves);
                assert_eq!(actual_root, expected_root);
                for (actual, expected) in actual.iter().zip(&expected) {
                    // SAFETY: both buffers were initialized with valid sentinel hashes before filling.
                    assert_eq!(unsafe { actual.assume_init() }, unsafe {
                        expected.assume_init()
                    });
                }
            }
        }
    }

    /// A hasher whose batches come back too short.
    #[derive(Copy, Clone, Debug, Eq, PartialEq)]
    struct ShortBatchHasher;

    impl<F: RichField> Hasher<F> for ShortBatchHasher {
        const HASH_SIZE: usize = <PoseidonHash as Hasher<F>>::HASH_SIZE;
        type Hash = <PoseidonHash as Hasher<F>>::Hash;
        type Permutation = <PoseidonHash as Hasher<F>>::Permutation;

        fn hash_no_pad(input: &[F]) -> Self::Hash {
            PoseidonHash::hash_no_pad(input)
        }

        fn two_to_one(left: Self::Hash, right: Self::Hash) -> Self::Hash {
            <PoseidonHash as Hasher<F>>::two_to_one(left, right)
        }

        fn two_to_one_batch(_nodes: &[Self::Hash]) -> Vec<Self::Hash> {
            Vec::new()
        }
    }

    #[test]
    #[should_panic]
    fn short_batch_never_reads_uninitialized_digests() {
        MerkleTree::<GoldilocksField, ShortBatchHasher>::new(
            vec![vec![GoldilocksField::ONE; 8]; 4],
            0,
        );
    }
}
