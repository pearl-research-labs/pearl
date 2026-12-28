//! Prover-only batch-tree row injection. The default constructor keeps the original path.

#[cfg(not(feature = "std"))]
use alloc::vec::Vec;

use super::BatchMerkleTree;
use crate::hash::hash_types::{RichField, NUM_HASH_OUT_ELTS};
use crate::plonk::config::{GenericHashOut, Hasher};
use plonky2_maybe_rayon::{
    IndexedParallelIterator, MaybeIntoParIter, MaybeParChunks, MaybeParIter, ParallelIterator,
};

impl<F: RichField, H: Hasher<F>> BatchMerkleTree<F, H> {
    /// Builds the same tree with parallel prover row injection and disposal.
    pub(crate) fn new_prover(leaves: Vec<Vec<Vec<F>>>, cap_height: usize) -> Self {
        Self::new_with_options::<true>(leaves, cap_height)
    }
}

pub(super) fn inject_at_equal_height<F: RichField, H: Hasher<F>>(
    cap: &[H::Hash],
    rows: &[Vec<F>],
) -> Vec<H::Hash> {
    // Chunks of a few SIMD lane groups, so the hasher can batch.
    cap.par_chunks(32)
        .zip(rows.par_chunks(32))
        .flat_map_iter(|(hashes, rows)| {
            let inputs = hashes
                .iter()
                .zip(rows)
                .map(|(hash, row)| (hash.to_vec(), row));
            let digest_len = hashes[0].to_vec().len();
            if digest_len == NUM_HASH_OUT_ELTS && rows.iter().all(|row| row.len() == digest_len) {
                // The usual case, a digest per row: fixed-size inputs, no second allocation.
                let inputs: Vec<[F; 2 * NUM_HASH_OUT_ELTS]> = inputs
                    .map(|(fields, row)| {
                        let mut input = [F::ZERO; 2 * NUM_HASH_OUT_ELTS];
                        input[..NUM_HASH_OUT_ELTS].copy_from_slice(&fields);
                        input[NUM_HASH_OUT_ELTS..].copy_from_slice(row);
                        input
                    })
                    .collect();
                H::hash_or_noop_batch(&inputs)
            } else {
                let inputs: Vec<Vec<F>> = inputs
                    .map(|(mut fields, row)| {
                        fields.extend(row);
                        fields
                    })
                    .collect();
                H::hash_or_noop_batch(&inputs)
            }
        })
        .collect()
}

pub(super) fn inject_rows<F: RichField, H: Hasher<F>>(
    cap: &[H::Hash],
    rows: &[Vec<F>],
) -> Vec<Vec<F>> {
    cap.par_iter()
        .with_min_len(1 << 13)
        .zip(rows)
        .map(|(hash, row)| {
            let mut fields = Vec::with_capacity(NUM_HASH_OUT_ELTS + row.len());
            fields.extend(hash.to_vec());
            fields.extend(row);
            fields
        })
        .collect()
}

pub(super) fn drop_rows<F: RichField>(rows: Vec<Vec<F>>) {
    rows.into_par_iter().with_min_len(1 << 13).for_each(drop);
}

#[cfg(test)]
mod tests {
    #[cfg(not(feature = "std"))]
    use alloc::vec;

    use super::*;
    use crate::field::goldilocks_field::GoldilocksField as F;
    use crate::field::types::Field;

    #[test]
    fn prover_tree_matches_original_constructor() {
        fn check<H: Hasher<F>>() {
            let mut layouts = vec![
                vec![(5, 0)],
                vec![(5, 0), (3, 3), (2, 4)],
                vec![(5, 0), (5, 3), (3, 4), (3, 7), (2, 1)],
            ];
            for width in [0, 3, 4, 7] {
                layouts.push(vec![(3, 4), (3, width)]);
            }
            for layout in layouts {
                let leaves: Vec<Vec<Vec<F>>> = layout
                    .iter()
                    .enumerate()
                    .map(|(group, &(height, width))| {
                        (0..1 << height)
                            .map(|row| {
                                (0..width)
                                    .map(|column| {
                                        F::from_canonical_usize(group * 1000 + row * 10 + column)
                                    })
                                    .collect()
                            })
                            .collect()
                    })
                    .collect();
                for cap in 0..=layout.last().unwrap().0 {
                    let tree = BatchMerkleTree::<F, H>::new_prover(leaves.clone(), cap);
                    assert_eq!(tree, BatchMerkleTree::<F, H>::new(leaves.clone(), cap));
                    if layout.len() == 2 && layout.iter().all(|&(height, _)| height == cap) {
                        let expected: Vec<_> = leaves[0]
                            .iter()
                            .zip(&leaves[1])
                            .map(|(first, second)| {
                                let mut fields = H::hash_or_noop(first).to_vec();
                                fields.extend(second);
                                H::hash_or_noop(&fields)
                            })
                            .collect();
                        assert_eq!(tree.cap.0, expected);
                        assert!(tree.digests.is_empty());
                    }
                }
            }
        }
        check::<crate::hash::poseidon::PoseidonHash>();
        check::<crate::hash::keccak::KeccakHash<32>>();
    }
}
