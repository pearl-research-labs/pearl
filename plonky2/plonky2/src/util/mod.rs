//! Utility module for helper methods and plonky2 serialization logic.

#[cfg(not(feature = "std"))]
use alloc::vec::Vec;

use plonky2_maybe_rayon::*;
#[doc(inline)]
pub use plonky2_util::*;

use crate::field::extension::{Extendable, FieldExtension};
use crate::field::polynomial::{PolynomialCoeffs, PolynomialValues};
use crate::field::types::Field;
use crate::hash::hash_types::RichField;

pub(crate) mod context_tree;
pub mod fft_par;
pub(crate) mod partial_products;
pub mod reducing;
pub mod serialization;
pub mod strided_view;
pub mod timing;

pub(crate) fn transpose_poly_values<F: Field>(polys: Vec<PolynomialValues<F>>) -> Vec<Vec<F>> {
    let poly_values = polys.into_iter().map(|p| p.values).collect::<Vec<_>>();
    transpose(&poly_values)
}

pub fn transpose<T: Send + Sync + Copy>(matrix: &[Vec<T>]) -> Vec<Vec<T>> {
    let len = matrix[0].len();
    (0..len)
        .into_par_iter()
        .map(|i| matrix.iter().map(|row| row[i]).collect())
        .collect()
}

/// Fused transpose + row bit-reversal:
/// `out[reverse_bits(j, log2(n))][i] = matrix[i][j]` for `matrix` of shape
/// `[rows][n]` with `n` a power of two — exactly
/// `reverse_index_bits_in_place(&mut transpose(matrix))`, as one blocked pass.
///
/// The two-step form gathers each output row from `rows` distinct cache lines,
/// then re-streams the whole matrix for the bit-reversal. Here input point
/// `j = h*CB + r` maps to output row `rev(r) * (n/CB) + rev(h)`, so each input
/// block `h` is a run of `CB` *contiguous* elements in every input row and
/// produces `CB` complete, disjoint output rows: parallel tasks need no
/// synchronization and the matrix streams through memory exactly once.
pub fn transpose_bitrev<T: Send + Sync + Copy>(matrix: &[Vec<T>]) -> Vec<Vec<T>> {
    let rows = matrix.len();
    debug_assert!(rows > 0);
    let n = matrix[0].len();
    debug_assert!(n.is_power_of_two());
    if rows == 0 || n == 0 {
        return Vec::new();
    }
    let lb = n.trailing_zeros() as usize;

    // Block width: 64 elements = 512B = 8 cache lines per input row chunk.
    const CB: usize = 64;
    let cb = CB.min(n);
    let num_blocks = n / cb;
    let lb_cb = cb.trailing_zeros() as usize;

    let mut out: Vec<Vec<T>> = (0..n).map(|_| Vec::new()).collect();

    // SAFETY wrapper: the pointer is only used to write disjoint rows. The
    // method (not a direct field access) makes closures capture the whole
    // wrapper, so `Sync` applies despite the raw pointer inside.
    struct OutPtr<T>(*mut Vec<T>);
    unsafe impl<T> Sync for OutPtr<T> {}
    impl<T> OutPtr<T> {
        #[inline]
        unsafe fn write_row(&self, idx: usize, row: Vec<T>) {
            *self.0.add(idx) = row;
        }
    }
    let out_ptr = OutPtr(out.as_mut_ptr());

    (0..num_blocks).into_par_iter().for_each(|h| {
        // Output rows owned by block h:
        // {rev_cb(r) * num_blocks + rev_hi(h) : r in 0..cb} — a bijective
        // cover of 0..n, so tasks write disjoint rows.
        let rev_hi = reverse_bits(h, lb - lb_cb);
        for r in 0..cb {
            let out_idx = reverse_bits(r, lb_cb) * num_blocks + rev_hi;
            let j = h * cb + r;
            // Gather the j-th element of every input row into this output row.
            let row: Vec<T> = matrix.iter().map(|m| m[j]).collect();
            unsafe {
                // SAFETY: `out_idx` < n and disjoint across tasks; `out`
                // outlives the parallel scope and is not read until after.
                out_ptr.write_row(out_idx, row);
            }
        }
    });
    out
}

/// Evaluate multiple polynomials at multiple points.
///
/// A polynomial is stored as its coefficients `c`, and its value at `x` is
/// `c[0] + c[1]*x + c[2]*x^2 + ...`, i.e. the dot product of `c` with `[1, x, x^2, ...]`.
/// The powers of each point are computed once and reused for every polynomial, and each dot
/// product is a `lazy_dot`.
///
/// Returns `ret: Vec<Vec<F>>` indexed as `ret[point_idx][poly_idx]`.
pub(crate) fn evaluate_polynomials_at_points<F: RichField>(
    polynomials: &[PolynomialCoeffs<F>],
    points: &[F],
) -> Vec<Vec<F>> {
    if polynomials.is_empty() {
        return vec![vec![]; points.len()];
    }
    let len = max_len(polynomials);
    let powers: Vec<Vec<u64>> = points.par_iter().map(|&x| powers_u64(x, len)).collect();
    let evals_per_poly: Vec<Vec<F>> = polynomials
        .par_iter()
        .map(|poly| powers.iter().map(|pw| lazy_dot(&poly.coeffs, pw)).collect())
        .collect();

    transpose(&evals_per_poly)
}

/// Evaluate multiple base-field polynomials at one extension-field point.
///
/// An extension element is stored as `D` base-field values; for `D = 2` it is a pair `[a, b]`
/// meaning `a + b*u`. Adding two elements adds them value by value, and multiplying by a
/// base-field value scales each value. The coefficients are base-field, so with
/// `x^i = [a[i], b[i]]`:
///
/// `p(x) = sum(c[i] * x^i) = [sum(c[i] * a[i]), sum(c[i] * b[i])]`
///
/// So `[1, x, x^2, ...]` is built once (the only extension multiplications) and stored as `D`
/// arrays: all the `a`s, then all the `b`s. Each polynomial is then `D` independent `lazy_dot`s
/// instead of one serial chain of extension multiplications.
pub(crate) fn evaluate_polynomials_at_ext_point<F: RichField + Extendable<D>, const D: usize>(
    polynomials: &[PolynomialCoeffs<F>],
    x: F::Extension,
) -> Vec<F::Extension> {
    let len = max_len(polynomials);
    let mut powers = vec![Vec::with_capacity(len); D];
    let mut power = F::Extension::ONE;
    for _ in 0..len {
        let components = power.to_basefield_array();
        for j in 0..D {
            powers[j].push(components[j].to_noncanonical_u64());
        }
        power *= x;
    }
    polynomials
        .par_iter()
        .map(|poly| {
            F::Extension::from_basefield_array(core::array::from_fn(|i| {
                lazy_dot(&poly.coeffs, &powers[i])
            }))
        })
        .collect()
}

fn max_len<F: Field>(polynomials: &[PolynomialCoeffs<F>]) -> usize {
    polynomials.iter().map(|p| p.len()).max().unwrap_or(0)
}

/// `[1, x, ..., x^(n-1)]` as raw u64s. Values may be non-canonical (>= p); `lazy_dot` reduces
/// at the end.
fn powers_u64<F: RichField>(x: F, n: usize) -> Vec<u64> {
    let mut out = Vec::with_capacity(n);
    let mut p = F::ONE;
    for _ in 0..n {
        out.push(p.to_noncanonical_u64());
        p *= x;
    }
    out
}

/// `sum(coeffs[i] * powers[i]) mod p`, reducing once at the end instead of once per term:
/// - a u64 * u64 product is below 2^128, so a u128 holds it exactly;
/// - adding it to the u128 running sum wraps past 2^128 at most once, so `carries` counts the
///   wraps (+0 or +1 per term);
/// - the exact sum is `carries * 2^128 + lo`, reduced mod p in the last line.
#[inline]
fn lazy_dot<F: RichField>(coeffs: &[F], powers: &[u64]) -> F {
    let (mut lo, mut carries) = (0u128, 0u64);
    for (&c, &p) in coeffs.iter().zip(powers) {
        let (sum, overflow) = lo.overflowing_add(c.to_noncanonical_u64() as u128 * p as u128);
        lo = sum;
        carries += overflow as u64;
    }
    let two_128 = F::from_noncanonical_u128(1 << 64).square();
    F::from_noncanonical_u128(lo) + F::from_noncanonical_u64(carries) * two_128
}

pub(crate) const fn reverse_bits(n: usize, num_bits: usize) -> usize {
    // NB: The only reason we need overflowing_shr() here as opposed
    // to plain '>>' is to accommodate the case n == num_bits == 0,
    // which would become `0 >> 64`. Rust thinks that any shift of 64
    // bits causes overflow, even when the argument is zero.
    n.reverse_bits()
        .overflowing_shr(usize::BITS - num_bits as u32)
        .0
}

/// Returns the field element at position `x_index` in the LDE coset domain of size `2^lde_bits`.
///
/// The domain is the coset `g * <ω>` where `g` is the multiplicative generator and `ω` is a
/// primitive `2^lde_bits`-th root of unity, laid out in bit-reversed order.
pub(crate) fn lde_coset_point<F: RichField>(x_index: usize, lde_bits: usize) -> F {
    F::MULTIPLICATIVE_GROUP_GENERATOR
        * F::primitive_root_of_unity(lde_bits).exp_u64(reverse_bits(x_index, lde_bits) as u64)
}

#[cfg(test)]
pub(crate) fn in_thread_pools(test: impl Fn(usize) + Sync) {
    for threads in [1, 4] {
        plonky2_maybe_rayon::rayon::ThreadPoolBuilder::new()
            .num_threads(threads)
            .build()
            .unwrap()
            .install(|| test(threads));
    }
}

#[cfg(test)]
mod tests {

    #[cfg(not(feature = "std"))]
    use alloc::vec;

    use super::*;
    use crate::field::goldilocks_field::GoldilocksField;
    use crate::field::types::Sample;

    #[test]
    fn test_lazy_dot_wraps() {
        type F = GoldilocksField;
        // Non-canonical u64::MAX inputs make every 128-bit product wrap the running sum.
        let n = 1 << 14;
        let coeffs = vec![GoldilocksField(u64::MAX); n];
        let powers = vec![u64::MAX; n];
        let max = F::from_noncanonical_u64(u64::MAX);
        let term = max * max;
        assert_eq!(
            lazy_dot(&coeffs, &powers),
            term * F::from_canonical_usize(n)
        );
    }

    #[test]
    fn test_evaluate_polynomials_at_points() {
        type F = GoldilocksField;
        let polys: Vec<PolynomialCoeffs<F>> = [0, 1, 7, 8192]
            .iter()
            .map(|&n| PolynomialCoeffs::new(F::rand_vec(n)))
            .collect();
        let points = F::rand_vec(14);
        let evals = evaluate_polynomials_at_points(&polys, &points);
        for (x, row) in points.iter().zip(&evals) {
            let expected: Vec<F> = polys.iter().map(|p| p.eval(*x)).collect();
            assert_eq!(row, &expected);
        }
        assert_eq!(
            evaluate_polynomials_at_points::<F>(&[], &points),
            vec![vec![]; 14]
        );
    }

    #[test]
    fn test_evaluate_polynomials_at_ext_point() {
        type F = GoldilocksField;
        let polys: Vec<PolynomialCoeffs<F>> = [0, 1, 7, 8192]
            .iter()
            .map(|&n| PolynomialCoeffs::new(F::rand_vec(n)))
            .collect();
        let zeta = <F as Extendable<2>>::Extension::rand();
        let expected: Vec<_> = polys
            .iter()
            .map(|p| p.to_extension::<2>().eval(zeta))
            .collect();
        assert_eq!(
            evaluate_polynomials_at_ext_point::<F, 2>(&polys, zeta),
            expected
        );
    }

    #[test]
    fn test_reverse_bits() {
        assert_eq!(reverse_bits(0b0000000000, 10), 0b0000000000);
        assert_eq!(reverse_bits(0b0000000001, 10), 0b1000000000);
        assert_eq!(reverse_bits(0b1000000000, 10), 0b0000000001);
        assert_eq!(reverse_bits(0b00000, 5), 0b00000);
        assert_eq!(reverse_bits(0b01011, 5), 0b11010);
    }

    #[test]
    fn test_transpose_bitrev() {
        // Must equal transpose() followed by reverse_index_bits_in_place().
        let check = |m: &[Vec<u64>]| {
            let mut expected = transpose(m);
            reverse_index_bits_in_place(&mut expected);
            assert_eq!(transpose_bitrev(m), expected);
        };
        // 1x256: single poly, pure bit-reversal.
        let m1: Vec<Vec<u64>> = vec![(0..256u64).collect()];
        check(&m1);
        // 3x256, 5x1024, 237x4096: odd row counts and non-power-of-two widths.
        let m3: Vec<Vec<u64>> = (0..3u64)
            .map(|i| (0..256u64).map(|j| i * 1000 + j).collect())
            .collect();
        check(&m3);
        let m5: Vec<Vec<u64>> = (0..5u64)
            .map(|i| (0..1024u64).map(|j| i * 4096 + j).collect())
            .collect();
        check(&m5);
        let m237: Vec<Vec<u64>> = (0..237u64)
            .map(|i| (0..4096u64).map(|j| i * 65536 + j).collect())
            .collect();
        check(&m237);
    }

    #[test]
    fn test_reverse_index_bits() {
        assert_eq!(reverse_index_bits(&[10, 20, 30, 40]), vec![10, 30, 20, 40]);

        let input256: Vec<u64> = (0..256).collect();
        #[rustfmt::skip]
        let output256: Vec<u64> = vec![
            0x00, 0x80, 0x40, 0xc0, 0x20, 0xa0, 0x60, 0xe0, 0x10, 0x90, 0x50, 0xd0, 0x30, 0xb0, 0x70, 0xf0,
            0x08, 0x88, 0x48, 0xc8, 0x28, 0xa8, 0x68, 0xe8, 0x18, 0x98, 0x58, 0xd8, 0x38, 0xb8, 0x78, 0xf8,
            0x04, 0x84, 0x44, 0xc4, 0x24, 0xa4, 0x64, 0xe4, 0x14, 0x94, 0x54, 0xd4, 0x34, 0xb4, 0x74, 0xf4,
            0x0c, 0x8c, 0x4c, 0xcc, 0x2c, 0xac, 0x6c, 0xec, 0x1c, 0x9c, 0x5c, 0xdc, 0x3c, 0xbc, 0x7c, 0xfc,
            0x02, 0x82, 0x42, 0xc2, 0x22, 0xa2, 0x62, 0xe2, 0x12, 0x92, 0x52, 0xd2, 0x32, 0xb2, 0x72, 0xf2,
            0x0a, 0x8a, 0x4a, 0xca, 0x2a, 0xaa, 0x6a, 0xea, 0x1a, 0x9a, 0x5a, 0xda, 0x3a, 0xba, 0x7a, 0xfa,
            0x06, 0x86, 0x46, 0xc6, 0x26, 0xa6, 0x66, 0xe6, 0x16, 0x96, 0x56, 0xd6, 0x36, 0xb6, 0x76, 0xf6,
            0x0e, 0x8e, 0x4e, 0xce, 0x2e, 0xae, 0x6e, 0xee, 0x1e, 0x9e, 0x5e, 0xde, 0x3e, 0xbe, 0x7e, 0xfe,
            0x01, 0x81, 0x41, 0xc1, 0x21, 0xa1, 0x61, 0xe1, 0x11, 0x91, 0x51, 0xd1, 0x31, 0xb1, 0x71, 0xf1,
            0x09, 0x89, 0x49, 0xc9, 0x29, 0xa9, 0x69, 0xe9, 0x19, 0x99, 0x59, 0xd9, 0x39, 0xb9, 0x79, 0xf9,
            0x05, 0x85, 0x45, 0xc5, 0x25, 0xa5, 0x65, 0xe5, 0x15, 0x95, 0x55, 0xd5, 0x35, 0xb5, 0x75, 0xf5,
            0x0d, 0x8d, 0x4d, 0xcd, 0x2d, 0xad, 0x6d, 0xed, 0x1d, 0x9d, 0x5d, 0xdd, 0x3d, 0xbd, 0x7d, 0xfd,
            0x03, 0x83, 0x43, 0xc3, 0x23, 0xa3, 0x63, 0xe3, 0x13, 0x93, 0x53, 0xd3, 0x33, 0xb3, 0x73, 0xf3,
            0x0b, 0x8b, 0x4b, 0xcb, 0x2b, 0xab, 0x6b, 0xeb, 0x1b, 0x9b, 0x5b, 0xdb, 0x3b, 0xbb, 0x7b, 0xfb,
            0x07, 0x87, 0x47, 0xc7, 0x27, 0xa7, 0x67, 0xe7, 0x17, 0x97, 0x57, 0xd7, 0x37, 0xb7, 0x77, 0xf7,
            0x0f, 0x8f, 0x4f, 0xcf, 0x2f, 0xaf, 0x6f, 0xef, 0x1f, 0x9f, 0x5f, 0xdf, 0x3f, 0xbf, 0x7f, 0xff,
        ];
        assert_eq!(reverse_index_bits(&input256[..]), output256);
    }

    #[test]
    fn test_reverse_index_bits_in_place_trivial() {
        let mut arr1: Vec<u64> = vec![10];
        reverse_index_bits_in_place(&mut arr1);
        assert_eq!(arr1, vec![10]);

        let mut arr2: Vec<u64> = vec![10, 20];
        reverse_index_bits_in_place(&mut arr2);
        assert_eq!(arr2, vec![10, 20]);
    }

    #[test]
    fn test_reverse_index_bits_in_place_small() {
        let mut arr4: Vec<u64> = vec![10, 20, 30, 40];
        reverse_index_bits_in_place(&mut arr4);
        assert_eq!(arr4, vec![10, 30, 20, 40]);

        let mut arr256: Vec<u64> = (0..256).collect();
        #[rustfmt::skip]
        let output256: Vec<u64> = vec![
            0x00, 0x80, 0x40, 0xc0, 0x20, 0xa0, 0x60, 0xe0, 0x10, 0x90, 0x50, 0xd0, 0x30, 0xb0, 0x70, 0xf0,
            0x08, 0x88, 0x48, 0xc8, 0x28, 0xa8, 0x68, 0xe8, 0x18, 0x98, 0x58, 0xd8, 0x38, 0xb8, 0x78, 0xf8,
            0x04, 0x84, 0x44, 0xc4, 0x24, 0xa4, 0x64, 0xe4, 0x14, 0x94, 0x54, 0xd4, 0x34, 0xb4, 0x74, 0xf4,
            0x0c, 0x8c, 0x4c, 0xcc, 0x2c, 0xac, 0x6c, 0xec, 0x1c, 0x9c, 0x5c, 0xdc, 0x3c, 0xbc, 0x7c, 0xfc,
            0x02, 0x82, 0x42, 0xc2, 0x22, 0xa2, 0x62, 0xe2, 0x12, 0x92, 0x52, 0xd2, 0x32, 0xb2, 0x72, 0xf2,
            0x0a, 0x8a, 0x4a, 0xca, 0x2a, 0xaa, 0x6a, 0xea, 0x1a, 0x9a, 0x5a, 0xda, 0x3a, 0xba, 0x7a, 0xfa,
            0x06, 0x86, 0x46, 0xc6, 0x26, 0xa6, 0x66, 0xe6, 0x16, 0x96, 0x56, 0xd6, 0x36, 0xb6, 0x76, 0xf6,
            0x0e, 0x8e, 0x4e, 0xce, 0x2e, 0xae, 0x6e, 0xee, 0x1e, 0x9e, 0x5e, 0xde, 0x3e, 0xbe, 0x7e, 0xfe,
            0x01, 0x81, 0x41, 0xc1, 0x21, 0xa1, 0x61, 0xe1, 0x11, 0x91, 0x51, 0xd1, 0x31, 0xb1, 0x71, 0xf1,
            0x09, 0x89, 0x49, 0xc9, 0x29, 0xa9, 0x69, 0xe9, 0x19, 0x99, 0x59, 0xd9, 0x39, 0xb9, 0x79, 0xf9,
            0x05, 0x85, 0x45, 0xc5, 0x25, 0xa5, 0x65, 0xe5, 0x15, 0x95, 0x55, 0xd5, 0x35, 0xb5, 0x75, 0xf5,
            0x0d, 0x8d, 0x4d, 0xcd, 0x2d, 0xad, 0x6d, 0xed, 0x1d, 0x9d, 0x5d, 0xdd, 0x3d, 0xbd, 0x7d, 0xfd,
            0x03, 0x83, 0x43, 0xc3, 0x23, 0xa3, 0x63, 0xe3, 0x13, 0x93, 0x53, 0xd3, 0x33, 0xb3, 0x73, 0xf3,
            0x0b, 0x8b, 0x4b, 0xcb, 0x2b, 0xab, 0x6b, 0xeb, 0x1b, 0x9b, 0x5b, 0xdb, 0x3b, 0xbb, 0x7b, 0xfb,
            0x07, 0x87, 0x47, 0xc7, 0x27, 0xa7, 0x67, 0xe7, 0x17, 0x97, 0x57, 0xd7, 0x37, 0xb7, 0x77, 0xf7,
            0x0f, 0x8f, 0x4f, 0xcf, 0x2f, 0xaf, 0x6f, 0xef, 0x1f, 0x9f, 0x5f, 0xdf, 0x3f, 0xbf, 0x7f, 0xff,
        ];
        reverse_index_bits_in_place(&mut arr256);
        assert_eq!(arr256, output256);
    }

    #[test]
    fn test_reverse_index_bits_in_place_big_even() {
        let mut arr: Vec<u64> = (0..1 << 16).collect();
        let target = reverse_index_bits(&arr);
        reverse_index_bits_in_place(&mut arr);
        assert_eq!(arr, target);
        reverse_index_bits_in_place(&mut arr);
        let range: Vec<u64> = (0..1 << 16).collect();
        assert_eq!(arr, range);
    }

    #[test]
    fn test_reverse_index_bits_in_place_big_odd() {
        let mut arr: Vec<u64> = (0..1 << 17).collect();
        let target = reverse_index_bits(&arr);
        reverse_index_bits_in_place(&mut arr);
        assert_eq!(arr, target);
        reverse_index_bits_in_place(&mut arr);
        let range: Vec<u64> = (0..1 << 17).collect();
        assert_eq!(arr, range);
    }
}
