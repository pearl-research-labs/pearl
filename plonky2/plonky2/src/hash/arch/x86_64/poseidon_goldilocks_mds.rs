//! Poseidon's width-12 MDS layer on every lane of a packed Goldilocks state.
//!
//! The matrix entries are small, so the low and high 32-bit halves of the state go through the
//! matrix as plain integers (both products stay below 2^41), and each output is reduced once.

use core::arch::x86_64::*;

use crate::field::goldilocks_field::GoldilocksField;
use crate::field::packable::Packable;
use crate::field::packed::PackedField;

/// One vector of `u64` lanes, as wide as the packing `Packable` selects for this build.
#[derive(Copy, Clone)]
#[repr(transparent)]
struct Lanes(imp::Vector);

#[cfg(not(all(
    target_feature = "avx512bw",
    target_feature = "avx512cd",
    target_feature = "avx512dq",
    target_feature = "avx512f",
    target_feature = "avx512vl"
)))]
mod imp {
    use super::*;

    pub(super) type Vector = __m256i;

    // SAFETY of every block below: this module is only compiled with AVX2 enabled.
    impl Lanes {
        #[inline(always)]
        pub(super) fn load(x: &[GoldilocksField; 4]) -> Self {
            Self(unsafe { _mm256_loadu_si256(x.as_ptr().cast()) })
        }
        #[inline(always)]
        pub(super) fn store(self, out: &mut [GoldilocksField; 4]) {
            unsafe { _mm256_storeu_si256(out.as_mut_ptr().cast(), self.0) }
        }
        #[inline(always)]
        pub(super) fn add(self, rhs: Self) -> Self {
            Self(unsafe { _mm256_add_epi64(self.0, rhs.0) })
        }
        #[inline(always)]
        pub(super) fn sub(self, rhs: Self) -> Self {
            Self(unsafe { _mm256_sub_epi64(self.0, rhs.0) })
        }
        #[inline(always)]
        pub(super) fn shl<const N: i32>(self) -> Self {
            Self(unsafe { _mm256_slli_epi64::<N>(self.0) })
        }
        #[inline(always)]
        pub(super) fn high_half(self) -> Self {
            Self(unsafe { _mm256_srli_epi64::<32>(self.0) })
        }
        #[inline(always)]
        pub(super) fn low_half(self) -> Self {
            Self(unsafe { _mm256_blend_epi32::<0xaa>(self.0, _mm256_setzero_si256()) })
        }
        /// `self + rhs`, plus 2^32 - 1 (which is 2^64 mod p) in the lanes that wrapped around.
        #[inline(always)]
        pub(super) fn add_mod(self, rhs: Self) -> Self {
            unsafe {
                // AVX2 only compares signed integers: flip the sign bits first.
                let sign = _mm256_set1_epi64x(i64::MIN);
                let sum = _mm256_add_epi64(self.0, rhs.0);
                let wrapped =
                    _mm256_cmpgt_epi64(_mm256_xor_si256(rhs.0, sign), _mm256_xor_si256(sum, sign));
                Self(_mm256_add_epi64(sum, _mm256_srli_epi64::<32>(wrapped)))
            }
        }
    }
}

#[cfg(all(
    target_feature = "avx512bw",
    target_feature = "avx512cd",
    target_feature = "avx512dq",
    target_feature = "avx512f",
    target_feature = "avx512vl"
))]
mod imp {
    use super::*;

    pub(super) type Vector = __m512i;

    // SAFETY of every block below: this module is only compiled with AVX-512 F enabled.
    impl Lanes {
        #[inline(always)]
        pub(super) fn load(x: &[GoldilocksField; 8]) -> Self {
            Self(unsafe { _mm512_loadu_si512(x.as_ptr().cast()) })
        }
        #[inline(always)]
        pub(super) fn store(self, out: &mut [GoldilocksField; 8]) {
            unsafe { _mm512_storeu_si512(out.as_mut_ptr().cast(), self.0) }
        }
        #[inline(always)]
        pub(super) fn add(self, rhs: Self) -> Self {
            Self(unsafe { _mm512_add_epi64(self.0, rhs.0) })
        }
        #[inline(always)]
        pub(super) fn sub(self, rhs: Self) -> Self {
            Self(unsafe { _mm512_sub_epi64(self.0, rhs.0) })
        }
        #[inline(always)]
        pub(super) fn shl<const N: u32>(self) -> Self {
            Self(unsafe { _mm512_slli_epi64::<N>(self.0) })
        }
        #[inline(always)]
        pub(super) fn high_half(self) -> Self {
            Self(unsafe { _mm512_srli_epi64::<32>(self.0) })
        }
        #[inline(always)]
        pub(super) fn low_half(self) -> Self {
            Self(unsafe { _mm512_and_si512(self.0, _mm512_set1_epi64(0xffff_ffff)) })
        }
        /// `self + rhs`, plus 2^32 - 1 (which is 2^64 mod p) in the lanes that wrapped around.
        #[inline(always)]
        pub(super) fn add_mod(self, rhs: Self) -> Self {
            unsafe {
                let sum = _mm512_add_epi64(self.0, rhs.0);
                let wrapped = _mm512_cmplt_epu64_mask(sum, rhs.0);
                let epsilon = _mm512_set1_epi64(0xffff_ffff);
                Self(_mm512_mask_add_epi64(sum, wrapped, sum, epsilon))
            }
        }
    }
}

type Packing = <GoldilocksField as Packable>::Packing;

/// `mds_layer` on every lane.
#[inline(always)]
pub(crate) fn mds_layer_packed(state: &[Packing; 12]) -> [Packing; 12] {
    let state = state.map(|x| Lanes::load(x.as_slice().try_into().unwrap()));
    let mut low = circulant(state.map(Lanes::low_half));
    let mut high = circulant(state.map(Lanes::high_half));
    // The diagonal matrix is 8 in the first row and 0 elsewhere.
    low[0] = low[0].add(state[0].low_half().shl::<3>());
    high[0] = high[0].add(state[0].high_half().shl::<3>());

    let mut result = [Packing::ZEROS; 12];
    for i in 0..12 {
        // low + 2^32 high = low + 2^32 high_lo + 2^64 high_hi, and 2^64 = 2^32 - 1 mod p.
        let high_hi = high[i].high_half();
        let small = low[i].add(high_hi.shl::<32>()).sub(high_hi); // < 2^42
        let sum = high[i].shl::<32>().add_mod(small);
        sum.store(result[i].as_slice_mut().try_into().unwrap());
    }
    result
}

/// The circulant part of the MDS matrix times `s`, for entries below 2^32. The lane form of
/// `poseidon12_mds::mds_multiply_freq`, with its constant products written as shifts. Differences
/// may wrap below zero in between, but the outputs are true sums below 2^40.
#[inline(always)]
fn circulant(s: [Lanes; 12]) -> [Lanes; 12] {
    let (a0, ar, ai, a2) = fft4_real([s[0], s[3], s[6], s[9]]);
    let (b0, br, bi, b2) = fft4_real([s[1], s[4], s[7], s[10]]);
    let (c0, cr, ci, c2) = fft4_real([s[2], s[5], s[8], s[11]]);

    // Block 1: [a0, b0, c0] times [16, 32, 16].
    let (a, b, c) = (a0.shl::<4>(), b0.shl::<4>(), c0.shl::<4>());
    let sum = a.add(b).add(c);
    let (u0, u1, u2) = (sum.add(c), sum.add(a), sum.add(b));

    // Block 2: complex [a, b, c] times [2 - i, -4 + i, 16 + i].
    let x2 = |x: Lanes| x.shl::<1>();
    let x4 = |x: Lanes| x.shl::<2>();
    let x16 = |x: Lanes| x.shl::<4>();
    let v0r = x2(ar).add(ai).add(br).add(x16(bi)).add(cr).sub(x4(ci));
    let v0i = x2(ai).sub(ar).add(bi).sub(x16(br)).add(ci).add(x4(cr));
    let v1r = x2(br).add(bi).add(cr).add(x16(ci)).sub(x4(ar)).sub(ai);
    let v1i = x2(bi).sub(br).add(ci).sub(x16(cr)).sub(x4(ai)).add(ar);
    let v2r = x2(cr).add(ci).add(x16(ar)).sub(ai).sub(x4(br)).sub(bi);
    let v2i = x2(ci).sub(cr).add(x16(ai)).add(ar).sub(x4(bi)).add(br);

    // Block 3, negated: [a2, b2, c2] times [1, 8, -2].
    let x8 = |x: Lanes| x.shl::<3>();
    let w0 = x2(b2).add(a2).sub(x8(c2));
    let w1 = x8(a2).add(b2).add(x2(c2));
    let w2 = x8(b2).add(c2).sub(x2(a2));

    let [r0, r3, r6, r9] = ifft4_real_unreduced(u0, v0r, v0i, w0);
    let [r1, r4, r7, r10] = ifft4_real_unreduced(u1, v1r, v1i, w1);
    let [r2, r5, r8, r11] = ifft4_real_unreduced(u2, v2r, v2i, w2);
    [r0, r1, r2, r3, r4, r5, r6, r7, r8, r9, r10, r11]
}

/// Lane form of `poseidon12_mds::fft4_real`.
#[inline(always)]
fn fft4_real([x0, x1, x2, x3]: [Lanes; 4]) -> (Lanes, Lanes, Lanes, Lanes) {
    let (z0, z2) = (x0.add(x2), x0.sub(x2));
    let (z1, minus_z3) = (x1.add(x3), x3.sub(x1));
    (z0.add(z1), z2, minus_z3, z0.sub(z1))
}

/// Lane form of `poseidon12_mds::ifft4_real_unreduced`, with the last input negated.
#[inline(always)]
fn ifft4_real_unreduced(y0: Lanes, re: Lanes, im: Lanes, minus_y2: Lanes) -> [Lanes; 4] {
    let (z0, z1) = (y0.sub(minus_y2), y0.add(minus_y2));
    [z0.add(re), z1.sub(im), z0.sub(re), z1.add(im)]
}
