//! Integer forward pass for the Stage-A residual net. Mirrors the quantization
//! contract in `evalnet/export_eval_net.py`: any change here needs the same change
//! there, verified by its integer-simulation check.

use super::doubt::ACTS;
#[cfg(test)]
use super::features::NUM_FEATURES;
use super::variant_features::MAX_VARIANT_FEATURES;
use super::weights::EvalNetWeights;

/// Hard cap on the residual so a bad net can misjudge, never dominate. Must
/// match the `--cap` the net was trained with.
pub const RESIDUAL_CAP: i32 = 1000;

/// Widest hidden layer the stack buffers below allow.
pub const MAX_H: usize = 256;

/// i16 weights (widened i8) against i16 activations over a 32-padded row:
/// one `pmaddwd` per 8 MACs, no tail. `w` and `x` are at least `len` long.
#[inline(always)]
fn dot_i16(w: &[i16], x: &[i16], len: usize) -> i32 {
    debug_assert!(len.is_multiple_of(32) && w.len() >= len && x.len() >= len);
    dot_i16_chunks(&w[..len], &x[..len])
}

#[cfg(target_arch = "x86_64")]
#[inline(always)]
fn dot_i16_chunks(w: &[i16], x: &[i16]) -> i32 {
    use std::arch::x86_64::*;
    unsafe {
        let mut acc = _mm_setzero_si128();
        for i in (0..w.len()).step_by(8) {
            let wv = _mm_loadu_si128(w.as_ptr().add(i) as *const __m128i);
            let xv = _mm_loadu_si128(x.as_ptr().add(i) as *const __m128i);
            acc = _mm_add_epi32(acc, _mm_madd_epi16(wv, xv));
        }
        let hi = _mm_add_epi32(acc, _mm_shuffle_epi32(acc, 0b01_00_11_10));
        let hi = _mm_add_epi32(hi, _mm_shuffle_epi32(hi, 0b10_11_00_01));
        _mm_cvtsi128_si32(hi)
    }
}

#[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
#[inline(always)]
fn dot_i16_chunks(w: &[i16], x: &[i16]) -> i32 {
    use std::arch::wasm32::*;
    unsafe {
        let mut acc = i32x4_splat(0);
        for i in (0..w.len()).step_by(8) {
            let wv = v128_load(w.as_ptr().add(i) as *const v128);
            let xv = v128_load(x.as_ptr().add(i) as *const v128);
            acc = i32x4_add(acc, i32x4_dot_i16x8(wv, xv));
        }
        i32x4_extract_lane::<0>(acc)
            + i32x4_extract_lane::<1>(acc)
            + i32x4_extract_lane::<2>(acc)
            + i32x4_extract_lane::<3>(acc)
    }
}

#[cfg(not(any(
    target_arch = "x86_64",
    all(target_arch = "wasm32", target_feature = "simd128")
)))]
#[inline(always)]
fn dot_i16_chunks(w: &[i16], x: &[i16]) -> i32 {
    let mut sum = 0i32;
    for (wc, xc) in w.chunks_exact(8).zip(x.chunks_exact(8)) {
        for k in 0..8 {
            sum += wc[k] as i32 * xc[k] as i32;
        }
    }
    sum
}

/// Horizontal sums of eight row accumulators, plus biases, shifted and clamped to
/// 0..=127, written as eight i16 activations.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
#[inline]
unsafe fn activate8(
    acc: &[std::arch::x86_64::__m256i; 8],
    b: *const i32,
    shift: u32,
    out: *mut i16,
) {
    use std::arch::x86_64::*;
    unsafe {
        let s01 = _mm256_hadd_epi32(acc[0], acc[1]);
        let s23 = _mm256_hadd_epi32(acc[2], acc[3]);
        let s45 = _mm256_hadd_epi32(acc[4], acc[5]);
        let s67 = _mm256_hadd_epi32(acc[6], acc[7]);
        let t0 = _mm256_hadd_epi32(s01, s23);
        let t1 = _mm256_hadd_epi32(s45, s67);
        let sums = _mm256_add_epi32(
            _mm256_permute2x128_si256(t0, t1, 0x20),
            _mm256_permute2x128_si256(t0, t1, 0x31),
        );
        let v = _mm256_add_epi32(sums, _mm256_loadu_si256(b as *const __m256i));
        let v = _mm256_sra_epi32(v, _mm_cvtsi32_si128(shift as i32));
        let v = _mm256_max_epi32(v, _mm256_setzero_si256());
        let v = _mm256_min_epi32(v, _mm256_set1_epi32(127));
        let v = _mm_packs_epi32(_mm256_castsi256_si128(v), _mm256_extracti128_si256(v, 1));
        _mm_storeu_si128(out as *mut __m128i, v);
    }
}

/// Eight rows per pass: one input load feeds eight madds, and a hadd tree turns
/// the eight accumulators into one vector of row sums instead of reducing each row.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn dense_layer_avx2(
    w: &[i16],
    b: &[i32],
    stride: usize,
    x: &[i16],
    shift: u32,
    out: &mut [i16],
) {
    use std::arch::x86_64::*;
    debug_assert!(out.len().is_multiple_of(8) && stride.is_multiple_of(16));
    debug_assert!(w.len() >= out.len() * stride && x.len() >= stride && b.len() >= out.len());
    unsafe {
        for g in (0..out.len()).step_by(8) {
            let rows = w.as_ptr().add(g * stride);
            let mut acc = [_mm256_setzero_si256(); 8];
            for i in (0..stride).step_by(16) {
                let xv = _mm256_loadu_si256(x.as_ptr().add(i) as *const __m256i);
                for (r, a) in acc.iter_mut().enumerate() {
                    let wv = _mm256_loadu_si256(rows.add(r * stride + i) as *const __m256i);
                    *a = _mm256_add_epi32(*a, _mm256_madd_epi16(wv, xv));
                }
            }
            activate8(&acc, b.as_ptr().add(g), shift, out.as_mut_ptr().add(g));
        }
    }
}

/// `dense_layer_avx2` for u8 inputs and i8 weights: `maddubs` takes 32 products per
/// instruction and exact pair sums, since inputs are 0..=127 and weights |w| <= 127.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn dense_layer_u8_avx2(
    w: &[i8],
    b: &[i32],
    stride: usize,
    x16: &[i16],
    shift: u32,
    out: &mut [i16],
) {
    use std::arch::x86_64::*;
    debug_assert!(out.len().is_multiple_of(8) && stride.is_multiple_of(32));
    debug_assert!(w.len() >= out.len() * stride && x16.len() >= stride && b.len() >= out.len());
    unsafe {
        // Narrow the 0..=127 activations to bytes once; packus keeps lane order after
        // the 64-bit permute.
        let mut xb = [0u8; MAX_H];
        for i in (0..stride).step_by(32) {
            let lo = _mm256_loadu_si256(x16.as_ptr().add(i) as *const __m256i);
            let hi = _mm256_loadu_si256(x16.as_ptr().add(i + 16) as *const __m256i);
            let packed = _mm256_permute4x64_epi64(_mm256_packus_epi16(lo, hi), 0b11_01_10_00);
            _mm256_storeu_si256(xb.as_mut_ptr().add(i) as *mut __m256i, packed);
        }
        let x = &xb[..stride];
        // Opaque to LLVM, which otherwise rewrites madd-by-ones as sign extends and
        // shuffles, eight instructions for one.
        let ones = std::hint::black_box(_mm256_set1_epi16(1));
        for g in (0..out.len()).step_by(8) {
            let rows = w.as_ptr().add(g * stride);
            let mut acc = [_mm256_setzero_si256(); 8];
            for i in (0..stride).step_by(32) {
                let xv = _mm256_loadu_si256(x.as_ptr().add(i) as *const __m256i);
                for (r, a) in acc.iter_mut().enumerate() {
                    let wv = _mm256_loadu_si256(rows.add(r * stride + i) as *const __m256i);
                    let pairs = _mm256_maddubs_epi16(xv, wv);
                    *a = _mm256_add_epi32(*a, _mm256_madd_epi16(pairs, ones));
                }
            }
            activate8(&acc, b.as_ptr().add(g), shift, out.as_mut_ptr().add(g));
        }
    }
}

/// Four accumulators to one vector of their horizontal sums, by a 4x4 transpose.
#[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
#[inline(always)]
fn reduce4_simd128(
    a: std::arch::wasm32::v128,
    b: std::arch::wasm32::v128,
    c: std::arch::wasm32::v128,
    d: std::arch::wasm32::v128,
) -> std::arch::wasm32::v128 {
    use std::arch::wasm32::*;
    let ab = i32x4_add(
        i32x4_shuffle::<0, 4, 1, 5>(a, b),
        i32x4_shuffle::<2, 6, 3, 7>(a, b),
    );
    let cd = i32x4_add(
        i32x4_shuffle::<0, 4, 1, 5>(c, d),
        i32x4_shuffle::<2, 6, 3, 7>(c, d),
    );
    i32x4_add(
        i32x4_shuffle::<0, 1, 4, 5>(ab, cd),
        i32x4_shuffle::<2, 3, 6, 7>(ab, cd),
    )
}

/// The wasm twin of `dense_layer_avx2`: eight rows share each input load, and the
/// row sums come out of two transposes instead of four lane extracts per row.
#[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
fn dense_layer_simd128(
    w: &[i16],
    b: &[i32],
    stride: usize,
    x: &[i16],
    shift: u32,
    out: &mut [i16],
) {
    use std::arch::wasm32::*;
    assert!(out.len().is_multiple_of(8) && stride.is_multiple_of(8));
    assert!(w.len() >= out.len() * stride && x.len() >= stride && b.len() >= out.len());
    let (zero, max) = (i32x4_splat(0), i32x4_splat(127));
    for g in (0..out.len()).step_by(8) {
        unsafe {
            let rows = w.as_ptr().add(g * stride);
            let mut acc = [zero; 8];
            for i in (0..stride).step_by(8) {
                let xv = v128_load(x.as_ptr().add(i) as *const v128);
                for (r, a) in acc.iter_mut().enumerate() {
                    let wv = v128_load(rows.add(r * stride + i) as *const v128);
                    *a = i32x4_add(*a, i32x4_dot_i16x8(wv, xv));
                }
            }
            let lo = reduce4_simd128(acc[0], acc[1], acc[2], acc[3]);
            let hi = reduce4_simd128(acc[4], acc[5], acc[6], acc[7]);
            let bias = b.as_ptr().add(g) as *const v128;
            let act = |s: v128, bias: v128| {
                i32x4_min(i32x4_max(i32x4_shr(i32x4_add(s, bias), shift), zero), max)
            };
            let (lo, hi) = (act(lo, v128_load(bias)), act(hi, v128_load(bias.add(1))));
            // Activations are 0..=127, so the saturating narrow is exact.
            v128_store(
                out.as_mut_ptr().add(g) as *mut v128,
                i16x8_narrow_i32x4(lo, hi),
            );
        }
    }
}

/// `x` must be zero beyond the layer's real input count up to `stride`.
#[inline(always)]
fn dense_layer(
    w: &[i16],
    b: &[i32],
    stride: usize,
    x: &[i16],
    shift: u32,
    out: &mut [i16],
    avx2: bool,
) {
    #[cfg(target_arch = "x86_64")]
    if avx2 && out.len().is_multiple_of(8) {
        return unsafe { dense_layer_avx2(w, b, stride, x, shift, out) };
    }
    #[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
    if out.len().is_multiple_of(8) {
        return dense_layer_simd128(w, b, stride, x, shift, out);
    }
    let _ = avx2;
    for (r, o) in out.iter_mut().enumerate() {
        let d = dot_i16(&w[r * stride..(r + 1) * stride], x, stride);
        *o = ((b[r] + d) >> shift).clamp(0, 127) as i16;
    }
}

#[inline(always)]
pub(super) fn has_avx2() -> bool {
    #[cfg(target_arch = "x86_64")]
    {
        use once_cell::sync::Lazy;
        static HAS_AVX2: Lazy<bool> = Lazy::new(|| is_x86_feature_detected!("avx2"));
        *HAS_AVX2
    }
    #[cfg(not(target_arch = "x86_64"))]
    false
}

/// The SIMD dense layer checked against the scalar integer layer on pseudo-random
/// weights, run inside whatever build calls it (the wasm harness uses it).
#[cfg(any(test, feature = "bench_positions"))]
pub fn kernel_selftest() -> bool {
    let (n_out, stride, shift) = (64usize, 128usize, 6u32);
    let mut seed = 0x9E3779B97F4A7C15u64;
    let mut next = |m: i64| {
        seed = seed
            .wrapping_mul(6364136223846793005)
            .wrapping_add(1442695040888963407);
        ((seed >> 33) as i64 % (2 * m + 1) - m) as i32
    };
    for _ in 0..50 {
        let w: Vec<i16> = (0..n_out * stride).map(|_| next(128) as i16).collect();
        let b: Vec<i32> = (0..n_out).map(|_| next(20_000)).collect();
        let x: Vec<i16> = (0..stride).map(|_| next(600) as i16).collect();
        for avx2 in [false, has_avx2()] {
            let mut got = vec![0i16; n_out];
            dense_layer(&w, &b, stride, &x, shift, &mut got, avx2);
            for r in 0..n_out {
                let d: i32 = (0..stride)
                    .map(|i| w[r * stride + i] as i32 * x[i] as i32)
                    .sum();
                if got[r] != ((b[r] + d) >> shift).clamp(0, 127) as i16 {
                    return false;
                }
            }
        }
        #[cfg(target_arch = "x86_64")]
        if has_avx2() {
            let w8: Vec<i8> = w.iter().map(|&v| v.clamp(-127, 127) as i8).collect();
            let xu: Vec<i16> = x.iter().map(|&v| v.clamp(0, 127)).collect();
            let mut got = vec![0i16; n_out];
            unsafe { dense_layer_u8_avx2(&w8, &b, stride, &xu, shift, &mut got) };
            for r in 0..n_out {
                let d: i32 = (0..stride)
                    .map(|i| w8[r * stride + i] as i32 * xu[i] as i32)
                    .sum();
                if got[r] != ((b[r] + d) >> shift).clamp(0, 127) as i16 {
                    return false;
                }
            }
        }
    }
    true
}

/// Layer 1 of the NNUE head as `n_dense` i16 inputs then `n_acc` byte inputs: the
/// accumulator activations are 0..=QA (64) and take 32 products per instruction.
#[cfg(target_arch = "x86_64")]
pub struct SplitLayer {
    n_dense: usize,
    n_acc: usize,
    w_dense: super::weights::AlignedI16,
    w_acc: Box<[i8]>,
}

#[cfg(target_arch = "x86_64")]
impl SplitLayer {
    /// Splits `net`'s first layer after its first `n_in` inputs.
    pub fn new(net: &EvalNetWeights, n_in: usize) -> Self {
        let (n_dense, n_acc) = (n_in.next_multiple_of(16), net.n_in - n_in);
        assert!(n_acc.is_multiple_of(64) && net.h1.is_multiple_of(8));
        let rows = || net.l1_w.as_slice().chunks_exact(net.stride1).take(net.h1);
        let mut w_dense = super::weights::AlignedI16::zeroed(net.h1 * n_dense);
        for (d, r) in w_dense.as_mut_slice().chunks_exact_mut(n_dense).zip(rows()) {
            d[..n_in].copy_from_slice(&r[..n_in]);
        }
        let w_acc = rows().flat_map(|r| r[n_in..net.n_in].iter().map(|&v| v as i8)).collect();
        SplitLayer {
            n_dense,
            n_acc,
            w_dense,
            w_acc,
        }
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn split_layer_avx2(
    l: &SplitLayer,
    b: &[i32],
    x: &[i16],
    acc_in: &[u8],
    shift: u32,
    out: &mut [i16],
) {
    use std::arch::x86_64::*;
    assert!(x.len() >= l.n_dense && acc_in.len() >= l.n_acc && b.len() >= out.len());
    assert!(out.len().is_multiple_of(8) && l.w_acc.len() >= out.len() * l.n_acc);
    unsafe {
        let ones = std::hint::black_box(_mm256_set1_epi16(1));
        for g in (0..out.len()).step_by(8) {
            let mut acc = [_mm256_setzero_si256(); 8];
            let rows = l.w_dense.as_slice().as_ptr().add(g * l.n_dense);
            for i in (0..l.n_dense).step_by(16) {
                let xv = _mm256_loadu_si256(x.as_ptr().add(i) as *const __m256i);
                for (r, a) in acc.iter_mut().enumerate() {
                    let wv = _mm256_loadu_si256(rows.add(r * l.n_dense + i) as *const __m256i);
                    *a = _mm256_add_epi32(*a, _mm256_madd_epi16(wv, xv));
                }
            }
            let rows = l.w_acc.as_ptr().add(g * l.n_acc);
            for i in (0..l.n_acc).step_by(64) {
                let x0 = _mm256_loadu_si256(acc_in.as_ptr().add(i) as *const __m256i);
                let x1 = _mm256_loadu_si256(acc_in.as_ptr().add(i + 32) as *const __m256i);
                for (r, a) in acc.iter_mut().enumerate() {
                    let w = rows.add(r * l.n_acc + i) as *const __m256i;
                    // Four products of at most 64 * 127 stay inside i16.
                    let pairs = _mm256_add_epi16(
                        _mm256_maddubs_epi16(x0, _mm256_loadu_si256(w)),
                        _mm256_maddubs_epi16(x1, _mm256_loadu_si256(w.add(1))),
                    );
                    *a = _mm256_add_epi32(*a, _mm256_madd_epi16(pairs, ones));
                }
            }
            activate8(&acc, b.as_ptr().add(g), shift, out.as_mut_ptr().add(g));
        }
    }
}

/// `forward` with the accumulator activations as bytes and layer 1 pre-split. Needs AVX2.
#[cfg(target_arch = "x86_64")]
pub fn forward_split(
    net: &EvalNetWeights,
    l: &SplitLayer,
    x: &[i16],
    acc_in: &[u8],
    acts: Option<&mut [i16; ACTS]>,
) -> i32 {
    debug_assert!(has_avx2());
    let mut h1 = [0i16; MAX_H];
    unsafe { split_layer_avx2(l, &net.l1_b, x, acc_in, net.s1, &mut h1[..net.h1]) };
    forward_from_h1(net, &h1, true, acts)
}

/// Input buffer wide enough for every layout (the NNUE head's is widest), padded to the
/// layer-1 stride.
pub const NUM_FEATURES_PAD: usize = super::weights::pad32({
    let w = if super::features::TAC_NET_INPUTS > MAX_VARIANT_FEATURES {
        super::features::TAC_NET_INPUTS
    } else {
        MAX_VARIANT_FEATURES
    };
    if super::nnue::HEAD_IN > w { super::nnue::HEAD_IN } else { w }
});

/// Raw net output in centipawns (White-ahead), before the residual cap. `x` holds at
/// least the net's `n_in` inputs.
pub fn forward(net: &EvalNetWeights, x: &[i16]) -> i32 {
    forward_acts(net, x, None)
}

/// `forward`, also handing out the activations of the hidden layers.
pub fn forward_acts(net: &EvalNetWeights, x: &[i16], acts: Option<&mut [i16; ACTS]>) -> i32 {
    debug_assert!(net.h1 <= MAX_H && net.h2 <= MAX_H);
    debug_assert!(net.n_in <= x.len() && net.stride1 <= NUM_FEATURES_PAD);

    // CReLU outputs fit i16, so every layer reuses the same i16 x i16 kernel.
    // The zero padding of each buffer covers the padded weight columns.
    let avx2 = has_avx2();
    let mut xp = [0i16; NUM_FEATURES_PAD];
    xp[..net.n_in].copy_from_slice(&x[..net.n_in]);

    let mut h1 = [0i16; MAX_H];
    dense_layer(
        net.l1_w.as_slice(),
        &net.l1_b,
        net.stride1,
        &xp,
        net.s1,
        &mut h1[..net.h1],
        avx2,
    );

    forward_from_h1(net, &h1, avx2, acts)
}

/// Layers 2 and 3 over the layer-1 activations.
#[inline(always)]
fn forward_from_h1(
    net: &EvalNetWeights,
    h1: &[i16; MAX_H],
    avx2: bool,
    acts: Option<&mut [i16; ACTS]>,
) -> i32 {
    let mut h2 = [0i16; MAX_H];
    #[cfg(target_arch = "x86_64")]
    if avx2 && net.h2.is_multiple_of(8) && net.stride2.is_multiple_of(32) {
        unsafe {
            dense_layer_u8_avx2(
                &net.l2_w8,
                &net.l2_b,
                net.stride2,
                h1,
                net.s2,
                &mut h2[..net.h2],
            )
        };
    } else {
        dense_layer(
            net.l2_w.as_slice(),
            &net.l2_b,
            net.stride2,
            h1,
            net.s2,
            &mut h2[..net.h2],
            avx2,
        );
    }
    #[cfg(not(target_arch = "x86_64"))]
    dense_layer(
        net.l2_w.as_slice(),
        &net.l2_b,
        net.stride2,
        h1,
        net.s2,
        &mut h2[..net.h2],
        avx2,
    );

    if let Some(acts) = acts {
        let (a, b) = acts.split_at_mut(ACTS / 2);
        a.copy_from_slice(&h1[..ACTS / 2]);
        b.copy_from_slice(&h2[..ACTS / 2]);
    }

    let raw = net.l3_b + dot_i16(net.l3_w.as_slice(), &h2, super::weights::pad32(net.h2));
    (raw as f32 * net.out_scale) as i32
}

#[cfg(test)]
mod tests {
    use super::*;

    fn tiny_net() -> EvalNetWeights {
        use super::super::weights::{AlignedI16, pad32};
        let n_in = NUM_FEATURES;
        EvalNetWeights {
            perspective: false,
            n_in,
            h1: 32,
            h2: 32,
            stride1: pad32(n_in),
            stride2: pad32(32),
            s1: 6,
            s2: 6,
            out_scale: 0.1,
            l1_w: AlignedI16::from_rows(&vec![1i16; 32 * n_in], n_in, pad32(n_in), 32),
            l1_b: vec![0i32; 32].into_boxed_slice(),
            l2_w: AlignedI16::from_rows(&vec![1i16; 32 * 32], 32, pad32(32), 32),
            #[cfg(target_arch = "x86_64")]
            l2_w8: vec![1i8; 32 * pad32(32)].into_boxed_slice(),
            l2_b: vec![0i32; 32].into_boxed_slice(),
            l3_w: AlignedI16::from_rows(&[1i16; 32], 32, pad32(32), 1),
            l3_b: 0,
        }
    }

    #[test]
    fn forward_matches_hand_computation() {
        let net = tiny_net();
        let mut x = [0i16; NUM_FEATURES];
        x[0] = 640; // acc1 = 640 -> h1 = min(640 >> 6, 127) = 10 for every neuron
        let h1 = (640 >> 6).clamp(0, 127);
        let h2 = ((h1 * 32) >> 6).clamp(0, 127);
        let raw = h2 * 32;
        assert_eq!(forward(&net, &x), (raw as f32 * 0.1) as i32);
    }

    /// Every kernel must reproduce the scalar integer layer exactly.
    #[test]
    fn dense_layer_matches_scalar_reference() {
        assert!(kernel_selftest());
    }

    #[test]
    fn forward_zero_input_is_bias_only() {
        let net = tiny_net();
        let x = [0i16; NUM_FEATURES];
        assert_eq!(forward(&net, &x), 0);
    }

    #[test]
    fn simd_dot_matches_scalar_with_signs() {
        let n = 256;
        let w: Vec<i16> = (0..n).map(|i| (i * 37 % 255 - 127) as i16).collect();
        let x: Vec<i16> = (0..n).map(|i| (i * 911 % 4001 - 2000) as i16).collect();
        for len in [32usize, 64, 96, 160, 256] {
            let s: i32 = w[..len]
                .iter()
                .zip(&x[..len])
                .map(|(a, b)| *a as i32 * *b as i32)
                .sum();
            assert_eq!(dot_i16(&w, &x, len), s, "len {len}");
        }
    }

    #[test]
    fn aligned_buffer_is_64_byte_aligned() {
        let b = super::super::weights::AlignedI16::zeroed(1000);
        assert_eq!(b.as_slice().as_ptr() as usize % 64, 0);
        assert!(b.as_slice().len() >= 1000);
    }
}

#[cfg(test)]
mod timing {
    use super::*;

    /// `cargo test --release --lib eval_net::inference::timing -- --nocapture --ignored`
    #[test]
    #[ignore]
    fn forward_ns() {
        let Some(net) = super::super::weights::EVAL_NET.as_ref() else {
            eprintln!("no net embedded");
            return;
        };
        let mut xs: Vec<[i16; NUM_FEATURES]> = Vec::new();
        for s in 0..256u32 {
            let mut x = [0i16; NUM_FEATURES];
            for (i, v) in x.iter_mut().enumerate() {
                *v = (((i as u32 * 2654435761u32).wrapping_add(s * 97)) % 400) as i16 - 100;
            }
            xs.push(x);
        }
        let iters = 200_000;
        let t = std::time::Instant::now();
        let mut sink = 0i64;
        for k in 0..iters {
            sink += forward(net, &xs[k & 255]) as i64;
        }
        let ns = t.elapsed().as_nanos() as f64 / iters as f64;
        eprintln!(
            "forward: {ns:.0} ns ({}x{}x{}), avx2={} sink={sink}",
            net.n_in,
            net.h1,
            net.h2,
            has_avx2()
        );
    }
}
