use crate::engine::{CORR_STRIDE, DA_STRIDE, Q_STRIDE};
use std::arch::x86_64::*;

#[inline(always)]
unsafe fn hsum256_ps(x: __m256) -> f32 {
    let hi = _mm256_extractf128_ps(x, 1);
    let mut res = _mm_add_ps(hi, _mm256_castps256_ps128(x));
    res = _mm_add_ps(res, _mm_movehl_ps(res, res));
    res = _mm_add_ss(res, _mm_movehdup_ps(res));
    _mm_cvtss_f32(res)
}

// ---------- AVX2 ----------
#[target_feature(enable = "avx2,fma")]
pub unsafe fn gemm_q8_avx2(
    q: *const i8,
    wsc: *const f32,
    base_o: usize,
    nout: usize,
    nin: usize,
    a_base: *const i8,
    _corr_base: *const i32,
    da_base: *const f32,
    toks: &[u16],
    out: *mut f32,
    out_stride: usize,
) {
    let nb = nin / 32;
    let sign_mask = _mm256_set1_epi8(-128i8); // 0x80
    let ones16 = _mm256_set1_epi16(1);
    for o in 0..nout {
        let wrow = q.add(o * nin) as *const u8;
        let ws = wsc.add(o * nb);
        for &ti in toks {
            let t = ti as usize;
            let arow = a_base.add(t * Q_STRIDE) as *const u8;
            let darow = da_base.add(t * DA_STRIDE);
            let mut acc = _mm256_setzero_ps();
            for b in 0..nb {
                let wu = _mm256_loadu_si256(wrow.add(b * 32) as *const __m256i);
                let w = _mm256_xor_si256(wu, sign_mask);
                let a = _mm256_loadu_si256(arow.add(b * 32) as *const __m256i);
                let ax = _mm256_sign_epi8(w, w);
                let sy = _mm256_sign_epi8(a, w);
                let prod = _mm256_maddubs_epi16(ax, sy);
                let v = _mm256_madd_epi16(ones16, prod);
                let qf = _mm256_cvtepi32_ps(v);
                let d = _mm256_set1_ps(*ws.add(b) * *darow.add(b));
                acc = _mm256_fmadd_ps(d, qf, acc);
            }
            *out.add(t * out_stride + base_o + o) = hsum256_ps(acc);
        }
    }
}

#[target_feature(enable = "avx2,fma")]
pub unsafe fn lm_head_argmax_avx2(
    q: *const i8,
    wsc: *const f32,
    a_base: *const i8,
    corr_base: *const i32,
    da_base: *const f32,
    nout: usize,
    nin: usize,
) -> (i32, f32) {
    let nb = nin / 32;
    let arow = a_base;
    let darow = da_base;
    let sign_mask = _mm256_set1_epi8(-128i8);
    let ones16 = _mm256_set1_epi16(1);
    let mut best = 0i32;
    let mut bestv = f32::NEG_INFINITY;
    for o in 0..nout {
        let wrow = q.add(o * nin) as *const u8;
        let ws = wsc.add(o * nb);
        let mut acc = _mm256_setzero_ps();
        for b in 0..nb {
            let wu = _mm256_loadu_si256(wrow.add(b * 32) as *const __m256i);
            let w = _mm256_xor_si256(wu, sign_mask);
            let a = _mm256_loadu_si256(arow.add(b * 32) as *const __m256i);
            let ax = _mm256_sign_epi8(w, w);
            let sy = _mm256_sign_epi8(a, w);
            let prod = _mm256_maddubs_epi16(ax, sy);
            let v = _mm256_madd_epi16(ones16, prod);
            let qf = _mm256_cvtepi32_ps(v);
            let d = _mm256_set1_ps(*ws.add(b) * *darow.add(b));
            acc = _mm256_fmadd_ps(d, qf, acc);
        }
        let s = hsum256_ps(acc);
        if o == 0 || s > bestv {
            bestv = s;
            best = o as i32;
        }
    }
    let _ = corr_base;
    (best, bestv)
}

// ---------- AVX-512 VNNI ----------
#[inline(always)]
#[target_feature(enable = "avx512f,avx512bw,avx512dq,avx512vl,avx512vnni,avx2,fma")]
unsafe fn gemm_q8_row4(
    q: *const i8,
    wsc: *const f32,
    o: usize,
    base_o: usize,
    nin: usize,
    nb: usize,
    arow: *const u8,
    crow: *const i32,
    darow: *const f32,
    out: *mut f32,
    out_stride: usize,
    t: usize,
) {
    let w0 = q.add(o * nin) as *const u8;
    let w1 = q.add((o + 1) * nin) as *const u8;
    let w2 = q.add((o + 2) * nin) as *const u8;
    let w3 = q.add((o + 3) * nin) as *const u8;
    let s0 = wsc.add(o * nb);
    let s1 = wsc.add((o + 1) * nb);
    let s2 = wsc.add((o + 2) * nb);
    let s3 = wsc.add((o + 3) * nb);
    let mut a0 = _mm256_setzero_ps();
    let mut a1 = _mm256_setzero_ps();
    let mut a2 = _mm256_setzero_ps();
    let mut a3 = _mm256_setzero_ps();
    let zero = _mm512_setzero_si512();
    let mut b = 0usize;
    while b + 2 <= nb {
        let a = _mm512_loadu_si512(arow.add(b * 32) as *const __m512i);
        let cv = _mm512_loadu_si512(crow.add(b * 8) as *const __m512i);
        let da0 = *darow.add(b);
        let da1 = *darow.add(b + 1);
        macro_rules! row {
            ($w:expr, $s:expr, $acc:ident) => {{
                let wu = _mm512_loadu_si512($w.add(b * 32) as *const __m512i);
                let v = _mm512_sub_epi32(_mm512_dpbusd_epi32(zero, wu, a), cv);
                let qf = _mm512_cvtepi32_ps(v);
                let lo = _mm512_castps512_ps256(qf);
                let hi = _mm512_extractf32x8_ps(qf, 1);
                let d0 = *$s.add(b) * da0;
                let d1 = *$s.add(b + 1) * da1;
                $acc = _mm256_fmadd_ps(_mm256_set1_ps(d0), lo, $acc);
                $acc = _mm256_fmadd_ps(_mm256_set1_ps(d1), hi, $acc);
            }};
        }
        row!(w0, s0, a0);
        row!(w1, s1, a1);
        row!(w2, s2, a2);
        row!(w3, s3, a3);
        b += 2;
    }
    if b < nb {
        let a = _mm256_loadu_si256(arow.add(b * 32) as *const __m256i);
        let cv = _mm256_loadu_si256(crow.add(b * 8) as *const __m256i);
        let da = *darow.add(b);
        let z = _mm256_setzero_si256();
        macro_rules! row1 {
            ($w:expr, $s:expr, $acc:ident) => {{
                let wu = _mm256_loadu_si256($w.add(b * 32) as *const __m256i);
                let v = _mm256_sub_epi32(_mm256_dpbusd_epi32(z, wu, a), cv);
                let qf = _mm256_cvtepi32_ps(v);
                let d = *$s.add(b) * da;
                $acc = _mm256_fmadd_ps(_mm256_set1_ps(d), qf, $acc);
            }};
        }
        row1!(w0, s0, a0);
        row1!(w1, s1, a1);
        row1!(w2, s2, a2);
        row1!(w3, s3, a3);
    }
    *out.add(t * out_stride + base_o + o) = hsum256_ps(a0);
    *out.add(t * out_stride + base_o + o + 1) = hsum256_ps(a1);
    *out.add(t * out_stride + base_o + o + 2) = hsum256_ps(a2);
    *out.add(t * out_stride + base_o + o + 3) = hsum256_ps(a3);
}

#[inline(always)]
#[target_feature(enable = "avx512f,avx512bw,avx512dq,avx512vl,avx512vnni,avx2,fma")]
unsafe fn gemm_q8_row1(
    q: *const i8,
    wsc: *const f32,
    o: usize,
    base_o: usize,
    nin: usize,
    nb: usize,
    arow: *const u8,
    crow: *const i32,
    darow: *const f32,
    out: *mut f32,
    out_stride: usize,
    t: usize,
) {
    let wrow = q.add(o * nin) as *const u8;
    let ws = wsc.add(o * nb);
    let zero = _mm512_setzero_si512();
    let mut acc = _mm256_setzero_ps();
    let mut b = 0usize;
    while b + 2 <= nb {
        let wu = _mm512_loadu_si512(wrow.add(b * 32) as *const __m512i);
        let a = _mm512_loadu_si512(arow.add(b * 32) as *const __m512i);
        let v = _mm512_dpbusd_epi32(zero, wu, a);
        let cv = _mm512_loadu_si512(crow.add(b * 8) as *const __m512i);
        let v = _mm512_sub_epi32(v, cv);
        let qf = _mm512_cvtepi32_ps(v);
        let lo = _mm512_castps512_ps256(qf);
        let hi = _mm512_extractf32x8_ps(qf, 1);
        let d0 = *ws.add(b) * *darow.add(b);
        let d1 = *ws.add(b + 1) * *darow.add(b + 1);
        acc = _mm256_fmadd_ps(_mm256_set1_ps(d0), lo, acc);
        acc = _mm256_fmadd_ps(_mm256_set1_ps(d1), hi, acc);
        b += 2;
    }
    if b < nb {
        let wu = _mm256_loadu_si256(wrow.add(b * 32) as *const __m256i);
        let a = _mm256_loadu_si256(arow.add(b * 32) as *const __m256i);
        let v = _mm256_dpbusd_epi32(_mm256_setzero_si256(), wu, a);
        let cv = _mm256_loadu_si256(crow.add(b * 8) as *const __m256i);
        let v = _mm256_sub_epi32(v, cv);
        let qf = _mm256_cvtepi32_ps(v);
        let d = *ws.add(b) * *darow.add(b);
        acc = _mm256_fmadd_ps(_mm256_set1_ps(d), qf, acc);
    }
    *out.add(t * out_stride + base_o + o) = hsum256_ps(acc);
}

// Four weight rows applied to M tokens at once: activation and correction
// blocks are loaded once and shared by all four rows.
#[inline(always)]
#[target_feature(enable = "avx512f,avx512bw,avx512dq,avx512vl,avx512vnni,avx2,fma")]
unsafe fn gemm_q8_quad_block<const M: usize>(
    w0: *const u8,
    w1: *const u8,
    w2: *const u8,
    w3: *const u8,
    ws0: *const f32,
    ws1: *const f32,
    ws2: *const f32,
    ws3: *const f32,
    nb: usize,
    a_base: *const i8,
    corr_base: *const i32,
    da_base: *const f32,
    toks: &[u16],
    ti: usize,
    out: *mut f32,
    out_stride: usize,
    base_o: usize,
    o: usize,
) {
    let zero = _mm512_setzero_si512();
    let mut ap = [0 as *const u8; M];
    let mut cp = [0 as *const i32; M];
    let mut dp = [0 as *const f32; M];
    for c in 0..M {
        let t = *toks.get_unchecked(ti + c) as usize;
        ap[c] = a_base.add(t * Q_STRIDE) as *const u8;
        cp[c] = corr_base.add(t * CORR_STRIDE) as *const i32;
        dp[c] = da_base.add(t * DA_STRIDE);
    }
    let mut acc0 = [_mm256_setzero_ps(); M];
    let mut acc1 = [_mm256_setzero_ps(); M];
    let mut acc2 = [_mm256_setzero_ps(); M];
    let mut acc3 = [_mm256_setzero_ps(); M];
    let mut b = 0usize;
    while b + 2 <= nb {
        let wu0 = _mm512_loadu_si512(w0.add(b * 32) as *const __m512i);
        let wu1 = _mm512_loadu_si512(w1.add(b * 32) as *const __m512i);
        let wu2 = _mm512_loadu_si512(w2.add(b * 32) as *const __m512i);
        let wu3 = _mm512_loadu_si512(w3.add(b * 32) as *const __m512i);
        let s00 = *ws0.add(b);
        let s01 = *ws0.add(b + 1);
        let s10 = *ws1.add(b);
        let s11 = *ws1.add(b + 1);
        let s20 = *ws2.add(b);
        let s21 = *ws2.add(b + 1);
        let s30 = *ws3.add(b);
        let s31 = *ws3.add(b + 1);
        for c in 0..M {
            let a = _mm512_loadu_si512((*ap.get_unchecked(c)).add(b * 32) as *const __m512i);
            let cv = _mm512_loadu_si512((*cp.get_unchecked(c)).add(b * 8) as *const __m512i);
            let da0 = *(*dp.get_unchecked(c)).add(b);
            let da1 = *(*dp.get_unchecked(c)).add(b + 1);
            macro_rules! row {
                ($wu:expr, $s0:expr, $s1:expr, $acc:ident) => {{
                    let v = _mm512_sub_epi32(_mm512_dpbusd_epi32(zero, $wu, a), cv);
                    let qf = _mm512_cvtepi32_ps(v);
                    let lo = _mm512_castps512_ps256(qf);
                    let hi = _mm512_extractf32x8_ps(qf, 1);
                    let mut ac = *$acc.get_unchecked(c);
                    ac = _mm256_fmadd_ps(_mm256_set1_ps($s0 * da0), lo, ac);
                    ac = _mm256_fmadd_ps(_mm256_set1_ps($s1 * da1), hi, ac);
                    *$acc.get_unchecked_mut(c) = ac;
                }};
            }
            row!(wu0, s00, s01, acc0);
            row!(wu1, s10, s11, acc1);
            row!(wu2, s20, s21, acc2);
            row!(wu3, s30, s31, acc3);
        }
        b += 2;
    }
    if b < nb {
        let wu0 = _mm256_loadu_si256(w0.add(b * 32) as *const __m256i);
        let wu1 = _mm256_loadu_si256(w1.add(b * 32) as *const __m256i);
        let wu2 = _mm256_loadu_si256(w2.add(b * 32) as *const __m256i);
        let wu3 = _mm256_loadu_si256(w3.add(b * 32) as *const __m256i);
        let s00 = *ws0.add(b);
        let s10 = *ws1.add(b);
        let s20 = *ws2.add(b);
        let s30 = *ws3.add(b);
        let z = _mm256_setzero_si256();
        for c in 0..M {
            let a = _mm256_loadu_si256((*ap.get_unchecked(c)).add(b * 32) as *const __m256i);
            let cv = _mm256_loadu_si256((*cp.get_unchecked(c)).add(b * 8) as *const __m256i);
            let da = *(*dp.get_unchecked(c)).add(b);
            macro_rules! row1 {
                ($wu:expr, $s:expr, $acc:ident) => {{
                    let v = _mm256_sub_epi32(_mm256_dpbusd_epi32(z, $wu, a), cv);
                    let mut ac = *$acc.get_unchecked(c);
                    ac = _mm256_fmadd_ps(_mm256_set1_ps($s * da), _mm256_cvtepi32_ps(v), ac);
                    *$acc.get_unchecked_mut(c) = ac;
                }};
            }
            row1!(wu0, s00, acc0);
            row1!(wu1, s10, acc1);
            row1!(wu2, s20, acc2);
            row1!(wu3, s30, acc3);
        }
    }
    for c in 0..M {
        let t = *toks.get_unchecked(ti + c) as usize;
        let base = out.add(t * out_stride + base_o + o);
        *base = hsum256_ps(*acc0.get_unchecked(c));
        *base.add(1) = hsum256_ps(*acc1.get_unchecked(c));
        *base.add(2) = hsum256_ps(*acc2.get_unchecked(c));
        *base.add(3) = hsum256_ps(*acc3.get_unchecked(c));
    }
}

#[target_feature(enable = "avx512f,avx512bw,avx512dq,avx512vl,avx512vnni,avx2,fma")]
pub unsafe fn gemm_q8_avx512(
    q: *const i8,
    wsc: *const f32,
    base_o: usize,
    nout: usize,
    nin: usize,
    a_base: *const i8,
    corr_base: *const i32,
    da_base: *const f32,
    toks: &[u16],
    out: *mut f32,
    out_stride: usize,
) {
    let nb = nin / 32;
    let nt = toks.len();
    if nt == 1 {
        let t = toks[0] as usize;
        let arow = a_base.add(t * Q_STRIDE) as *const u8;
        let crow = corr_base.add(t * CORR_STRIDE) as *const i32;
        let darow = da_base.add(t * DA_STRIDE);
        let mut o = 0usize;
        while o + 4 <= nout {
            gemm_q8_row4(q, wsc, o, base_o, nin, nb, arow, crow, darow, out, out_stride, t);
            o += 4;
        }
        while o < nout {
            gemm_q8_row1(q, wsc, o, base_o, nin, nb, arow, crow, darow, out, out_stride, t);
            o += 1;
        }
        return;
    }
    let mut o = 0usize;
    while o + 4 <= nout {
        let w0 = q.add(o * nin) as *const u8;
        let w1 = q.add((o + 1) * nin) as *const u8;
        let w2 = q.add((o + 2) * nin) as *const u8;
        let w3 = q.add((o + 3) * nin) as *const u8;
        let s0 = wsc.add(o * nb);
        let s1 = wsc.add((o + 1) * nb);
        let s2 = wsc.add((o + 2) * nb);
        let s3 = wsc.add((o + 3) * nb);
        let mut ti = 0usize;
        while ti + 6 <= nt {
            gemm_q8_quad_block::<6>(w0, w1, w2, w3, s0, s1, s2, s3, nb, a_base, corr_base, da_base, toks, ti, out, out_stride, base_o, o);
            ti += 6;
        }
        while ti + 5 <= nt {
            gemm_q8_quad_block::<5>(w0, w1, w2, w3, s0, s1, s2, s3, nb, a_base, corr_base, da_base, toks, ti, out, out_stride, base_o, o);
            ti += 5;
        }
        while ti + 4 <= nt {
            gemm_q8_quad_block::<4>(w0, w1, w2, w3, s0, s1, s2, s3, nb, a_base, corr_base, da_base, toks, ti, out, out_stride, base_o, o);
            ti += 4;
        }
        while ti + 3 <= nt {
            gemm_q8_quad_block::<3>(w0, w1, w2, w3, s0, s1, s2, s3, nb, a_base, corr_base, da_base, toks, ti, out, out_stride, base_o, o);
            ti += 3;
        }
        while ti + 2 <= nt {
            gemm_q8_quad_block::<2>(w0, w1, w2, w3, s0, s1, s2, s3, nb, a_base, corr_base, da_base, toks, ti, out, out_stride, base_o, o);
            ti += 2;
        }
        while ti < nt {
            let t = *toks.get_unchecked(ti) as usize;
            gemm_q8_row4(
                q,
                wsc,
                o,
                base_o,
                nin,
                nb,
                a_base.add(t * Q_STRIDE) as *const u8,
                corr_base.add(t * CORR_STRIDE),
                da_base.add(t * DA_STRIDE),
                out,
                out_stride,
                t,
            );
            ti += 1;
        }
        o += 4;
    }
    while o < nout {
        for &ti in toks {
            let t = ti as usize;
            gemm_q8_row1(
                q,
                wsc,
                o,
                base_o,
                nin,
                nb,
                a_base.add(t * Q_STRIDE) as *const u8,
                corr_base.add(t * CORR_STRIDE),
                da_base.add(t * DA_STRIDE),
                out,
                out_stride,
                t,
            );
        }
        o += 1;
    }
}

#[target_feature(enable = "avx512f,avx512bw,avx512dq,avx512vl,avx512vnni,avx2,fma")]
pub unsafe fn lm_head_argmax_avx512(
    q: *const i8,
    wsc: *const f32,
    a_base: *const i8,
    corr_base: *const i32,
    da_base: *const f32,
    nout: usize,
    nin: usize,
) -> (i32, f32) {
    let nb = nin / 32;
    let arow = a_base as *const u8;
    let crow = corr_base as *const i32;
    let darow = da_base;
    let zero = _mm512_setzero_si512();
    let mut best = 0i32;
    let mut bestv = f32::NEG_INFINITY;
    let mut o = 0usize;
    while o + 4 <= nout {
        let w0 = q.add(o * nin) as *const u8;
        let w1 = q.add((o + 1) * nin) as *const u8;
        let w2 = q.add((o + 2) * nin) as *const u8;
        let w3 = q.add((o + 3) * nin) as *const u8;
        let s0 = wsc.add(o * nb);
        let s1 = wsc.add((o + 1) * nb);
        let s2 = wsc.add((o + 2) * nb);
        let s3 = wsc.add((o + 3) * nb);
        let mut a0 = _mm256_setzero_ps();
        let mut a1 = _mm256_setzero_ps();
        let mut a2 = _mm256_setzero_ps();
        let mut a3 = _mm256_setzero_ps();
        let mut b = 0usize;
        while b + 2 <= nb {
            let a = _mm512_loadu_si512(arow.add(b * 32) as *const __m512i);
            let cv = _mm512_loadu_si512(crow.add(b * 8) as *const __m512i);
            let da0 = *darow.add(b);
            let da1 = *darow.add(b + 1);
            macro_rules! row {
                ($w:expr, $s:expr, $acc:ident) => {{
                    let wu = _mm512_loadu_si512($w.add(b * 32) as *const __m512i);
                    let v = _mm512_sub_epi32(_mm512_dpbusd_epi32(zero, wu, a), cv);
                    let qf = _mm512_cvtepi32_ps(v);
                    let lo = _mm512_castps512_ps256(qf);
                    let hi = _mm512_extractf32x8_ps(qf, 1);
                    let d0 = *$s.add(b) * da0;
                    let d1 = *$s.add(b + 1) * da1;
                    $acc = _mm256_fmadd_ps(_mm256_set1_ps(d0), lo, $acc);
                    $acc = _mm256_fmadd_ps(_mm256_set1_ps(d1), hi, $acc);
                }};
            }
            row!(w0, s0, a0);
            row!(w1, s1, a1);
            row!(w2, s2, a2);
            row!(w3, s3, a3);
            b += 2;
        }
        if b < nb {
            let a = _mm256_loadu_si256(arow.add(b * 32) as *const __m256i);
            let cv = _mm256_loadu_si256(crow.add(b * 8) as *const __m256i);
            let da = *darow.add(b);
            let z = _mm256_setzero_si256();
            macro_rules! row1 {
                ($w:expr, $s:expr, $acc:ident) => {{
                    let wu = _mm256_loadu_si256($w.add(b * 32) as *const __m256i);
                    let v = _mm256_sub_epi32(_mm256_dpbusd_epi32(z, wu, a), cv);
                    let qf = _mm256_cvtepi32_ps(v);
                    let d = *$s.add(b) * da;
                    $acc = _mm256_fmadd_ps(_mm256_set1_ps(d), qf, $acc);
                }};
            }
            row1!(w0, s0, a0);
            row1!(w1, s1, a1);
            row1!(w2, s2, a2);
            row1!(w3, s3, a3);
        }
        let r = [hsum256_ps(a0), hsum256_ps(a1), hsum256_ps(a2), hsum256_ps(a3)];
        for j in 0..4 {
            let s = r[j];
            if o + j == 0 || s > bestv {
                bestv = s;
                best = (o + j) as i32;
            }
        }
        o += 4;
    }
    while o < nout {
        let wrow = q.add(o * nin) as *const u8;
        let ws = wsc.add(o * nb);
        let mut acc = _mm256_setzero_ps();
        let mut b = 0usize;
        while b + 2 <= nb {
            let wu = _mm512_loadu_si512(wrow.add(b * 32) as *const __m512i);
            let a = _mm512_loadu_si512(arow.add(b * 32) as *const __m512i);
            let v = _mm512_dpbusd_epi32(zero, wu, a);
            let cv = _mm512_loadu_si512(crow.add(b * 8) as *const __m512i);
            let v = _mm512_sub_epi32(v, cv);
            let qf = _mm512_cvtepi32_ps(v);
            let lo = _mm512_castps512_ps256(qf);
            let hi = _mm512_extractf32x8_ps(qf, 1);
            let d0 = *ws.add(b) * *darow.add(b);
            let d1 = *ws.add(b + 1) * *darow.add(b + 1);
            acc = _mm256_fmadd_ps(_mm256_set1_ps(d0), lo, acc);
            acc = _mm256_fmadd_ps(_mm256_set1_ps(d1), hi, acc);
            b += 2;
        }
        if b < nb {
            let wu = _mm256_loadu_si256(wrow.add(b * 32) as *const __m256i);
            let a = _mm256_loadu_si256(arow.add(b * 32) as *const __m256i);
            let v = _mm256_dpbusd_epi32(_mm256_setzero_si256(), wu, a);
            let cv = _mm256_loadu_si256(crow.add(b * 8) as *const __m256i);
            let v = _mm256_sub_epi32(v, cv);
            let qf = _mm256_cvtepi32_ps(v);
            let d = *ws.add(b) * *darow.add(b);
            acc = _mm256_fmadd_ps(_mm256_set1_ps(d), qf, acc);
        }
        let s = hsum256_ps(acc);
        if o == 0 || s > bestv {
            bestv = s;
            best = o as i32;
        }
        o += 1;
    }
    (best, bestv)
}

// ================= exact-order SIMD kernels =================
use crate::engine::{engram_slots, f16_round, ggml_vexpf, read_f16_raw, EngramTables};
use crate::layout::*;

#[inline(always)]
unsafe fn reduce_u256_ordered(u: __m256) -> f32 {
    let hi = _mm256_extractf128_ps(u, 1);
    let lo = _mm256_castps256_ps128(u);
    let w = _mm_add_ps(hi, lo);
    let p = _mm_permute_ps(w, 0x4e);
    let x = _mm_add_ps(w, p);
    let l1 = _mm_shuffle_ps(x, x, 0x55);
    _mm_cvtss_f32(_mm_add_ss(x, l1))
}

#[inline(always)]
unsafe fn hsum512_exact(z: __m512) -> f32 {
    let hi = _mm512_extractf32x8_ps(z, 1);
    let lo = _mm512_castps512_ps256(z);
    reduce_u256_ordered(_mm256_add_ps(hi, lo))
}

#[inline(always)]
unsafe fn hsum16_avx2(lo: __m256, hi: __m256) -> f32 {
    reduce_u256_ordered(_mm256_add_ps(lo, hi))
}

#[target_feature(enable = "avx2,fma")]
pub unsafe fn dot_f32_avx2_exact(a: *const f32, b: *const f32, n: usize) -> f32 {
    let z = _mm256_setzero_ps();
    let mut lo = [z; 4];
    let mut hi = [z; 4];
    let mut i = 0usize;
    while i + 64 <= n {
        for j in 0..4 {
            let base = i + j * 16;
            lo[j] = _mm256_fmadd_ps(_mm256_loadu_ps(a.add(base)), _mm256_loadu_ps(b.add(base)), lo[j]);
            hi[j] = _mm256_fmadd_ps(_mm256_loadu_ps(a.add(base + 8)), _mm256_loadu_ps(b.add(base + 8)), hi[j]);
        }
        i += 64;
    }
    let slo = _mm256_add_ps(_mm256_add_ps(lo[0], lo[2]), _mm256_add_ps(lo[1], lo[3]));
    let shi = _mm256_add_ps(_mm256_add_ps(hi[0], hi[2]), _mm256_add_ps(hi[1], hi[3]));
    let mut r = hsum16_avx2(slo, shi);
    while i < n {
        r += *a.add(i) * *b.add(i);
        i += 1;
    }
    r
}

#[target_feature(enable = "avx512f,avx512bw,avx512dq,avx512vl,avx512vnni,avx2,fma")]
pub unsafe fn dot_f16_tiny_avx512(x: *const f32, y: *const f32, k: usize) -> f32 {
    let mut acc = _mm512_setzero_ps();
    let mut l = 0usize;
    while l + 16 <= k {
        acc = _mm512_fmadd_ps(_mm512_loadu_ps(x.add(l)), _mm512_loadu_ps(y.add(l)), acc);
        l += 16;
    }
    hsum512_exact(acc)
}

#[target_feature(enable = "avx2,fma")]
pub unsafe fn dot_f16_tiny_avx2(x: *const f32, y: *const f32, k: usize) -> f32 {
    let mut lo = _mm256_setzero_ps();
    let mut hi = _mm256_setzero_ps();
    let mut l = 0usize;
    while l + 16 <= k {
        lo = _mm256_fmadd_ps(_mm256_loadu_ps(x.add(l)), _mm256_loadu_ps(y.add(l)), lo);
        hi = _mm256_fmadd_ps(_mm256_loadu_ps(x.add(l + 8)), _mm256_loadu_ps(y.add(l + 8)), hi);
        l += 16;
    }
    hsum16_avx2(lo, hi)
}

#[target_feature(enable = "avx512f,avx512bw,avx512dq,avx512vl,avx512vnni,avx2,fma")]
pub unsafe fn dot_f16_vec_avx512(x: *const f32, y: *const f32, n: usize) -> f32 {
    let np = n & !63;
    let mut a0 = _mm512_setzero_ps();
    let mut a1 = _mm512_setzero_ps();
    let mut a2 = _mm512_setzero_ps();
    let mut a3 = _mm512_setzero_ps();
    let mut i = 0usize;
    while i < np {
        a0 = _mm512_fmadd_ps(_mm512_loadu_ps(x.add(i)), _mm512_loadu_ps(y.add(i)), a0);
        a1 = _mm512_fmadd_ps(_mm512_loadu_ps(x.add(i + 16)), _mm512_loadu_ps(y.add(i + 16)), a1);
        a2 = _mm512_fmadd_ps(_mm512_loadu_ps(x.add(i + 32)), _mm512_loadu_ps(y.add(i + 32)), a2);
        a3 = _mm512_fmadd_ps(_mm512_loadu_ps(x.add(i + 48)), _mm512_loadu_ps(y.add(i + 48)), a3);
        i += 64;
    }
    let s = _mm512_add_ps(_mm512_add_ps(a0, a2), _mm512_add_ps(a1, a3));
    let res = hsum512_exact(s);
    let mut sumd = res as f64;
    for k in np..n {
        sumd += ((*x.add(k)) * (*y.add(k))) as f64;
    }
    sumd as f32
}

#[target_feature(enable = "avx2,fma")]
pub unsafe fn dot_f16_vec_avx2(x: *const f32, y: *const f32, n: usize) -> f32 {
    let np = n & !63;
    let z = _mm256_setzero_ps();
    let mut lo = [z; 4];
    let mut hi = [z; 4];
    let mut i = 0usize;
    while i < np {
        for j in 0..4 {
            let base = i + j * 16;
            lo[j] = _mm256_fmadd_ps(_mm256_loadu_ps(x.add(base)), _mm256_loadu_ps(y.add(base)), lo[j]);
            hi[j] = _mm256_fmadd_ps(_mm256_loadu_ps(x.add(base + 8)), _mm256_loadu_ps(y.add(base + 8)), hi[j]);
        }
        i += 64;
    }
    let slo = _mm256_add_ps(_mm256_add_ps(lo[0], lo[2]), _mm256_add_ps(lo[1], lo[3]));
    let shi = _mm256_add_ps(_mm256_add_ps(hi[0], hi[2]), _mm256_add_ps(hi[1], hi[3]));
    let res = hsum16_avx2(slo, shi);
    let mut sumd = res as f64;
    for k in np..n {
        sumd += ((*x.add(k)) * (*y.add(k))) as f64;
    }
    sumd as f32
}

// ---------- router ----------
// Four length-1024 rows dotted with one x, sharing each x load; same
// 4-accumulator stepping-64 order and reduction as dot_row_1024_toks.
#[inline(always)]
#[target_feature(enable = "avx512f,avx512bw,avx512dq,avx512vl,avx512vnni,avx2,fma")]
unsafe fn dot4_rows_1024<const SS: bool>(
    x: *const f32,
    w0: *const f32,
    w1: *const f32,
    w2: *const f32,
    w3: *const f32,
    out: *mut f32,
    ss_out: *mut f32,
) {
    let mut a00 = _mm512_setzero_ps();
    let mut a01 = _mm512_setzero_ps();
    let mut a02 = _mm512_setzero_ps();
    let mut a03 = _mm512_setzero_ps();
    let mut a10 = _mm512_setzero_ps();
    let mut a11 = _mm512_setzero_ps();
    let mut a12 = _mm512_setzero_ps();
    let mut a13 = _mm512_setzero_ps();
    let mut a20 = _mm512_setzero_ps();
    let mut a21 = _mm512_setzero_ps();
    let mut a22 = _mm512_setzero_ps();
    let mut a23 = _mm512_setzero_ps();
    let mut a30 = _mm512_setzero_ps();
    let mut a31 = _mm512_setzero_ps();
    let mut a32 = _mm512_setzero_ps();
    let mut a33 = _mm512_setzero_ps();
    let mut s0 = _mm512_setzero_ps();
    let mut s1 = _mm512_setzero_ps();
    let mut s2 = _mm512_setzero_ps();
    let mut s3 = _mm512_setzero_ps();
    let mut i = 0usize;
    while i < 1024 {
        let x0 = _mm512_loadu_ps(x.add(i));
        let x1 = _mm512_loadu_ps(x.add(i + 16));
        let x2 = _mm512_loadu_ps(x.add(i + 32));
        let x3 = _mm512_loadu_ps(x.add(i + 48));
        if SS {
            s0 = _mm512_fmadd_ps(x0, x0, s0);
            s1 = _mm512_fmadd_ps(x1, x1, s1);
            s2 = _mm512_fmadd_ps(x2, x2, s2);
            s3 = _mm512_fmadd_ps(x3, x3, s3);
        }
        macro_rules! acc_row {
            ($w:expr, $a0:ident, $a1:ident, $a2:ident, $a3:ident) => {{
                $a0 = _mm512_fmadd_ps(x0, _mm512_loadu_ps($w.add(i)), $a0);
                $a1 = _mm512_fmadd_ps(x1, _mm512_loadu_ps($w.add(i + 16)), $a1);
                $a2 = _mm512_fmadd_ps(x2, _mm512_loadu_ps($w.add(i + 32)), $a2);
                $a3 = _mm512_fmadd_ps(x3, _mm512_loadu_ps($w.add(i + 48)), $a3);
            }};
        }
        acc_row!(w0, a00, a01, a02, a03);
        acc_row!(w1, a10, a11, a12, a13);
        acc_row!(w2, a20, a21, a22, a23);
        acc_row!(w3, a30, a31, a32, a33);
        i += 64;
    }
    *out = hsum512_exact(_mm512_add_ps(_mm512_add_ps(a00, a02), _mm512_add_ps(a01, a03)));
    *out.add(1) = hsum512_exact(_mm512_add_ps(_mm512_add_ps(a10, a12), _mm512_add_ps(a11, a13)));
    *out.add(2) = hsum512_exact(_mm512_add_ps(_mm512_add_ps(a20, a22), _mm512_add_ps(a21, a23)));
    *out.add(3) = hsum512_exact(_mm512_add_ps(_mm512_add_ps(a30, a32), _mm512_add_ps(a31, a33)));
    if SS {
        *ss_out = hsum512_exact(_mm512_add_ps(_mm512_add_ps(s0, s2), _mm512_add_ps(s1, s3)));
    }
}

#[inline(always)]
#[target_feature(enable = "avx512f,avx512bw,avx512dq,avx512vl,avx512vnni,avx2,fma")]
unsafe fn router_finish(
    x: *const f32,
    rb: *const f32,
    h: *mut f32,
    w: *mut f32,
    g: &mut [f32; 8],
    ss: f32,
) {
    let scale = 1.0f32 / (ss / 1024.0f32 + 1e-6f32).sqrt();
    for k in 0..8 {
        g[k] = g[k].mul_add(scale, *rb.add(k));
    }
    let m = g[0].max(g[1]).max(g[2].max(g[3]));
    let e0 = (g[0] - m).exp();
    let e1 = (g[1] - m).exp();
    let e2 = (g[2] - m).exp();
    let e3 = (g[3] - m).exp();
    let inv = 1.0f32 / (e0 + e1 + e2 + e3);
    let s0 = _mm512_set1_ps(e0);
    let s1 = _mm512_set1_ps(e1);
    let s2 = _mm512_set1_ps(e2);
    let s3 = _mm512_set1_ps(e3);
    let si = _mm512_set1_ps(inv);
    let mut i = 0usize;
    while i + 16 <= 256 {
        let x0 = _mm512_loadu_ps(x.add(i));
        let x1 = _mm512_loadu_ps(x.add(256 + i));
        let x2 = _mm512_loadu_ps(x.add(512 + i));
        let x3 = _mm512_loadu_ps(x.add(768 + i));
        let mut v = _mm512_mul_ps(s1, x1);
        v = _mm512_fmadd_ps(s0, x0, v);
        v = _mm512_fmadd_ps(s2, x2, v);
        v = _mm512_fmadd_ps(s3, x3, v);
        v = _mm512_mul_ps(v, si);
        _mm512_storeu_ps(h.add(i), v);
        i += 16;
    }
    for s in 0..4 {
        *w.add(s) = 2.0f32 / (1.0f32 + (-g[4 + s]).exp());
    }
}

#[target_feature(enable = "avx512f,avx512bw,avx512dq,avx512vl,avx512vnni,avx2,fma")]
pub unsafe fn router_avx512(
    res: *const f32,
    rw: *const f32,
    rb: *const f32,
    t_count: usize,
    hidden: *mut f32,
    write: *mut f32,
) {
    for t in 0..t_count {
        let x = res.add(t * 1024);
        let mut g = [0.0f32; 8];
        let mut ss = 0.0f32;
        dot4_rows_1024::<true>(x, rw, rw.add(1024), rw.add(2048), rw.add(3072), g.as_mut_ptr(), &mut ss);
        dot4_rows_1024::<false>(
            x,
            rw.add(4096),
            rw.add(5120),
            rw.add(6144),
            rw.add(7168),
            g.as_mut_ptr().add(4),
            std::ptr::null_mut(),
        );
        router_finish(x, rb, hidden.add(t * 256), write.add(t * 4), &mut g, ss);
    }
}

#[target_feature(enable = "avx2,fma")]
pub unsafe fn router_avx2(
    res: *const f32,
    rw: *const f32,
    rb: *const f32,
    t_count: usize,
    hidden: *mut f32,
    write: *mut f32,
) {
    for t in 0..t_count {
        let x = res.add(t * 1024);
        let ss = dot_f32_avx2_exact(x, x, 1024);
        let scale = 1.0f32 / (ss / 1024.0f32 + 1e-6f32).sqrt();
        let mut g = [0.0f32; 8];
        for k in 0..8 {
            let value = dot_f32_avx2_exact(rw.add(k * 1024), x, 1024);
            g[k] = value.mul_add(scale, *rb.add(k));
        }
        let m = g[0].max(g[1]).max(g[2].max(g[3]));
        let e0 = (g[0] - m).exp();
        let e1 = (g[1] - m).exp();
        let e2 = (g[2] - m).exp();
        let e3 = (g[3] - m).exp();
        let inv = 1.0f32 / (e0 + e1 + e2 + e3);
        let s0 = _mm256_set1_ps(e0);
        let s1 = _mm256_set1_ps(e1);
        let s2 = _mm256_set1_ps(e2);
        let s3 = _mm256_set1_ps(e3);
        let si = _mm256_set1_ps(inv);
        let h = hidden.add(t * 256);
        let mut i = 0usize;
        while i + 8 <= 256 {
            let x0 = _mm256_loadu_ps(x.add(i));
            let x1 = _mm256_loadu_ps(x.add(256 + i));
            let x2 = _mm256_loadu_ps(x.add(512 + i));
            let x3 = _mm256_loadu_ps(x.add(768 + i));
            let mut v = _mm256_mul_ps(s1, x1);
            v = _mm256_fmadd_ps(s0, x0, v);
            v = _mm256_fmadd_ps(s2, x2, v);
            v = _mm256_fmadd_ps(s3, x3, v);
            v = _mm256_mul_ps(v, si);
            _mm256_storeu_ps(h.add(i), v);
            i += 8;
        }
        let w = write.add(t * 4);
        for s in 0..4 {
            *w.add(s) = 2.0f32 / (1.0f32 + (-g[4 + s]).exp());
        }
    }
}

// ---------- residual update ----------
#[target_feature(enable = "avx512f,avx512bw,avx512dq,avx512vl,avx512vnni,avx2,fma")]
pub unsafe fn update_residual_avx512(res: *mut f32, write: *const f32, branch: *const f32, t_count: usize) {
    for t in 0..t_count {
        let r = res.add(t * 1024);
        let w = write.add(t * 4);
        let b = branch.add(t * 256);
        for s in 0..4 {
            let g = _mm512_set1_ps(*w.add(s));
            let rs = r.add(s * 256);
            let mut d = 0usize;
            while d + 16 <= 256 {
                let cur = _mm512_loadu_ps(rs.add(d));
                let bv = _mm512_loadu_ps(b.add(d));
                _mm512_storeu_ps(rs.add(d), _mm512_fmadd_ps(g, bv, cur));
                d += 16;
            }
        }
    }
}

#[target_feature(enable = "avx2,fma")]
pub unsafe fn update_residual_avx2(res: *mut f32, write: *const f32, branch: *const f32, t_count: usize) {
    for t in 0..t_count {
        let r = res.add(t * 1024);
        let w = write.add(t * 4);
        let b = branch.add(t * 256);
        for s in 0..4 {
            let g = _mm256_set1_ps(*w.add(s));
            let rs = r.add(s * 256);
            let mut d = 0usize;
            while d + 8 <= 256 {
                let cur = _mm256_loadu_ps(rs.add(d));
                let bv = _mm256_loadu_ps(b.add(d));
                _mm256_storeu_ps(rs.add(d), _mm256_fmadd_ps(g, bv, cur));
                d += 8;
            }
        }
    }
}

// ---------- f16 rounding ----------
#[inline(always)]
#[target_feature(enable = "avx512f,avx512bw,avx512dq,avx512vl,avx512vnni,avx2,fma,f16c")]
unsafe fn round_f16_avx512(p: *mut f32, n: usize) {
    let mut i = 0usize;
    while i + 16 <= n {
        let v = _mm512_loadu_ps(p.add(i));
        let h = _mm512_cvtps_ph(v, 0);
        _mm512_storeu_ps(p.add(i), _mm512_cvtph_ps(h));
        i += 16;
    }
    while i < n {
        *p.add(i) = f16_round(*p.add(i));
        i += 1;
    }
}

#[inline(always)]
#[target_feature(enable = "avx2,fma,f16c")]
unsafe fn round_f16_avx2(p: *mut f32, n: usize) {
    let mut i = 0usize;
    while i + 8 <= n {
        let v = _mm256_loadu_ps(p.add(i));
        let h = _mm256_cvtps_ph(v, 0);
        _mm256_storeu_ps(p.add(i), _mm256_cvtph_ps(h));
        i += 8;
    }
    while i < n {
        *p.add(i) = f16_round(*p.add(i));
        i += 1;
    }
}

// ---------- exp / softmax ----------
#[inline(always)]
#[target_feature(enable = "avx512f,avx512bw,avx512dq,avx512vl,avx512vnni,avx2,fma")]
unsafe fn vexpf_avx512(x: __m512) -> __m512 {
    let r = _mm512_set1_ps(f32::from_bits(0x4b40_0000));
    let z = _mm512_fmadd_ps(x, _mm512_set1_ps(f32::from_bits(0x3fb8_aa3b)), r);
    let n = _mm512_sub_ps(z, r);
    let c2 = _mm512_set1_ps(f32::from_bits(0x3f31_7200));
    let c3 = _mm512_set1_ps(f32::from_bits(0x35bf_be8e));
    let b = _mm512_fnmadd_ps(n, c3, _mm512_fnmadd_ps(n, c2, x));
    let u = _mm512_mul_ps(b, b);
    let j = _mm512_fmadd_ps(
        _mm512_fmadd_ps(
            _mm512_fmadd_ps(_mm512_set1_ps(f32::from_bits(0x3c07_2010)), b, _mm512_set1_ps(f32::from_bits(0x3d2b_9f17))),
            u,
            _mm512_fmadd_ps(_mm512_set1_ps(f32::from_bits(0x3e2a_af33)), b, _mm512_set1_ps(f32::from_bits(0x3eff_fedb))),
        ),
        u,
        _mm512_fmadd_ps(_mm512_set1_ps(f32::from_bits(0x3f7f_fff6)), b, _mm512_set1_ps(1.0)),
    );
    let res = _mm512_scalef_ps(j, n);
    let zero = _mm512_setzero_ps();
    let d = _mm512_cmp_ps_mask(_mm512_abs_ps(n), _mm512_set1_ps(192.0), _CMP_GT_OQ);
    if d == 0 {
        return res;
    }
    let alt = _mm512_mask_blend_ps(
        _mm512_cmp_ps_mask(n, zero, _CMP_LE_OQ),
        _mm512_set1_ps(f32::INFINITY),
        zero,
    );
    _mm512_mask_blend_ps(d, res, alt)
}

#[inline(always)]
#[target_feature(enable = "avx2,fma")]
unsafe fn vexpf_avx2(x: __m256) -> __m256 {
    let r = _mm256_set1_ps(f32::from_bits(0x4b40_0000));
    let z = _mm256_fmadd_ps(x, _mm256_set1_ps(f32::from_bits(0x3fb8_aa3b)), r);
    let n = _mm256_sub_ps(z, r);
    let c2 = _mm256_set1_ps(f32::from_bits(0x3f31_7200));
    let c3 = _mm256_set1_ps(f32::from_bits(0x35bf_be8e));
    let b = _mm256_fnmadd_ps(n, c3, _mm256_fnmadd_ps(n, c2, x));
    let u = _mm256_mul_ps(b, b);
    let j = _mm256_fmadd_ps(
        _mm256_fmadd_ps(
            _mm256_fmadd_ps(_mm256_set1_ps(f32::from_bits(0x3c07_2010)), b, _mm256_set1_ps(f32::from_bits(0x3d2b_9f17))),
            u,
            _mm256_fmadd_ps(_mm256_set1_ps(f32::from_bits(0x3e2a_af33)), b, _mm256_set1_ps(f32::from_bits(0x3eff_fedb))),
        ),
        u,
        _mm256_fmadd_ps(_mm256_set1_ps(f32::from_bits(0x3f7f_fff6)), b, _mm256_set1_ps(1.0)),
    );
    let zero = _mm256_setzero_ps();
    let ni = _mm256_cvtps_epi32(n);
    let inr = _mm256_and_si256(
        _mm256_cmpgt_epi32(ni, _mm256_set1_epi32(-127)),
        _mm256_cmpgt_epi32(_mm256_set1_epi32(128), ni),
    );
    let pow2 = _mm256_castsi256_ps(_mm256_slli_epi32(_mm256_add_epi32(ni, _mm256_set1_epi32(127)), 23));
    let res = _mm256_mul_ps(j, pow2);
    let d = _mm256_cmp_ps(_mm256_andnot_ps(_mm256_set1_ps(-0.0), n), _mm256_set1_ps(192.0), _CMP_GT_OQ);
    let alt = _mm256_blendv_ps(
        _mm256_set1_ps(f32::INFINITY),
        zero,
        _mm256_cmp_ps(n, zero, _CMP_LE_OQ),
    );
    let mut r = _mm256_blendv_ps(res, alt, d);
    // lanes with |n| > 126 (and not d) need scalef subnormal/overflow: scalar fallback
    let exc = _mm256_andnot_ps(d, _mm256_cmp_ps(_mm256_castsi256_ps(inr), zero, _CMP_EQ_OQ));
    if _mm256_movemask_ps(exc) != 0 {
        let mut xa = [0.0f32; 8];
        let mut ra = [0.0f32; 8];
        _mm256_storeu_ps(xa.as_mut_ptr(), x);
        _mm256_storeu_ps(ra.as_mut_ptr(), r);
        let m = _mm256_movemask_ps(exc);
        for l in 0..8 {
            if (m >> l) & 1 != 0 {
                ra[l] = ggml_vexpf(xa[l]);
            }
        }
        r = _mm256_loadu_ps(ra.as_ptr());
    }
    r
}

#[inline(always)]
#[target_feature(enable = "avx512f,avx512bw,avx512dq,avx512vl,avx512vnni,avx2,fma")]
unsafe fn softmax_avx512(raw: *const f32, n_kv: usize, valid: usize, scale: f32, probs: *mut f32) {
    let mut max = f32::NEG_INFINITY;
    for i in 0..valid {
        let v = *raw.add(i) * scale;
        if v > max {
            max = v;
        }
    }
    let smax = _mm512_set1_ps(max);
    let sscale = _mm512_set1_ps(scale);
    let mut sumd = 0.0f64;
    let mut i = 0usize;
    while i < n_kv {
        if i >= valid {
            _mm512_storeu_ps(probs.add(i), _mm512_setzero_ps());
            i += 16;
            continue;
        }
        let x = if i + 16 <= valid {
            _mm512_sub_ps(_mm512_mul_ps(_mm512_loadu_ps(raw.add(i)), sscale), smax)
        } else {
            let mut t = [0.0f32; 16];
            for j in 0..16 {
                let idx = i + j;
                t[j] = if idx < valid {
                    (*raw.add(idx) * scale) - max
                } else {
                    f32::NEG_INFINITY
                };
            }
            _mm512_loadu_ps(t.as_ptr())
        };
        let val = vexpf_avx512(x);
        _mm512_storeu_ps(probs.add(i), val);
        sumd += hsum512_exact(val) as f64;
        i += 16;
    }
    let inv = (1.0f64 / sumd) as f32;
    let si = _mm512_set1_ps(inv);
    let mut k = 0usize;
    while k + 16 <= n_kv {
        _mm512_storeu_ps(probs.add(k), _mm512_mul_ps(_mm512_loadu_ps(probs.add(k)), si));
        k += 16;
    }
    while k < n_kv {
        *probs.add(k) *= inv;
        k += 1;
    }
}

#[inline(always)]
#[target_feature(enable = "avx2,fma")]
unsafe fn softmax_avx2(raw: *const f32, n_kv: usize, valid: usize, scale: f32, probs: *mut f32) {
    let mut max = f32::NEG_INFINITY;
    for i in 0..valid {
        let v = *raw.add(i) * scale;
        if v > max {
            max = v;
        }
    }
    let smax = _mm256_set1_ps(max);
    let sscale = _mm256_set1_ps(scale);
    let mut sumd = 0.0f64;
    let mut i = 0usize;
    while i < n_kv {
        if i >= valid {
            _mm256_storeu_ps(probs.add(i), _mm256_setzero_ps());
            _mm256_storeu_ps(probs.add(i + 8), _mm256_setzero_ps());
            i += 16;
            continue;
        }
        let (xlo, xhi) = if i + 16 <= valid {
            (
                _mm256_sub_ps(_mm256_mul_ps(_mm256_loadu_ps(raw.add(i)), sscale), smax),
                _mm256_sub_ps(_mm256_mul_ps(_mm256_loadu_ps(raw.add(i + 8)), sscale), smax),
            )
        } else {
            let mut t = [0.0f32; 16];
            for j in 0..16 {
                let idx = i + j;
                t[j] = if idx < valid {
                    (*raw.add(idx) * scale) - max
                } else {
                    f32::NEG_INFINITY
                };
            }
            (_mm256_loadu_ps(t.as_ptr()), _mm256_loadu_ps(t.as_ptr().add(8)))
        };
        let vlo = vexpf_avx2(xlo);
        let vhi = vexpf_avx2(xhi);
        _mm256_storeu_ps(probs.add(i), vlo);
        _mm256_storeu_ps(probs.add(i + 8), vhi);
        sumd += hsum16_avx2(vlo, vhi) as f64;
        i += 16;
    }
    let inv = (1.0f64 / sumd) as f32;
    let si = _mm256_set1_ps(inv);
    let mut k = 0usize;
    while k + 8 <= n_kv {
        _mm256_storeu_ps(probs.add(k), _mm256_mul_ps(_mm256_loadu_ps(probs.add(k)), si));
        k += 8;
    }
    while k < n_kv {
        *probs.add(k) *= inv;
        k += 1;
    }
}


// ---------- attention (one token, KV cache already filled by the engine) ----------
#[target_feature(enable = "avx512f,avx512bw,avx512dq,avx512vl,avx512vnni,avx2,fma,f16c")]
pub unsafe fn attention_tok_avx512(
    qkv_t: *mut f32,
    pos: usize,
    n_kv: usize,
    layer: usize,
    kv: *mut f32,
    att_t: *mut f32,
) {
    let scale = 1.0f32 / 32.0f32.sqrt();
    let cbase = kv.add(layer * 32768);
    let kcache = cbase;
    let vcache = cbase.add(16384);
    let mut scores = [[0.0f32; 256]; 4];
    let valid = pos + 1;
    for kvh in 0..2 {
        // QK dots for the four heads sharing this KV head: load each K row once.
        let mut q0 = [_mm512_setzero_ps(); 4];
        let mut q1 = [_mm512_setzero_ps(); 4];
        for hh in 0..4 {
            let qptr = qkv_t.add((kvh * 4 + hh) * 32);
            q0[hh] = _mm512_loadu_ps(qptr);
            q1[hh] = _mm512_loadu_ps(qptr.add(16));
        }
        for s in 0..valid {
            let kptr = kcache.add(s * 64 + kvh * 32);
            let k0 = _mm512_loadu_ps(kptr);
            let k1 = _mm512_loadu_ps(kptr.add(16));
            for hh in 0..4 {
                let acc = _mm512_fmadd_ps(q1[hh], k1, _mm512_mul_ps(q0[hh], k0));
                scores[hh][s] = hsum512_exact(acc);
            }
        }
        for hh in 0..4 {
            let sp = scores[hh].as_mut_ptr();
            softmax_avx512(sp, n_kv, valid, scale, sp);
            round_f16_avx512(sp, n_kv);
        }
        // Batched V dots, 4 dims x 4 heads: each V row load is shared by the
        // four heads. Each output keeps the same lane/position grouping as
        // dot_f16_tiny, so the result is bit-identical.
        let mut d0 = 0usize;
        while d0 < 32 {
            let mut acc = [_mm512_setzero_ps(); 16];
            let mut l = 0usize;
            while l + 16 <= n_kv {
                let pv = [
                    _mm512_loadu_ps(scores[0].as_ptr().add(l)),
                    _mm512_loadu_ps(scores[1].as_ptr().add(l)),
                    _mm512_loadu_ps(scores[2].as_ptr().add(l)),
                    _mm512_loadu_ps(scores[3].as_ptr().add(l)),
                ];
                for j in 0..4 {
                    let vv = _mm512_loadu_ps(vcache.add((kvh * 32 + d0 + j) * 256 + l));
                    for hh in 0..4 {
                        let idx = hh * 4 + j;
                        acc[idx] = _mm512_fmadd_ps(vv, pv[hh], acc[idx]);
                    }
                }
                l += 16;
            }
            for hh in 0..4 {
                for j in 0..4 {
                    *att_t.add((kvh * 4 + hh) * 32 + d0 + j) = hsum512_exact(acc[hh * 4 + j]);
                }
            }
            d0 += 4;
        }
    }
}

#[target_feature(enable = "avx2,fma,f16c")]
pub unsafe fn attention_tok_avx2(
    qkv_t: *mut f32,
    pos: usize,
    n_kv: usize,
    layer: usize,
    kv: *mut f32,
    att_t: *mut f32,
) {
    let scale = 1.0f32 / 32.0f32.sqrt();
    let cbase = kv.add(layer * 32768);
    let kcache = cbase;
    let vcache = cbase.add(16384);
    let mut raw = [0.0f32; 256];
    let mut probs = [0.0f32; 256];
    let valid = pos + 1;
    for h in 0..8 {
        let kvh = h >> 2;
        let qptr = qkv_t.add(h * 32);
        let q0 = _mm256_loadu_ps(qptr);
        let q1 = _mm256_loadu_ps(qptr.add(8));
        let q2 = _mm256_loadu_ps(qptr.add(16));
        let q3 = _mm256_loadu_ps(qptr.add(24));
        for s in 0..valid {
            let kptr = kcache.add(s * 64 + kvh * 32);
            let lo = _mm256_fmadd_ps(q2, _mm256_loadu_ps(kptr.add(16)), _mm256_mul_ps(q0, _mm256_loadu_ps(kptr)));
            let hi = _mm256_fmadd_ps(q3, _mm256_loadu_ps(kptr.add(24)), _mm256_mul_ps(q1, _mm256_loadu_ps(kptr.add(8))));
            *raw.as_mut_ptr().add(s) = hsum16_avx2(lo, hi);
        }
        softmax_avx2(raw.as_ptr(), n_kv, valid, scale, probs.as_mut_ptr());
        round_f16_avx2(probs.as_mut_ptr(), n_kv);
        let mut d0 = 0usize;
        while d0 < 32 {
            let z = _mm256_setzero_ps();
            let mut lo = [z; 4];
            let mut hi = [z; 4];
            let mut l = 0usize;
            while l + 16 <= n_kv {
                let plo = _mm256_loadu_ps(probs.as_ptr().add(l));
                let phi = _mm256_loadu_ps(probs.as_ptr().add(l + 8));
                for j in 0..4 {
                    let vp = vcache.add((kvh * 32 + d0 + j) * 256 + l);
                    lo[j] = _mm256_fmadd_ps(_mm256_loadu_ps(vp), plo, lo[j]);
                    hi[j] = _mm256_fmadd_ps(_mm256_loadu_ps(vp.add(8)), phi, hi[j]);
                }
                l += 16;
            }
            for j in 0..4 {
                *att_t.add(h * 32 + d0 + j) = reduce_u256_ordered(_mm256_add_ps(lo[j], hi[j]));
            }
            d0 += 4;
        }
    }
}
// ---------- engram ----------
#[target_feature(enable = "avx2,fma,f16c")]
unsafe fn engram_body_avx2(
    hidden: *mut f32,
    tokens: &[u32],
    pos: usize,
    f: *const f32,
    tables: EngramTables,
    prefill: bool,
) {
    let slots = engram_slots(tokens, pos);
    let t2 = tables.base.add(tables.off[0]);
    let t3 = tables.base.add(tables.off[1]);
    let t4 = tables.base.add(tables.off[2]);
    let mut mem = [0.0f32; 64];
    let p2 = t2.add(slots[0] * 64);
    for j in 0..32 {
        mem[j] = read_f16_raw(p2.add(j * 2));
    }
    let p3 = t3.add(slots[1] * 32);
    let p4 = t4.add(slots[2] * 32);
    for j in 0..16 {
        mem[32 + j] = read_f16_raw(p3.add(j * 2));
        mem[48 + j] = read_f16_raw(p4.add(j * 2));
    }
    let wq = f.add(ENGRAM_QUERY_F);
    let wk = f.add(ENGRAM_KEY_F);
    let wv = f.add(ENGRAM_VALUE_F);
    let mut qv = [0.0f32; 32];
    let mut kv = [0.0f32; 32];
    let mut hf = [0.0f32; 256];
    for i in 0..256 {
        hf[i] = *hidden.add(i);
    }
    round_f16_avx2(hf.as_mut_ptr(), 256);
    for o in 0..32 {
        let wr = wq.add(o * 256);
        qv[o] = if prefill {
            dot_f16_tiny_avx2(wr, hf.as_ptr(), 256)
        } else {
            dot_f16_vec_avx2(wr, hf.as_ptr(), 256)
        };
        let wkr = wk.add(o * 64);
        kv[o] = if prefill {
            dot_f16_tiny_avx2(wkr, mem.as_ptr(), 64)
        } else {
            dot_f16_vec_avx2(wkr, mem.as_ptr(), 64)
        };
    }
    let mut q2 = 0.0f32;
    let mut k2 = 0.0f32;
    for j in 0..32 {
        q2 += qv[j] * qv[j];
        k2 += kv[j] * kv[j];
    }
    let qs = 1.0f32 / (q2 / 32.0f32 + 1e-6f32).sqrt();
    let ks = 1.0f32 / (k2 / 32.0f32 + 1e-6f32).sqrt();
    let mut dot = 0.0f32;
    for j in 0..32 {
        dot += (qv[j] * qs) * (kv[j] * ks);
    }
    let gain = 2.0f32 / (1.0f32 + (-dot / 32.0f32.sqrt()).exp());
    let mut sv = [0.0f32; 256];
    for o in 0..256 {
        let wr = wv.add(o * 64);
        sv[o] = if prefill {
            dot_f16_tiny_avx2(wr, mem.as_ptr(), 64)
        } else {
            dot_f16_vec_avx2(wr, mem.as_ptr(), 64)
        };
    }
    let sg = _mm256_set1_ps(gain);
    let mut i = 0usize;
    while i + 8 <= 256 {
        let h = _mm256_loadu_ps(hidden.add(i));
        let v = _mm256_loadu_ps(sv.as_ptr().add(i));
        _mm256_storeu_ps(hidden.add(i), _mm256_fmadd_ps(sg, v, h));
        i += 8;
    }
}

#[target_feature(enable = "avx2,fma,f16c")]
pub unsafe fn engram_avx2(
    hidden: *mut f32,
    tokens: &[u32],
    pos: usize,
    f: *const f32,
    tables: EngramTables,
    prefill: bool,
) {
    engram_body_avx2(hidden, tokens, pos, f, tables, prefill);
}

#[inline(always)]
#[target_feature(enable = "avx512f,avx512bw,avx512dq,avx512vl,avx512vnni,avx2,fma,f16c")]
unsafe fn engram_prefill_block<const M: usize>(
    hidden: *mut f32,
    tokens: &[u32],
    pos0: usize,
    t0: usize,
    f: *const f32,
    tables: EngramTables,
) {
    let t2 = tables.base.add(tables.off[0]);
    let t3 = tables.base.add(tables.off[1]);
    let t4 = tables.base.add(tables.off[2]);
    let mut mem = [[0.0f32; 64]; M];
    let mut hf = [[0.0f32; 256]; M];
    for c in 0..M {
        let slots = engram_slots(tokens, pos0 + t0 + c);
        let p2 = t2.add(slots[0] * 64);
        for j in 0..32 {
            mem[c][j] = read_f16_raw(p2.add(j * 2));
        }
        let p3 = t3.add(slots[1] * 32);
        let p4 = t4.add(slots[2] * 32);
        for j in 0..16 {
            mem[c][32 + j] = read_f16_raw(p3.add(j * 2));
            mem[c][48 + j] = read_f16_raw(p4.add(j * 2));
        }
        let h = hidden.add((t0 + c) * 256);
        for i in 0..256 {
            hf[c][i] = *h.add(i);
        }
        round_f16_avx2(hf[c].as_mut_ptr(), 256);
    }
    let wq = f.add(ENGRAM_QUERY_F);
    let wk = f.add(ENGRAM_KEY_F);
    let wv = f.add(ENGRAM_VALUE_F);
    let mut qv = [[0.0f32; 32]; M];
    let mut kv = [[0.0f32; 32]; M];
    let mut sv = [[0.0f32; 256]; M];
    for o in 0..32 {
        let wr = wq.add(o * 256);
        let mut acc = [_mm512_setzero_ps(); M];
        let mut l = 0usize;
        while l < 256 {
            let w0 = _mm512_loadu_ps(wr.add(l));
            for c in 0..M {
                acc[c] = _mm512_fmadd_ps(_mm512_loadu_ps(hf[c].as_ptr().add(l)), w0, acc[c]);
            }
            l += 16;
        }
        for c in 0..M {
            qv[c][o] = hsum512_exact(acc[c]);
        }
    }
    for o in 0..32 {
        let wr = wk.add(o * 64);
        let mut acc = [_mm512_setzero_ps(); M];
        let mut l = 0usize;
        while l < 64 {
            let w0 = _mm512_loadu_ps(wr.add(l));
            for c in 0..M {
                acc[c] = _mm512_fmadd_ps(_mm512_loadu_ps(mem[c].as_ptr().add(l)), w0, acc[c]);
            }
            l += 16;
        }
        for c in 0..M {
            kv[c][o] = hsum512_exact(acc[c]);
        }
    }
    let mut gain = [0.0f32; M];
    for c in 0..M {
        let mut q2 = 0.0f32;
        let mut k2 = 0.0f32;
        for j in 0..32 {
            q2 += qv[c][j] * qv[c][j];
            k2 += kv[c][j] * kv[c][j];
        }
        let qs = 1.0f32 / (q2 / 32.0f32 + 1e-6f32).sqrt();
        let ks = 1.0f32 / (k2 / 32.0f32 + 1e-6f32).sqrt();
        let mut dot = 0.0f32;
        for j in 0..32 {
            dot += (qv[c][j] * qs) * (kv[c][j] * ks);
        }
        gain[c] = 2.0f32 / (1.0f32 + (-dot / 32.0f32.sqrt()).exp());
    }
    for o in 0..256 {
        let wr = wv.add(o * 64);
        let mut acc = [_mm512_setzero_ps(); M];
        let mut l = 0usize;
        while l < 64 {
            let w0 = _mm512_loadu_ps(wr.add(l));
            for c in 0..M {
                acc[c] = _mm512_fmadd_ps(_mm512_loadu_ps(mem[c].as_ptr().add(l)), w0, acc[c]);
            }
            l += 16;
        }
        for c in 0..M {
            sv[c][o] = hsum512_exact(acc[c]);
        }
    }
    for c in 0..M {
        let h = hidden.add((t0 + c) * 256);
        let sg = _mm512_set1_ps(gain[c]);
        let mut i = 0usize;
        while i < 256 {
            let hv = _mm512_loadu_ps(h.add(i));
            let svv = _mm512_loadu_ps(sv[c].as_ptr().add(i));
            _mm512_storeu_ps(h.add(i), _mm512_fmadd_ps(sg, svv, hv));
            i += 16;
        }
    }
}

#[target_feature(enable = "avx512f,avx512bw,avx512dq,avx512vl,avx512vnni,avx2,fma,f16c")]
pub unsafe fn engram_batch_avx512(
    hidden: *mut f32,
    tokens: &[u32],
    pos0: usize,
    t_count: usize,
    f: *const f32,
    tables: EngramTables,
) {
    let mut t = 0usize;
    while t + 12 <= t_count {
        engram_prefill_block::<12>(hidden, tokens, pos0, t, f, tables);
        t += 12;
    }
    if t + 8 <= t_count {
        engram_prefill_block::<8>(hidden, tokens, pos0, t, f, tables);
        t += 8;
    }
    if t + 5 <= t_count {
        engram_prefill_block::<5>(hidden, tokens, pos0, t, f, tables);
        t += 5;
    }
    while t + 4 <= t_count {
        engram_prefill_block::<4>(hidden, tokens, pos0, t, f, tables);
        t += 4;
    }
    if t + 3 <= t_count {
        engram_prefill_block::<3>(hidden, tokens, pos0, t, f, tables);
        t += 3;
    }
    if t + 2 <= t_count {
        engram_prefill_block::<2>(hidden, tokens, pos0, t, f, tables);
        t += 2;
    }
    if t < t_count {
        engram_prefill_block::<1>(hidden, tokens, pos0, t, f, tables);
    }
}

#[target_feature(enable = "avx2,fma,f16c")]
pub unsafe fn engram_batch_avx2(
    hidden: *mut f32,
    tokens: &[u32],
    pos0: usize,
    t_count: usize,
    f: *const f32,
    tables: EngramTables,
) {
    for t in 0..t_count {
        engram_body_avx2(hidden.add(t * 256), tokens, pos0 + t, f, tables, true);
    }
}

#[target_feature(enable = "avx512f,avx512bw,avx512dq,avx512vl,avx512vnni,avx2,fma,f16c")]
pub unsafe fn engram_avx512(
    hidden: *mut f32,
    tokens: &[u32],
    pos: usize,
    f: *const f32,
    tables: EngramTables,
    prefill: bool,
) {
    engram_body_avx2(hidden, tokens, pos, f, tables, prefill);
}

// ---------- activation quantization ----------
#[inline(always)]
#[target_feature(enable = "avx512f,avx512bw,avx512dq,avx512vl,avx512vnni,avx2,fma")]
unsafe fn quant_row_avx512(
    x: *const f32,
    nin: usize,
    t: usize,
    a_base: *mut i8,
    corr_base: *mut i32,
    da_base: *mut f32,
) {
    let nb = nin / 32;
    let a_out = a_base.add(t * Q_STRIDE);
    let corr_out = corr_base.add(t * CORR_STRIDE);
    let da_out = da_base.add(t * DA_STRIDE);
    let sign = _mm512_set1_ps(-0.0);
    for b in 0..nb {
        let xb = x.add(b * 32);
        let v0 = _mm512_loadu_ps(xb);
        let v1 = _mm512_loadu_ps(xb.add(16));
        let a0 = _mm512_andnot_ps(sign, v0);
        let a1 = _mm512_andnot_ps(sign, v1);
        let amax = _mm512_reduce_max_ps(_mm512_max_ps(a0, a1));
        let d = amax / 127.0f32;
        let id = if amax != 0.0 { 127.0f32 / amax } else { 0.0f32 };
        *da_out.add(b) = f16_round(d);
        let sid = _mm512_set1_ps(id);
        let r0 = _mm512_roundscale_ps(_mm512_mul_ps(v0, sid), 8);
        let r1 = _mm512_roundscale_ps(_mm512_mul_ps(v1, sid), 8);
        let q0 = _mm512_cvtps_epi32(r0);
        let q1 = _mm512_cvtps_epi32(r1);
        let b0 = _mm512_cvtepi32_epi8(q0);
        let b1 = _mm512_cvtepi32_epi8(q1);
        _mm_storeu_si128(a_out.add(b * 32) as *mut __m128i, b0);
        _mm_storeu_si128(a_out.add(b * 32 + 16) as *mut __m128i, b1);
        // 8 correction lanes = 128 * sum of each group of 4 activation bytes.
        let bytes = _mm256_inserti128_si256(_mm256_castsi128_si256(b0), b1, 1);
        let i16v = _mm512_cvtepi8_epi16(bytes);
        let pairs = _mm512_madd_epi16(i16v, _mm512_set1_epi16(1));
        let lo = _mm512_castsi512_si256(pairs);
        let hi = _mm512_extracti64x4_epi64(pairs, 1);
        let h = _mm256_hadd_epi32(lo, hi);
        let idx = _mm256_setr_epi32(0, 1, 4, 5, 2, 3, 6, 7);
        let corr = _mm256_slli_epi32(_mm256_permutevar8x32_epi32(h, idx), 7);
        _mm256_storeu_si256(corr_out.add(b * 8) as *mut __m256i, corr);
    }
}

#[target_feature(enable = "avx512f,avx512bw,avx512dq,avx512vl,avx512vnni,avx2,fma")]
pub unsafe fn quant_batch_avx512(
    x_base: *const f32,
    x_stride: usize,
    toks: &[u16],
    nin: usize,
    a_base: *mut i8,
    corr_base: *mut i32,
    da_base: *mut f32,
) {
    for &ti in toks {
        let t = ti as usize;
        quant_row_avx512(x_base.add(t * x_stride), nin, t, a_base, corr_base, da_base);
    }
}

#[target_feature(enable = "avx2,fma")]
pub unsafe fn quant_batch_avx2(
    x_base: *const f32,
    x_stride: usize,
    toks: &[u16],
    nin: usize,
    a_base: *mut i8,
    corr_base: *mut i32,
    da_base: *mut f32,
) {
    let nb = nin / 32;
    let sign = _mm256_set1_ps(-0.0);
    for &ti in toks {
        let t = ti as usize;
        let xrow = x_base.add(t * x_stride);
        let a_out = a_base.add(t * Q_STRIDE);
        let corr_out = corr_base.add(t * CORR_STRIDE);
        let da_out = da_base.add(t * DA_STRIDE);
        for b in 0..nb {
            let xb = xrow.add(b * 32);
            let v0 = _mm256_loadu_ps(xb);
            let v1 = _mm256_loadu_ps(xb.add(8));
            let v2 = _mm256_loadu_ps(xb.add(16));
            let v3 = _mm256_loadu_ps(xb.add(24));
            let m0 = _mm256_max_ps(_mm256_andnot_ps(sign, v0), _mm256_andnot_ps(sign, v1));
            let m1 = _mm256_max_ps(_mm256_andnot_ps(sign, v2), _mm256_andnot_ps(sign, v3));
            let m = _mm256_max_ps(m0, m1);
            let mut ma = [0.0f32; 8];
            _mm256_storeu_ps(ma.as_mut_ptr(), m);
            let mut amax = 0.0f32;
            for j in 0..8 {
                if ma[j] > amax {
                    amax = ma[j];
                }
            }
            let d = amax / 127.0f32;
            let id = if amax != 0.0 { 127.0f32 / amax } else { 0.0f32 };
            *da_out.add(b) = f16_round(d);
            let sid = _mm256_set1_ps(id);
            let q0 = _mm256_cvtps_epi32(_mm256_round_ps(_mm256_mul_ps(v0, sid), 8));
            let q1 = _mm256_cvtps_epi32(_mm256_round_ps(_mm256_mul_ps(v1, sid), 8));
            let q2 = _mm256_cvtps_epi32(_mm256_round_ps(_mm256_mul_ps(v2, sid), 8));
            let q3 = _mm256_cvtps_epi32(_mm256_round_ps(_mm256_mul_ps(v3, sid), 8));
            let mut q = [0i32; 32];
            _mm256_storeu_si256(q.as_mut_ptr() as *mut __m256i, q0);
            _mm256_storeu_si256(q.as_mut_ptr().add(8) as *mut __m256i, q1);
            _mm256_storeu_si256(q.as_mut_ptr().add(16) as *mut __m256i, q2);
            _mm256_storeu_si256(q.as_mut_ptr().add(24) as *mut __m256i, q3);
            let ab = a_out.add(b * 32);
            for j in 0..32 {
                *ab.add(j) = q[j] as i8;
            }
            let cb = corr_out.add(b * 8);
            for k in 0..8 {
                *cb.add(k) = (q[k * 4] + q[k * 4 + 1] + q[k * 4 + 2] + q[k * 4 + 3]) << 7;
            }
        }
    }
}

// ---------- silu * up ----------
// llama.cpp executes GGML_OP_SWIGLU_PACKED for both dense and MoE FFN; its scalar
// ggml_silu_f32 uses libm expf. Reproduce that bit-for-bit (vector ggml_v_expf gave 997/999).
#[target_feature(enable = "avx512f,avx512bw,avx512dq,avx512vl,avx512vnni,avx2,fma")]
pub unsafe fn silu_mul_avx512(gate: *const f32, act: *mut f32, t_count: usize, gate_stride: usize, n: usize) {
    silu_mul_scalar(gate, act, t_count, gate_stride, n);
}

#[target_feature(enable = "avx2,fma")]
pub unsafe fn silu_mul_avx2(gate: *const f32, act: *mut f32, t_count: usize, gate_stride: usize, n: usize) {
    silu_mul_scalar(gate, act, t_count, gate_stride, n);
}

#[inline(always)]
pub(crate) unsafe fn silu_mul_scalar(gate: *const f32, act: *mut f32, t_count: usize, gate_stride: usize, n: usize) {
    for t in 0..t_count {
        let g = gate.add(t * gate_stride);
        let a = act.add(t * n);
        for j in 0..n {
            let x = *g.add(j);
            *a.add(j) = (x / (1.0f32 + (-x).exp())) * *g.add(n + j);
        }
    }
}

// ---------- rmsnorm ----------
#[target_feature(enable = "avx512f,avx512bw,avx512dq,avx512vl,avx512vnni,avx2,fma")]
pub unsafe fn rmsnorm_batch_avx512(x: *const f32, w: *const f32, out: *mut f32, t_count: usize) {
    for t in 0..t_count {
        let xt = x.add(t * 256);
        let ot = out.add(t * 256);
        let mut s0 = _mm512_setzero_pd();
        let mut s1 = _mm512_setzero_pd();
        let mut s2 = _mm512_setzero_pd();
        let mut s3 = _mm512_setzero_pd();
        let mut i = 0usize;
        while i + 32 <= 256 {
            let v0 = _mm256_mul_ps(_mm256_loadu_ps(xt.add(i)), _mm256_loadu_ps(xt.add(i)));
            let v1 = _mm256_mul_ps(_mm256_loadu_ps(xt.add(i + 8)), _mm256_loadu_ps(xt.add(i + 8)));
            let v2 = _mm256_mul_ps(_mm256_loadu_ps(xt.add(i + 16)), _mm256_loadu_ps(xt.add(i + 16)));
            let v3 = _mm256_mul_ps(_mm256_loadu_ps(xt.add(i + 24)), _mm256_loadu_ps(xt.add(i + 24)));
            s0 = _mm512_add_pd(s0, _mm512_cvtps_pd(v0));
            s1 = _mm512_add_pd(s1, _mm512_cvtps_pd(v1));
            s2 = _mm512_add_pd(s2, _mm512_cvtps_pd(v2));
            s3 = _mm512_add_pd(s3, _mm512_cvtps_pd(v3));
            i += 32;
        }
        let sumd = _mm512_reduce_add_pd(_mm512_add_pd(_mm512_add_pd(s0, s2), _mm512_add_pd(s1, s3)));
        let mean = (sumd / 256.0f64) as f32;
        let scale = 1.0f32 / (mean + 1.0e-6f32).sqrt();
        let ss = _mm512_set1_ps(scale);
        let mut i = 0usize;
        while i + 16 <= 256 {
            let xv = _mm512_loadu_ps(xt.add(i));
            let wv = _mm512_loadu_ps(w.add(i));
            let o = _mm512_mul_ps(_mm512_mul_ps(xv, ss), wv);
            _mm512_storeu_ps(ot.add(i), o);
            i += 16;
        }
    }
}

#[target_feature(enable = "avx2,fma")]
pub unsafe fn rmsnorm_batch_avx2(x: *const f32, w: *const f32, out: *mut f32, t_count: usize) {
    for t in 0..t_count {
        let xt = x.add(t * 256);
        let ot = out.add(t * 256);
        let mut s0 = _mm256_setzero_pd();
        let mut s1 = _mm256_setzero_pd();
        let mut s2 = _mm256_setzero_pd();
        let mut s3 = _mm256_setzero_pd();
        let mut i = 0usize;
        while i + 16 <= 256 {
            let v0 = _mm_mul_ps(_mm_loadu_ps(xt.add(i)), _mm_loadu_ps(xt.add(i)));
            let v1 = _mm_mul_ps(_mm_loadu_ps(xt.add(i + 4)), _mm_loadu_ps(xt.add(i + 4)));
            let v2 = _mm_mul_ps(_mm_loadu_ps(xt.add(i + 8)), _mm_loadu_ps(xt.add(i + 8)));
            let v3 = _mm_mul_ps(_mm_loadu_ps(xt.add(i + 12)), _mm_loadu_ps(xt.add(i + 12)));
            s0 = _mm256_add_pd(s0, _mm256_cvtps_pd(v0));
            s1 = _mm256_add_pd(s1, _mm256_cvtps_pd(v1));
            s2 = _mm256_add_pd(s2, _mm256_cvtps_pd(v2));
            s3 = _mm256_add_pd(s3, _mm256_cvtps_pd(v3));
            i += 16;
        }
        let s01 = _mm256_add_pd(s0, s1);
        let s23 = _mm256_add_pd(s2, s3);
        let ss4 = _mm256_add_pd(s01, s23);
        let lo = _mm256_castpd256_pd128(ss4);
        let hi = _mm256_extractf128_pd(ss4, 1);
        let sum2 = _mm_add_pd(lo, hi);
        let sumd = _mm_cvtsd_f64(sum2) + _mm_cvtsd_f64(_mm_unpackhi_pd(sum2, sum2));
        let mean = (sumd / 256.0f64) as f32;
        let scale = 1.0f32 / (mean + 1.0e-6f32).sqrt();
        let ss = _mm256_set1_ps(scale);
        let mut i = 0usize;
        while i + 8 <= 256 {
            let xv = _mm256_loadu_ps(xt.add(i));
            let wv = _mm256_loadu_ps(w.add(i));
            let o = _mm256_mul_ps(_mm256_mul_ps(xv, ss), wv);
            _mm256_storeu_ps(ot.add(i), o);
            i += 8;
        }
    }
}

// ---------- rope (NORM, 32-dim heads) ----------
static ROPE_IDX_E: [i32; 16] = [0, 2, 4, 6, 8, 10, 12, 14, 16, 18, 20, 22, 24, 26, 28, 30];
static ROPE_IDX_O: [i32; 16] = [1, 3, 5, 7, 9, 11, 13, 15, 17, 19, 21, 23, 25, 27, 29, 31];
static ROPE_IDX_P0: [i32; 16] = [0, 16, 1, 17, 2, 18, 3, 19, 4, 20, 5, 21, 6, 22, 7, 23];
static ROPE_IDX_P1: [i32; 16] = [8, 24, 9, 25, 10, 26, 11, 27, 12, 28, 13, 29, 14, 30, 15, 31];

#[target_feature(enable = "avx512f,avx512bw,avx512dq,avx512vl,avx512vnni,avx2,fma")]
pub unsafe fn rope_avx512(qkv: *mut f32, pos: usize, f: *const f32) {
    let cos = f.add(ROPE_OFF + pos * 16);
    let sin = f.add(ROPE_OFF + 4096 + pos * 16);
    let c = _mm512_loadu_ps(cos);
    let s = _mm512_loadu_ps(sin);
    let ie = _mm512_loadu_si512(ROPE_IDX_E.as_ptr() as *const __m512i);
    let io = _mm512_loadu_si512(ROPE_IDX_O.as_ptr() as *const __m512i);
    let ip0 = _mm512_loadu_si512(ROPE_IDX_P0.as_ptr() as *const __m512i);
    let ip1 = _mm512_loadu_si512(ROPE_IDX_P1.as_ptr() as *const __m512i);
    for h in 0..10 {
        let base = if h < 8 { h * 32 } else { 256 + (h - 8) * 32 };
        let z0 = _mm512_loadu_ps(qkv.add(base));
        let z1 = _mm512_loadu_ps(qkv.add(base + 16));
        let x0 = _mm512_permutex2var_ps(z0, ie, z1);
        let x1 = _mm512_permutex2var_ps(z0, io, z1);
        let ps = _mm512_mul_ps(x1, s);
        let pc = _mm512_mul_ps(x1, c);
        let ev = _mm512_fmsub_ps(c, x0, ps);
        let od = _mm512_fmadd_ps(s, x0, pc);
        let out0 = _mm512_permutex2var_ps(ev, ip0, od);
        let out1 = _mm512_permutex2var_ps(ev, ip1, od);
        _mm512_storeu_ps(qkv.add(base), out0);
        _mm512_storeu_ps(qkv.add(base + 16), out1);
    }
}

#[target_feature(enable = "avx2,fma")]
pub unsafe fn rope_avx2(qkv: *mut f32, pos: usize, f: *const f32) {
    let cos = f.add(ROPE_OFF + pos * 16);
    let sin = f.add(ROPE_OFF + 4096 + pos * 16);
    let idx = _mm256_setr_epi32(0, 1, 4, 5, 2, 3, 6, 7);
    for h in 0..10 {
        let base = if h < 8 { h * 32 } else { 256 + (h - 8) * 32 };
        for half in 0..2 {
            let off = base + half * 16;
            let v0 = _mm256_loadu_ps(qkv.add(off));
            let v1 = _mm256_loadu_ps(qkv.add(off + 8));
            let x0s = _mm256_shuffle_ps(v0, v1, 0x88);
            let x1s = _mm256_shuffle_ps(v0, v1, 0xdd);
            let x0 = _mm256_permutevar8x32_ps(x0s, idx);
            let x1 = _mm256_permutevar8x32_ps(x1s, idx);
            let c = _mm256_loadu_ps(cos.add(half * 8));
            let s = _mm256_loadu_ps(sin.add(half * 8));
            let ps = _mm256_mul_ps(x1, s);
            let pc = _mm256_mul_ps(x1, c);
            let ev = _mm256_fmsub_ps(c, x0, ps);
            let od = _mm256_fmadd_ps(s, x0, pc);
            let lo = _mm256_unpacklo_ps(ev, od);
            let hi = _mm256_unpackhi_ps(ev, od);
            let out0 = _mm256_permute2f128_ps(lo, hi, 0x20);
            let out1 = _mm256_permute2f128_ps(lo, hi, 0x31);
            _mm256_storeu_ps(qkv.add(off), out0);
            _mm256_storeu_ps(qkv.add(off + 8), out1);
        }
    }
}

#[target_feature(enable = "avx512f,avx512bw,avx512dq,avx512vl,avx512vnni,avx2,fma,f16c")]
pub unsafe fn round_f16_slice_avx512(p: *mut f32, n: usize) {
    round_f16_avx512(p, n);
}

#[target_feature(enable = "avx2,fma,f16c")]
pub unsafe fn round_f16_slice_avx2(p: *mut f32, n: usize) {
    round_f16_avx2(p, n);
}
