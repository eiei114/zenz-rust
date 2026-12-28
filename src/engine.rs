use crate::f16_to_f32;
use crate::layout::*;
use crate::MAX_SEQ;

#[derive(Clone, Copy)]
pub(crate) struct EngramTables {
    pub base: *const u8,
    pub off: [usize; 3],
}


// scratch layout (in f32 units)
const SC_KV: usize = 0; // 8 layers * 2 * 256 * 64 = 262144
const SC_RES: usize = 262144; // 256 * 1024
const SC_HID: usize = 524288; // 256 * 256
const SC_WRITE: usize = 589824; // 256 * 4
const SC_NORM: usize = 590848; // 256 * 256
const SC_QKV: usize = 656384; // 256 * 384
const SC_ATT: usize = 754688; // 256 * 256
const SC_BR: usize = 820224; // 256 * 256
const SC_ACT: usize = 885760; // 256 * 512
const SC_GU: usize = 1016832; // 256 * 1024
const SC_QA: usize = 1278976; // u8: 256 * 512 bytes
const SC_QCORR: usize = 1311744; // i32: 256 * 128
const SC_QDA: usize = 1344512; // f32: 256 * 16
const SC_TMP: usize = 1348608; // 1024
pub const SCRATCH_LEN: usize = 1349632;

pub(crate) const Q_STRIDE: usize = 512;
pub(crate) const CORR_STRIDE: usize = 128;
pub(crate) const DA_STRIDE: usize = 16;

// ---------- f16 rounding helpers ----------
#[inline(always)]
pub(crate) fn f32_to_f16(v: f32) -> u16 {
    let x = v.to_bits();
    let sign = ((x >> 16) & 0x8000) as u16;
    let exp = ((x >> 23) & 0xFF) as i32;
    let mant = x & 0x007F_FFFF;
    if exp == 255 {
        let m = if mant != 0 { 0x0200 | ((mant >> 13) as u16) } else { 0 };
        return sign | 0x7C00 | m;
    }
    let e = exp - 127 + 15;
    if e >= 31 {
        return sign | 0x7C00;
    }
    if e <= 0 {
        if e < -10 {
            return sign;
        }
        let shift = (14 - e) as u32;
        let full = mant | 0x0080_0000;
        let half = 1u32 << (shift - 1);
        let mut q = full >> shift;
        let rem = full & ((1u32 << shift) - 1);
        if rem > half || (rem == half && (q & 1) != 0) {
            q += 1;
        }
        return sign | (q as u16);
    }
    let mut m = mant >> 13;
    let rem = mant & 0x1FFF;
    let mut ee = e;
    if rem > 0x1000 || (rem == 0x1000 && (m & 1) != 0) {
        m += 1;
        if m == 0x400 {
            m = 0;
            ee += 1;
            if ee >= 31 {
                return sign | 0x7C00;
            }
        }
    }
    sign | ((ee as u16) << 10) | (m as u16)
}

#[inline(always)]
pub(crate) fn f16_round(v: f32) -> f32 {
    f16_to_f32(f32_to_f16(v) as u32)
}

// ---------- exact reductions ----------
// matches _mm512_reduce_add_ps codegen / ggml hsum order
#[inline(always)]
fn reduce16(v: &[f32; 16]) -> f32 {
    let mut u = [0.0f32; 8];
    for i in 0..8 {
        u[i] = v[i] + v[i + 8];
    }
    let mut w = [0.0f32; 4];
    for i in 0..4 {
        w[i] = u[i] + u[i + 4];
    }
    (w[0] + w[2]) + (w[1] + w[3])
}

// ggml_vec_dot_f32: 4 zmm accumulators stepping 64, reduce16, leftovers sequential
#[inline(always)]
unsafe fn dot_f32_ggml(a: *const f32, b: *const f32, n: usize) -> f32 {
    let np = n & !63;
    let mut acc = [[0.0f32; 16]; 4];
    let mut i = 0usize;
    while i < np {
        for j in 0..4 {
            let base = i + j * 16;
            for l in 0..16 {
                acc[j][l] = (*a.add(base + l)).mul_add(*b.add(base + l), acc[j][l]);
            }
        }
        i += 64;
    }
    let mut s = [0.0f32; 16];
    for l in 0..16 {
        let t0 = acc[0][l] + acc[2][l];
        let t1 = acc[1][l] + acc[3][l];
        s[l] = t0 + t1;
    }
    let mut sumf = reduce16(&s);
    for k in np..n {
        sumf += *a.add(k) * *b.add(k);
    }
    sumf
}

// ggml_vec_dot_f16 with f32 arrays holding f16-exact values (contiguous)
pub(crate) unsafe fn dot_f16_ggml(x: *const f32, y: *const f32, n: usize) -> f32 {
    let np = n & !63;
    let mut acc = [[0.0f32; 16]; 4];
    let mut i = 0usize;
    while i < np {
        for j in 0..4 {
            let base = i + j * 16;
            for l in 0..16 {
                acc[j][l] = (*x.add(base + l)).mul_add(*y.add(base + l), acc[j][l]);
            }
        }
        i += 64;
    }
    let mut s = [0.0f32; 16];
    for l in 0..16 {
        let t0 = acc[0][l] + acc[2][l];
        let t1 = acc[1][l] + acc[3][l];
        s[l] = t0 + t1;
    }
    let res = reduce16(&s);
    let mut sumd = res as f64;
    for k in np..n {
        let p = (*x.add(k)) * (*y.add(k));
        sumd += p as f64;
    }
    sumd as f32
}

// tinyBLAS F16 (single zmm accumulator stepping 16); k must be multiple of 16
pub(crate) unsafe fn dot_f16_tiny(x: *const f32, y: *const f32, k: usize) -> f32 {
    let mut acc = [0.0f32; 16];
    let mut l = 0usize;
    while l < k {
        for j in 0..16 {
            acc[j] = (*x.add(l + j)).mul_add(*y.add(l + j), acc[j]);
        }
        l += 16;
    }
    reduce16(&acc)
}

// ggml_v_expf (AVX512DQ branch) scalar replica
#[inline(always)]
pub(crate) fn ggml_vexpf(x: f32) -> f32 {
    let r = f32::from_bits(0x4b40_0000);
    let z = x.mul_add(f32::from_bits(0x3fb8_aa3b), r);
    let n = z - r;
    let inner = (-n).mul_add(f32::from_bits(0x3f31_7200), x);
    let b = (-n).mul_add(f32::from_bits(0x35bf_be8e), inner);
    let d = n.abs() > 192.0f32;
    if d {
        return if n <= 0.0 { 0.0 } else { f32::INFINITY };
    }
    let u = b * b;
    let t1 = f32::from_bits(0x3c07_2010).mul_add(b, f32::from_bits(0x3d2b_9f17));
    let t2 = f32::from_bits(0x3e2a_af33).mul_add(b, f32::from_bits(0x3eff_fedb));
    let t3 = t1.mul_add(u, t2);
    let t4 = f32::from_bits(0x3f7f_fff6).mul_add(b, 1.0f32);
    let j = t3.mul_add(u, t4);
    // scalef(j, n): n is an integer-valued float
    let ni = n as i32;
    if ni >= -126 && ni <= 127 {
        j * f32::from_bits(((ni + 127) as u32) << 23)
    } else if ni > 127 {
        if j > 0.0 { f32::INFINITY } else if j < 0.0 { f32::NEG_INFINITY } else { 0.0 }
    } else if ni < -1075 {
        if j > 0.0 { 0.0 } else if j < 0.0 { -0.0 } else { 0.0 }
    } else {
        (j as f64 * 2.0f64.powi(ni)) as f32
    }
}

// ---------- scalar kernels ----------
#[derive(Clone, Copy)]
pub(crate) struct Kern {
    pub gemm: unsafe fn(
        *const i8,
        *const f32,
        usize,
        usize,
        usize,
        *const i8,
        *const i32,
        *const f32,
        &[u16],
        *mut f32,
        usize,
    ),
    pub argmax: unsafe fn(*const i8, *const f32, *const i8, *const i32, *const f32, usize, usize) -> (i32, f32),
    pub router: unsafe fn(*const f32, *const f32, *const f32, usize, *mut f32, *mut f32),
    pub attention_tok: unsafe fn(*mut f32, usize, usize, usize, *mut f32, *mut f32),
    pub update_residual: unsafe fn(*mut f32, *const f32, *const f32, usize),
    pub engram: unsafe fn(*mut f32, &[u32], usize, *const f32, EngramTables, bool),
    pub engram_batch: unsafe fn(*mut f32, &[u32], usize, usize, *const f32, EngramTables),
    pub dot_f16_tiny: unsafe fn(*const f32, *const f32, usize) -> f32,
    pub dot_f16_vec: unsafe fn(*const f32, *const f32, usize) -> f32,
    pub quant: unsafe fn(*const f32, usize, &[u16], usize, *mut i8, *mut i32, *mut f32),
    pub silu_mul: unsafe fn(*const f32, *mut f32, usize, usize, usize),
    pub rmsnorm: unsafe fn(*const f32, *const f32, *mut f32, usize),
    pub rope: unsafe fn(*mut f32, usize, *const f32),
    pub round_f16: unsafe fn(*mut f32, usize),
}

unsafe fn quant_row(x: *const f32, nin: usize, t: usize, a_base: *mut i8, corr_base: *mut i32, da_base: *mut f32) {
    let nb = nin / 32;
    let a_out = a_base.add(t * Q_STRIDE);
    let corr_out = corr_base.add(t * CORR_STRIDE);
    let da_out = da_base.add(t * DA_STRIDE);
    for b in 0..nb {
        let xb = x.add(b * 32);
        let mut amax = 0.0f32;
        for j in 0..32 {
            let av = (*xb.add(j)).abs();
            if av > amax {
                amax = av;
            }
        }
        let d = amax / 127.0f32;
        let id = if amax != 0.0 { 127.0f32 / amax } else { 0.0f32 };
        *da_out.add(b) = f16_round(d);
        let ab = a_out.add(b * 32);
        let cb = corr_out.add(b * 8);
        let mut l = [0i32; 8];
        for j in 0..32 {
            let q = (*xb.add(j) * id).round_ties_even() as i32;
            *ab.add(j) = q as i8;
            l[j >> 2] += q;
        }
        for k in 0..8 {
            *cb.add(k) = l[k] << 7;
        }
    }
}

pub(crate) unsafe fn quant_batch(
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
        quant_row(x_base.add(t * x_stride), nin, t, a_base, corr_base, da_base);
    }
}

#[inline(always)]
unsafe fn dot_q8_row(
    wrow: *const u8,
    ws: *const f32,
    arow: *const i8,
    crow: *const i32,
    darow: *const f32,
    nb: usize,
) -> f32 {
    let mut acc = [0.0f32; 8];
    for b in 0..nb {
        let wb = wrow.add(b * 32);
        let ab = arow.add(b * 32);
        let cb = crow.add(b * 8);
        let mut l = [0i32; 8];
        for j in 0..32 {
            let w = *wb.add(j) as i32;
            let av = *ab.add(j) as i32;
            l[j >> 2] += w * av;
        }
        for k in 0..8 {
            l[k] -= *cb.add(k);
        }
        let d = *ws.add(b) * *darow.add(b);
        for k in 0..8 {
            acc[k] = d.mul_add(l[k] as f32, acc[k]);
        }
    }
    ((acc[0] + acc[4]) + (acc[2] + acc[6])) + ((acc[1] + acc[5]) + (acc[3] + acc[7]))
}

pub(crate) unsafe fn gemm_q8_scalar(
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
    for o in 0..nout {
        let wrow = q.add(o * nin) as *const u8;
        let ws = wsc.add(o * nb);
        for &ti in toks {
            let t = ti as usize;
            let s = dot_q8_row(
                wrow,
                ws,
                a_base.add(t * Q_STRIDE),
                corr_base.add(t * CORR_STRIDE),
                da_base.add(t * DA_STRIDE),
                nb,
            );
            *out.add(t * out_stride + base_o + o) = s;
        }
    }
}

pub(crate) unsafe fn lm_head_argmax_scalar(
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
    let crow = corr_base;
    let darow = da_base;
    let mut best = 0i32;
    let mut bestv = dot_q8_row(q as *const u8, wsc, arow, crow, darow, nb);
    for o in 1..nout {
        let wrow = q.add(o * nin) as *const u8;
        let ws = wsc.add(o * nb);
        let s = dot_q8_row(wrow, ws, arow, crow, darow, nb);
        if s > bestv {
            bestv = s;
            best = o as i32;
        }
    }
    (best, bestv)
}

pub(crate) unsafe fn hc4_router(
    res: *const f32,
    rw: *const f32,
    rb: *const f32,
    t_count: usize,
    hidden: *mut f32,
    write: *mut f32,
) {
    for t in 0..t_count {
        let x = res.add(t * 1024);
        let ss = dot_f32_ggml(x, x, 1024);
        let scale = 1.0f32 / (ss / 1024.0f32 + 1e-6f32).sqrt();
        let mut g = [0.0f32; 8];
        for k in 0..8 {
            let value = dot_f32_ggml(rw.add(k * 1024), x, 1024);
            g[k] = value.mul_add(scale, *rb.add(k));
        }
        let m = g[0].max(g[1]).max(g[2].max(g[3]));
        let a = (g[0] - m).exp();
        let b = (g[1] - m).exp();
        let c = (g[2] - m).exp();
        let d = (g[3] - m).exp();
        let inv = 1.0f32 / (a + b + c + d);
        let h = hidden.add(t * 256);
        for i in 0..256 {
            // matches GCC contraction: t = b*x1 (rounded); t = fma(a,x0,t); t = fma(c,x2,t); t = fma(d,x3,t); * inv
            let mut v = b * *x.add(256 + i);
            v = a.mul_add(*x.add(i), v);
            v = c.mul_add(*x.add(512 + i), v);
            v = d.mul_add(*x.add(768 + i), v);
            *h.add(i) = v * inv;
        }
        let w = write.add(t * 4);
        for s in 0..4 {
            *w.add(s) = 2.0f32 / (1.0f32 + (-g[4 + s]).exp());
        }
    }
}

pub(crate) unsafe fn rmsnorm_batch(x: *const f32, w: *const f32, out: *mut f32, t_count: usize) {
    for t in 0..t_count {
        let xt = x.add(t * 256);
        let ot = out.add(t * 256);
        let mut sumd = 0.0f64;
        for i in 0..256 {
            let v = *xt.add(i);
            sumd += (v * v) as f64;
        }
        let mean = (sumd / 256.0f64) as f32;
        let scale = 1.0f32 / (mean + 1.0e-6f32).sqrt();
        for i in 0..256 {
            *ot.add(i) = (*xt.add(i) * scale) * *w.add(i);
        }
    }
}

#[inline]
fn tok_at(tokens: &[u32], pos: usize, lag: usize) -> u64 {
    if lag > pos {
        6000
    } else {
        tokens[pos - lag] as u64
    }
}
#[inline]
fn is_marker(tokens: &[u32], pos: usize, lag: usize) -> bool {
    tok_at(tokens, pos, lag) == 203 && tok_at(tokens, pos, lag + 1) == 120 && tok_at(tokens, pos, lag + 2) == 172
}

pub(crate) fn engram_slots(tokens: &[u32], pos: usize) -> [usize; 3] {
    let m0 = is_marker(tokens, pos, 0);
    let m1 = is_marker(tokens, pos, 1);
    let m2 = is_marker(tokens, pos, 2);
    let m3 = is_marker(tokens, pos, 3);
    let base = if m0 { tok_at(tokens, pos, 3) } else { tok_at(tokens, pos, 0) };
    let mut code = ((base as u32).wrapping_add(1)).wrapping_mul(0x9E3779B1);
    let mut recent = m0;
    let salts = [0x85EBCA77u32, 0xC2B2AE3Du32, 0x27D4EB2Fu32];
    let rows = [131072u32, 524288u32, 262144u32];
    let markers = [m1, m2, m3];
    let mut out = [0usize; 3];
    for lag in 1..=3usize {
        recent = recent || markers[lag - 1];
        let tok = if recent {
            tok_at(tokens, pos, lag + 3)
        } else {
            tok_at(tokens, pos, lag)
        };
        code ^= ((tok as u32).wrapping_add(1)).wrapping_mul(salts[lag - 1]);
        let mixed = (code ^ ((code >> 16) & 0xFFFF)).wrapping_mul(0x7FEB352D);
        let slot = (mixed ^ ((mixed >> 15) & 0x1FFFF)) & (rows[lag - 1] - 1);
        out[lag - 1] = slot as usize;
    }
    out
}

#[inline(always)]
pub(crate) unsafe fn read_f16_raw(p: *const u8) -> f32 {
    let b0 = *p as u32;
    let b1 = *p.add(1) as u32;
    f16_to_f32(b0 | (b1 << 8))
}

unsafe fn engram_apply_scalar(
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
        hf[i] = f16_round(*hidden.add(i));
    }
    for o in 0..32 {
        let wr = wq.add(o * 256);
        qv[o] = if prefill {
            dot_f16_tiny(wr, hf.as_ptr(), 256)
        } else {
            dot_f16_ggml(wr, hf.as_ptr(), 256)
        };
        let wkr = wk.add(o * 64);
        kv[o] = if prefill {
            dot_f16_tiny(wkr, mem.as_ptr(), 64)
        } else {
            dot_f16_ggml(wkr, mem.as_ptr(), 64)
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
    for o in 0..256 {
        let wr = wv.add(o * 64);
        let sv = if prefill {
            dot_f16_tiny(wr, mem.as_ptr(), 64)
        } else {
            dot_f16_ggml(wr, mem.as_ptr(), 64)
        };
        *hidden.add(o) = sv.mul_add(gain, *hidden.add(o));
    }
}

unsafe fn engram_batch_scalar(
    hidden: *mut f32,
    tokens: &[u32],
    pos0: usize,
    t_count: usize,
    f: *const f32,
    tables: EngramTables,
) {
    for t in 0..t_count {
        engram_apply_scalar(hidden.add(t * 256), tokens, pos0 + t, f, tables, true);
    }
}

pub(crate) unsafe fn apply_rope(qkv: *mut f32, pos: usize, f: *const f32) {
    let cos = f.add(ROPE_OFF + pos * 16);
    let sin = f.add(ROPE_OFF + 4096 + pos * 16);
    for h in 0..10 {
        let base = if h < 8 { h * 32 } else { 256 + (h - 8) * 32 };
        for j in 0..16 {
            let c = *cos.add(j);
            let s = *sin.add(j);
            let idx = base + j * 2;
            let x0 = *qkv.add(idx);
            let x1 = *qkv.add(idx + 1);
            let p_sin = x1 * s;
            let p_cos = x1 * c;
            *qkv.add(idx) = c.mul_add(x0, -p_sin);
            *qkv.add(idx + 1) = s.mul_add(x0, p_cos);
        }
    }
}

// softmax over n_kv entries; first `valid` entries hold raw scores, rest are masked (-inf)
unsafe fn attention_softmax(raw: *const f32, n_kv: usize, valid: usize, scale: f32, probs: *mut f32) {
    let mut max = f32::NEG_INFINITY;
    for i in 0..valid {
        let v = *raw.add(i) * scale;
        if v > max {
            max = v;
        }
    }
    let mut sumd = 0.0f64;
    let mut i = 0usize;
    while i + 16 <= n_kv {
        let mut val = [0.0f32; 16];
        for j in 0..16 {
            let idx = i + j;
            let x = if idx < valid {
                (*raw.add(idx) * scale) - max
            } else {
                f32::NEG_INFINITY
            };
            val[j] = ggml_vexpf(x);
        }
        sumd += reduce16(&val) as f64;
        for j in 0..16 {
            *probs.add(i + j) = val[j];
        }
        i += 16;
    }
    while i < n_kv {
        let x = if i < valid {
            (*raw.add(i) * scale) - max
        } else {
            f32::NEG_INFINITY
        };
        let e = x.exp();
        sumd += e as f64;
        *probs.add(i) = e;
        i += 1;
    }
    let inv = (1.0f64 / sumd) as f32;
    for k in 0..n_kv {
        *probs.add(k) *= inv;
    }
}

pub(crate) unsafe fn attention_tok_scalar(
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
        for s in 0..valid {
            let kptr = kcache.add(s * 64 + kvh * 32);
            *raw.as_mut_ptr().add(s) = dot_f16_tiny(qptr, kptr, 32);
        }
        attention_softmax(raw.as_ptr(), n_kv, valid, scale, probs.as_mut_ptr());
        for s in 0..n_kv {
            *probs.as_mut_ptr().add(s) = f16_round(*probs.as_ptr().add(s));
        }
        for d in 0..32 {
            let vptr = vcache.add((kvh * 32 + d) * 256);
            *att_t.add(h * 32 + d) = dot_f16_tiny(vptr, probs.as_ptr(), n_kv);
        }
    }
}


unsafe fn attention_layer(
    kern: Kern,
    qkv: *mut f32,
    t_count: usize,
    pos0: usize,
    layer: usize,
    kv: *mut f32,
    att: *mut f32,
) {
    let cbase = kv.add(layer * 32768);
    let kcache = cbase;
    let vcache = cbase.add(16384);
    for t in 0..t_count {
        let pos = pos0 + t;
        let qkv_t = qkv.add(t * 384);
        (kern.round_f16)(qkv_t, 384);
        let kdst = kcache.add(pos * 64);
        for j in 0..64 {
            *kdst.add(j) = *qkv_t.add(256 + j);
        }
        for j in 0..64 {
            *vcache.add(j * 256 + pos) = *qkv_t.add(320 + j);
        }
    }
    let total = pos0 + t_count;
    let padded = ((total + 31) / 32) * 32;
    let n_kv = if padded > 256 { 256 } else if padded < 32 { 32 } else { padded };
    for p in total..n_kv {
        for j in 0..64 {
            *vcache.add(j * 256 + p) = 0.0;
        }
    }
    crate::pool::attention(&kern, qkv, t_count, pos0, n_kv, layer, kv, att);
}

pub(crate) unsafe fn update_residual(res: *mut f32, write: *const f32, branch: *const f32, t_count: usize) {
    for t in 0..t_count {
        let r = res.add(t * 1024);
        let w = write.add(t * 4);
        let b = branch.add(t * 256);
        for s in 0..4 {
            let g = *w.add(s);
            let rs = r.add(s * 256);
            for d in 0..256 {
                *rs.add(d) = g.mul_add(*b.add(d), *rs.add(d));
            }
        }
    }
}

#[inline(always)]
fn silu(x: f32) -> f32 {
    // llama.cpp runs GGML_OP_SWIGLU_PACKED, whose scalar ggml_silu_f32 uses libm expf.
    x / (1.0f32 + (-x).exp())
}

pub(crate) unsafe fn rmsnorm_batch_scalar(x: *const f32, w: *const f32, out: *mut f32, t_count: usize) {
    rmsnorm_batch(x, w, out, t_count);
}
pub(crate) unsafe fn rope_scalar(qkv: *mut f32, pos: usize, f: *const f32) {
    apply_rope(qkv, pos, f);
}
pub(crate) unsafe fn round_f16_scalar(p: *mut f32, n: usize) {
    for i in 0..n {
        *p.add(i) = f16_round(*p.add(i));
    }
}
pub(crate) unsafe fn silu_mul_scalar(gate: *const f32, act: *mut f32, t_count: usize, gate_stride: usize, n: usize) {
    for t in 0..t_count {
        let g = gate.add(t * gate_stride);
        let a = act.add(t * n);
        for j in 0..n {
            *a.add(j) = silu(*g.add(j)) * *g.add(n + j);
        }
    }
}

const ATTN_NORM_F: [usize; 8] = [
    L0_ATTN_NORM_F, L1_ATTN_NORM_F, L2_ATTN_NORM_F, L3_ATTN_NORM_F,
    L4_ATTN_NORM_F, L5_ATTN_NORM_F, L6_ATTN_NORM_F, L7_ATTN_NORM_F,
];
const FFN_NORM_F: [usize; 8] = [
    L0_FFN_NORM_F, L1_FFN_NORM_F, L2_FFN_NORM_F, L3_FFN_NORM_F,
    L4_FFN_NORM_F, L5_FFN_NORM_F, L6_FFN_NORM_F, L7_FFN_NORM_F,
];
const ATTN_RW_F: [usize; 8] = [
    L0_ATTN_RW_F, L1_ATTN_RW_F, L2_ATTN_RW_F, L3_ATTN_RW_F,
    L4_ATTN_RW_F, L5_ATTN_RW_F, L6_ATTN_RW_F, L7_ATTN_RW_F,
];
const ATTN_RB_F: [usize; 8] = [
    L0_ATTN_RB_F, L1_ATTN_RB_F, L2_ATTN_RB_F, L3_ATTN_RB_F,
    L4_ATTN_RB_F, L5_ATTN_RB_F, L6_ATTN_RB_F, L7_ATTN_RB_F,
];
const FFN_RW_F: [usize; 8] = [
    L0_FFN_RW_F, L1_FFN_RW_F, L2_FFN_RW_F, L3_FFN_RW_F,
    L4_FFN_RW_F, L5_FFN_RW_F, L6_FFN_RW_F, L7_FFN_RW_F,
];
const FFN_RB_F: [usize; 8] = [
    L0_FFN_RB_F, L1_FFN_RB_F, L2_FFN_RB_F, L3_FFN_RB_F,
    L4_FFN_RB_F, L5_FFN_RB_F, L6_FFN_RB_F, L7_FFN_RB_F,
];
const QKV_Q: [usize; 8] = [
    L0_QKV_Q, L1_QKV_Q, L2_QKV_Q, L3_QKV_Q, L4_QKV_Q, L5_QKV_Q, L6_QKV_Q, L7_QKV_Q,
];
const QKV_F: [usize; 8] = [
    L0_QKV_F, L1_QKV_F, L2_QKV_F, L3_QKV_F, L4_QKV_F, L5_QKV_F, L6_QKV_F, L7_QKV_F,
];
const ATTN_OUT_Q: [usize; 8] = [
    L0_ATTN_OUT_Q, L1_ATTN_OUT_Q, L2_ATTN_OUT_Q, L3_ATTN_OUT_Q,
    L4_ATTN_OUT_Q, L5_ATTN_OUT_Q, L6_ATTN_OUT_Q, L7_ATTN_OUT_Q,
];
const ATTN_OUT_F: [usize; 8] = [
    L0_ATTN_OUT_F, L1_ATTN_OUT_F, L2_ATTN_OUT_F, L3_ATTN_OUT_F,
    L4_ATTN_OUT_F, L5_ATTN_OUT_F, L6_ATTN_OUT_F, L7_ATTN_OUT_F,
];
const DENSE_GU_Q: [usize; 8] = [L0_GATE_UP_Q, L1_GATE_UP_Q, L2_GATE_UP_Q, 0, L4_GATE_UP_Q, 0, L6_GATE_UP_Q, 0];
const DENSE_GU_F: [usize; 8] = [L0_GATE_UP_F, L1_GATE_UP_F, L2_GATE_UP_F, 0, L4_GATE_UP_F, 0, L6_GATE_UP_F, 0];
const DENSE_DOWN_Q: [usize; 8] = [L0_DOWN_Q, L1_DOWN_Q, L2_DOWN_Q, 0, L4_DOWN_Q, 0, L6_DOWN_Q, 0];
const DENSE_DOWN_F: [usize; 8] = [L0_DOWN_F, L1_DOWN_F, L2_DOWN_F, 0, L4_DOWN_F, 0, L6_DOWN_F, 0];
const MOE_ROUTER_F: [usize; 8] = [0, 0, 0, L3_MOE_ROUTER_F, 0, L5_MOE_ROUTER_F, 0, L7_MOE_ROUTER_F];
const MOE_GU_Q: [usize; 8] = [0, 0, 0, L3_MOE_GATE_UP_Q, 0, L5_MOE_GATE_UP_Q, 0, L7_MOE_GATE_UP_Q];
const MOE_GU_F: [usize; 8] = [0, 0, 0, L3_MOE_GATE_UP_F, 0, L5_MOE_GATE_UP_F, 0, L7_MOE_GATE_UP_F];
const MOE_DOWN_Q: [usize; 8] = [0, 0, 0, L3_MOE_DOWN_Q, 0, L5_MOE_DOWN_Q, 0, L7_MOE_DOWN_Q];
const MOE_DOWN_F: [usize; 8] = [0, 0, 0, L3_MOE_DOWN_F, 0, L5_MOE_DOWN_F, 0, L7_MOE_DOWN_F];

unsafe fn forward_batch(
    kern: Kern,
    q: *const i8,
    f: *const f32,
    sp: *mut f32,
    tokens: &[u32],
    pos0: usize,
    t_count: usize,
    tables: EngramTables,
) -> i32 {
    // 1. embedding
    for t in 0..t_count {
        let tok = tokens[pos0 + t] as usize;
        let qrow = q.add(EMBED_Q + tok * 256) as *const u8;
        let srow = f.add(EMBED_F + tok * 8);
        let res = sp.add(SC_RES + t * 1024);
        for b in 0..8 {
            let d = *srow.add(b);
            let wb = qrow.add(b * 32);
            for j in 0..32 {
                let val = d * ((*wb.add(j) as i32) - 128) as f32;
                let idx = b * 32 + j;
                for s in 0..4 {
                    *res.add(s * 256 + idx) = val;
                }
            }
        }
    }

    let all_toks: [u16; 256] = {
        let mut a = [0u16; 256];
        for t in 0..t_count {
            a[t] = t as u16;
        }
        a
    };
    let toks_all = &all_toks[..t_count];
    let prefill = t_count >= 2;

    let res_base = sp.add(SC_RES);
    let hid = sp.add(SC_HID);
    let wr = sp.add(SC_WRITE);
    let norm = sp.add(SC_NORM);
    let qkv = sp.add(SC_QKV);
    let att = sp.add(SC_ATT);
    let br = sp.add(SC_BR);
    let act = sp.add(SC_ACT);
    let gu = sp.add(SC_GU);
    let qa = sp.add(SC_QA) as *mut i8;
    let qcorr = sp.add(SC_QCORR) as *mut i32;
    let qda = sp.add(SC_QDA);
    let tmp = sp.add(SC_TMP);

    for i in 0..8 {
        // attention block
        crate::pool::router(&kern, res_base, f.add(ATTN_RW_F[i]), f.add(ATTN_RB_F[i]), t_count, hid, wr);
        if i == 1 {
            if prefill {
                (kern.engram_batch)(hid, tokens, pos0, t_count, f, tables);
            } else {
                (kern.engram)(hid, tokens, pos0, f, tables, false);
            }
        }
        (kern.rmsnorm)(hid, f.add(ATTN_NORM_F[i]), norm, t_count);
        crate::pool::quant(&kern, norm, 256, toks_all, 256, qa, qcorr, qda);
        crate::pool::gemm(
            &kern,
            q.add(QKV_Q[i]),
            f.add(QKV_F[i]),
            384,
            256,
            qa,
            qcorr,
            qda,
            toks_all,
            qkv,
            384,
        );
        for t in 0..t_count {
            (kern.rope)(qkv.add(t * 384), pos0 + t, f);
        }
        attention_layer(kern, qkv, t_count, pos0, i, sp.add(SC_KV), att);
        crate::pool::quant(&kern, att, 256, toks_all, 256, qa, qcorr, qda);
        crate::pool::gemm(
            &kern,
            q.add(ATTN_OUT_Q[i]),
            f.add(ATTN_OUT_F[i]),
            256,
            256,
            qa,
            qcorr,
            qda,
            toks_all,
            br,
            256,
        );
        (kern.update_residual)(res_base, wr, br, t_count);

        // ffn block
        crate::pool::router(&kern, res_base, f.add(FFN_RW_F[i]), f.add(FFN_RB_F[i]), t_count, hid, wr);
        (kern.rmsnorm)(hid, f.add(FFN_NORM_F[i]), norm, t_count);
        crate::pool::quant(&kern, norm, 256, toks_all, 256, qa, qcorr, qda);
        if i == 3 || i == 5 || i == 7 {
            // MoE: route each token (F16 dot)
            let mut expert = [0u8; 256];
            let mut nf = [0.0f32; 256];
            for t in 0..t_count {
                let nt = norm.add(t * 256);
                std::ptr::copy_nonoverlapping(nt, nf.as_mut_ptr(), 256);
                (kern.round_f16)(nf.as_mut_ptr(), 256);
                let mut best_e = 0usize;
                let mut maxv = f32::NEG_INFINITY;
                for e in 0..8 {
                    let wrp = f.add(MOE_ROUTER_F[i] + e * 256);
                    let s = if prefill {
                        (kern.dot_f16_tiny)(wrp, nf.as_ptr(), 256)
                    } else {
                        (kern.dot_f16_vec)(wrp, nf.as_ptr(), 256)
                    };
                    let m = if maxv > s { maxv } else { s };
                    maxv = m;
                    if maxv == s {
                        best_e = e;
                    }
                }
                expert[t] = best_e as u8;
            }
            let mut list = [0u16; 256];
            let mut off = [0u16; 9];
            let mut n = 0usize;
            for e in 0..8 {
                for t in 0..t_count {
                    if expert[t] as usize == e {
                        list[n] = t as u16;
                        n += 1;
                    }
                }
                off[e + 1] = n as u16;
            }
            let mut chunks_gu = [0u16; 9];
            let mut chunks_dn = [0u16; 9];
            for e in 0..8 {
                let empty = off[e] == off[e + 1];
                chunks_gu[e + 1] = chunks_gu[e] + if empty { 0 } else { (1024 + 31) / 32 };
                chunks_dn[e + 1] = chunks_dn[e] + if empty { 0 } else { (256 + 31) / 32 };
            }
            crate::pool::moe_gemm(
                &kern,
                q.add(MOE_GU_Q[i]),
                f.add(MOE_GU_F[i]),
                1024 * 256,
                1024 * 8,
                1024,
                256,
                qa,
                qcorr,
                qda,
                &list[..n],
                &off,
                &chunks_gu,
                gu,
                1024,
            );
            crate::pool::silu_mul(&kern, gu, act, t_count, 1024, 512);
            crate::pool::quant(&kern, act, 512, toks_all, 512, qa, qcorr, qda);
            crate::pool::moe_gemm(
                &kern,
                q.add(MOE_DOWN_Q[i]),
                f.add(MOE_DOWN_F[i]),
                256 * 512,
                256 * 16,
                256,
                512,
                qa,
                qcorr,
                qda,
                &list[..n],
                &off,
                &chunks_dn,
                br,
                256,
            );
        } else {
            crate::pool::gemm(
                &kern,
                q.add(DENSE_GU_Q[i]),
                f.add(DENSE_GU_F[i]),
                1024,
                256,
                qa,
                qcorr,
                qda,
                toks_all,
                gu,
                1024,
            );
            crate::pool::silu_mul(&kern, gu, act, t_count, 1024, 512);
            crate::pool::quant(&kern, act, 512, toks_all, 512, qa, qcorr, qda);
            crate::pool::gemm(
                &kern,
                q.add(DENSE_DOWN_Q[i]),
                f.add(DENSE_DOWN_F[i]),
                256,
                512,
                qa,
                qcorr,
                qda,
                toks_all,
                br,
                256,
            );
        }
        (kern.update_residual)(res_base, wr, br, t_count);
    }

    let last = (t_count - 1) * 1024;
    let r = res_base.add(last);
    let fh = tmp;
    for d in 0..256 {
        let s = ((*r.add(d) + *r.add(256 + d)) + *r.add(512 + d)) + *r.add(768 + d);
        *fh.add(d) = s * 0.25f32;
    }
    let fnorm = tmp.add(256);
    (kern.rmsnorm)(fh, f.add(NORM_F), fnorm, 1);
    let toks0 = [0u16; 1];
    (kern.quant)(fnorm, 0, &toks0, 256, qa, qcorr, qda);
    crate::pool::argmax(&kern, q.add(EMBED_Q), f.add(EMBED_F), qa, qcorr, qda, 6000, 256).0
}

pub unsafe fn generate_impl(
    q: &[i8],
    f: &[f32],
    scratch: &mut [f32],
    prompt: &[u32],
    max_new: usize,
    out: &mut [u32],
    tables: EngramTables,
) -> usize {
    let qp = q.as_ptr();
    let fp = f.as_ptr();
    let sp = scratch.as_mut_ptr();
    let kern = select_kern();
    let p = prompt.len();
    let mut seq = [0u32; MAX_SEQ];
    seq[..p].copy_from_slice(prompt);
    let mut seq_len = p;
    let _ = crate::pool::begin();
    let mut next = forward_batch(kern, qp, fp, sp, &seq[..p], 0, p, tables);
    let mut gen = 0usize;
    while next != 3 && gen < max_new && gen < out.len() && seq_len < MAX_SEQ {
        out[gen] = next as u32;
        gen += 1;
        seq[seq_len] = next as u32;
        seq_len += 1;
        if gen >= max_new || gen >= out.len() || seq_len >= MAX_SEQ {
            break;
        }
        next = forward_batch(kern, qp, fp, sp, &seq[..seq_len], seq_len - 1, 1, tables);
    }
    crate::pool::end();
    gen
}

#[inline]
pub(crate) fn select_kern() -> Kern {
    let has_avx512 = is_x86_feature_detected!("avx512vnni")
        && is_x86_feature_detected!("avx512vl")
        && is_x86_feature_detected!("avx512bw")
        && is_x86_feature_detected!("avx512dq")
        && is_x86_feature_detected!("avx512f")
        && is_x86_feature_detected!("avx2")
        && is_x86_feature_detected!("fma")
        && is_x86_feature_detected!("f16c");
    let has_avx2 = is_x86_feature_detected!("avx2") && is_x86_feature_detected!("fma") && is_x86_feature_detected!("f16c");
    if !cfg!(feature = "portable") && !cfg!(feature = "force-avx2") && has_avx512 {
        Kern {
            gemm: crate::kernels::gemm_q8_avx512,
            argmax: crate::kernels::lm_head_argmax_avx512,
            router: crate::kernels::router_avx512,
            attention_tok: crate::kernels::attention_tok_avx512,
            update_residual: crate::kernels::update_residual_avx512,
            engram: crate::kernels::engram_avx512,
            engram_batch: crate::kernels::engram_batch_avx512,
            dot_f16_tiny: crate::kernels::dot_f16_tiny_avx512,
            dot_f16_vec: crate::kernels::dot_f16_vec_avx512,
            quant: crate::kernels::quant_batch_avx512,
            silu_mul: crate::kernels::silu_mul_avx512,
            rmsnorm: crate::kernels::rmsnorm_batch_avx512,
            rope: crate::kernels::rope_avx512,
            round_f16: crate::kernels::round_f16_slice_avx512,
        }
    } else if !cfg!(feature = "portable") && has_avx2 {
        Kern {
            gemm: crate::kernels::gemm_q8_avx2,
            argmax: crate::kernels::lm_head_argmax_avx2,
            router: crate::kernels::router_avx2,
            attention_tok: crate::kernels::attention_tok_avx2,
            update_residual: crate::kernels::update_residual_avx2,
            engram: crate::kernels::engram_avx2,
            engram_batch: crate::kernels::engram_batch_avx2,
            dot_f16_tiny: crate::kernels::dot_f16_tiny_avx2,
            dot_f16_vec: crate::kernels::dot_f16_vec_avx2,
            quant: crate::kernels::quant_batch_avx2,
            silu_mul: crate::kernels::silu_mul_avx2,
            rmsnorm: crate::kernels::rmsnorm_batch_avx2,
            rope: crate::kernels::rope_avx2,
            round_f16: crate::kernels::round_f16_slice_avx2,
        }
    } else {
        Kern {
            gemm: gemm_q8_scalar,
            argmax: lm_head_argmax_scalar,
            router: hc4_router,
            attention_tok: attention_tok_scalar,
            update_residual: update_residual,
            engram: engram_apply_scalar,
            engram_batch: engram_batch_scalar,
            dot_f16_tiny: dot_f16_tiny,
            dot_f16_vec: dot_f16_ggml,
            quant: quant_batch,
            silu_mul: silu_mul_scalar,
            rmsnorm: rmsnorm_batch_scalar,
            rope: rope_scalar,
            round_f16: round_f16_scalar,
        }
    }
}


