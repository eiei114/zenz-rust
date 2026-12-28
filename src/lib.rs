mod engine;
mod kernels;
mod layout;
mod pool;

use layout::*;
use std::slice;

pub const MAX_SEQ: usize = 256;
pub const VOCAB: usize = 6000;
pub const SCRATCH_LEN: usize = engine::SCRATCH_LEN;

// ---------- GGUF low level ----------
#[inline]
fn rd_u16(b: &[u8], p: usize) -> Option<u32> {
    let s = b.get(p..p.checked_add(2)?)?;
    Some((s[0] as u32) | ((s[1] as u32) << 8))
}
#[inline]
fn rd_u32(b: &[u8], p: usize) -> Option<u32> {
    let s = b.get(p..p.checked_add(4)?)?;
    Some(u32::from_le_bytes([s[0], s[1], s[2], s[3]]))
}
#[inline]
fn rd_u64(b: &[u8], p: usize) -> Option<u64> {
    let s = b.get(p..p.checked_add(8)?)?;
    Some(u64::from_le_bytes([s[0], s[1], s[2], s[3], s[4], s[5], s[6], s[7]]))
}
pub fn f16_to_f32(h: u32) -> f32 {
    let sign = (h >> 15) & 1;
    let exp = (h >> 10) & 31;
    let mant = h & 1023;
    if exp == 0 {
        if mant == 0 {
            return f32::from_bits(sign << 31);
        }
        let v = (mant as f32) * 5.9604644775390625e-8;
        return if sign != 0 { -v } else { v };
    }
    if exp == 31 {
        return f32::from_bits((sign << 31) | 0x7F80_0000 | (mant << 13));
    }
    f32::from_bits((sign << 31) | ((exp + 112) << 23) | (mant << 13))
}

fn skip_value(b: &[u8], p: usize, typ: u32) -> Option<usize> {
    match typ {
        0 | 1 | 7 => {
            let q = p.checked_add(1)?;
            if q <= b.len() { Some(q) } else { None }
        }
        2 | 3 => {
            let q = p.checked_add(2)?;
            if q <= b.len() { Some(q) } else { None }
        }
        4 | 5 | 6 => {
            let q = p.checked_add(4)?;
            if q <= b.len() { Some(q) } else { None }
        }
        10 | 11 | 12 => {
            let q = p.checked_add(8)?;
            if q <= b.len() { Some(q) } else { None }
        }
        8 => {
            let n = rd_u64(b, p)? as usize;
            let e = p.checked_add(8)?.checked_add(n)?;
            if e <= b.len() { Some(e) } else { None }
        }
        9 => {
            let et = rd_u32(b, p)?;
            let cnt = rd_u64(b, p.checked_add(4)?)? as usize;
            if cnt > b.len() {
                return None;
            }
            let mut q = p.checked_add(12)?;
            if q > b.len() {
                return None;
            }
            for _ in 0..cnt {
                q = skip_value(b, q, et)?;
            }
            Some(q)
        }
        _ => None,
    }
}

struct Meta {
    tc: usize,
    tok_pos: usize,
    tok_cnt: usize,
    mrg_pos: usize,
    mrg_cnt: usize,
    tensors_pos: usize,
}

fn scan_meta(gguf: &[u8]) -> Option<Meta> {
    if gguf.len() < 24 || &gguf[0..4] != b"GGUF" {
        return None;
    }
    let tc64 = rd_u64(gguf, 8)?;
    let kc64 = rd_u64(gguf, 16)?;
    if tc64 > gguf.len() as u64 / 16 || kc64 > gguf.len() as u64 / 8 {
        return None;
    }
    let tc = tc64 as usize;
    let kc = kc64 as usize;
    let mut pos = 24usize;
    let mut meta = Meta {
        tc,
        tok_pos: 0,
        tok_cnt: 0,
        mrg_pos: 0,
        mrg_cnt: 0,
        tensors_pos: 0,
    };
    for _ in 0..kc {
        let klen = rd_u64(gguf, pos)? as usize;
        let ks = pos.checked_add(8)?;
        let ke = ks.checked_add(klen)?;
        if ke > gguf.len() {
            return None;
        }
        let key = &gguf[ks..ke];
        pos = ke;
        let typ = rd_u32(gguf, pos)?;
        pos = pos.checked_add(4)?;
        if (key == b"tokenizer.ggml.tokens" || key == b"tokenizer.ggml.merges") && typ == 9 {
            let et = rd_u32(gguf, pos)?;
            let cnt = rd_u64(gguf, pos.checked_add(4)?)? as usize;
            if et != 8 || cnt > gguf.len() {
                return None;
            }
            let arr = pos.checked_add(12)?;
            let mut q = arr;
            for _ in 0..cnt {
                let slen = rd_u64(gguf, q)? as usize;
                let s = q.checked_add(8)?;
                let e = s.checked_add(slen)?;
                if e > gguf.len() {
                    return None;
                }
                q = e;
            }
            if key == b"tokenizer.ggml.tokens" {
                meta.tok_pos = arr;
                meta.tok_cnt = cnt;
            } else {
                meta.mrg_pos = arr;
                meta.mrg_cnt = cnt;
            }
            pos = q;
        } else {
            pos = skip_value(gguf, pos, typ)?;
        }
    }
    let mut q = pos;
    for _ in 0..tc {
        let nlen = rd_u64(gguf, q)? as usize;
        let ns = q.checked_add(8)?;
        let ne = ns.checked_add(nlen)?;
        if ne > gguf.len() {
            return None;
        }
        q = ne;
        let nd = rd_u32(gguf, q)? as usize;
        q = q.checked_add(4)?;
        if nd == 0 || nd > 4 {
            return None;
        }
        let dsz = nd.checked_mul(8)?;
        q = q.checked_add(dsz)?;
        if q > gguf.len() {
            return None;
        }
        q = q.checked_add(12)?;
        if q > gguf.len() {
            return None;
        }
    }
    meta.tensors_pos = pos;
    Some(meta)
}

// Validate every tensor needed by the engine and return each payload's file offset.
fn parse_tensors(gguf: &[u8], meta: &Meta) -> Option<[usize; DEFS.len()]> {
    let mut found = [false; DEFS.len()];
    let mut t_off = [0usize; DEFS.len()];
    let mut pos = meta.tensors_pos;
    for _ in 0..meta.tc {
        let nlen = usize::try_from(rd_u64(gguf, pos)?).ok()?;
        let ns = pos.checked_add(8)?;
        let ne = ns.checked_add(nlen)?;
        if ne > gguf.len() {
            return None;
        }
        let name = &gguf[ns..ne];
        pos = ne;
        let nd = rd_u32(gguf, pos)? as usize;
        pos = pos.checked_add(4)?;
        if nd == 0 || nd > 4 {
            return None;
        }
        let dend = pos.checked_add(nd.checked_mul(8)?)?;
        if dend > gguf.len() {
            return None;
        }
        let mut dims = [0u64; 4];
        for j in 0..nd {
            dims[j] = rd_u64(gguf, pos + j * 8)?;
        }
        pos = dend;
        let typ = rd_u32(gguf, pos)?;
        pos = pos.checked_add(4)?;
        let toff = usize::try_from(rd_u64(gguf, pos)?).ok()?;
        pos = pos.checked_add(8)?;
        for i in 0..DEFS.len() {
            if DEFS[i].name.as_bytes() == name {
                if found[i] {
                    return None;
                }
                let d = &DEFS[i];
                let want_typ = match d.kind {
                    0 => 8u32,
                    1 => 0u32,
                    2 | 3 => 1u32,
                    _ => return None,
                };
                if typ != want_typ {
                    return None;
                }
                let mut prod = 1u64;
                for j in 0..nd {
                    prod = prod.checked_mul(dims[j])?;
                }
                if prod != d.count as u64 {
                    return None;
                }
                if d.kind == 0 || d.kind == 2 || d.kind == 3 {
                    let nin = usize::try_from(dims[0]).ok()?;
                    let nout = if nd > 1 { dims[1] } else { 1 };
                    if nin != d.nin || nout != d.nout as u64 {
                        return None;
                    }
                }
                found[i] = true;
                t_off[i] = toff;
                break;
            }
        }
    }
    if !found.iter().all(|&x| x) {
        return None;
    }
    let data_start = pos.checked_add(31)? / 32 * 32;
    if data_start > gguf.len() {
        return None;
    }
    let mut payload = [0usize; DEFS.len()];
    for i in 0..DEFS.len() {
        let d = &DEFS[i];
        let src = data_start.checked_add(t_off[i])?;
        let need = match d.kind {
            0 => {
                let nb = d.nin / 32;
                let rows = d.count / d.nin;
                rows.checked_mul(nb)?.checked_mul(34)?
            }
            1 => d.count.checked_mul(4)?,
            2 | 3 => d.count.checked_mul(2)?,
            _ => return None,
        };
        if src.checked_add(need)? > gguf.len() {
            return None;
        }
        payload[i] = src;
    }
    Some(payload)
}

// ---------- v buffer tables ----------
const V_HDR: usize = 16;
const H_NTOK: usize = 0;
const H_NMRG: usize = 1;
const H_VCAP: usize = 2;
const H_MCAP: usize = 3;
const H_OTOK: usize = 4;
const H_OVTAB: usize = 5;
const H_OMRG: usize = 6;
const H_OMTAB: usize = 7;

fn next_pow2(x: usize) -> Option<usize> {
    if x < 16 {
        return Some(16);
    }
    let mut p = 16usize;
    while p < x {
        p = p.checked_mul(2)?;
    }
    Some(p)
}

fn v_len_from_meta(m: &Meta) -> Option<usize> {
    let tok = m.tok_cnt.checked_mul(2)?.checked_add(1)?;
    let mrg = m.mrg_cnt.checked_mul(2)?.checked_add(1)?;
    let vcap = next_pow2(tok)?;
    let mcap = next_pow2(mrg)?;
    V_HDR
        .checked_add(m.tok_cnt.checked_mul(3)?)?
        .checked_add(vcap)?
        .checked_add(m.mrg_cnt.checked_mul(5)?)?
        .checked_add(mcap)
}

#[inline(always)]
fn hash64(mut h: u64) -> u64 {
    h ^= h >> 33;
    h = h.wrapping_mul(0xff51afd7ed558ccd);
    h ^= h >> 33;
    h = h.wrapping_mul(0xc4ceb9fe1a85ec53);
    h ^ (h >> 33)
}
#[inline(always)]
fn hash_vocab(bits: u64, len: u32) -> usize {
    hash64(bits ^ (len as u64).wrapping_mul(0x9E3779B97F4A7C15)) as usize
}
#[inline(always)]
fn hash_merge(a_bits: u64, a_len: u32, b_bits: u64, b_len: u32) -> usize {
    let h = a_bits ^ (a_len as u64).wrapping_mul(0x9E3779B97F4A7C15);
    let h = h.wrapping_mul(0x9E3779B97F4A7C15) ^ b_bits ^ ((b_len as u64) << 48);
    hash64(h) as usize
}

fn gpt2_cp(b: u64) -> u64 {
    if (33..=126).contains(&b) || (161..=172).contains(&b) || (174..=255).contains(&b) {
        return b;
    }
    let mut n = 0u64;
    for x in 0..b {
        if !((33..=126).contains(&x) || (161..=172).contains(&x) || (174..=255).contains(&x)) {
            n += 1;
        }
    }
    256 + n
}

// Decode a GPT-2 unicode-space UTF-8 byte string to raw bytes (<= 8).
fn decode_gpt2(s: &[u8], map: &[u8; 324]) -> Option<(u64, u32)> {
    let mut bits = 0u64;
    let mut len = 0u32;
    let mut i = 0usize;
    while i < s.len() {
        let b = s[i];
        let cp: usize;
        if b < 0x80 {
            cp = b as usize;
            i += 1;
        } else if b & 0xE0 == 0xC0 {
            if i + 1 >= s.len() {
                return None;
            }
            cp = (((b & 0x1F) as usize) << 6) | ((s[i + 1] & 0x3F) as usize);
            i += 2;
        } else {
            return None;
        }
        if cp >= 324 || len >= 8 {
            return None;
        }
        let rb = map[cp];
        bits |= (rb as u64) << (len * 8);
        len += 1;
    }
    Some((bits, len))
}

fn gpt2_decode_map() -> [u8; 324] {
    let mut map = [0u8; 324];
    for b in 0..256u64 {
        map[gpt2_cp(b) as usize] = b as u8;
    }
    map
}

fn build_v(gguf: &[u8], meta: &Meta, v: &mut [u32]) -> Option<()> {
    let n_tok = meta.tok_cnt;
    let n_mrg = meta.mrg_cnt;
    if n_tok == 0 || n_mrg == 0 || n_tok >= u32::MAX as usize || n_mrg >= u32::MAX as usize {
        return None;
    }
    let vcap = next_pow2(n_tok.checked_mul(2)?.checked_add(1)?)?;
    let mcap = next_pow2(n_mrg.checked_mul(2)?.checked_add(1)?)?;
    let off_tok = V_HDR;
    let off_vtab = off_tok.checked_add(n_tok.checked_mul(3)?)?;
    let off_mrg = off_vtab.checked_add(vcap)?;
    let off_mtab = off_mrg.checked_add(n_mrg.checked_mul(5)?)?;
    let total = off_mtab.checked_add(mcap)?;
    if v.len() < total {
        return None;
    }
    v[H_NTOK] = n_tok as u32;
    v[H_NMRG] = n_mrg as u32;
    v[H_VCAP] = vcap as u32;
    v[H_MCAP] = mcap as u32;
    v[H_OTOK] = off_tok as u32;
    v[H_OVTAB] = off_vtab as u32;
    v[H_OMRG] = off_mrg as u32;
    v[H_OMTAB] = off_mtab as u32;

    let map = gpt2_decode_map();

    // tokens
    let mut pos = meta.tok_pos;
    for idx in 0..n_tok {
        let slen = usize::try_from(rd_u64(gguf, pos)?).ok()?;
        let s_start = pos.checked_add(8)?;
        let s_end = s_start.checked_add(slen)?;
        let s = gguf.get(s_start..s_end)?;
        pos = s_end;
        let (bits, len) = decode_gpt2(s, &map)?;
        let o = off_tok + 3 * idx;
        v[o] = bits as u32;
        v[o + 1] = (bits >> 32) as u32;
        v[o + 2] = len;
        // insert into vocab table
        let mut slot = hash_vocab(bits, len) & (vcap - 1);
        loop {
            let cur = v[off_vtab + slot];
            if cur == 0 {
                v[off_vtab + slot] = (idx + 1) as u32;
                break;
            }
            let cid = (cur - 1) as usize;
            let co = off_tok + 3 * cid;
            if v[co] == bits as u32 && v[co + 1] == (bits >> 32) as u32 && v[co + 2] == len {
                v[off_vtab + slot] = (idx + 1) as u32;
                break;
            }
            slot = (slot + 1) & (vcap - 1);
        }
    }
    // merges
    let mut pos = meta.mrg_pos;
    for idx in 0..n_mrg {
        let slen = usize::try_from(rd_u64(gguf, pos)?).ok()?;
        let s_start = pos.checked_add(8)?;
        let s_end = s_start.checked_add(slen)?;
        let s = gguf.get(s_start..s_end)?;
        pos = s_end;
        // split on ASCII space
        let sp = s.iter().position(|&c| c == b' ')?;
        let (abits, alen) = decode_gpt2(&s[..sp], &map)?;
        let (bbits, blen) = decode_gpt2(&s[sp + 1..], &map)?;
        let o = off_mrg + 5 * idx;
        v[o] = abits as u32;
        v[o + 1] = (abits >> 32) as u32;
        v[o + 2] = bbits as u32;
        v[o + 3] = (bbits >> 32) as u32;
        v[o + 4] = alen | (blen << 8);
        let mut slot = hash_merge(abits, alen, bbits, blen) & (mcap - 1);
        loop {
            let cur = v[off_mtab + slot];
            if cur == 0 {
                v[off_mtab + slot] = (idx + 1) as u32;
                break;
            }
            let cm = (cur - 1) as usize;
            let co = off_mrg + 5 * cm;
            if v[co] == abits as u32
                && v[co + 1] == (abits >> 32) as u32
                && v[co + 2] == bbits as u32
                && v[co + 3] == (bbits >> 32) as u32
                && v[co + 4] == (alen | (blen << 8))
            {
                v[off_mtab + slot] = (idx + 1) as u32;
                break;
            }
            slot = (slot + 1) & (mcap - 1);
        }
    }
    Some(())
}

#[inline(always)]
fn lookup_vocab(
    v: &[u32],
    off_tok: usize,
    off_vtab: usize,
    vcap: usize,
    n_tok: usize,
    bits: u64,
    len: u32,
) -> u32 {
    let mut slot = hash_vocab(bits, len) & (vcap - 1);
    let lo = bits as u32;
    let hi = (bits >> 32) as u32;
    for _ in 0..vcap {
        let cur = v[off_vtab + slot];
        if cur == 0 {
            return 0;
        }
        let cid = (cur - 1) as usize;
        if cid >= n_tok {
            return 0;
        }
        let co = off_tok + 3 * cid;
        if v[co] == lo && v[co + 1] == hi && v[co + 2] == len {
            return (cur - 1) as u32;
        }
        slot = (slot + 1) & (vcap - 1);
    }
    0
}

#[inline(always)]
fn lookup_merge(
    v: &[u32],
    off_mrg: usize,
    off_mtab: usize,
    mcap: usize,
    n_mrg: usize,
    a_bits: u64,
    a_len: u32,
    b_bits: u64,
    b_len: u32,
) -> Option<u32> {
    if a_len > 8 || b_len > 8 {
        return None;
    }
    let mut slot = hash_merge(a_bits, a_len, b_bits, b_len) & (mcap - 1);
    let alo = a_bits as u32;
    let ahi = (a_bits >> 32) as u32;
    let blo = b_bits as u32;
    let bhi = (b_bits >> 32) as u32;
    let meta = a_len | (b_len << 8);
    for _ in 0..mcap {
        let cur = v[off_mtab + slot];
        if cur == 0 {
            return None;
        }
        let cm = (cur - 1) as usize;
        if cm >= n_mrg {
            return None;
        }
        let co = off_mrg + 5 * cm;
        if v[co] == alo && v[co + 1] == ahi && v[co + 2] == blo && v[co + 3] == bhi && v[co + 4] == meta {
            return Some(cur - 1);
        }
        slot = (slot + 1) & (mcap - 1);
    }
    None
}

// ---------- tokenizer ----------
fn tokenize_v(v: &[u32], prompt: &[u8], out: &mut [u32]) -> i32 {
    if v.len() < V_HDR {
        return -1;
    }
    let off_tok = v[H_OTOK] as usize;
    let off_vtab = v[H_OVTAB] as usize;
    let off_mrg = v[H_OMRG] as usize;
    let off_mtab = v[H_OMTAB] as usize;
    let vcap = v[H_VCAP] as usize;
    let mcap = v[H_MCAP] as usize;
    let n_tok = v[H_NTOK] as usize;
    let n_mrg = v[H_NMRG] as usize;
    if vcap < 16 || mcap < 16 || vcap & (vcap - 1) != 0 || mcap & (mcap - 1) != 0 {
        return -1;
    }
    let bad = || {
        off_tok
            .checked_add(n_tok.checked_mul(3).unwrap_or(usize::MAX))
            .map_or(true, |x| x > v.len())
            || off_vtab.checked_add(vcap).map_or(true, |x| x > v.len())
            || off_mrg
                .checked_add(n_mrg.checked_mul(5).unwrap_or(usize::MAX))
                .map_or(true, |x| x > v.len())
            || off_mtab.checked_add(mcap).map_or(true, |x| x > v.len())
    };
    if bad() {
        return -1;
    }
    let n = prompt.len();
    if n == 0 {
        return 1;
    }
    if n > 1024 {
        return -1;
    }
    let mut sym = [0u64; 1024];
    let mut slen = [0u32; 1024];
    for i in 0..n {
        sym[i] = prompt[i] as u64;
        slen[i] = 1;
    }
    let mut cnt = n;
    loop {
        let mut best_rank = u32::MAX;
        let mut best_i = usize::MAX;
        for i in 0..cnt - 1 {
            if let Some(r) = lookup_merge(
                v, off_mrg, off_mtab, mcap, n_mrg, sym[i], slen[i], sym[i + 1], slen[i + 1],
            ) {
                if r < best_rank {
                    best_rank = r;
                    best_i = i;
                }
            }
        }
        if best_i == usize::MAX {
            break;
        }
        let la = slen[best_i];
        let lb = slen[best_i + 1];
        if la + lb > 8 {
            // cannot happen for this model, but keep safe: stop merging this pair
            break;
        }
        let merged = sym[best_i] | (sym[best_i + 1] << (8 * la));
        sym[best_i] = merged;
        slen[best_i] = la + lb;
        for j in best_i + 1..cnt - 1 {
            sym[j] = sym[j + 1];
            slen[j] = slen[j + 1];
        }
        cnt -= 1;
    }
    if cnt > out.len() {
        return -1;
    }
    for i in 0..cnt {
        out[i] = lookup_vocab(v, off_tok, off_vtab, vcap, n_tok, sym[i], slen[i]);
    }
    (cnt + 1) as i32
}

fn detokenize_v(v: &[u32], ids: &[u32], out: &mut [u8]) -> i32 {
    if v.len() < V_HDR {
        return -1;
    }
    let off_tok = v[H_OTOK] as usize;
    let n_tok = v[H_NTOK] as usize;
    if off_tok
        .checked_add(n_tok.checked_mul(3).unwrap_or(usize::MAX))
        .map_or(true, |x| x > v.len())
    {
        return -1;
    }
    let mut outn = 0usize;
    for &id in ids {
        if id as usize >= n_tok {
            return -1;
        }
        let o = off_tok + 3 * id as usize;
        let bits = (v[o] as u64) | ((v[o + 1] as u64) << 32);
        let len = v[o + 2] as usize;
        if len > 8 {
            return -1;
        }
        let end = match outn.checked_add(len) {
            Some(e) if e <= out.len() => e,
            _ => return -1,
        };
        for j in 0..len {
            out[outn + j] = (bits >> (8 * j)) as u8;
        }
        outn = end;
    }
    (outn + 1) as i32
}

// ---------- init ----------
fn init_impl(
    gguf: &[u8],
    meta: &Meta,
    payload: &[usize; DEFS.len()],
    q: &mut [i8],
    f: &mut [f32],
    v: &mut [u32],
) -> i32 {
    let mut table_offs = [0u64; 3];
    let mut n_tables = 0usize;
    for i in 0..DEFS.len() {
        let d = &DEFS[i];
        let src = payload[i];
        match d.kind {
            0 => {
                let nb = d.nin / 32;
                let rows = d.count / d.nin;
                for row in 0..rows {
                    let srow = src + row * nb * 34;
                    let qrow = d.q_off + row * d.nin;
                    let frow = d.f_off + row * nb;
                    for b in 0..nb {
                        let bo = srow + b * 34;
                        let dbits = match rd_u16(gguf, bo) {
                            Some(x) => x,
                            None => return -1,
                        };
                        f[frow + b] = f16_to_f32(dbits);
                        let g = &gguf[bo + 2..bo + 34];
                        let qo = qrow + b * 32;
                        unsafe {
                            let dst = q.as_mut_ptr().add(qo) as *mut u64;
                            for w in 0..4 {
                                let mut a = [0u8; 8];
                                a.copy_from_slice(&g[w * 8..w * 8 + 8]);
                                let v = u64::from_le_bytes(a) ^ 0x8080_8080_8080_8080;
                                std::ptr::write_unaligned(dst.add(w), v);
                            }
                        }
                    }
                }
            }
            1 => {
                let need = d.count * 4;
                unsafe {
                    std::ptr::copy_nonoverlapping(
                        gguf.as_ptr().add(src),
                        f.as_mut_ptr().add(d.f_off) as *mut u8,
                        need,
                    );
                }
            }
            2 => {
                if n_tables >= 3 {
                    return -1;
                }
                table_offs[n_tables] = src as u64;
                n_tables += 1;
            }
            3 => {
                for k in 0..d.count {
                    let h = match rd_u16(gguf, src + k * 2) {
                        Some(x) => x,
                        None => return -1,
                    };
                    f[d.f_off + k] = f16_to_f32(h);
                }
            }
            _ => return -1,
        }
    }
    if n_tables != 3 {
        return -1;
    }
    for i in 0..3 {
        let o = table_offs[i];
        f[ENGRAM_OFF_F + 2 * i] = f32::from_bits(o as u32);
        f[ENGRAM_OFF_F + 2 * i + 1] = f32::from_bits((o >> 32) as u32);
    }
    // RoPE tables (match ggml_rope_cache_init: iterative theta *= theta_scale)
    let theta_scale = 10000.0f32.powf(-2.0f32 / 32.0f32);
    for pos in 0..MAX_SEQ {
        let mut theta = pos as f32;
        for j in 0..16 {
            f[ROPE_OFF + pos * 16 + j] = theta.cos();
            f[ROPE_OFF + 4096 + pos * 16 + j] = theta.sin();
            theta *= theta_scale;
        }
    }
    if build_v(gguf, meta, v).is_none() {
        return -1;
    }
    1
}

// ---------- C ABI ----------
#[no_mangle]
pub extern "C" fn zenz3_sizes(
    gguf: *const u8,
    gguf_len: usize,
    out: *mut u64,
    out_len: usize,
) -> i32 {
    unsafe {
        if gguf.is_null() || out.is_null() || out_len < 4 || gguf_len < 24 {
            return -1;
        }
        let g = slice::from_raw_parts(gguf, gguf_len);
        let meta = match scan_meta(g) {
            Some(m) => m,
            None => return -1,
        };
        if meta.tok_cnt == 0 || meta.mrg_cnt == 0 {
            return -1;
        }
        let vlen = match v_len_from_meta(&meta) {
            Some(x) => x,
            None => return -1,
        };
        if parse_tensors(g, &meta).is_none() {
            return -1;
        }
        let o = slice::from_raw_parts_mut(out, out_len);
        o[0] = Q_LEN as u64;
        o[1] = F_LEN as u64;
        o[2] = vlen as u64;
        o[3] = SCRATCH_LEN as u64;
        1
    }
}

#[no_mangle]
pub extern "C" fn zenz3_init(
    gguf: *const u8,
    gguf_len: usize,
    q: *mut i8,
    q_len: usize,
    f: *mut f32,
    f_len: usize,
    v: *mut u32,
    v_len: usize,
) -> i32 {
    unsafe {
        if gguf.is_null() || q.is_null() || f.is_null() || v.is_null() {
            return -1;
        }
        if q_len < Q_LEN || f_len < F_LEN || gguf_len < 24 {
            return -1;
        }
        let g = slice::from_raw_parts(gguf, gguf_len);
        let meta = match scan_meta(g) {
            Some(m) => m,
            None => return -1,
        };
        if meta.tok_cnt == 0 || meta.mrg_cnt == 0 {
            return -1;
        }
        let vlen = match v_len_from_meta(&meta) {
            Some(x) => x,
            None => return -1,
        };
        if v_len < vlen {
            return -1;
        }
        let payload = match parse_tensors(g, &meta) {
            Some(p) => p,
            None => return -1,
        };
        let qs = slice::from_raw_parts_mut(q, q_len);
        let fs = slice::from_raw_parts_mut(f, f_len);
        let vs = slice::from_raw_parts_mut(v, v_len);
        init_impl(g, &meta, &payload, qs, fs, vs)
    }
}

#[no_mangle]
pub extern "C" fn zenz3_tokenize(
    _gguf: *const u8,
    _gguf_len: usize,
    v: *const u32,
    v_len: usize,
    prompt: *const u8,
    prompt_len: usize,
    out: *mut u32,
    out_len: usize,
) -> i32 {
    unsafe {
        if v.is_null() || out.is_null() || v_len < V_HDR {
            return -1;
        }
        let vs = slice::from_raw_parts(v, v_len);
        let p: &[u8] = if prompt_len == 0 {
            &[]
        } else {
            if prompt.is_null() {
                return -1;
            }
            slice::from_raw_parts(prompt, prompt_len)
        };
        let os = slice::from_raw_parts_mut(out, out_len);
        tokenize_v(vs, p, os)
    }
}

#[no_mangle]
pub extern "C" fn zenz3_detokenize(
    _gguf: *const u8,
    _gguf_len: usize,
    v: *const u32,
    v_len: usize,
    ids: *const u32,
    ids_len: usize,
    out: *mut u8,
    out_len: usize,
) -> i32 {
    unsafe {
        if v.is_null() || out.is_null() || v_len < V_HDR {
            return -1;
        }
        let vs = slice::from_raw_parts(v, v_len);
        let is: &[u32] = if ids_len == 0 {
            &[]
        } else {
            if ids.is_null() {
                return -1;
            }
            slice::from_raw_parts(ids, ids_len)
        };
        let os = slice::from_raw_parts_mut(out, out_len);
        detokenize_v(vs, is, os)
    }
}

#[no_mangle]
pub extern "C" fn zenz3_generate(
    gguf: *const u8,
    gguf_len: usize,
    q: *const i8,
    q_len: usize,
    f: *const f32,
    f_len: usize,
    scratch: *mut f32,
    scratch_len: usize,
    prompt: *const u32,
    prompt_len: usize,
    max_new: u32,
    out: *mut u32,
    out_len: usize,
) -> i32 {
    unsafe {
        if gguf.is_null() || q.is_null() || f.is_null() || scratch.is_null() || out.is_null() {
            return -1;
        }
        if q_len < Q_LEN || f_len < F_LEN || scratch_len < SCRATCH_LEN {
            return -1;
        }
        if prompt.is_null() || prompt_len == 0 || prompt_len > MAX_SEQ || out_len == 0 {
            return -1;
        }
        let ps = slice::from_raw_parts(prompt, prompt_len);
        for &t in ps {
            if t as usize >= VOCAB {
                return -1;
            }
        }
        if max_new == 0 {
            return 1;
        }
        let qs = slice::from_raw_parts(q, q_len);
        let fs = slice::from_raw_parts(f, f_len);
        let mut offs = [0usize; 3];
        for i in 0..3 {
            let lo = fs[ENGRAM_OFF_F + 2 * i].to_bits() as u64;
            let hi = fs[ENGRAM_OFF_F + 2 * i + 1].to_bits() as u64;
            let o = match usize::try_from(lo | (hi << 32)) {
                Ok(x) => x,
                Err(_) => return -1,
            };
            if o.checked_add(ENGRAM_TABLE_BYTES[i]).map_or(true, |e| e > gguf_len) {
                return -1;
            }
            offs[i] = o;
        }
        let ss = slice::from_raw_parts_mut(scratch, scratch_len);
        let os = slice::from_raw_parts_mut(out, out_len);
        let tables = engine::EngramTables { base: gguf, off: offs };
        let n = engine::generate_impl(qs, fs, ss, ps, max_new as usize, os, tables);
        (n + 1) as i32
    }
}
