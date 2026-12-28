// Load-safe worker pool: every operation is split into small chunks claimed from an
// atomic counter. The calling thread also claims chunks, so a descheduled worker only
// delays the single chunk it actually claimed, never a whole row range. The caller
// waits only for chunks that were claimed (completed == total), never for a worker
// that has not claimed anything yet.
use std::cell::UnsafeCell;
use std::ffi::c_void;
use std::sync::atomic::{AtomicBool, AtomicU32, AtomicUsize, Ordering};
use std::sync::OnceLock;

use crate::engine::Kern;

type PthreadT = usize;

// glibc sigset_t is 128 bytes on x86_64.
#[repr(C)]
struct SigSet {
    _val: [u64; 16],
}

extern "C" {
    fn getpid() -> i32;
    fn pthread_create(
        t: *mut PthreadT,
        attr: *const c_void,
        start: extern "C" fn(*mut c_void) -> *mut c_void,
        arg: *mut c_void,
    ) -> i32;
    fn pthread_join(t: PthreadT, retval: *mut *mut c_void) -> i32;
    fn pthread_sigmask(how: i32, set: *const SigSet, old: *mut SigSet) -> i32;
    fn sigfillset(set: *mut SigSet) -> i32;
    fn syscall(num: i64, ...) -> i64;
}

const SIG_SETMASK: i32 = 2;
const SYS_FUTEX: i64 = 202;
const FUTEX_WAIT_PRIVATE: i64 = 128;
const FUTEX_WAKE_PRIVATE: i64 = 129;

unsafe fn futex_wait(addr: *const u32, val: u32) {
    syscall(SYS_FUTEX, addr as i64, FUTEX_WAIT_PRIVATE, val as i64, 0i64, 0i64, 0i64);
}

unsafe fn futex_wake(addr: *const u32, n: i32) {
    syscall(SYS_FUTEX, addr as i64, FUTEX_WAKE_PRIVATE, n as i64, 0i64, 0i64, 0i64);
}

pub const NUM_THREADS: usize = if cfg!(feature = "single-thread") { 1 } else { 4 };

const SLOT_COUNT: usize = 8;
const ARGMAX_CHUNK: usize = 64;
const ARGMAX_CHUNKS: usize = 256;
const GEMM_CHUNK: usize = 32;
const SPIN_ACTIVE: u32 = 500;
const SPIN_IDLE: u32 = 200;

const K_GEMM: u8 = 1;
const K_ARGMAX: u8 = 2;
const K_SILU: u8 = 3;
const K_ATTN: u8 = 4;
const K_ROUTER: u8 = 5;
const K_QUANT: u8 = 6;
const K_MOE: u8 = 7;

#[derive(Clone, Copy)]
struct Task {
    kind: u8,
    chunk: usize,
    total: usize,
    // gemm / argmax
    q: *const i8,
    wsc: *const f32,
    nout: usize,
    nin: usize,
    a_base: *const i8,
    corr_base: *const i32,
    da_base: *const f32,
    toks: [u16; 256],
    ntoks: usize,
    out: *mut f32,
    out_stride: usize,
    // silu
    gate: *const f32,
    act: *mut f32,
    gate_stride: usize,
    sn: usize,
    // attention
    qkv: *mut f32,
    pos0: usize,
    n_kv: usize,
    layer: usize,
    kv: *mut f32,
    att: *mut f32,
    // fused MoE gemm
    moe_q: *const i8,
    moe_wsc: *const f32,
    moe_q_stride: usize,
    moe_wsc_stride: usize,
    moe_off: [u16; 9],
    moe_chunks: [u16; 9],
    // router / quant
    res: *const f32,
    rw: *const f32,
    rb: *const f32,
    hidden: *mut f32,
    write: *mut f32,
    x_base: *const f32,
    x_stride: usize,
    qa: *mut i8,
    qcorr: *mut i32,
    qda: *mut f32,
}

impl Task {
    const fn empty() -> Task {
        Task {
            kind: 0,
            chunk: 0,
            total: 0,
            q: std::ptr::null(),
            wsc: std::ptr::null(),
            nout: 0,
            nin: 0,
            a_base: std::ptr::null(),
            corr_base: std::ptr::null(),
            da_base: std::ptr::null(),
            toks: [0u16; 256],
            ntoks: 0,
            out: std::ptr::null_mut(),
            out_stride: 0,
            gate: std::ptr::null(),
            act: std::ptr::null_mut(),
            gate_stride: 0,
            sn: 0,
            qkv: std::ptr::null_mut(),
            pos0: 0,
            n_kv: 0,
            layer: 0,
            kv: std::ptr::null_mut(),
            att: std::ptr::null_mut(),
            moe_q: std::ptr::null(),
            moe_wsc: std::ptr::null(),
            moe_q_stride: 0,
            moe_wsc_stride: 0,
            moe_off: [0u16; 9],
            moe_chunks: [0u16; 9],
            res: std::ptr::null(),
            rw: std::ptr::null(),
            rb: std::ptr::null(),
            hidden: std::ptr::null_mut(),
            write: std::ptr::null_mut(),
            x_base: std::ptr::null(),
            x_stride: 0,
            qa: std::ptr::null_mut(),
            qcorr: std::ptr::null_mut(),
            qda: std::ptr::null_mut(),
        }
    }
}

#[repr(align(64))]
struct Slot {
    // Number of workers currently inside run_slot for this slot. The caller never
    // reuses a slot while this is non-zero; it picks another free slot or runs the
    // operation on the calling thread. The atomics and the read-only task live on
    // separate cache lines so chunk claims/completions do not invalidate task lines.
    active: AtomicUsize,
    _pad0: [u8; 56],
    next: AtomicUsize,
    _pad1: [u8; 56],
    completed: AtomicUsize,
    _pad2: [u8; 56],
    task: UnsafeCell<Task>,
    amax: UnsafeCell<[(f32, i32); ARGMAX_CHUNKS]>,
}

unsafe impl Sync for Slot {}

impl Slot {
    const fn new() -> Slot {
        Slot {
            active: AtomicUsize::new(0),
            _pad0: [0; 56],
            next: AtomicUsize::new(0),
            _pad1: [0; 56],
            completed: AtomicUsize::new(0),
            _pad2: [0; 56],
            task: UnsafeCell::new(Task::empty()),
            amax: UnsafeCell::new([(0.0f32, 0i32); ARGMAX_CHUNKS]),
        }
    }
}

static SLOTS: [Slot; SLOT_COUNT] = [const { Slot::new() }; SLOT_COUNT];
static EPOCH: AtomicUsize = AtomicUsize::new(0);
static ACTIVE: AtomicBool = AtomicBool::new(false);
static STOP: AtomicBool = AtomicBool::new(false);
static POOL_OK: AtomicBool = AtomicBool::new(false);
static FUTEX_WORD: AtomicU32 = AtomicU32::new(0);
static SLEEPERS: AtomicUsize = AtomicUsize::new(0);

struct Pool {
    threads: Vec<PthreadT>,
    pid: u32,
}

static POOL: OnceLock<Option<Pool>> = OnceLock::new();

// Raw pthreads (not std::thread) so no TLS destructor from this DSO is registered:
// otherwise glibc defers the .fini_array callback until process exit and workers
// would survive dlclose.
extern "C" fn worker_entry(_: *mut c_void) -> *mut c_void {
    let kern = crate::engine::select_kern();
    let mut last = 0usize;
    let mut spins = 0u32;
    loop {
        if STOP.load(Ordering::Acquire) {
            return std::ptr::null_mut();
        }
        let e = EPOCH.load(Ordering::SeqCst);
        if e != last {
            let slot = &SLOTS[e % SLOT_COUNT];
            // SeqCst on both sides of this store-load handshake (worker announces
            // active, then rechecks EPOCH; caller checks active before writing the
            // task, then stores EPOCH): either the caller sees active != 0 and skips
            // this slot, or the worker sees a newer EPOCH and skips the stale task.
            slot.active.fetch_add(1, Ordering::SeqCst);
            if EPOCH.load(Ordering::SeqCst) == e {
                unsafe { run_slot(&kern, slot) };
                last = e;
            }
            slot.active.fetch_sub(1, Ordering::SeqCst);
            spins = 0;
            continue;
        }
        let lim = if ACTIVE.load(Ordering::Relaxed) { SPIN_ACTIVE } else { SPIN_IDLE };
        if spins < lim {
            spins += 1;
            std::hint::spin_loop();
            continue;
        }
        let v = FUTEX_WORD.load(Ordering::SeqCst);
        SLEEPERS.fetch_add(1, Ordering::SeqCst);
        // SeqCst on both sides of SLEEPERS/EPOCH/STOP and SLEEPERS/FUTEX_WORD:
        // the waker stores the condition and then checks SLEEPERS; the worker bumps
        // SLEEPERS and then rechecks the condition. Both must see each other.
        if STOP.load(Ordering::SeqCst) || EPOCH.load(Ordering::SeqCst) != last {
            SLEEPERS.fetch_sub(1, Ordering::SeqCst);
            continue;
        }
        unsafe { futex_wait(FUTEX_WORD.as_ptr(), v) };
        SLEEPERS.fetch_sub(1, Ordering::SeqCst);
        spins = 0;
    }
}

fn wake_workers() {
    if SLEEPERS.load(Ordering::SeqCst) != 0 {
        FUTEX_WORD.fetch_add(1, Ordering::SeqCst);
        unsafe { futex_wake(FUTEX_WORD.as_ptr(), i32::MAX) };
    }
}

fn spawn_pool() -> Option<Pool> {
    let pid = unsafe { getpid() as u32 };
    let mut threads = Vec::new();
    // Workers inherit the caller's signal mask; block every signal while creating
    // them, then restore the caller's mask (the host, fcitx5, handles signals).
    let mut full = SigSet { _val: [0; 16] };
    let mut old = SigSet { _val: [0; 16] };
    unsafe {
        sigfillset(&mut full);
        pthread_sigmask(SIG_SETMASK, &full, &mut old);
    }
    let mut ok = true;
    for _ in 1..NUM_THREADS {
        let mut tid: PthreadT = 0;
        let rc = unsafe { pthread_create(&mut tid, std::ptr::null(), worker_entry, std::ptr::null_mut()) };
        if rc != 0 {
            ok = false;
            break;
        }
        threads.push(tid);
    }
    unsafe {
        pthread_sigmask(SIG_SETMASK, &old, std::ptr::null_mut());
    }
    if !ok {
        STOP.store(true, Ordering::SeqCst);
        wake_workers();
        for t in threads {
            unsafe { pthread_join(t, std::ptr::null_mut()) };
        }
        STOP.store(false, Ordering::SeqCst);
        ACTIVE.store(false, Ordering::Relaxed);
        return None;
    }
    Some(Pool { threads, pid })
}

/// Call once per generate: returns true when workers may be used. A forked child
/// sees the parent's pid and falls back to the single-threaded path.
pub fn begin() -> bool {
    if NUM_THREADS <= 1 {
        return false;
    }
    let opt = POOL.get_or_init(spawn_pool);
    let ok = match opt {
        Some(p) => p.pid == unsafe { getpid() as u32 },
        None => false,
    };
    ACTIVE.store(ok, Ordering::Relaxed);
    POOL_OK.store(ok, Ordering::Relaxed);
    ok
}

pub fn end() {
    POOL_OK.store(false, Ordering::Relaxed);
    ACTIVE.store(false, Ordering::Relaxed);
}

extern "C" fn pool_fini() {
    if let Some(Some(pool)) = POOL.get() {
        if pool.pid == unsafe { getpid() as u32 } {
            STOP.store(true, Ordering::SeqCst);
            wake_workers();
            for &t in &pool.threads {
                unsafe { pthread_join(t, std::ptr::null_mut()) };
            }
        }
    }
}

#[used]
#[link_section = ".fini_array"]
static FINI_ENTRY: extern "C" fn() = pool_fini;

#[inline(always)]
fn pool_opt() -> Option<&'static Pool> {
    if !POOL_OK.load(Ordering::Relaxed) {
        return None;
    }
    match POOL.get() {
        Some(Some(p)) => Some(p),
        _ => None,
    }
}

// Pick an epoch/slot that no worker is using. The caller is the only writer of
// EPOCH, so reading it with Relaxed here is enough for the next value; the store
// that publishes the task happens later with SeqCst. Never reuse the current
// EPOCH's slot (k starts at 1 and stops before SLOT_COUNT): a worker that read the
// current EPOCH just before we write could still pass its recheck before our store.
unsafe fn publish(task: &Task) -> Option<(usize, &'static Slot)> {
    let prev = EPOCH.load(Ordering::Relaxed);
    for k in 1..SLOT_COUNT {
        let e = prev.wrapping_add(k);
        let slot = &SLOTS[e % SLOT_COUNT];
        if slot.active.load(Ordering::SeqCst) == 0 {
            slot.next.store(0, Ordering::Relaxed);
            slot.completed.store(0, Ordering::Relaxed);
            *slot.task.get() = *task;
            return Some((e, slot));
        }
    }
    None
}

unsafe fn launch(e: usize, slot: &Slot, kern: &Kern) {
    // SeqCst releases the task writes to any worker that sees this epoch and pairs
    // with the worker's SeqCst EPOCH load/recheck.
    EPOCH.store(e, Ordering::SeqCst);
    wake_workers();
    run_slot(kern, slot);
    let total = (*slot.task.get()).total;
    let mut spins = 0u32;
    // completed is a single direction counter (workers Release, caller Acquire);
    // every claimed chunk must finish before the caller reads the result.
    while slot.completed.load(Ordering::Acquire) != total {
        if spins < 4000 {
            spins += 1;
            std::hint::spin_loop();
        } else {
            std::thread::yield_now();
        }
    }
}

unsafe fn run_slot(kern: &Kern, slot: &Slot) {
    let task = &*slot.task.get();
    loop {
        if STOP.load(Ordering::Acquire) {
            return;
        }
        // Relaxed is enough for uniqueness of chunk indices; task fields are
        // immutable until the slot is reused after active == 0.
        let c = slot.next.fetch_add(1, Ordering::Relaxed);
        if c >= task.total {
            return;
        }
        match task.kind {
            K_GEMM => {
                let o0 = c * task.chunk;
                let rows = (task.nout - o0).min(task.chunk);
                let nb = task.nin / 32;
                (kern.gemm)(
                    task.q.add(o0 * task.nin),
                    task.wsc.add(o0 * nb),
                    o0,
                    rows,
                    task.nin,
                    task.a_base,
                    task.corr_base,
                    task.da_base,
                    &task.toks[..task.ntoks],
                    task.out,
                    task.out_stride,
                );
            }
            K_ARGMAX => {
                let o0 = c * ARGMAX_CHUNK;
                let rows = (task.nout - o0).min(ARGMAX_CHUNK);
                let nb = task.nin / 32;
                let (idx, val) = (kern.argmax)(
                    task.q.add(o0 * task.nin),
                    task.wsc.add(o0 * nb),
                    task.a_base,
                    task.corr_base,
                    task.da_base,
                    rows,
                    task.nin,
                );
                *(*slot.amax.get()).get_unchecked_mut(c) = (val, o0 as i32 + idx);
            }
            K_SILU => {
                let t = c;
                (kern.silu_mul)(
                    task.gate.add(t * task.gate_stride),
                    task.act.add(t * task.sn),
                    1,
                    task.gate_stride,
                    task.sn,
                );
            }
            K_ATTN => {
                let t = c;
                (kern.attention_tok)(
                    task.qkv.add(t * 384),
                    task.pos0 + t,
                    task.n_kv,
                    task.layer,
                    task.kv,
                    task.att.add(t * 256),
                );
            }
            K_ROUTER => {
                let t = c;
                (kern.router)(
                    task.res.add(t * 1024),
                    task.rw,
                    task.rb,
                    1,
                    task.hidden.add(t * 256),
                    task.write.add(t * 4),
                );
            }
            K_MOE => {
                let c = c as u16;
                let mut e = 0usize;
                while c >= task.moe_chunks[e + 1] {
                    e += 1;
                }
                let local = (c - task.moe_chunks[e]) as usize;
                let o0 = local * task.chunk;
                let rows = (task.nout - o0).min(task.chunk);
                let s = task.moe_off[e] as usize;
                let en = task.moe_off[e + 1] as usize;
                let nb = task.nin / 32;
                (kern.gemm)(
                    task.moe_q.add(e * task.moe_q_stride + o0 * task.nin),
                    task.moe_wsc.add(e * task.moe_wsc_stride + o0 * nb),
                    o0,
                    rows,
                    task.nin,
                    task.a_base,
                    task.corr_base,
                    task.da_base,
                    &task.toks[s..en],
                    task.out,
                    task.out_stride,
                );
            }
            _ => {
                (kern.quant)(
                    task.x_base,
                    task.x_stride,
                    &task.toks[c..c + 1],
                    task.nin,
                    task.qa,
                    task.qcorr,
                    task.qda,
                );
            }
        }
        // Release publishes this chunk's output; the caller's Acquire load of
        // completed == total synchronizes with every worker's release sequence.
        slot.completed.fetch_add(1, Ordering::Release);
    }
}

pub unsafe fn gemm(
    kern: &Kern,
    q: *const i8,
    wsc: *const f32,
    nout: usize,
    nin: usize,
    a_base: *const i8,
    corr_base: *const i32,
    da_base: *const f32,
    toks: &[u16],
    out: *mut f32,
    out_stride: usize,
) {
    if pool_opt().is_some() {
        let chunk = GEMM_CHUNK;
        let mut task = Task::empty();
        task.kind = K_GEMM;
        task.q = q;
        task.wsc = wsc;
        task.nout = nout;
        task.nin = nin;
        task.a_base = a_base;
        task.corr_base = corr_base;
        task.da_base = da_base;
        task.toks[..toks.len()].copy_from_slice(toks);
        task.ntoks = toks.len();
        task.out = out;
        task.out_stride = out_stride;
        task.chunk = chunk;
        task.total = (nout + chunk - 1) / chunk;
        if let Some((e, slot)) = publish(&task) {
            launch(e, slot, kern);
            return;
        }
    }
    (kern.gemm)(q, wsc, 0, nout, nin, a_base, corr_base, da_base, toks, out, out_stride);
}

pub unsafe fn argmax(
    kern: &Kern,
    q: *const i8,
    wsc: *const f32,
    a_base: *const i8,
    corr_base: *const i32,
    da_base: *const f32,
    nout: usize,
    nin: usize,
) -> (i32, f32) {
    if pool_opt().is_some() {
        let mut task = Task::empty();
        task.kind = K_ARGMAX;
        task.q = q;
        task.wsc = wsc;
        task.nout = nout;
        task.nin = nin;
        task.a_base = a_base;
        task.corr_base = corr_base;
        task.da_base = da_base;
        task.total = (nout + ARGMAX_CHUNK - 1) / ARGMAX_CHUNK;
        if let Some((e, slot)) = publish(&task) {
            launch(e, slot, kern);
            let res = &*slot.amax.get();
            let mut best = res[0].1;
            let mut bestv = res[0].0;
            for c in 1..task.total {
                let (v, i) = res[c];
                if v > bestv {
                    bestv = v;
                    best = i;
                }
            }
            return (best, bestv);
        }
    }
    (kern.argmax)(q, wsc, a_base, corr_base, da_base, nout, nin)
}

pub unsafe fn silu_mul(kern: &Kern, gate: *const f32, act: *mut f32, t_count: usize, gate_stride: usize, n: usize) {
    if t_count >= 2 && pool_opt().is_some() {
        let mut task = Task::empty();
        task.kind = K_SILU;
        task.gate = gate;
        task.act = act;
        task.gate_stride = gate_stride;
        task.sn = n;
        task.total = t_count;
        if let Some((e, slot)) = publish(&task) {
            launch(e, slot, kern);
            return;
        }
    }
    (kern.silu_mul)(gate, act, t_count, gate_stride, n);
}

pub unsafe fn attention(
    kern: &Kern,
    qkv: *mut f32,
    t_count: usize,
    pos0: usize,
    n_kv: usize,
    layer: usize,
    kv: *mut f32,
    att: *mut f32,
) {
    if t_count >= 2 && pool_opt().is_some() {
        let mut task = Task::empty();
        task.kind = K_ATTN;
        task.qkv = qkv;
        task.pos0 = pos0;
        task.n_kv = n_kv;
        task.layer = layer;
        task.kv = kv;
        task.att = att;
        task.total = t_count;
        if let Some((e, slot)) = publish(&task) {
            launch(e, slot, kern);
            return;
        }
    }
    for t in 0..t_count {
        (kern.attention_tok)(
            qkv.add(t * 384),
            pos0 + t,
            n_kv,
            layer,
            kv,
            att.add(t * 256),
        );
    }
}

pub unsafe fn router(
    kern: &Kern,
    res: *const f32,
    rw: *const f32,
    rb: *const f32,
    t_count: usize,
    hidden: *mut f32,
    write: *mut f32,
) {
    if t_count >= 2 && pool_opt().is_some() {
        let mut task = Task::empty();
        task.kind = K_ROUTER;
        task.res = res;
        task.rw = rw;
        task.rb = rb;
        task.hidden = hidden;
        task.write = write;
        task.total = t_count;
        if let Some((e, slot)) = publish(&task) {
            launch(e, slot, kern);
            return;
        }
    }
    (kern.router)(res, rw, rb, t_count, hidden, write);
}

pub unsafe fn quant(
    kern: &Kern,
    x_base: *const f32,
    x_stride: usize,
    toks: &[u16],
    nin: usize,
    a_base: *mut i8,
    corr_base: *mut i32,
    da_base: *mut f32,
) {
    if toks.len() >= 2 && pool_opt().is_some() {
        let mut task = Task::empty();
        task.kind = K_QUANT;
        task.x_base = x_base;
        task.x_stride = x_stride;
        task.toks[..toks.len()].copy_from_slice(toks);
        task.nin = nin;
        task.qa = a_base;
        task.qcorr = corr_base;
        task.qda = da_base;
        task.total = toks.len();
        if let Some((e, slot)) = publish(&task) {
            launch(e, slot, kern);
            return;
        }
    }
    (kern.quant)(x_base, x_stride, toks, nin, a_base, corr_base, da_base);
}

pub unsafe fn moe_gemm(
    kern: &Kern,
    q: *const i8,
    wsc: *const f32,
    q_stride: usize,
    wsc_stride: usize,
    nout: usize,
    nin: usize,
    a_base: *const i8,
    corr_base: *const i32,
    da_base: *const f32,
    toks: &[u16],
    off: &[u16; 9],
    chunks: &[u16; 9],
    out: *mut f32,
    out_stride: usize,
) {
    if pool_opt().is_some() {
        let mut task = Task::empty();
        task.kind = K_MOE;
        task.moe_q = q;
        task.moe_wsc = wsc;
        task.moe_q_stride = q_stride;
        task.moe_wsc_stride = wsc_stride;
        task.nout = nout;
        task.nin = nin;
        task.a_base = a_base;
        task.corr_base = corr_base;
        task.da_base = da_base;
        task.toks[..toks.len()].copy_from_slice(toks);
        task.moe_off = *off;
        task.moe_chunks = *chunks;
        task.out = out;
        task.out_stride = out_stride;
        task.chunk = GEMM_CHUNK;
        task.total = chunks[8] as usize;
        if let Some((e, slot)) = publish(&task) {
            launch(e, slot, kern);
            return;
        }
    }
    for e in 0..8usize {
        let s = off[e] as usize;
        let en = off[e + 1] as usize;
        if s == en {
            continue;
        }
        (kern.gemm)(
            q.add(e * q_stride),
            wsc.add(e * wsc_stride),
            0,
            nout,
            nin,
            a_base,
            corr_base,
            da_base,
            &toks[s..en],
            out,
            out_stride,
        );
    }
}
