// Corrupt-model test: truncations and header/tensor-info mutations must return a
// negative value from zenz3_sizes/zenz3_init without crashing or reading out of bounds.
// Run under: prlimit --core=1 tests/corrupt-test model.gguf lib.so
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <dlfcn.h>
#include <fstream>
#include <string>
#include <vector>
#include <algorithm>

static std::vector<uint8_t> g;
static int fails = 0, cases = 0;
static const char *g_path = "";

static uint32_t rd32(size_t p) { uint32_t x; std::memcpy(&x, g.data() + p, 4); return x; }
static uint64_t rd64(size_t p) { uint64_t x; std::memcpy(&x, g.data() + p, 8); return x; }

static size_t skip_value(size_t p, uint32_t t) {
    switch (t) {
    case 0: case 1: case 7: return p + 1;
    case 2: case 3: return p + 2;
    case 4: case 5: case 6: return p + 4;
    case 10: case 11: case 12: return p + 8;
    case 8: { uint64_t n = rd64(p); return p + 8 + n; }
    case 9: {
        uint32_t et = rd32(p); uint64_t cnt; std::memcpy(&cnt, g.data() + p + 4, 8);
        size_t q = p + 12;
        for (uint64_t i = 0; i < cnt; ++i) q = skip_value(q, et);
        return q;
    }
    default: return p;
    }
}

struct Kv { size_t key_len_off, key_off; uint64_t key_len; uint32_t type; size_t val_off; size_t next; std::string key; };
struct Ten {
    size_t name_len_off, name_off; uint64_t name_len; std::string name;
    size_t nd_off; uint32_t nd; size_t dims_off, typ_off, off_off;
    uint32_t typ; uint64_t off; std::vector<uint64_t> dims;
};

static bool is_known(const std::string &n) {
    static const char *skip[] = {".attn_k.", ".attn_q.", ".attn_v.", ".ffn_gate.", ".ffn_up.", ".ffn_gate_exps.", ".ffn_up_exps."};
    for (const char *s : skip) if (n.find(s) != std::string::npos) return false;
    return true;
}

int main(int argc, char **argv) {
    if (argc < 3) return std::fprintf(stderr, "usage: corrupt_test model.gguf lib.so\n"), 2;
    g_path = argv[1];
    {
        std::ifstream in(g_path, std::ios::binary);
        g.assign((std::istreambuf_iterator<char>(in)), {});
    }
    void *h = dlopen(argv[2], RTLD_NOW | RTLD_LOCAL);
    if (!h) return std::fprintf(stderr, "dlopen: %s\n", dlerror()), 1;
    auto sizes = reinterpret_cast<int32_t (*)(const uint8_t *, size_t, uint64_t *, size_t)>(dlsym(h, "zenz3_sizes"));
    auto init = reinterpret_cast<int32_t (*)(const uint8_t *, size_t, int8_t *, size_t, float *, size_t, uint32_t *, size_t)>(dlsym(h, "zenz3_init"));
    auto gen = reinterpret_cast<int32_t (*)(const uint8_t *, size_t, const int8_t *, size_t, const float *, size_t, float *, size_t, const uint32_t *, size_t, uint32_t, uint32_t *, size_t)>(dlsym(h, "zenz3_generate"));
    if (!sizes || !init || !gen) return std::fprintf(stderr, "missing symbols\n"), 1;

    uint64_t sz[4] = {};
    if (sizes(g.data(), g.size(), sz, 4) != 1) return std::fprintf(stderr, "valid sizes failed\n"), 1;
    std::vector<int8_t> q(sz[0]);
    std::vector<float> f(sz[1]), scratch(sz[3]);
    std::vector<uint32_t> v(sz[2]);
    if (init(g.data(), g.size(), q.data(), q.size(), f.data(), f.size(), v.data(), v.size()) != 1)
        return std::fprintf(stderr, "valid init failed\n"), 1;

    // generate must reject an invalid gguf pointer length even after a valid init
    {
        uint32_t prompt[3] = {5, 5, 5}, out[8] = {};
        if (gen(g.data(), g.size(), q.data(), q.size(), f.data(), f.size(), scratch.data(), scratch.size(), prompt, 3, 4, out, 8) <= 0)
            std::fprintf(stderr, "valid generate failed\n"), ++fails;
        for (size_t len : {(size_t)0, (size_t)1, (size_t)100, g.size() / 2}) {
            ++cases;
            if (gen(g.data(), len, q.data(), q.size(), f.data(), f.size(), scratch.data(), scratch.size(), prompt, 3, 4, out, 8) >= 0)
                std::printf("FAIL generate len=%zu returned >= 0\n", len), ++fails;
        }
    }

    // Parse metadata and tensor infos to find mutation points.
    std::vector<Kv> kvs;
    std::vector<Ten> tensors;
    size_t nt = rd64(8), nkv = rd64(16), p = 24;
    for (size_t i = 0; i < nkv; ++i) {
        Kv kv;
        kv.key_len_off = p; kv.key_len = rd64(p); kv.key_off = p + 8;
        kv.key.assign((const char *)g.data() + kv.key_off, kv.key_len);
        p = kv.key_off + kv.key_len;
        kv.type = rd32(p); p += 4;
        kv.val_off = p;
        if (kv.type == 9) {
            uint32_t et = rd32(p);
            uint64_t cnt; std::memcpy(&cnt, g.data() + p + 4, 8);
            size_t qq = p + 12;
            for (uint64_t j = 0; j < cnt; ++j) qq = skip_value(qq, et);
            kv.next = qq;
        } else {
            kv.next = skip_value(p, kv.type);
        }
        p = kv.next;
        kvs.push_back(kv);
    }
    size_t tensors_pos = p;
    for (size_t i = 0; i < nt; ++i) {
        Ten t;
        t.name_len_off = p; t.name_len = rd64(p); t.name_off = p + 8;
        t.name.assign((const char *)g.data() + t.name_off, t.name_len);
        p = t.name_off + t.name_len;
        t.nd_off = p; t.nd = rd32(p); p += 4;
        t.dims_off = p;
        for (uint32_t j = 0; j < t.nd; ++j) t.dims.push_back(rd64(p + 8 * j));
        p += 8 * t.nd;
        t.typ_off = p; t.typ = rd32(p); p += 4;
        t.off_off = p; t.off = rd64(p); p += 8;
        tensors.push_back(t);
    }
    size_t data_start = (p + 31) / 32 * 32;

    auto check_bad = [&](const char *what) {
        ++cases;
        uint64_t s[4] = {};
        int32_t rs = sizes(g.data(), g.size(), s, 4);
        int32_t ri = init(g.data(), g.size(), q.data(), q.size(), f.data(), f.size(), v.data(), v.size());
        if (rs >= 0 || ri >= 0) {
            if (fails++ < 20) std::printf("FAIL %s: sizes=%d init=%d\n", what, rs, ri);
        }
    };
    auto with_bytes = [&](size_t off, const void *data, size_t n, const char *what) {
        std::vector<uint8_t> old(g.begin() + off, g.begin() + off + n);
        std::memcpy(g.data() + off, data, n);
        check_bad(what);
        std::memcpy(g.data() + off, old.data(), n);
    };
    auto set_u32 = [&](size_t off, uint32_t val, const char *what) { with_bytes(off, &val, 4, what); };
    auto set_u64 = [&](size_t off, uint64_t val, const char *what) { with_bytes(off, &val, 8, what); };
    char buf[128];

    // Truncations: every point in the header area and a dense grid over the file.
    std::vector<size_t> cuts;
    for (size_t i = 0; i < 512; ++i) cuts.push_back(i);
    for (size_t i = 512; i < data_start + 256; i += 17) cuts.push_back(i);
    for (size_t i = 1; i < 400; ++i) cuts.push_back(g.size() * i / 400);
    cuts.push_back(g.size() - 1);
    cuts.push_back(g.size() - 32);
    cuts.push_back(data_start - 1);
    cuts.push_back(data_start);
    std::sort(cuts.begin(), cuts.end());
    cuts.erase(std::unique(cuts.begin(), cuts.end()), cuts.end());
    for (size_t len : cuts) {
        if (len >= g.size()) continue;
        ++cases;
        uint64_t s[4] = {};
        int32_t rs = sizes(g.data(), len, s, 4);
        int32_t ri = init(g.data(), len, q.data(), q.size(), f.data(), f.size(), v.data(), v.size());
        if (rs >= 0 || ri >= 0) {
            if (fails++ < 20) std::printf("FAIL trunc len=%zu: sizes=%d init=%d\n", len, rs, ri);
        }
    }

    // Absurd GGUF counts.
    for (uint64_t val : {(uint64_t)0, (uint64_t)1, (uint64_t)nt + 1, (uint64_t)1 << 40, ~(uint64_t)0})
        set_u64(8, val, "tensor count");
    for (uint64_t val : {(uint64_t)0, (uint64_t)1, (uint64_t)nkv + 1, (uint64_t)1 << 40, ~(uint64_t)0})
        set_u64(16, val, "kv count");

    // Metadata mutations: key length, unknown value type, string/array counts.
    for (size_t i = 0; i < kvs.size(); ++i) {
        const Kv &kv = kvs[i];
        snprintf(buf, sizeof buf, "kv[%zu] key len", i);
        set_u64(kv.key_len_off, ~(uint64_t)0, buf);
        size_t type_off = kv.key_off + kv.key_len;
        uint32_t bad_type = 999;
        with_bytes(type_off, &bad_type, 4, "kv type");
        if (kv.type == 8) {
            snprintf(buf, sizeof buf, "kv[%zu] string len", i);
            set_u64(kv.val_off, ~(uint64_t)0, buf);
        }
        if (kv.type == 9) {
            snprintf(buf, sizeof buf, "kv[%zu] array count", i);
            uint64_t huge = ~(uint64_t)0;
            with_bytes(kv.val_off + 4, &huge, 8, buf);
            uint32_t bad_et = 99;
            with_bytes(kv.val_off, &bad_et, 4, "kv array elem type");
        }
    }

    // Tensor-info mutations on the tensors the engine reads.
    for (size_t i = 0; i < tensors.size(); ++i) {
        const Ten &t = tensors[i];
        if (!is_known(t.name)) continue;
        snprintf(buf, sizeof buf, "tensor[%zu] %s", i, t.name.c_str());
        set_u64(t.name_len_off, ~(uint64_t)0, buf);
        set_u32(t.nd_off, 0, buf);
        set_u32(t.nd_off, 5, buf);
        set_u32(t.nd_off, 100, buf);
        if (t.nd > 0) set_u64(t.dims_off, ~(uint64_t)0, buf);
        if (t.nd > 0) set_u64(t.dims_off, t.dims[0] + 1, buf);
        set_u32(t.typ_off, 99, buf);
        set_u32(t.typ_off, t.typ == 8 ? 0 : 8, buf);
        set_u64(t.off_off, ~(uint64_t)0, buf);
        set_u64(t.off_off, (uint64_t)g.size(), buf);
        if (t.nd == 2 && t.typ != 0 && t.dims[0] != t.dims[1]) {
            uint64_t sw[2] = {t.dims[1], t.dims[0]};
            with_bytes(t.dims_off, sw, 16, "tensor swapped dims");
        }
        // duplicate tensor name: rename to another known tensor of the same length
        for (size_t j = 0; j < tensors.size(); ++j) {
            if (j == i || !is_known(tensors[j].name)) continue;
            if (tensors[j].name.size() == t.name.size()) {
                with_bytes(t.name_off, tensors[j].name.data(), t.name.size(), "duplicate tensor name");
                break;
            }
        }
    }
    std::printf("corrupt_test: %d cases, %d failures\n", cases, fails);
    dlclose(h);
    return fails ? 1 : 0;
}
