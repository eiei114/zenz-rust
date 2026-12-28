// zenz エンジン (.so) の検証とベンチ。ABI は include/zenz3.h。
//   zenz-check check model.gguf golden.tsv lib.so...    (4 プロセスに分割)
//   zenz-check bench model.gguf ITERS lib.so...        (ライブラリを交互に実行)
//   zenz-check fuzz  model.gguf SEED ref.so lib.so...     (乱数入力で ref と全出力を比較。約 12 秒)
//   zenz-check load  model.gguf ITERS lib.so...        (bench と同じ。空回りプロセス 8 個で CPU を埋めて測る)
#include <algorithm>
#include <atomic>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <dlfcn.h>
#include <fstream>
#include <memory>
#include <random>
#include <sstream>
#include <string>
#include <fcntl.h>
#include <sys/file.h>
#include <csignal>
#include <sys/mman.h>
#include <sys/prctl.h>
#include <sys/wait.h>
#include <unistd.h>
#include <vector>

#include "../include/zenz3.h"

using Clock = std::chrono::steady_clock;
using Ids = std::vector<uint32_t>;
static double ms(Clock::time_point a, Clock::time_point b) {
    return std::chrono::duration<double, std::milli>(b - a).count();
}

template <class T> struct Buf {
    T *p = nullptr;
    size_t n = 0;
    void alloc(size_t count) {
        std::free(p);
        n = count;
        const size_t bytes = std::max<size_t>(64, (count * sizeof(T) + 63) / 64 * 64);
        p = static_cast<T *>(std::aligned_alloc(64, bytes));
        std::memset(p, 0, bytes);
    }
    ~Buf() { std::free(p); }
};

struct Engine {
    std::string path;
    void *h = nullptr;
    const std::vector<uint8_t> *g = nullptr;
    Buf<int8_t> q;
    Buf<float> f, scratch;
    Buf<uint32_t> v;
    double initMs = 0;
    decltype(&zenz3_sizes) sizes = nullptr;
    decltype(&zenz3_init) init = nullptr;
    decltype(&zenz3_tokenize) tok = nullptr;
    decltype(&zenz3_generate) generate3 = nullptr;
    decltype(&zenz3_detokenize) detok = nullptr;

    template <class F> void sym(F &fn, const char *name) { fn = reinterpret_cast<F>(dlsym(h, name)); }

    bool open(const std::string &p, const std::vector<uint8_t> &gguf) {
        path = p;
        g = &gguf;
        h = dlopen(p.c_str(), RTLD_NOW | RTLD_LOCAL);
        if (!h) return std::fprintf(stderr, "dlopen: %s\n", dlerror()), false;
        sym(sizes, "zenz3_sizes");
        sym(init, "zenz3_init");
        sym(tok, "zenz3_tokenize");
        sym(generate3, "zenz3_generate");
        sym(detok, "zenz3_detokenize");
        if (!sizes || !init || !tok || !generate3 || !detok)
            return std::fprintf(stderr, "%s: zenz3 symbols missing\n", p.c_str()), false;
        const auto a = Clock::now();
        uint64_t s[4] = {};
        if (sizes(gguf.data(), gguf.size(), s, 4) != 1) return std::fprintf(stderr, "sizes failed\n"), false;
        q.alloc(s[0]);
        f.alloc(s[1]);
        v.alloc(s[2]);
        scratch.alloc(s[3]);
        if (init(gguf.data(), gguf.size(), q.p, q.n, f.p, f.n, v.p, v.n) != 1)
            return std::fprintf(stderr, "init failed\n"), false;
        initMs = ms(a, Clock::now());
        return true;
    }
    int32_t gen(size_t scratchLen, const Ids &p, uint32_t maxNew, uint32_t *out, size_t cap) const {
        return generate3(g->data(), g->size(), q.p, q.n, f.p, f.n, scratch.p, scratchLen, p.data(), p.size(), maxNew, out, cap);
    }
    double memMb() const { return (q.n + 4.0 * (f.n + v.n + scratch.n)) / 1048576.0; }

    bool tokenize(const std::string &s, Ids &out) {
        out.assign(512, 0);
        const auto *p = reinterpret_cast<const uint8_t *>(s.data());
        const int32_t n = tok(g->data(), g->size(), v.p, v.n, p, s.size(), out.data(), out.size()) - 1;
        out.resize(std::max(n, 0));
        return n >= 0;
    }
    bool generate(const Ids &prompt, uint32_t maxNew, Ids &out) {
        out.assign(256, 0);
        const int32_t n = gen(scratch.n, prompt, maxNew, out.data(), out.size()) - 1;
        out.resize(std::max(n, 0));
        return n >= 0;
    }
    bool text(const Ids &ids, std::string &out) {
        uint8_t b[4096];
        const int32_t n = detok(g->data(), g->size(), v.p, v.n, ids.data(), ids.size(), b, sizeof b) - 1;
        out.assign(reinterpret_cast<char *>(b), std::max(n, 0));
        return n >= 0;
    }
};

constexpr int kShards = 4;
struct Row {
    std::string reading, text;
    Ids prompt, gen;
};
static Ids parseIds(const std::string &s) {
    Ids v;
    std::stringstream ss(s);
    for (std::string x; std::getline(ss, x, ',');)
        if (!x.empty()) v.push_back(static_cast<uint32_t>(std::stoul(x)));
    return v;
}
static std::string wrap(const std::string &r) { return "\xEE\xB8\x80" + r + "\xEE\xB8\x81"; }
static std::vector<Row> readGolden(const char *path) {
    std::vector<Row> rows;
    std::ifstream in(path);
    for (std::string line; std::getline(in, line);) {
        std::vector<std::string> c;
        size_t a = 0;
        for (size_t b; (b = line.find('\t', a)) != std::string::npos; a = b + 1) c.push_back(line.substr(a, b - a));
        c.push_back(line.substr(a));
        c.resize(4);
        rows.push_back({c[0], c[3], parseIds(c[1]), parseIds(c[2])});
    }
    return rows;
}

static int edgeCases(Engine &e) {
    int bad = 0;
    const auto expect = [&](bool ok, const char *what) {
        if (!ok) ++bad, std::printf("  EDGE FAIL: %s\n", what);
    };
    const auto &g = *e.g;
    uint64_t s[4];
    expect(e.sizes(g.data(), 100, s, 4) < 0, "truncated gguf (100B) -> negative");
    expect(e.sizes(g.data(), 0, s, 4) < 0, "empty gguf -> negative");
    std::vector<uint8_t> junk(4096, 0x5a);
    expect(e.sizes(junk.data(), junk.size(), s, 4) < 0, "bad magic -> negative");
    expect(e.init(g.data(), g.size(), e.q.p, 0, e.f.p, 0, e.v.p, 0) < 0, "init with short buffers -> negative");
    Ids o(256);
    const Ids p300(300, 5), bad1 = {172, 120, 202, 999999}, p5(5, 5);
    const auto gen = [&](const Ids &p, uint32_t mx, size_t cap, size_t sc) {
        return e.gen(sc, p, mx, o.data(), cap);
    };
    expect(gen(p300, 32, 256, e.scratch.n) < 0, "prompt > 256 tokens -> negative");
    expect(gen(bad1, 32, 256, e.scratch.n) < 0, "token id >= vocab -> negative");
    expect(gen({}, 32, 256, e.scratch.n) < 0, "empty prompt -> negative");
    expect(gen(p5, 32, 256, 0) < 0, "short scratch -> negative");
    expect(gen(p5, 0, 256, e.scratch.n) == 1, "max_new=0 -> 1 (zero tokens)");
    const Ids p255(255, 5), p256(256, 5);
    expect(gen(p255, 32, 256, e.scratch.n) <= 2, "prompt 255 + generated must stay <= 256");
    expect(gen(p256, 32, 256, e.scratch.n) == 1, "prompt 256 -> 1 (zero tokens)");
    uint8_t t[4];
    const Ids three = {738, 797, 246};
    expect(e.detok(g.data(), g.size(), e.v.p, e.v.n, three.data(), 3, t, 4) < 0, "detokenize small out -> negative");
    expect(e.detok(g.data(), g.size(), e.v.p, e.v.n, bad1.data(), 4, t, 4) < 0, "detokenize bad id -> negative");
    expect(e.tok(g.data(), g.size(), e.v.p, e.v.n, nullptr, 0, o.data(), 256) == 1, "tokenize empty -> 1");
    const std::string pr = wrap("キョウトデハタラク");
    expect(e.tok(g.data(), g.size(), e.v.p, e.v.n, reinterpret_cast<const uint8_t *>(pr.data()), pr.size(), o.data(), 2) < 0,
           "tokenize small out -> negative");
    return bad;
}

int main(int argc, char **argv) {
    if (argc < 5) return std::fprintf(stderr, "usage: see header comment\n"), 2;
    const std::string mode = argv[1];
    // 並行実行で計測が乱れないよう、自分自身をロックファイルとして直列化する。
    // ビルドも `flock tests/zenz-check <cmd>` で同じロックに載せられる。
    flock(open("/proc/self/exe", O_RDONLY | O_CLOEXEC), LOCK_EX);
    // 検証対象が落ちても、デスクトップにクラッシュ通知を出さない (子プロセスにも引き継がれる)。
    prctl(PR_SET_DUMPABLE, 0);
    std::ifstream in(argv[2], std::ios::binary);
    const std::vector<uint8_t> gguf((std::istreambuf_iterator<char>(in)), {});
    if (gguf.empty()) return std::fprintf(stderr, "cannot read model\n"), 1;

    if (mode == "check") {
        const auto rows = readGolden(argv[3]);
        int failed = 0;
        for (int i = 4; i < argc; ++i) {
            Engine e;
            if (!e.open(argv[i], gguf)) return 1;
            // [tokOk, genOk, textOk, 完了した子の数]
            auto *cnt = static_cast<std::atomic<int> *>(mmap(nullptr, 4 * sizeof(std::atomic<int>), PROT_READ | PROT_WRITE,
                                                             MAP_SHARED | MAP_ANONYMOUS, -1, 0));
            const auto a = Clock::now();
            std::fflush(stdout);
            for (int w = 0; w < kShards; ++w) {
                if (fork() != 0) continue;
                int shown = 0;
                for (size_t r = w; r < rows.size(); r += kShards) {
                    const Row &row = rows[r];
                    Ids p, g;
                    std::string t;
                    const bool ok = e.tokenize(wrap(row.reading), p) && p == row.prompt;
                    e.generate(row.prompt, 128, g);
                    e.text(g, t);
                    for (char &c : t) if (c == '\t' || c == '\n') c = ' ';
                    cnt[0] += ok;
                    cnt[1] += g == row.gen;
                    cnt[2] += t == row.text;
                    if ((!ok || g != row.gen) && shown++ < 3)
                        std::printf("  diff %s%s: got=%s want=%s\n", ok ? "" : "[TOKENIZE] ", row.reading.c_str(),
                                    t.c_str(), row.text.c_str());
                }
                ++cnt[3];
                std::fflush(stdout);
                _exit(0);
            }
            while (wait(nullptr) > 0) {}
            const int tokOk = cnt[0], genOk = cnt[1], textOk = cnt[2];
            if (cnt[3] != kShards) {
                ++failed;
                std::printf("%s CRASH: %d/%d workers finished\n", argv[i], cnt[3].load(), kShards);
                continue; // 続けると境界テストで自分も落ちる
            }
            const double total = ms(a, Clock::now());
            const int bad = edgeCases(e);
            failed += bad;
            std::printf("%s  tokenize %d/%zu  gen %d/%zu  text %d/%zu  edge_fail %d  corpus %.0fms\n", argv[i],
                        tokOk, rows.size(), genOk, rows.size(), textOk, rows.size(), bad, total);
        }
        return failed ? 1 : 0;
    }
    if (mode == "fuzz") {
        std::vector<std::unique_ptr<Engine>> es;
        for (int i = 4; i < argc; ++i) {
            es.push_back(std::make_unique<Engine>());
            if (!es.back()->open(argv[i], gguf)) return 1;
        }
        std::mt19937 rng(std::atoi(argv[3]));
        const auto below = [&](uint32_t n) { return static_cast<uint32_t>(rng() % n); };
        const auto stop = Clock::now() + std::chrono::seconds(12);
        int cases = 0, diffs = 0;
        for (; Clock::now() < stop; ++cases) {
            // 奇数回: 壊れた UTF-8 を含むバイト列、偶数回: 任意の Unicode 文字列
            std::string text;
            for (uint32_t n = below(cases % 8 == 0 ? 200 : 24); n > 0; --n) {
                const uint32_t kind = below(8);
                if (cases % 2 && kind == 0) { text += static_cast<char>(below(256)); continue; }
                uint32_t cp = kind < 5 ? 0x30a1 + below(90) : kind == 5 ? 1 + below(127) : kind == 6 ? 0x4e00 + below(20000)
                                                                                               : 0x1f300 + below(500);
                if (cp < 0x80) text += static_cast<char>(cp);
                else if (cp < 0x10000) text += {char(0xe0 | cp >> 12), char(0x80 | (cp >> 6 & 63)), char(0x80 | (cp & 63))};
                else text += {char(0xf0 | cp >> 18), char(0x80 | (cp >> 12 & 63)), char(0x80 | (cp >> 6 & 63)), char(0x80 | (cp & 63))};
            }
            Ids random(1 + below(cases % 8 == 0 ? 256 : 32));
            for (auto &id : random) id = below(6000);
            const uint32_t maxNew = below(40);
            Ids refTok, refGen, refGen2;
            std::string refText;
            for (size_t k = 0; k < es.size(); ++k) {
                Ids tok, gen, gen2;
                std::string out;
                const bool tokOk = es[k]->tokenize(text, tok);
                if (tokOk && !tok.empty() && tok.size() <= 256) es[k]->generate(tok, maxNew, gen);
                es[k]->generate(random, maxNew, gen2);
                es[k]->text(random, out);
                if (k == 0) refTok = tok, refGen = gen, refGen2 = gen2, refText = out;
                else if (tok != refTok || out != refText || gen != refGen || gen2 != refGen2) {
                    if (diffs++ < 5)
                        std::printf("  diff #%d %s:%s%s%s%s (tokens %zu -> %zu/%zu, ids %zu -> %zu/%zu, max_new %u)\n", cases, argv[4 + k],
                                    tok != refTok ? " tokenize" : "", out != refText ? " detokenize" : "",
                                    gen != refGen ? " generate(text)" : "", gen2 != refGen2 ? " generate(ids)" : "",
                                    refTok.size(), refGen.size(), gen.size(), random.size(), refGen2.size(), gen2.size(),
                                    maxNew);
                }
            }
        }
        std::printf("fuzz seed %s: %d cases, %d diffs\n", argv[3], cases, diffs);
        return diffs ? 1 : 0;
    }
    const int iters = std::atoi(argv[3]);
    const std::vector<std::string> inputs = {"キョウトデハタラク", "ニホンゴノヘンカン", "アシタハハレ",
                                             "キョウハイイテンキデス", "ワタシハゲンジツトシテ"};
    std::vector<std::unique_ptr<Engine>> es;
    for (int i = 4; i < argc; ++i) {
        es.push_back(std::make_unique<Engine>());
        if (!es.back()->open(argv[i], gguf)) return 1;
    }
    std::vector<pid_t> spinners;
    for (int i = 0; mode == "load" && i < 8; ++i) {
        const pid_t pid = fork();
        if (pid == 0) {
            prctl(PR_SET_PDEATHSIG, SIGKILL); // 親が落ちても残さない
            for (volatile unsigned x = 0;;) x = x + 1;
        }
        spinners.push_back(pid);
    }
    std::vector<std::vector<double>> samples(es.size());
    for (int it = 0; it < iters; ++it)
        for (const auto &s : inputs)
            for (size_t k = 0; k < es.size(); ++k) {
                Ids p, g;
                std::string t;
                const auto a = Clock::now();
                es[k]->tokenize(wrap(s), p);
                es[k]->generate(p, 32, g);
                es[k]->text(g, t);
                samples[k].push_back(ms(a, Clock::now()));
            }
    for (const pid_t pid : spinners) kill(pid, SIGKILL);
    for (size_t k = 0; k < es.size(); ++k) {
        auto &v = samples[k];
        std::sort(v.begin(), v.end());
        double sum = 0;
        for (double x : v) sum += x;
        std::printf("%-60s avg=%.3fms p50=%.3fms p95=%.3fms min=%.3fms init=%.1fms mem=%.1fMB\n",
                    es[k]->path.c_str(), sum / v.size(), v[v.size() / 2], v[v.size() * 95 / 100], v[0], es[k]->initMs,
                    es[k]->memMb());
    }
    return 0;
}
