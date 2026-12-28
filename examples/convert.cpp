// 最小の使用例: カタカナの読みを漢字かな交じり文に変換する。
//   g++ -O2 -std=c++20 examples/convert.cpp -o convert -ldl
//   ./convert model.gguf LIB.so キョウトデハタラク
#include "../include/zenz3.h"

#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <dlfcn.h>
#include <fcntl.h>
#include <string>
#include <sys/mman.h>
#include <sys/stat.h>

template <class T> static T *buffer(uint64_t count) { // 64 バイト境界、ゼロ初期化
    const size_t bytes = (count * sizeof(T) + 63) / 64 * 64 + 64;
    void *p = std::aligned_alloc(64, bytes);
    if (!p) std::exit(1);
    return static_cast<T *>(std::memset(p, 0, bytes));
}
template <class F> static F load(void *lib, const char *name) {
    void *p = dlsym(lib, name);
    if (!p) { std::fprintf(stderr, "%s がない\n", name); std::exit(1); }
    return reinterpret_cast<F>(p);
}

int main(int argc, char **argv) {
    if (argc < 4) return std::fprintf(stderr, "convert model.gguf LIB.so 読み(カタカナ)...\n"), 2;
    const int fd = open(argv[1], O_RDONLY | O_CLOEXEC);
    struct stat st = {};
    if (fd < 0 || fstat(fd, &st) != 0) return std::perror(argv[1]), 1;
    const size_t size = static_cast<size_t>(st.st_size);
    void *map = mmap(nullptr, size, PROT_READ, MAP_PRIVATE, fd, 0);
    if (map == MAP_FAILED) return std::perror("mmap"), 1;
    const auto *gguf = static_cast<const uint8_t *>(map);
    void *lib = dlopen(argv[2], RTLD_NOW);
    if (!lib) return std::fprintf(stderr, "%s\n", dlerror()), 1;
    const auto sizes = load<decltype(&zenz3_sizes)>(lib, "zenz3_sizes");
    const auto init = load<decltype(&zenz3_init)>(lib, "zenz3_init");
    const auto tokenize = load<decltype(&zenz3_tokenize)>(lib, "zenz3_tokenize");
    const auto generate = load<decltype(&zenz3_generate)>(lib, "zenz3_generate");
    const auto detokenize = load<decltype(&zenz3_detokenize)>(lib, "zenz3_detokenize");

    uint64_t n[4] = {};
    if (sizes(gguf, size, n, 4) != 1) return std::fprintf(stderr, "対応していないモデル\n"), 1;
    auto *q = buffer<int8_t>(n[0]);
    auto *f = buffer<float>(n[1]);
    auto *v = buffer<uint32_t>(n[2]);
    auto *scratch = buffer<float>(n[3]);
    if (init(gguf, size, q, n[0], f, n[1], v, n[2]) != 1) return std::fprintf(stderr, "初期化に失敗\n"), 1;

    for (int i = 3; i < argc; ++i) {
        // プロンプトの形式: U+EE00 + 読み + U+EE01
        const std::string prompt = std::string("\xEE\xB8\x80") + argv[i] + "\xEE\xB8\x81";
        uint32_t ids[256], out[256];
        uint8_t text[4096];
        const int32_t np = tokenize(gguf, size, v, n[2], reinterpret_cast<const uint8_t *>(prompt.data()),
                                    prompt.size(), ids, 256) - 1;
        const int32_t ng = np <= 0 ? -1 : generate(gguf, size, q, n[0], f, n[1], scratch, n[3], ids, np, 256 - np, out, 256) - 1;
        const int32_t nt = ng <= 0 ? -1 : detokenize(gguf, size, v, n[2], out, ng, text, sizeof text) - 1;
        if (nt < 0) std::printf("%s -> (変換できない)\n", argv[i]);
        else std::printf("%s -> %.*s\n", argv[i], nt, reinterpret_cast<const char *>(text));
    }
}
