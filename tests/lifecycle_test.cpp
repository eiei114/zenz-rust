// Lifecycle test: dlopen/dlclose cycles (worker threads must end) and fork()
// after the pool exists in the parent (child must still generate).
#include <cstdint>
#include <cstdio>
#include <dirent.h>
#include <cstdlib>
#include <cstring>
#include <dlfcn.h>
#include <fstream>
#include <string>
#include <sys/resource.h>
#include <sys/wait.h>
#include <time.h>
#include <unistd.h>
#include <vector>

struct Api {
    void *h = nullptr;
    int32_t (*sizes)(const uint8_t *, size_t, uint64_t *, size_t) = nullptr;
    int32_t (*init)(const uint8_t *, size_t, int8_t *, size_t, float *, size_t, uint32_t *, size_t) = nullptr;
    int32_t (*tok)(const uint8_t *, size_t, const uint32_t *, size_t, const uint8_t *, size_t, uint32_t *, size_t) = nullptr;
    int32_t (*gen)(const uint8_t *, size_t, const int8_t *, size_t, const float *, size_t, float *, size_t,
                   const uint32_t *, size_t, uint32_t, uint32_t *, size_t) = nullptr;
    int32_t (*detok)(const uint8_t *, size_t, const uint32_t *, size_t, const uint32_t *, size_t, uint8_t *, size_t) = nullptr;
    std::vector<int8_t> q;
    std::vector<float> f, scratch;
    std::vector<uint32_t> v;
};

static int task_count() {
    DIR *d = opendir("/proc/self/task");
    if (!d) return -1;
    int n = 0;
    while (readdir(d)) ++n;
    closedir(d);
    return n - 2; // skip . and ..
}

// pthread_join returns slightly before the kernel removes the task from /proc,
// so wait up to 1 s for the count to drop. A leaked worker never disappears.
static int settled_task_count(int expected) {
    int n = task_count();
    for (int i = 0; i < 1000 && n != expected; ++i) {
        usleep(1000);
        n = task_count();
    }
    return n;
}

static bool open_engine(const char *path, const std::vector<uint8_t> &gguf, Api &a) {
    a.h = dlopen(path, RTLD_NOW | RTLD_LOCAL);
    if (!a.h) return std::fprintf(stderr, "dlopen: %s\n", dlerror()), false;
    a.sizes = reinterpret_cast<decltype(a.sizes)>(dlsym(a.h, "zenz3_sizes"));
    a.init = reinterpret_cast<decltype(a.init)>(dlsym(a.h, "zenz3_init"));
    a.tok = reinterpret_cast<decltype(a.tok)>(dlsym(a.h, "zenz3_tokenize"));
    a.gen = reinterpret_cast<decltype(a.gen)>(dlsym(a.h, "zenz3_generate"));
    a.detok = reinterpret_cast<decltype(a.detok)>(dlsym(a.h, "zenz3_detokenize"));
    if (!a.sizes || !a.init || !a.tok || !a.gen || !a.detok) return false;
    uint64_t s[4] = {};
    if (a.sizes(gguf.data(), gguf.size(), s, 4) != 1) return false;
    a.q.resize(s[0]);
    a.f.resize(s[1]);
    a.v.resize(s[2]);
    a.scratch.resize(s[3]);
    return a.init(gguf.data(), gguf.size(), a.q.data(), a.q.size(), a.f.data(), a.f.size(), a.v.data(), a.v.size()) == 1;
}

static std::string run(Api &a, const std::vector<uint8_t> &gguf, const char *reading) {
    std::string prompt = std::string("\xEE\xB8\x80") + reading + "\xEE\xB8\x81";
    std::vector<uint32_t> toks(512);
    const int32_t n = a.tok(gguf.data(), gguf.size(), a.v.data(), a.v.size(),
                            reinterpret_cast<const uint8_t *>(prompt.data()), prompt.size(), toks.data(), toks.size());
    if (n <= 0) return "<tokenize failed>";
    toks.resize(n - 1);
    std::vector<uint32_t> out(256);
    const int32_t g = a.gen(gguf.data(), gguf.size(), a.q.data(), a.q.size(), a.f.data(), a.f.size(),
                            a.scratch.data(), a.scratch.size(), toks.data(), toks.size(), 32, out.data(), out.size());
    if (g <= 0) return "<generate failed>";
    out.resize(g - 1);
    std::vector<uint8_t> text(4096);
    const int32_t t = a.detok(gguf.data(), gguf.size(), a.v.data(), a.v.size(), out.data(), out.size(), text.data(), text.size());
    if (t <= 0) return "<detokenize failed>";
    return std::string(reinterpret_cast<char *>(text.data()), t - 1);
}

int main(int argc, char **argv) {
    if (argc < 3) return std::fprintf(stderr, "usage: lifecycle_test model.gguf lib.so\n"), 2;
    std::ifstream in(argv[1], std::ios::binary);
    const std::vector<uint8_t> gguf((std::istreambuf_iterator<char>(in)), {});
    const int base_tasks = task_count();
    std::string ref;
    for (int round = 0; round < 3; ++round) {
        Api a;
        if (!open_engine(argv[2], gguf, a)) return 1;
        const std::string text = run(a, gguf, "キョウトデハタラク");
        const int during = task_count();
        if (round == 0) ref = text;
        if (text != ref) return std::fprintf(stderr, "round %d text differs\n", round), 1;
        if (dlclose(a.h) != 0) return std::fprintf(stderr, "dlclose: %s\n", dlerror()), 1;
        const int after = settled_task_count(base_tasks);
        std::printf("round %d: text=%s tasks during=%d after=%d (base=%d)\n", round, text.c_str(), during, after, base_tasks);
        if (after != base_tasks) return std::fprintf(stderr, "worker threads leaked\n"), 1;
    }
    // fork after the parent has a live pool: child must fall back to single thread.
    Api a;
    if (!open_engine(argv[2], gguf, a)) return 1;
    const std::string parent_text = run(a, gguf, "アシタハハレ");
    struct rusage r0, r1;
    getrusage(RUSAGE_SELF, &r0);
    struct timespec ts = {0, 500 * 1000 * 1000};
    nanosleep(&ts, nullptr);
    getrusage(RUSAGE_SELF, &r1);
    const double cpu_ms = (r1.ru_utime.tv_sec - r0.ru_utime.tv_sec) * 1e3 +
                          (r1.ru_utime.tv_usec - r0.ru_utime.tv_usec) / 1e3 +
                          (r1.ru_stime.tv_sec - r0.ru_stime.tv_sec) * 1e3 +
                          (r1.ru_stime.tv_usec - r0.ru_stime.tv_usec) / 1e3;
    std::printf("idle 500ms cpu=%.2fms\n", cpu_ms);
    if (cpu_ms > 20.0) return std::fprintf(stderr, "workers not sleeping\n"), 1;
    const pid_t pid = fork();
    if (pid == 0) {
        const std::string child_text = run(a, gguf, "アシタハハレ");
        _exit(child_text == parent_text ? 0 : 3);
    }
    int st = 0;
    waitpid(pid, &st, 0);
    std::printf("fork child status=%d (0 = same tokens)\n", WIFEXITED(st) ? WEXITSTATUS(st) : -1);
    if (!WIFEXITED(st) || WEXITSTATUS(st) != 0) return 1;
    dlclose(a.h);
    if (settled_task_count(base_tasks) != base_tasks) return std::fprintf(stderr, "threads leaked at end\n"), 1;
    std::printf("OK\n");
    return 0;
}
