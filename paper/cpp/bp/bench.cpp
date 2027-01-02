#include "codec.hpp"
#include <chrono>
#include <iostream>
#include <random>
using namespace pack;
using Tick = int64_t;
Tick now() {
    using namespace std::chrono;
    return duration_cast<nanoseconds>(steady_clock::now().time_since_epoch()).count();
}
// Materialize the allocation and stored output even when only its size enters the checksum.
inline void escape(const void *ptr) { asm volatile("" ::"g"(ptr) : "memory"); }
constexpr Method variants[] = {All, Prune, Table, Rmq, PowerAll, Pow,
                               RmqNo45, RmqNo23, RmqNo1, PowNo1, PowNo23};
constexpr Method counted[] = {Rmq, RmqNo45, RmqNo23, RmqNo1};
using Queries = std::array<std::array<U, 4>, std::size(counted)>;

// Independent of the timer. Check actual calls against the surviving pack counts.
void audit(Work &w, Choice full, Choice power, Queries &totals) {
    Profile p;
    for (size_t i = 0; i < std::size(counted); ++i) {
        p.clear(w.n);
        Method m = counted[i];
        require(w.select<true>(m, &p) == full && w.select(m) == full, "ablation changed BP choice");
        int packs = 0;
        for (int s = 1; s < w.n; ++s) {
            int reason = p.reason[s];
            require(reason <= 5, "incomplete attribution");
            if (reason == 0) packs += w.count(s);
            if (m == RmqNo1) require(reason != 1, "integer multiples disabled");
            if (m == RmqNo23) require(reason != 2 && reason != 3, "bounds disabled");
            if (m == RmqNo45) require(reason < 4 && !p.probe && !p.direct, "two-pack rules disabled");
        }
        require(p.probe <= 1 && p.direct <= 1 && p.full + p.tail + 2*p.direct == packs, "RMQ counts");
        totals[i][0] += p.full;
        totals[i][1] += p.tail;
        totals[i][2] += p.probe;
        totals[i][3] += p.direct;
    }
    for (Method m : {Pow, PowNo1, PowNo23}) {
        p.clear(w.n);
        require(w.select<true>(m, &p) == power && w.select(m) == power, "power-of-two optimum");
        int covered = 0;
        for (int mask : p.masks) {
            require(!(covered & mask), "overlapping attribution");
            covered |= mask;
        }
        require(covered == 2 * int(std::bit_floor(unsigned(w.n))) - 1, "power-of-two coverage");
        if (m == PowNo1) require(!p.masks[1], "integer multiples disabled");
        if (m == PowNo23) require(!p.masks[2] && !p.masks[3], "bounds disabled");
    }
}

struct Sample {
    Work w;
    std::vector<int64_t> raw;
    std::vector<U> shifted;
    std::vector<Stream> streams[4];
    int cap, points;

    void prepare(const char *path, size_t start, int n, int capacity, bool ablation) {
        Queries totals{};
        require(std::find(std::begin(caps), std::end(caps), capacity) != std::end(caps), "capacity");
        require(BP_FIXED_SIZE <= capacity, "fixed pack size exceeds page capacity");
        require(n > 0 && n <= (1 << 22) && start % capacity == 0, "input range");
        cap = capacity;
        points = n;
        raw.resize(n);
        shifted.resize(n);
        std::ifstream input(path, std::ios::binary);
        input.seekg(start * 8);
        require(bool(input.read(reinterpret_cast<char *>(raw.data()), n * 8)), "short input");

        Profile profile;
        U counts[4][6]{}, bytes[4]{};
        int hist[limit+1]{}, ties = 0;
        for (int off = 0; off < n; off += cap) {
            int len = min(cap, n-off);
            auto ptr = raw.data() + off;
            w.transform(ptr, len);
            std::copy_n(w.x, len, shifted.data()+off);
            w.widths(w.x, len);
            profile.clear(len);
            auto r = w.select<true>(Rmq, &profile);
            auto p = w.select<true>(Pow, &profile);
            int hits;
            auto a = w.enumerate<true>(&hits);
            require(r.cost == a.cost && p == w.select(PowerAll), "exhaustive minimum");
            require(w.select(Rmq) == r && w.select(Pow) == p, "timed/profile mismatch");
            if (cap == 1024)
                require(w.select(Prune) == r && w.select(Table) == a, "search ablation");
            if (ablation) audit(w, r, p, totals);
            ++hist[r.s];
            ties += hits > 1;
            for (int j = 1; j <= len; ++j) {
                auto reason = profile.reason[j];
                require(reason <= 5, "unclassified candidate");
                ++counts[Rmq][reason];
            }
            for (int j = 0; j < 4; ++j)
                counts[Pow][j] += std::popcount(unsigned(profile.masks[j]));
            for (int i = 0; i < 4; ++i) {
                auto v = bp_encode(w, ptr, len, cap, Method(i));
                int count;
                auto decoded = bp_decode(w, v, cap, count);
                require(count == len && std::equal(decoded.get(), decoded.get()+len, ptr), "round trip");
                bytes[i] += v.size;
                streams[i].push_back(std::move(v));
            }
        }
        require(bytes[All] == bytes[Rmq] && bytes[Pow] >= bytes[Rmq], "page sizes");
        std::cout << ties << '\n';
        for (int i = 0; i < 4; ++i) {
            std::cout << bytes[i];
            for (auto count : counts[i]) std::cout << ' ' << count;
            std::cout << '\n';
        }
        for (int s = 1; s <= cap; ++s)
            if (hist[s]) std::cout << s << ' ' << hist[s] << '\n';
        if (ablation) {
            for (auto &group : totals) {
                std::cout << "queries";
                for (auto count : group) std::cout << ' ' << count;
                std::cout << '\n';
            }
        }
        std::cout << "ready" << std::endl;
    }
    Tick timed(char phase, int m, int batches) {
        require(cap && m >= 0 && m < (phase == 'S' ? int(std::size(variants)) : 4) && batches > 0, "invalid timing mode");
        U hash = 7;
        Tick start = now();
        for (int rep = 0; rep < batches; rep++) {
            if (phase == 'D') {
                for (auto &v : streams[m]) {
                    int count;
                    auto x = bp_decode(w, v, cap, count);
                    escape(x.get());
                    hash = 31 * hash + U(x[count - 1]);
                }
            } else if (phase == 'E') {
                for (int o = 0; o < points; o += cap) {
                    auto v = bp_encode(w, raw.data() + o, min(cap, points - o), cap, Method(m));
                    escape(v.data());
                    hash = 31 * hash + v.size;
                }
            } else {
                require(phase == 'S' && cap == 1024, "search only for 1024");
                for (int o = 0; o < points; o += cap) {
                    w.widths(shifted.data() + o, min(cap, points - o));
                    Choice x = w.select(variants[m]);
                    hash = hash * 31 + x.cost * 1025 + x.s;
                }
            }
        }
        escape(&hash);
        return now() - start;
    }
};
void tests() {
    std::mt19937_64 rng(12252026);
    Work w;
    Profile p;
    auto test = [&](const std::vector<int64_t> &a) {
        int n = a.size(), cap = max({128, BP_FIXED_SIZE, int(std::bit_ceil(unsigned(n)))});
        w.transform(a.data(), n);
        w.widths(w.x, n);
        auto exact = w.select(All), power = w.select(PowerAll);
        p.clear(n);
        auto r = w.select<true>(Rmq, &p);
        auto g = w.select<true>(Pow, &p);
        require(exact.cost == r.cost && power == g && w.select(Table) == exact &&
                    w.select(Prune) == r,
                "reference on synthetic");
        Queries totals{};
        audit(w, r, power, totals);
        require(*std::max_element(p.reason + 1, p.reason + n + 1) <= 5, "incomplete profile");
        for (Method m : {Fixed, All, Pow, Rmq}) {
            auto st = bp_encode(w, a.data(), n, cap, m);
            int count;
            auto decoded = bp_decode(w, st, cap, count);
            require(count == n && std::equal(a.begin(), a.end(), decoded.get()), "synthetic round trip");
        }
    };
    test({0, 1});
    require(w.select(Rmq).s == 2 && w.select(All).s == 1, "tie order");
    test({32, 1, 0, 32, 1, 4, 2, 1});
    test({INT64_MIN, -1, INT64_MIN + 2});
    test({-7, INT64_MAX - 7});
    for (int n = 1; n <= 1024; n++)
        test(std::vector<int64_t>(n, -933));
    for (int mask = 0; mask < 4096; mask++) {
        std::vector<int64_t> a(12);
        for (int j = 0; j < 12; j++)
            a[j] = (mask >> j & 1) ? 32768 : 0;
        test(a);
    }
    for (int i = 0; i < 1800; i++) {
        int n = 1 + rng() % 1024;
        std::vector<int64_t> a(n);
        int bits = rng() % 64;
        for (auto &item : a)
            item = int64_t(rng() & ((U(1) << bits) - 1)) - 101;
        test(a);
    }
    for (int cap : caps)
        for (int n : {cap - 1, cap}) {
            std::vector<int64_t> a(n);
            for (auto &v : a)
                v = (rng() % 5 == 0 ? 32000 : 0);
            a.back() = 1 << 25;
            test(a);
        }
    std::cout << "PASS: exhaustive costs, ties, round trips, zero runs, tails and all capacities\n";
}

int main(int argc, char **argv) {
    try {
        if (argc == 2 && std::string(argv[1]) == "--print-forward") {
            for (auto parent : make_forward()) std::cout << parent << '\n';
            return 0;
        }
        const bool ablation = argc == 7 && std::string(argv[6]) == "--ablation";
        require(argc == 2 || argc == 6 || ablation,
                "bp --print-forward | FORWARD [FILE OFFSET COUNT CAPACITY [--ablation]]");
        load_forward(argv[1]);
        if (argc == 2) {
            tests();
            return 0;
        }
        Sample sample;
        sample.prepare(argv[2], std::stoull(argv[3]), std::stoi(argv[4]), std::stoi(argv[5]), ablation);
        char phase;
        int index, batches;
        Tick warmup;
        while (std::cin >> phase >> index >> batches >> warmup) {
            require(phase == 'E' || phase == 'D' || phase == 'S', "phase");
            if (!batches) {
                int passes = 0;
                Tick total = 0;
                while (total < warmup || passes < 3) {
                    total += sample.timed(phase, index, 1);
                    ++passes;
                }
                batches = 1;
            }
            std::cout << sample.timed(phase, index, batches) << std::endl;
        }
    } catch (const std::exception &e) {
        std::cerr << e.what() << std::endl;
        return 1;
    }
}
