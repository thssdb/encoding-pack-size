#pragma once
#include <algorithm>
#include <array>
#include <bit>
#include <cstdint>
#include <cstring>
#include <fstream>
#include <memory>
#include <stdexcept>
#include <string>
#include <vector>

namespace pack {
using U = uint64_t;
using B = uint8_t;
using std::max;
using std::min;
constexpr int limit = 8192;
constexpr int caps[] = {128, 256, 512, 1024, 2048, 4096, 8192};
inline void require(bool value, const char *reason) {
    if (!value)
        throw std::runtime_error(reason);
}
inline int width(U x) { return std::bit_width(x); }
enum Method { Fixed, All, Pow, Rmq, Prune, Table, PowerAll };
struct Choice {
    int s, cost;
    bool operator==(const Choice &) const = default;
};
// Section 3.1.2. The first prime to reach a composite is its smallest
// prime factor. The quotient is therefore its largest proper divisor.
using Forward = std::array<uint16_t, limit + 1>;
inline Forward make_forward() {
    Forward table{};
    for (int p = 2; p <= limit / 2; ++p) {
        if (table[p]) continue;
        for (int s = 2 * p; s <= limit; s += p)
            if (!table[s]) table[s] = s / p;
    }
    table[2] = 1; // Set this after sieving. Other primes have no predecessor.
    return table;
}

inline Forward forward{};
inline void load_forward(const std::string &file = "forward.txt") {
    std::ifstream in(file);
    const auto expected = make_forward();
    for (int s = 0; s <= limit; ++s) {
        int parent;
        require(bool(in >> parent) && parent == expected[s], "predecessor table mismatch");
        forward[s] = parent;
    }
    require((in >> std::ws).eof(), "extra predecessor table entries");
}
// Codes are in paper order. A candidate that was actually evaluated overrides any mark.
struct Profile {
    B reason[limit + 1];
    int masks[4]; // Pow2: evaluated, propositions 1, 2 and 3
    void clear(int n) {
        std::fill_n(reason, n + 1, B(255));
        reason[n] = 0;
        std::fill_n(masks, 4, 0);
    }
    void mark(int a, int b, int code) {
        for (int s = a; s <= b; s++)
            if (reason[s] == 255)
                reason[s] = code;
    }
    void power(int first, int last, int code) {
        for (int k = first; k <= last; k *= 2)
            if (!(masks[0] & k))
                masks[code] |= k;
    }
};
struct Work {
    alignas(64) U x[limit];
    alignas(64) B y[limit];
    B prefix[limit + 1], inc[limit + 1], descriptors[limit];
    int sum[limit + 1], n, z;
    // Level zero aliases y. A single reusable allocation, rebuilt for each RMQ query page.
    alignas(64) B table[13][limit];
    U transform(const int64_t *raw, int len) {
        n = len;
        int64_t m = *std::min_element(raw, raw + n);
        for (int i = 0; i < n; i++)
            x[i] = U(raw[i]) - U(m);
        return U(m);
    }
    void widths(const U *a, int len) {
        n = len;
        int hi = 0;
        for (int i = 0; i < n; i++) {
            int v = width(a[i]);
            y[i] = v;
            hi = max(hi, v);
        }
        require(hi <= 63, "offset outside the supported 63-bit range");
        z = width(hi);
    }
    void build() {
        const B *prev = y;
        for (int k = 0, h = 1; 2 * h <= n; k++, h *= 2) {
            B *row = table[k];
            for (int i = 0; i <= n - 2 * h; i++)
                row[i] = max(prev[i], prev[i + h]);
            prev = row;
        }
    }
    void bounds() {
        sum[0] = 0;
        prefix[0] = 0;
        for (int i = 0; i < n; i++) {
            sum[i + 1] = sum[i] + y[i];
            prefix[i + 1] = max(prefix[i], y[i]);
        }
    }
    int count(int s) const { return (n + s - 1) / s; }
    int lower(int s) const { return s * prefix[s] + sum[n] - sum[s] + z; }
    int lower2(int s) const { return sum[n] + count(s) * z; }
    static inline int scan(const B *a, int len) {
        B hi = 0;
        for (int i = 0; i < len; i++)
            hi = max(hi, a[i]);
        return hi;
    }
    template <bool rmq> int cost(int s) const {
        int c = count(s) * z;
        if constexpr (rmq) {
            int k = std::bit_width(unsigned(s)) - 1;
            const B *row = k ? table[k - 1] : y;
            int off = s - (1 << k), l = 0;
            for (; l + s <= n; l += s)
                c += s * max(row[l], row[l + off]);
            if (l < n) {
                int r = n - l, j = std::bit_width(unsigned(r)) - 1;
                const B *v = j ? table[j - 1] : y;
                c += r * max(v[l], v[n - (1 << j)]);
            }
        } else {
            int l = 0;
            for (; l + s <= n; l += s)
                c += s * scan(y + l, s);
            if (l < n)
                c += (n - l) * scan(y + l, n - l);
        }
        return c;
    }
    template <bool rmq, bool powers = false> Choice enumerate(int *ties = nullptr) const {
        Choice a{0, INT32_MAX};
        int hits = 0;
        for (int s = 1; s <= n; s = powers ? s * 2 : s + 1) {
            int c = cost<rmq>(s);
            if (c < a.cost) {
                a = {s, c};
                hits = 1;
            } else
                hits += c == a.cost;
        }
        if (ties)
            *ties = hits;
        return a;
    }
    template <bool record> Choice powers(Profile *p) {
        // Only a logarithmic number of prefix endpoints can be queried.
        // Sum the full page once and extend [0,s) only for visited powers.
        int total = 0, head = 0, prev = 0;
        B highest = 0;
        for (int i = 0; i < n; ++i)
            total += y[i];
        int top = std::bit_floor(unsigned(n));
        Choice best{top, cost<false>(top)};
        const int seed = best.cost;
        if constexpr (record)
            p->masks[0] = top;
        for (int s = 1; s <= top; s *= 2) {
            int add = 0;
            B peak = 0;
            for (int i = prev; i < s; ++i) {
                add += y[i];
                peak = max(peak, y[i]);
            }
            head += add;
            highest = max(highest, peak);
            prev = s;
            if (s * highest + total - head + z > best.cost) {
                if constexpr (record)
                    p->power(s, top, 2);
                break;
            }
            const int packs = count(s);
            if (total + packs * z > best.cost) {
                if constexpr (record)
                    p->power(s, s, 3);
                continue;
            }
            if constexpr (record)
                p->masks[0] |= s;
            // Singleton packs cost exactly the second bound, including a short page.
            const int c = s == top ? seed : s == 1 ? total + n * z : cost<false>(s);
            if (c < best.cost || (c == best.cost && s < best.s))
                best = {s, c};
            if (c - (packs - 1) * z > best.cost) {
                if constexpr (record)
                    p->power(2 * s, top, 1);
                break;
            }
        }
        return best;
    }
    // Algorithm 2. The suffix maximum excludes the last element.
    template <bool rmq, bool record> Choice prune(Profile *p) {
        bounds();
        if constexpr (rmq)
            build();
        Choice best{n, n * prefix[n] + z};
        int cross = 0, stop = n, skip = n;
        bool eta = false, theta = false;
        for (int s = 1; s < n; s++) {
            if (lower(s) <= lower2(s) && lower(s + 1) >= lower2(s + 1)) {
                cross = s;
                break;
            }
        }
        B mid = 0, last = y[n - 1];
        for (int s = n - 1; s >= (n + 1) / 2; --s) {
            if (mid <= last && last <= prefix[s]) {
                eta = true;
                stop = s;
            }
            if (mid <= prefix[s] && prefix[s] <= last) {
                theta = true;
                if (s < n - 1 && prefix[s] < last)
                    skip = s;
            }
            mid = max(mid, y[s - 1]);
        }
        std::fill_n(inc, n + 1, 0);
        int cached = -1;
        auto evaluate = [&](int s) {
            if constexpr (record)
                p->reason[s] = 0;
            int c = s == n - 1 && cached >= 0 ? cached : cost<rmq>(s);
            if (c < best.cost)
                best = {s, c};
            return c;
        };
        if (!cross) {
            for (int s = 1; s <= n; s++)
                evaluate(s);
            return best;
        }
        if (skip < n - 1) {
            cached = cost<rmq>(n - 1);
            if constexpr (record)
                p->reason[n - 1] = 0;
        }
        auto omit = [&](int s) {
            if (skip <= s && s < n - 1) {
                if constexpr (record)
                    p->mark(s, s, 5);
                return true;
            }
            return false;
        };
        auto certify = [&](int s) {
            int c = evaluate(s);
            inc[s] = (c - (count(s) - 1) * z > best.cost);
        };
        for (int s = cross; s >= 1; s--) {
            if (best.cost < lower2(s)) {
                if constexpr (record)
                    p->mark(1, s, 3);
                break;
            }
            if (!omit(s))
                certify(s);
        }
        for (int s = cross + 1; s <= stop; s++) {
            if (best.cost < lower(s)) {
                if constexpr (record)
                    p->mark(s, n, 2);
                return best;
            }
            if (omit(s))
                continue;
            if (inc[forward[s]]) {
                inc[s] = 1;
                if constexpr (record)
                    p->mark(s, s, 1);
                continue;
            }
            certify(s);
        }
        if (eta) {
            if constexpr (record)
                p->mark(stop + 1, n - 1, 4);
            evaluate(stop);
        }
        if (theta)
            evaluate(n - 1);
        return best;
    }
    template <bool profile = false> Choice select(Method m, Profile *p = nullptr) {
        switch (m) {
        case Fixed:
            return {8, cost<false>(8)};
        case All:
            return enumerate<false>();
        case PowerAll:
            return enumerate<false, true>();
        case Table:
            build();
            return enumerate<true>();
        case Prune:
            return prune<false, profile>(p);
        case Rmq:
            return prune<true, profile>(p);
        case Pow:
            return powers<profile>(p);
        default:
            throw std::logic_error("not a BP selector");
        }
    }
};
} // namespace pack
