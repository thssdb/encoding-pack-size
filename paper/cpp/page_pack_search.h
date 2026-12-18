#ifndef ENCODING_OPTIMAL_PAGE_PACK_SEARCH_H
#define ENCODING_OPTIMAL_PAGE_PACK_SEARCH_H

#include <algorithm>
#include <cstdint>
#include <vector>

namespace storage {
namespace optimal {

// The input is a single page of bit widths. With per-pack byte padding,
// only the unrounded value cost is a lower bound for every aligned multiple.
inline int page_pack_search(const std::vector<uint8_t>& y, int z, bool pow2,
                            bool byte_padded, int max_size = 1024) {
    const int n = static_cast<int>(y.size());
    const int last = std::min(n, max_size);
    if (last <= 1) return 1;
    std::vector<int> sum(n + 1), prefix(n + 1);
    for (int i = 0; i < n; ++i) {
        sum[i+1] = sum[i] + y[i];
        prefix[i+1] = std::max(prefix[i], int(y[i]));
    }
    auto lower = [&](int s) { return s * prefix[s] + sum[n] - sum[s] + z; };
    auto other = [&](int s) { return sum[n] + ((n + s - 1) / s) * z; };
    std::vector<std::vector<uint8_t>> table;
    if (!pow2) {
        table.push_back(y);
        for (int len = 2; len <= last; len *= 2) {
            const auto& prev = table.back();
            std::vector<uint8_t> row(n - len + 1);
            for (int i = 0; i <= n - len; ++i)
                row[i] = std::max(prev[i], prev[i + len / 2]);
            table.push_back(std::move(row));
        }
    }
    int best = pow2 ? 1 << (31 - __builtin_clz(unsigned(last))) : last;
    int minimum = INT32_MAX;
    auto visit = [&](int s) {
        int payload = 0, cost = ((n + s - 1) / s) * z;
        for (int l = 0; l < n; l += s) {
            int r = std::min(l + s, n), q;
            if (pow2) {
                q = *std::max_element(y.begin() + l, y.begin() + r);
            } else {
                int k = 31 - __builtin_clz(unsigned(r - l));
                q = std::max(table[k][l], table[k][r - (1 << k)]);
            }
            int bits = (r - l) * q;
            payload += bits;
            cost += byte_padded ? ((bits + 7) / 8) * 8 : bits;
        }
        if (cost < minimum || (cost == minimum && s < best)) {
            best = s;
            minimum = cost;
        }
        return payload + z > minimum;
    };
    const int seed = best;
    visit(seed);
    if (pow2) {
        for (int s = 1; s < seed; s *= 2) {
            if (lower(s) > minimum) break;
            if (other(s) <= minimum && visit(s)) break;
        }
        return best;
    }

    // The two-pack endpoint rules require continuous bit packing.
    int stop = last, skip = n;
    if (!byte_padded && last == n) {
        int middle = 0;
        for (int s = n - 1; s >= (n + 1) / 2; --s) {
            if (middle <= y.back() && y.back() <= prefix[s]) stop = s;
            if (middle <= prefix[s] && prefix[s] < y.back()) skip = s;
            // At the next smaller s, the middle gains the old first pack's last value.
            middle = std::max(middle, int(y[s-1]));
        }
    }
    int split = 1;
    while (split < last && lower(split + 1) < other(split + 1)) ++split;
    std::vector<uint8_t> excluded(last + 1);
    auto check = [&](int s) {
        if (s == seed || (skip <= s && s < n - 1)) return;
        if (!excluded[s] && visit(s))
            for (int t = 2*s; t <= last; t += s) excluded[t] = 1;
    };
    for (int s = std::min(split, stop); s >= 1 && other(s) <= minimum; --s) check(s);
    for (int s = split + 1; s <= stop && lower(s) <= minimum; ++s) check(s);
    return best;
}

}  // namespace optimal
}  // namespace storage
#endif
