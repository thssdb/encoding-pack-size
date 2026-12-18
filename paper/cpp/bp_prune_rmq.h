#ifndef ENCODING_OPTIMAL_BP_PRUNE_RMQ_H
#define ENCODING_OPTIMAL_BP_PRUNE_RMQ_H

#include <algorithm>
#include <cstdint>
#include <memory>
#include <utility>
#include <vector>

namespace storage {
namespace optimal {

// Defaults retain the legacy format. Extended streams use 1024 and 88.
template <typename Width>
inline int bp_prune_rmq(const std::vector<Width>& widths, int n,
                        int max_pack_size = 32, int z = 80) {
    const int limit = std::min(n, max_pack_size);
    if (limit <= 0) return 1;
    std::vector<int> prefix(limit + 1), forward(limit + 1);
    std::vector<int64_t> sums(limit + 1);
    int64_t total = 0;
    int global_width = 0, last_max = -1, max_gap = 0;
    int low_width = widths[0], second_width = -1;
    bool two_widths = true;
    std::vector<std::pair<int, int>> runs;
    const int run_limit = std::max(1, n / limit);
    bool use_runs = true;
    std::vector<bool> certified(limit + 1);
    for (int i = 0; i < n; ++i) {
        const int w = widths[i];
        total += w;
        low_width = std::min(low_width, w);
        if (two_widths && w != widths[0]) {
            if (second_width == -1) second_width = w;
            else if (w != second_width) two_widths = false;
        }
        if (use_runs && (i == 0 || w != widths[i - 1])) {
            if (static_cast<int>(runs.size()) == run_limit) {
                use_runs = false;
                runs.clear();
            } else {
                runs.emplace_back(i, w);
            }
        }
        if (w > global_width) {
            global_width = w;
            last_max = i;
            max_gap = i;
        } else if (w == global_width) {
            max_gap = std::max(max_gap, i - last_max - 1);
            last_max = i;
        }
    }
    max_gap = std::max(max_gap, n - last_max - 1);
    if (total == static_cast<int64_t>(n) * global_width) {
        const int packs = (n - 1) / limit + 1;
        return (n - 1) / packs + 1;
    }
    std::vector<int> suffix(limit + 1);
    for (int s = 1; s <= limit; ++s) {
        prefix[s] = std::max(prefix[s - 1], static_cast<int>(widths[s - 1]));
        sums[s] = sums[s - 1] + widths[s - 1];
        suffix[s] = std::max(suffix[s - 1], static_cast<int>(widths[n - s]));
        for (int factor = 2; factor * factor <= s; ++factor) {
            if (s % factor == 0) { forward[s] = s / factor; break; }
        }
    }
    // Two distinct widths admit exact costs from long low-width intervals.
    // Shorter intervals cannot contain a full feasible pack and need no entry.
    std::vector<std::pair<int, int>> low_gaps;
    int minimum_feasible = 1;
    int64_t seed_cost = -1;
    if (two_widths) {
        seed_cost = ((static_cast<int64_t>(n) + limit - 1) / limit) * z;
        for (int l = 0; l < n; l += limit) {
            int maximum = 0, end = std::min(n, l + limit);
            for (int i = l; i < end; ++i) maximum = std::max(maximum, static_cast<int>(widths[i]));
            seed_cost += static_cast<int64_t>(end - l) * maximum;
        }
        const int64_t max_packs = (seed_cost - total) / z;
        minimum_feasible = static_cast<int>((n - 1) / max_packs + 1);
        int start = 0;
        for (int i = 0; i < n; ++i) {
            if (widths[i] == global_width) {
                if (i - start >= minimum_feasible) low_gaps.emplace_back(start, i);
                start = i + 1;
            }
        }
        if (n - start >= minimum_feasible) low_gaps.emplace_back(start, n);
    }
    // Only levels queried by legal packs are materialized.
    int levels = 32 - __builtin_clz(static_cast<unsigned>(limit));
    std::vector<std::unique_ptr<uint8_t[]>> table;
    auto build_table = [&]() {
        if (!table.empty()) return;
        table.resize(levels);
        table[0].reset(new uint8_t[n]);
        std::copy(widths.begin(), widths.begin() + n, table[0].get());
        for (int k = 1; k < levels; ++k) {
            int length = 1 << k, half = length >> 1;
            // Every entry is written below, so avoid an extra zero-fill pass.
            table[k].reset(new uint8_t[n - length + 1]);
            for (int l = 0; l + length <= n; ++l)
                table[k][l] = std::max(table[k - 1][l], table[k - 1][l + half]);
        }
    };
    auto cost = [&](int s) {
        if (s == limit && seed_cost >= 0) return seed_cost;
        int64_t value = ((static_cast<int64_t>(n) + s - 1) / s) * z;
        const int tail = n % s, full_end = n - tail;
        // Every full pack contains a global maximum if it exceeds every gap.
        if (s > max_gap) {
            return value + static_cast<int64_t>(full_end) * global_width +
                   static_cast<int64_t>(tail) * suffix[tail];
        }
        // Avoid summaries with more intervals than full packs. The lazy RMQ
        // has a setup cost, so moderately sparse summaries still use gaps.
        if (two_widths && s >= minimum_feasible &&
            low_gaps.size() <= static_cast<size_t>(full_end / s)) {
            int64_t low_packs = 0;
            for (const auto& gap : low_gaps)
                low_packs += std::max(0, gap.second / s - (gap.first + s - 1) / s);
            return value + static_cast<int64_t>(full_end) * global_width -
                   low_packs * s * (global_width - low_width) +
                   static_cast<int64_t>(tail) * suffix[tail];
        }
        if (use_runs) {
            // Runs summarize the cost only. The stream still has one global s.
            int used = 0, maximum = 0;
            for (size_t r = 0; r < runs.size(); ++r) {
                int length = (r + 1 < runs.size() ? runs[r + 1].first : n) - runs[r].first;
                const int w = runs[r].second;
                if (used) {
                    int take = std::min(s - used, length);
                    maximum = std::max(maximum, w);
                    used += take;
                    length -= take;
                    if (used == s) {
                        value += static_cast<int64_t>(s) * maximum;
                        used = maximum = 0;
                    }
                }
                const int full = length / s;
                value += static_cast<int64_t>(full) * s * w;
                length -= full * s;
                if (length) { used = length; maximum = w; }
            }
            return value + static_cast<int64_t>(used) * maximum;
        }
        build_table();
        const int k = 31 - __builtin_clz(static_cast<unsigned>(s));
        const uint8_t* left = table[k].get();
        const uint8_t* right = left + s - (1 << k);
        int64_t maxima_sum = 0;
        for (int l = 0; l < full_end; l += s)
            maxima_sum += std::max(left[l], right[l]);
        return value + maxima_sum * s + static_cast<int64_t>(tail) * suffix[tail];
    };
    auto lower = [&](int s) { return static_cast<int64_t>(s) * prefix[s] + total - sums[s] + z; };
    auto lower_prime = [&](int s) { return total + ((static_cast<int64_t>(n) + s - 1) / s) * z; };
    int best = limit;
    int64_t best_cost = cost(best);
    auto evaluate = [&](int s) {
        int64_t c = cost(s);
        // Keep the existing selector's smallest-optimum tie convention.
        if (c < best_cost || (c == best_cost && s < best)) { best = s; best_cost = c; }
        certified[s] = c - (((static_cast<int64_t>(n) + s - 1) / s) - 1) * z > best_cost;
    };
    // Intersect the lower-bound crossover with the codec's legal candidate range.
    // No crossing inside this range means one bound dominates throughout.
    int split = 0;
    while (split < limit && lower(split + 1) <= lower_prime(split + 1)) ++split;
    for (int s = split; s >= 1; --s) {
        if (best_cost < lower_prime(s)) break;
        evaluate(s);
    }
    for (int s = split + 1; s <= limit; ++s) {
        if (best_cost < lower(s)) break;
        if (forward[s] && certified[forward[s]]) { certified[s] = true; continue; }
        evaluate(s);
    }
    return best;
}

}  // namespace optimal
}  // namespace storage
#endif
