#pragma once
#include <algorithm>
#include <cstdint>
#include <vector>
extern "C" int prmq_select(const uint32_t *, int, int, int);

namespace alp {
inline thread_local bool prmq_enabled = false;
inline thread_local int prmq_simd = 0;
inline constexpr uint8_t prmq_marker = 255;

// A vector contains its chosen size, then a directory of offsets and widths.
// Each group's contiguous payload starts on a 32-bit word boundary.
inline void pack_variable(const int32_t *encoded, uint32_t base,
                          std::vector<uint32_t> &out) {
    uint32_t residuals[1024];
    for (int i = 0; i < 1024; ++i) residuals[i] = uint32_t(encoded[i]) - base;
    int step = prmq_select(residuals, prmq_simd, 3, 32);
    const size_t begin = out.size();
    out.resize(begin + 1 + (1024 + step - 1) / step, 0);
    out[begin] = step;
    for (int start = 0, group = 0; start < 1024; start += step, ++group) {
        const int len = std::min(step, 1024 - start);
        const uint32_t peak = *std::max_element(residuals + start, residuals + start + len);
        const int width = peak ? 32 - __builtin_clz(peak) : 0;
        const size_t pos = out.size();
        out[begin + group + 1] = uint32_t(pos - begin) << 8 | width;
        out.resize(pos + (len * width + 31) / 32);
        if (!width) continue;
        auto *payload = out.data() + pos;
        uint64_t pending = 0;
        int bits = 0;
        for (int i = 0; i < len; ++i) {
            pending |= uint64_t(residuals[start+i]) << bits;
            bits += width;
            if (bits >= 32) {
                *payload++ = uint32_t(pending);
                pending >>= 32;
                bits -= 32;
            }
        }
        if (bits) *payload = uint32_t(pending);
    }
}

inline void decode_variable(const uint32_t *words, uint32_t base, float *dst,
                            uint8_t factor, uint8_t exponent) {
    int step = words[0];
    for (int begin = 0, k = 1; begin < 1024; begin += step, ++k) {
        int len = std::min(step, 1024 - begin), width = words[k] & 255;
        auto *payload = words + (words[k] >> 8);
        const uint32_t mask = width == 32 ? UINT32_MAX : (uint32_t(1) << width) - 1;
        uint64_t pending = 0;
        int bits = 0;
        for (int i = 0; i < len; ++i) {
            if (bits < width) { pending |= uint64_t(*payload++) << bits; bits += 32; }
            int32_t value = int32_t(base + (uint32_t(pending) & mask));
            dst[begin + i] = decoder<float>::decode_value(value, factor, exponent);
            pending >>= width;
            bits -= width;
        }
    }
}
}
