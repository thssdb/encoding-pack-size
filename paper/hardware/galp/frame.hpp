#pragma once
#include <cstdint>
#include <cstring>
#include <stdexcept>
#include <type_traits>

// Serialize the official ExtendedColumn arrays. The caller knows the row count.
#ifdef HARDWARE_TAIL
extern unsigned batch_pages;
#endif
namespace galp_frame {
#ifdef HARDWARE_TAIL
static const unsigned& pages = batch_pages;
static unsigned n;
#else
constexpr unsigned n = 32768, pages = n / 1024;
#endif
constexpr size_t capacity = 1 << 21;
using Column = flsgpu::host::ALPExtendedColumn<float>;
struct Cursor {
    unsigned char* data;
    size_t bytes;
    size_t pos = 0;
    template<bool writing, class T> void array(T*& p, size_t count) {
        size_t aligned = (pos + alignof(T) - 1) & ~(alignof(T) - 1);
        if (aligned > bytes || count > (bytes-aligned) / sizeof(T)) throw std::runtime_error("invalid ALP frame");
        if constexpr (writing) {
            if (aligned != pos) std::memset(data + pos, 0, aligned - pos);
            if (count) std::memcpy(data + aligned, p, count*sizeof(T));
        } else { p = reinterpret_cast<T*>(data + aligned); }
        pos = aligned + count * sizeof(T);
    }
    template<bool writing> void column(Column& c) {
        auto& bp = c.ffor.bp;
        uint32_t sizes[2] = {uint32_t(bp.n_packed_values),uint32_t(c.n_exceptions)};
        uint32_t *counts=sizes;
        array<writing>(counts,2);
        if constexpr (!writing) { bp.n_values=n; bp.n_packed_values=counts[0]; c.n_exceptions=counts[1]; }
        array<writing>(bp.vector_offsets,pages);
        array<writing>(c.exceptions_offsets,pages);
        array<writing>(bp.bit_widths,pages);
        array<writing>(c.ffor.bases,pages);
        array<writing>(c.factor_indices,pages);
        array<writing>(c.fraction_indices,pages);
        array<writing>(c.offsets_counts,pages*32);
        array<writing>(bp.packed_array,bp.n_packed_values);
        array<writing>(c.exceptions,c.n_exceptions);
        array<writing>(c.positions,c.n_exceptions);
    }
};
inline Column read(const unsigned char *p, size_t bytes) {
    Column c{};
    Cursor cur{const_cast<unsigned char*>(p),bytes};
    cur.column<false>(c);
    if (cur.pos != bytes) throw std::runtime_error("ALP frame length mismatch");
    return c;
}
}
