#pragma once
#include "search.hpp"
#ifndef BP_FIXED_SIZE
#define BP_FIXED_SIZE 8
#endif
namespace pack {
static_assert(BP_FIXED_SIZE >= 2 && BP_FIXED_SIZE <= 512 && std::has_single_bit(unsigned(BP_FIXED_SIZE)));
static_assert(std::endian::native == std::endian::little);
template <class T> inline void store(B *p, T x) { std::memcpy(p, &x, sizeof x); }
template <class T> inline T read(const B *p) {
    T x;
    std::memcpy(&x, p, sizeof x);
    return x;
}
struct Stream {
    int size;
    std::unique_ptr<B[]> bytes;
    // The extra 8 scratch bytes belong to the allocation, never to the serialized stream.
    explicit Stream(int len) : size(len), bytes(new B[len + 8]) {
        bytes[0] = 0;
        store<U>(bytes.get() + len, 0);
    }
    const B *data() const { return bytes.get(); }
};
using Decoded = std::unique_ptr<int64_t[]>;

// MSB first as in BitWriterV2. Buffer complete 64-bit words in a register.
struct Writer {
    B *out;
    U pending = 0;
    int used = 0;
    void put(U v, int bits) {
        if (!bits)
            return;
        int free = 64 - used;
        if (bits < free) {
            pending |= v << (free - bits);
            used += bits;
        } else {
            int tail = bits - free;
            store<U>(out, __builtin_bswap64(pending | (v >> tail)));
            out += 8;
            pending = tail ? v << (64 - tail) : 0;
            used = tail;
        }
    }
    void finish() {
        if (used)
            store<U>(out, __builtin_bswap64(pending));
    }
};
struct Reader {
    const B *src;
    int pos = 0;
    inline U small(int b) {
        U v = __builtin_bswap64(read<U>(src + (pos >> 3))) << (pos & 7);
        pos += b;
        return v >> (64 - b);
    }
    U get(int b) {
        if (!b)
            return 0;
        if (b <= 56)
            return small(b);
        U hi = small(32);
        return (hi << (b - 32)) | small(b - 32);
    }
};
inline Stream bp_encode(Work &w, const int64_t *raw, int n, int cap, Method method) {
    U base = w.transform(raw, n);
    w.widths(w.x, n);
    const int s = method == Fixed ? BP_FIXED_SIZE : w.select(method).s;
    int count = 0, field = std::countr_zero(unsigned(cap));
    int bits = 71 + field * 2;
    for (int i = 0; i < n; i += s) {
        int len = min(s, n - i), q = Work::scan(w.y + i, len);
        w.descriptors[count++] = q;
        bits += w.z + len * q;
    }
    Stream out((bits + 7) / 8);
    Writer bw{out.bytes.get()};
    bw.put(n - 1, field);
    bw.put(s - 1, field);
    bw.put(0, 1);
    bw.put(base, 64);
    bw.put(w.z, 6);
    for (int j = 0; j < count; j++)
        bw.put(w.descriptors[j], w.z);
    for (int l = 0, j = 0; l < n; l += s, ++j) {
        int q = w.descriptors[j];
        if (q)
            for (int i = l; i < min(n, l + s); i++)
                bw.put(w.x[i], q);
    }
    bw.finish();
    return out;
}
inline Decoded bp_decode(Work &w, const Stream &data, int cap, int &count) {
    int field = std::countr_zero(unsigned(cap));
    require(data.size * 8 >= 71 + 2 * field, "short BP header");
    Reader br{data.data()};
    int n = int(br.small(field)) + 1, s = int(br.small(field)) + 1;
    require(!br.small(1), "unexpected transform");
    U base = br.get(64);
    int z = br.small(6);
    int groups = (n + s - 1) / s;
    require(z <= 6 && br.pos + groups * z <= data.size * 8, "invalid descriptors");
    for (int j = 0; j < groups; j++)
        w.descriptors[j] = br.get(z);
    Decoded out(new int64_t[n]);
    count = n;
    for (int l = 0, j = 0; l < n; l += s, j++) {
        int q = w.descriptors[j], end = min(n, l + s);
        require(br.pos + q * (end - l) <= data.size * 8, "short BP payload");
        if (!q) {
            std::fill(out.get() + l, out.get() + end, int64_t(base));
            continue;
        }
        if (q <= 56) {
            for (int i = l; i < end; i++)
                out[i] = int64_t(br.small(q) + base);
        } else
            for (int i = l; i < end; i++)
                out[i] = int64_t(br.get(q) + base);
    }
    require((br.pos + 7) / 8 == data.size, "trailing bytes");
    return out;
}
} // namespace pack
