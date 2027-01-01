#pragma once
#include <cstdint>
#include <cstring>
#include "common/allocator/byte_stream.h"

namespace storage {

// V3 keeps the V2 packer and header fields. Concatenate the significant
// MSB-first bits of both, including any header starting inside a byte.
class PageBitWriter {
    // Worst case: a separate 88-bit header and 64-bit value per residual.
    uint8_t data_[1024 * 19 + 1];
    unsigned pos_ = 0;

    void append(const uint8_t* src, unsigned bits) {
        if (!bits) return;
        const unsigned n = (bits + 7) / 8, shift = pos_ % 8;
        uint8_t* dst = data_ + pos_ / 8;
        if (!shift) {
            std::memcpy(dst, src, n);
        } else {
            dst[0] |= src[0] >> shift;
            for (unsigned i = 1; i < n; ++i)
                dst[i] = (src[i-1] << (8-shift)) | (src[i] >> shift);
            dst[n] = src[n-1] << (8-shift);
        }
        pos_ += bits;
        if (pos_ % 8) data_[pos_ / 8] &= 0xffu << (8 - pos_ % 8);
    }

 public:
    void pack(int n, int width, uint64_t base, const uint8_t* payload) {
        uint8_t head[11];
        head[0] = n >> 8;
        head[1] = n;
        head[2] = width;
        for (int i = 0; i < 8; ++i) head[3+i] = base >> (56 - 8*i);
        append(head, 88);
        append(payload, n * width);
    }

    int flush(common::ByteStream& out) const {
        return out.write_buf(data_, (pos_ + 7) / 8);
    }
};

class PageBitReader {
    unsigned used_ = 0;
    uint8_t last_ = 0;
    uint8_t scratch_[8192 + 2];

 public:
    void reset() { used_ = 0; }
    bool padding_ok() const {
        return !used_ || !(last_ & ((1u << (8 - used_)) - 1));
    }
    int take(common::ByteStream& in, uint8_t* dst, unsigned bits) {
        if (!bits) return common::E_OK;
        const unsigned n = (bits + 7) / 8;
        const unsigned total = (used_ + bits + 7) / 8;
        const unsigned keep = used_ != 0;
        uint8_t* raw = keep ? scratch_ : dst;
        if (keep) raw[0] = last_;
        if (total > keep) {
            uint32_t got = 0;
            int ret = in.read_buf(raw + keep, total - keep, got);
            if (ret != common::E_OK) return ret;
            if (got != total - keep) return common::E_PARTIAL_READ;
        }
        last_ = raw[total - 1];
        if (keep) {
            raw[total] = 0;
            for (unsigned i = 0; i < n; ++i)
                dst[i] = (raw[i] << used_) | (raw[i+1] >> (8-used_));
        }
        used_ = (used_ + bits) % 8;
        if (bits % 8) dst[n-1] &= 0xffu << (8 - bits % 8);
        return common::E_OK;
    }
};
}  // namespace storage
