/*
 * Licensed to the Apache Software Foundation (ASF) under one
 * or more contributor license agreements.  See the NOTICE file
 * distributed with this work for additional information
 * regarding copyright ownership.  The ASF licenses this file
 * to you under the Apache License, Version 2.0 (the
 * License); you may not use this file except in compliance
 * with the License.  You may obtain a copy of the License at
 *
 *     http://www.apache.org/licenses/LICENSE-2.0
 *
 * Unless required by applicable law or agreed to in writing,
 * software distributed under the License is distributed on an
 * "AS IS" BASIS, WITHOUT WARRANTIES OR CONDITIONS OF ANY
 * KIND, either express or implied.  See the License for the
 * specific language governing permissions and limitations
 * under the License.
 */

#ifndef FIG18_V3_CODEC_H
#define FIG18_V3_CODEC_H

#include <array>
#include <algorithm>
#include <cstdlib>
#include <cstring>
#include <cstdint>
#include <iostream>
#include <vector>

#if defined(__ARM_NEON)
#include <arm_neon.h>
#endif

#include "common/allocator/byte_stream.h"
#include "encoding/bitpacking/int64_packer_n.h"
#include "encoding/decoder.h"
#include "encoding/encoder.h"
#include "encoding/fire.h"
#include "encoding/int64_rle_decoder.h"
#include "encoding/int64_rle_encoder.h"
#include "encoding/optimal/sprintz_optimal_pack_size.h"
#include "encoding/optimal/page_pack_search.h"
#include "page_bits.h"

namespace storage {

// Experimental V3 format: [0][3] then bit-contiguous [count:16, width:8,
// predecessor:64, residuals:count*width] packs. Pad once at page end.
// Count=0,width=0 is the singleton page.
class SprintzPageEncoder final : public Encoder {
   public:
    static constexpr bool kNeonEnabled =
#if defined(__ARM_NEON)
        true;
#else
        false;
#endif

    explicit SprintzPageEncoder(bool use_optimal_pack_size, int fixed_pack_size = 8,
                                   const std::string &predict_method = "delta",
                                   int optimal_chunk_min_size = 1024,
                                   bool enable_simd = false,
                                   int max_pack_size = 1024, bool page_byte_search = true,
                                   bool pow2_only = false)
        : use_optimal_(use_optimal_pack_size),
          page_byte_search_(page_byte_search),
          pow2_only_(pow2_only),
          max_pack_size_(std::max(1, std::min(1024, max_pack_size))),
          fixed_pack_size_(std::max(1, std::min(max_pack_size_, fixed_pack_size))),
          predict_method_(predict_method),
          optimal_chunk_min_size_(std::max(2, optimal_chunk_min_size)),
          enable_simd_(enable_simd),
          fire_pred_(3),
          packer_n_(1, enable_simd) {
        reset();
    }

    void reset() override {
        values_.clear();
        chunk_.clear();
        marker_written_ = false;
        bw_scratch_.clear();
        delta_widths_.clear();
        bw_hist_.fill(0);
        bw_hist_total_blocks_ = 0;
        collect_bw_stats_ = false;
        bw_stats_topk_ = 0;
        if (use_optimal_) {
            if (const char *env = std::getenv("TSFILE_OPT_BW_TOPK")) {
                int k = atoi(env);
                if (k > 0) {
                    collect_bw_stats_ = true;
                    bw_stats_topk_ = std::min(32, k);
                }
            }
        }
    }

    void destroy() override {}

    int encode(bool, common::ByteStream &) override { return common::E_TYPE_NOT_MATCH; }
    int encode(int32_t, common::ByteStream &) override { return common::E_TYPE_NOT_MATCH; }
    int encode(float, common::ByteStream &) override { return common::E_TYPE_NOT_MATCH; }
    int encode(double, common::ByteStream &) override { return common::E_TYPE_NOT_MATCH; }
    int encode(common::String, common::ByteStream &) override {
        return common::E_TYPE_NOT_MATCH;
    }

    int encode(int64_t value, common::ByteStream &out) override {
        // Buffer into chunk; encode on flush (whole-stream encoding for benchmarks/tests).
        chunk_.push_back(value);
        return common::E_OK;
    }

    int flush(common::ByteStream &out) override {
        if (chunk_.size() > 1024 || max_pack_size_ != 1024 ||
            predict_method_ != "delta" || !page_byte_search_) return common::E_OUT_OF_RANGE;
        if (!chunk_.empty()) {
            // Encode remaining chunk; if only 1 value, write single-value block.
            if ((int)chunk_.size() == 1) {
                write_marker_if_needed(out);
                // [0][0][preValue]
                write_pack_length(0, out);
                common::SerializationUtil::write_ui8(0, out);
                common::SerializationUtil::write_ui64((uint64_t)chunk_[0], out);
                chunk_.clear();
            } else {
                int ret = encode_chunk(out);
                if (ret != common::E_OK) return ret;
            }
        }

        // Trailing legacy path for values_ is unused here; keep for parity.
        if (!values_.empty()) {
            // Encode any pending as RLE (rare). Format: [0][size] + RLE payload
            common::SerializationUtil::write_ui8(0, out);
            common::SerializationUtil::write_int_little_endian_padded_on_bit_width(
                (int32_t)values_.size(), out, 1);
            Int64RleEncoder rle;
            for (auto v : values_) {
                rle.encode(v, out);
            }
            rle.flush(out);
            values_.clear();
        }
        if (collect_bw_stats_ && bw_hist_total_blocks_ > 0) {
            print_bw_topk();
        }
        reset();
        return common::E_OK;
    }

    int get_max_byte_size() override {
        return static_cast<int>(std::min<size_t>(INT32_MAX,
            2 + (chunk_.size() + values_.size() + 2) * 19));
    }

   private:
    static FORCE_INLINE uint64_t u64_max_upto_32_scalar(const int64_t *p, int n) {
        uint64_t m = 0;
        for (int i = 0; i < n; i++) m = std::max(m, (uint64_t)p[i]);
        return m;
    }

    static FORCE_INLINE uint64_t u64_max_upto_32_neon(const int64_t *p, int n) {
        // Best-effort SIMD for arm64; falls back to scalar.
        uint64_t m = 0;
#if defined(__ARM_NEON)
        int i = 0;
        uint64x2_t vmax2 = vdupq_n_u64(0);
        for (; i + 1 < n; i += 2) {
            // Treat residuals as unsigned magnitudes (they are non-negative after zigzag).
            uint64x2_t v = vld1q_u64(reinterpret_cast<const uint64_t *>(p + i));
            // Some toolchains don't expose vmaxq_u64; implement via compare+select.
            uint64x2_t mask = vcgtq_u64(v, vmax2);
            vmax2 = vbslq_u64(mask, v, vmax2);
        }
        uint64_t lanes[2];
        vst1q_u64(lanes, vmax2);
        m = std::max(lanes[0], lanes[1]);
        for (; i < n; i++) m = std::max(m, (uint64_t)p[i]);
#else
        for (int i = 0; i < n; i++) m = std::max(m, (uint64_t)p[i]);
#endif
        return m;
    }

    int encode_chunk(common::ByteStream &out) {
        if ((int)chunk_.size() < 2) {
            // defer to values_ for flush
            for (auto v : chunk_) values_.push_back(v);
            chunk_.clear();
            return common::E_OK;
        }
        write_marker_if_needed(out);

        const int n = (int)chunk_.size();
        const bool delta = predict_method_ == "delta";
        const int rlen = n - 1;
        int pack_size = fixed_pack_size_;
        if (delta) {
            if (use_optimal_) {
                // Selection needs widths, not a whole-column int64 residual copy.
                delta_widths_.resize(rlen);
                for (int i = 0; i < rlen; ++i) {
                    uint64_t value = static_cast<uint64_t>(zigzag(delta_at(i)));
                    delta_widths_[i] = optimal::residual_width(value);
                }
                const int overhead = max_pack_size_ > 32 ? 88 : 80;
                pack_size = page_byte_search_
                    ? optimal::page_pack_search(delta_widths_, overhead, pow2_only_, false, max_pack_size_)
                    : optimal::bp_prune_rmq(delta_widths_, rlen, max_pack_size_, overhead);
            }
        } else {
            residuals_.resize(rlen);
            fire_pred_.reset();
            for (int i = 0; i < rlen; ++i)
                residuals_[i] = zigzag(fire_predict(chunk_[i + 1], chunk_[i]));
            if (use_optimal_)
                pack_size = optimal::SprintzOptimalPackSize::find_optimal_pack_size(
                    residuals_.data(), rlen, &bw_scratch_, enable_simd_, max_pack_size_,
                    max_pack_size_ > 32 ? 88 : 80);
        }
        pack_size = std::max(1, std::min(max_pack_size_, pack_size));

        const int num_packs = (rlen + pack_size - 1) / pack_size;

        PageBitWriter page;
        packer_n_.set_width(1);

        for (int p = 0; p < num_packs; p++) {
            int start = p * pack_size;
            int end = std::min(start + pack_size, rlen);
            int actual_pack = end - start;
            // preValue is originals[start]
            int64_t block_pre = chunk_[start];

            uint64_t maxv = 0;
            const int64_t* packed_values;
            if (delta) {
                for (int i = 0; i < actual_pack; ++i) {
                    int64_t value = zigzag(delta_at(start + i));
                    residual_scratch_[i] = value;
                    maxv = std::max(maxv, static_cast<uint64_t>(value));
                }
                packed_values = residual_scratch_;
            } else if (enable_simd_) {
                maxv = u64_max_upto_32_neon(residuals_.data() + start, actual_pack);
                packed_values = residuals_.data() + start;
            } else {
                maxv = u64_max_upto_32_scalar(residuals_.data() + start, actual_pack);
                packed_values = residuals_.data() + start;
            }
            const int bit_width = optimal::residual_width(maxv);
            if (collect_bw_stats_) {
                bw_hist_[bit_width]++;
                bw_hist_total_blocks_++;
            }

            if (bit_width != 0) {
                packer_n_.set_width(bit_width);
                packer_n_.pack_n_values(packed_values, 0, actual_pack, packed_scratch_);
            }

            page.pack(actual_pack, bit_width, static_cast<uint64_t>(block_pre), packed_scratch_);
        }
        chunk_.clear();
        return page.flush(out);
    }

    void print_bw_topk() const {
        struct Pair {
            int bw;
            uint32_t cnt;
        };
        std::vector<Pair> v;
        v.reserve(65);
        for (int bw = 0; bw <= 64; bw++) {
            uint32_t c = bw_hist_[(size_t)bw];
            if (c) v.push_back(Pair{bw, c});
        }
        std::sort(v.begin(), v.end(), [](const Pair &a, const Pair &b) {
            if (a.cnt != b.cnt) return a.cnt > b.cnt;
            return a.bw < b.bw;
        });
        int k = std::min<int>(bw_stats_topk_, (int)v.size());
        std::cout << "[opt-bw-topk] blocks=" << (unsigned long long)bw_hist_total_blocks_
                  << " topk=" << k << "\n";
        for (int i = 0; i < k; i++) {
            double pct = 100.0 * (double)v[i].cnt / (double)bw_hist_total_blocks_;
            std::cout << "  bw=" << v[i].bw << " cnt=" << (unsigned long long)v[i].cnt
                      << " pct=" << pct << "\n";
        }
        std::cout.flush();
    }

    void write_marker_if_needed(common::ByteStream &out) {
        if (marker_written_) return;
        common::SerializationUtil::write_ui8(0, out);
        common::SerializationUtil::write_ui8(3, out);
        marker_written_ = true;
    }

    void write_pack_length(int length, common::ByteStream &out) const {
        if (max_pack_size_ > 32)
            common::SerializationUtil::write_ui16(static_cast<uint16_t>(length), out);
        else
            common::SerializationUtil::write_ui8(static_cast<uint8_t>(length), out);
    }

    int64_t fire_predict(int64_t value, int64_t prev) {
        int64_t pred = fire_pred_.predict(prev);
        int64_t err = value - pred;
        fire_pred_.train(prev, value, err);
        return err;
    }

    int64_t delta_at(int i) const {
        return static_cast<int64_t>(static_cast<uint64_t>(chunk_[i + 1]) -
                                    static_cast<uint64_t>(chunk_[i]));
    }

    static int64_t zigzag(int64_t pred) {
        uint64_t value = static_cast<uint64_t>(pred);
        return static_cast<int64_t>(pred <= 0 ? uint64_t(0) - 2 * value : 2 * value - 1);
    }

   private:
    bool use_optimal_;
    bool page_byte_search_;
    bool pow2_only_;
    int max_pack_size_;
    int fixed_pack_size_;
    std::string predict_method_;
    int optimal_chunk_min_size_;
    bool enable_simd_;

    LongFire fire_pred_;
    std::vector<int64_t> values_;
    std::vector<int64_t> chunk_;
    bool marker_written_;
    std::vector<int> bw_scratch_;
    std::vector<uint8_t> delta_widths_;
    std::vector<int64_t> residuals_;
    int64_t residual_scratch_[1024];
    uint8_t packed_scratch_[8192];
    bitpacking::Int64PackerN packer_n_;

    // Optional light stats (Optimal only; enabled by env TSFILE_OPT_BW_TOPK)
    bool collect_bw_stats_ = false;
    int bw_stats_topk_ = 0;
    std::array<uint32_t, 65> bw_hist_{};
    uint64_t bw_hist_total_blocks_ = 0;
};

class SprintzPageDecoder final : public Decoder {
   public:
    explicit SprintzPageDecoder(const std::string &predict_method = "delta",
                                    bool enable_simd_unpack = true)
        : predict_method_(predict_method),
          unpacker_(1, enable_simd_unpack),
          fire_pred_(3) {
        reset();
    }

    void reset() override {
        determined_ = false;
        optimal_mode_ = false;
        reader_.reset();
        current_.clear();
        idx_ = 0;
        fire_pred_.reset();
        emit_pre_value_ = true;
    }

    bool page_finished() const {
        return idx_ == current_.size() && reader_.padding_ok();
    }

    bool has_remaining(const common::ByteStream &buffer) override {
        return idx_ < current_.size() || buffer.has_remaining();
    }

    int read_boolean(bool &, common::ByteStream &) override { return common::E_TYPE_NOT_MATCH; }
    int read_int32(int32_t &, common::ByteStream &) override { return common::E_TYPE_NOT_MATCH; }
    int read_float(float &, common::ByteStream &) override { return common::E_TYPE_NOT_MATCH; }
    int read_double(double &, common::ByteStream &) override { return common::E_TYPE_NOT_MATCH; }
    int read_String(common::String &, common::PageArena &, common::ByteStream &) override {
        return common::E_TYPE_NOT_MATCH;
    }

    int read_int64(int64_t &ret_value, common::ByteStream &in) override {
        if (idx_ >= current_.size()) {
            int ret = decode_next_block(in);
            if (ret != common::E_OK) return ret;
        }
        if (idx_ >= current_.size()) return common::E_NO_MORE_DATA;
        ret_value = current_[idx_++];
        return common::E_OK;
    }

   private:
    int decode_next_block(common::ByteStream &in) {
        if (!determined_) {
            // Both fixed and selected pack sizes use the same versioned format.
            uint8_t b0 = 0, b1 = 0;
            int ret = common::SerializationUtil::read_ui8(b0, in);
            if (ret != common::E_OK) return ret;
            ret = common::SerializationUtil::read_ui8(b1, in);
            if (ret != common::E_OK) return ret;
            optimal_mode_ = (b0 == 0 && b1 == 3);
            determined_ = true;
            if (!optimal_mode_) {
                return common::E_OUT_OF_RANGE;
            }
        }

        uint8_t header[11];
        int ret = reader_.take(in, header, 88);
        if (ret != common::E_OK) return ret;
        const int pack_size = (int(header[0]) << 8) | header[1];
        const int bit_width = header[2];
        if (pack_size > 1024 || bit_width > 64 ||
            (!pack_size && (bit_width || !emit_pre_value_))) return common::E_OUT_OF_RANGE;
        uint64_t pre_u64 = 0;
        for (int i = 3; i < 11; ++i) pre_u64 = (pre_u64 << 8) | header[i];
        if (!bit_width) {
            std::fill_n(pack_residuals_, pack_size, int64_t(0));
        } else {
            ret = reader_.take(in, packed_scratch_, pack_size * bit_width);
            if (ret != common::E_OK) return ret;
            unpacker_.set_width(bit_width);
            unpacker_.unpack_n_values(packed_scratch_, 0, pack_size, pack_residuals_);
        }

        const int offset = emit_pre_value_ ? 1 : 0;
        current_.resize(static_cast<size_t>(pack_size + offset));
        if (offset) current_[0] = static_cast<int64_t>(pre_u64);
        int64_t previous = static_cast<int64_t>(pre_u64);
        if (predict_method_ == "delta") {
            for (int i = 0; i < pack_size; i++) {
                uint64_t z = (uint64_t)pack_residuals_[i];
                int64_t e = (z % 2 == 0) ? -(int64_t)(z / 2) : (int64_t)((z + 1) / 2);
                previous = static_cast<int64_t>(static_cast<uint64_t>(previous) + static_cast<uint64_t>(e));
                current_[i + offset] = previous;
            }
        } else {
            fire_pred_.reset();
            for (int i = 0; i < pack_size; i++) {
                uint64_t z = (uint64_t)pack_residuals_[i];
                int64_t e = (z % 2 == 0) ? -(int64_t)(z / 2) : (int64_t)((z + 1) / 2);
                int64_t pred = fire_pred_.predict(previous);
                int64_t v = pred + e;
                current_[i + offset] = v;
                fire_pred_.train(previous, v, e);
                previous = v;
            }
        }

        emit_pre_value_ = false;
        idx_ = 0;
        return common::E_OK;
    }

   private:
    std::string predict_method_;
    bitpacking::Int64PackerN unpacker_;
    LongFire fire_pred_;

    uint8_t packed_scratch_[8192];
    int64_t pack_residuals_[1024];

    bool determined_;
    bool optimal_mode_;
    PageBitReader reader_;
    std::vector<int64_t> current_;
    size_t idx_;
    bool emit_pre_value_;
};

}  // namespace storage

#endif  // FIG18_V3_CODEC_H
