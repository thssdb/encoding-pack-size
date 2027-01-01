namespace {
// Plain bit-by-bit writer and brute-force search, independent of the production
// packer, RMQ, shift helpers, and the driver's all-page oracle.
struct ReferenceWire {
    std::vector<uint8_t> bytes;
    unsigned pos = 0;

    void add(uint64_t x, int bits) {
        while (bits--) {
            if (!(pos % 8)) bytes.push_back(0);
            bytes.back() |= ((x >> bits) & 1u) << (7 - pos % 8);
            ++pos;
        }
    }
    int page(const std::vector<int64_t>& values, int fixed, bool pow2 = false) {
        pos = 0;
        add(3, 16);
        int n = static_cast<int>(values.size()) - 1;
        if (!n) {
            add(0, 24);
            add(values[0], 64);
            return 0;
        }
        std::vector<uint64_t> z(n);
        std::vector<uint8_t> widths(n);
        for (int i = 0; i < n; ++i) {
            int64_t delta = values[i+1] - values[i];
            z[i] = delta <= 0 ? -2 * delta : 2 * delta - 1;
            for (uint64_t q = z[i]; q; q >>= 1) ++widths[i];
        }
        auto width = [&](int l, int r) {
            return *std::max_element(widths.begin()+l, widths.begin()+r);
        };
        int s = fixed;
        if (!s) {
            int best = INT32_MAX;
            for (int k = 1; k <= n; k = pow2 ? 2*k : k+1) {
                int cost = 0;
                for (int i = 0; i < n; i += k) {
                    int end = std::min(i+k,n);
                    cost += 88 + (end-i)*width(i,end);
                }
                if (cost < best) { s = k; best = cost; }
            }
            EXPECT_EQ(storage::optimal::page_pack_search(widths,88,pow2,false), s);
        }
        for (int i = 0; i < n; i += s) {
            int end = std::min(i+s,n), w = width(i,end);
            add(end-i,16);
            add(w,8);
            add(values[i],64);
            for (int j=i; j<end; ++j) add(z[j],w);
        }
        return s;
    }
};

TEST(PageByte, MixedPagesAgainstReference) {
    std::vector<std::vector<int64_t>> pages{{-19},{1,2,3,4,5,6,7,8,9,10},{-3,-3,-3,4,4,4,1,1,1,7},
                                           {31,32,33,1,2,6,5,6,7},std::vector<int64_t>(1024,5)};
    std::mt19937 rng(24681357);
    for (int n : {2,3,6,7,8,9,37,83,120,511,1011,1024}) {
        std::vector<int64_t> row(n,0);
        for (int i=1; i<n; ++i)
            row[i] = row[i-1] + (i%73 == 0 ? 1000007 : int(rng()%7)-3);
        pages.push_back(row);
    }
    for (int fixed : {0,1,2,3,5,7,8,9,17,32,65,511,1024}) {
        common::ByteStream stream(37,common::MOD_ENCODER_OBJ);
        SprintzPageEncoder enc(!fixed, fixed, "delta",512,false,1024,true);
        ReferenceWire ref;
        bool unaligned = false;
        for (const auto& row : pages) {
            int s=ref.page(row,fixed);
            if (s && s%8 && s<int(row.size())-1) unaligned=true;
            for (int64_t x : row) ASSERT_EQ(enc.encode(x,stream),common::E_OK);
            ASSERT_EQ(enc.flush(stream),common::E_OK);
            ASSERT_EQ(stream.total_size(),ref.bytes.size());
        }
        if (!fixed) { ASSERT_TRUE(unaligned); }
        char* wire=common::get_bytes_from_bytestream(stream);
        ASSERT_NE(wire,nullptr);
        EXPECT_EQ(0,std::memcmp(wire,ref.bytes.data(),ref.bytes.size()));
        free(wire);
        for (bool simd : {false,true}) {
            common::ByteStream src(41,common::MOD_DECODER_OBJ);
            ASSERT_EQ(src.write_buf(ref.bytes.data(),ref.bytes.size()),common::E_OK);
            SprintzPageDecoder dec("delta",simd);
            for (const auto& row : pages) {
                dec.reset();
                for (int64_t x : row) {
                    int64_t actual=0;
                    ASSERT_EQ(dec.read_int64(actual,src),common::E_OK);
                    ASSERT_EQ(actual,x);
                }
                ASSERT_TRUE(dec.page_finished());
            }
            ASSERT_FALSE(dec.has_remaining(src));
        }
    }
}

TEST(PageByte, PowerOfTwoCandidatesAndTail) {
    // There are 1023 residuals on a full page. One full-width pack
    // is available to unrestricted search, while Pow2 must use two.
    std::vector<std::vector<int64_t>> pages{
        std::vector<int64_t>(1024, 7), {12}, {-2147483648LL, 2147483647LL},
        {1, 2, 3, 4, 5, 6, 7}, {10, 10, 9, 2048, 3, 1, 0, 0, 0, 1}};
    std::mt19937 rng(314159);
    for (int n : {3, 8, 9, 10, 257, 513, 1023, 1024}) {
        std::vector<int64_t> row(n);
        for (auto& value : row) value = int(rng() % 4096) - 2048;
        pages.push_back(row);
    }
    common::ByteStream stream(41, common::MOD_ENCODER_OBJ);
    SprintzPageEncoder enc(true, 8, "delta", 512, false, 1024, true, true);
    ReferenceWire ref;
    for (size_t i = 0; i < pages.size(); ++i) {
        const int s = ref.page(pages[i], 0, true);
        if (!i) { ASSERT_EQ(s, 512); }
        for (int64_t x : pages[i]) ASSERT_EQ(enc.encode(x, stream), common::E_OK);
        ASSERT_EQ(enc.flush(stream), common::E_OK);
        ASSERT_EQ(stream.total_size(), ref.bytes.size());
    }
    char* wire = common::get_bytes_from_bytestream(stream);
    ASSERT_NE(wire, nullptr);
    EXPECT_EQ(std::memcmp(wire, ref.bytes.data(), ref.bytes.size()), 0);
    free(wire);
    SprintzPageDecoder decoder("delta", true);
    for (const auto& row : pages) {
        decoder.reset();
        for (int64_t x : row) {
            int64_t value;
            ASSERT_EQ(decoder.read_int64(value, stream), common::E_OK);
            ASSERT_EQ(value, x);
        }
        ASSERT_TRUE(decoder.page_finished());
    }
    ASSERT_FALSE(decoder.has_remaining(stream));
}

TEST(PageByte, RejectOldVersionAndBadPadding) {
    for (int kind : {0,1,2}) {
        ReferenceWire ref;
        ref.page({0,1,2,3},3);
        if (kind == 0) ref.bytes[1]=2;
        if (kind == 1) ref.bytes.pop_back();
        if (kind == 2) ref.bytes.back()|=1;
        common::ByteStream src(32,common::MOD_DECODER_OBJ);
        ASSERT_EQ(src.write_buf(ref.bytes.data(),ref.bytes.size()),common::E_OK);
        SprintzPageDecoder dec;
        int64_t value;
        if (kind<2) { ASSERT_NE(dec.read_int64(value,src),common::E_OK); }
        else {
            for (int i=0;i<4;++i) ASSERT_EQ(dec.read_int64(value,src),common::E_OK);
            ASSERT_FALSE(dec.page_finished());
        }
    }
}

TEST(PageByte, NoPaddingBetweenPacks) {
    common::ByteStream out(64,common::MOD_ENCODER_OBJ);
    SprintzPageEncoder enc(false,3,"delta",512,false,1024,true);
    for (int64_t i=0;i<10;++i) ASSERT_EQ(enc.encode(i,out),common::E_OK);
    ASSERT_EQ(enc.flush(out),common::E_OK);
    // Three 3-bit payloads share two bytes. The pack-padded stream takes 38.
    ASSERT_EQ(out.total_size(),37u);
}
}  // namespace
