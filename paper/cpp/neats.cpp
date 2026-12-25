// NeaTS experiment A. Fit each page independently and pack within model segments.
#include "segments.hpp"
#include "packing.hpp"
using Codec = pfa::neats::compressor<uint32_t, int64_t, double, float, double>;
using Model = Codec::poa_t;
using Type = Model::approx_fun_t;
struct Stats {
    uint64_t pages = 0, segments = 0, nonzero = 0, repaired = 0, adjusted_points = 0, points = 0,
             zero = 0, full = 0;
    uint64_t packs = 0, payload = 0, descriptor = 0, header = 0, pad = 0, smaller = 0, equal = 0,
             larger = 0;
};
struct Totals {
    uint64_t bytes = 0, enc = 0, dec = 0;
};
int64_t radius(int b) { return b ? (int64_t{1} << (b - 1)) : 0; }
// The bit length of this code gives the required signed width. Only
// offset residuals are written to the stream.
uint64_t signed_width_code(int64_t x) { return (uint64_t(x) << 1) ^ uint64_t(-(x < 0)); }
uint32_t startof(const Codec::out_t &f) {
    return std::visit([](const auto &m) { return m.get_start(); }, f);
}
int64_t predict(const Codec::out_t &f, int j) {
    return std::visit([&](const auto &m) { return m(j + 1); }, f);
}

void audit_segment(Stats &a, const Writer &w, size_t from, const Values &codes, int b, Layout mode,
                   int b0) {
    int n = codes.size();
    ++a.segments;
    a.points += n;
    a.nonzero += b != 0;
    a.repaired += b0 != b;
    if (b0 != b)
        a.adjusted_points += n;
    for (auto u : codes) {
        a.zero += !u;
        a.full += width(u) == b;
    }
    size_t nr = 0, raw = 0, meta = 0;
    int s = n;
    if (b && mode != Original) {
        Reader head{w.buf, from};
        s = 1 + head.get(10);
        require(s >= 1 && s <= n && (mode != Pow2 || !(s & (s - 1))), "size domain");
        nr = (n + s - 1) / s;
        meta = 10 + nr * width(b);
        for (int j = 0; j < n; j += s) {
            int hi = std::min(j + s, n);
            raw += (hi - j) * width(*std::max_element(codes.begin() + j, codes.begin() + hi));
        }
    } else {
        raw = n * b;
        nr = (b > 0);
    }
    size_t actual = w.pos - from, base = ((size_t(n) * b + 7) / 8) * 8;
    require(actual == 8 * ((raw + meta + 7) / 8), "segment byte accounting");
    a.payload += raw;
    a.packs += nr;
    a.descriptor += meta;
    a.pad += actual - raw - meta;
    a.smaller += actual < base;
    a.equal += actual == base;
    a.larger += actual > base;
}

void encode(Writer &w, const Page &original, int n, int cap, int64_t shift, Layout mode, Check *audit,
            Stats *st, Values *common) {
    Page x;
    for (int j = 0; j < n; j++)
        x[j] = original[j] + shift;
    Codec c{uint8_t(cap)};
    c.partitioning(x.begin(), x.begin() + n);
    auto &v = c.mem_out;
    int m = v.size();
    require(m > 0 && m <= n && startof(v[0].second) == 0, "NeaTS partition");
    w.put(shift, 64);
    w.put(m, 16);
    for (auto &seg : v)
        w.put(startof(seg.second), 32);
    if (audit) {
        ++st->pages;
        st->header += w.pos;
        common->insert(common->end(), {uint64_t(n), uint64_t(m), uint64_t(shift)});
    }
    for (int i = 0; i < m; ++i) {
        auto &f = v[i].second;
        int l = startof(f), r = i + 1 == m ? n : int(startof(v[i + 1].second));
        require(0 <= l && l < r && r <= n, "segment range");
        auto t = std::visit([](auto &m) { return m.type(); }, f);
        auto [d, t0, t1, t2] = std::visit([](auto &m) { return m.parameters(); }, f);
        const int b0 = v[i].first;
        Values codes(r - l);
        uint64_t bits = 0;
        if (audit)
            common->insert(common->end(), {uint64_t(l), uint64_t(r), uint64_t(t), uint64_t(b0),
                                           d.value_or(0), cast_bits<uint32_t>(t0.value_or(0)),
                                           cast_bits<uint32_t>(t1), cast_bits<uint64_t>(t2)});
        for (int j = l; j < r; ++j) {
            int64_t y = predict(f, j);
            require(y > -(1LL << 54) && y < (1LL << 54), "prediction outside range");
            int64_t e = x[j] - y;
            if (audit)
                common->push_back(uint64_t(e));
            bits |= signed_width_code(e);
            codes[j - l] = uint64_t(e);
        }
        // Preserve the model width unless coefficient rounding requires more bits.
        int b = std::max(b0, width(bits));
        require(b < 57, "residual out of range");
        for (auto &u : codes)
            u += uint64_t(radius(b));
        size_t pos = w.pos;
        w.put((uint8_t(t) << 6) | b, 8);
        if (d)
            w.put(*d, 32);
        if (t0)
            w.put(cast_bits<uint32_t>(*t0), 32);
        w.put(cast_bits<uint32_t>(t1), 32);
        w.put(cast_bits<uint64_t>(t2), 64);
        if (audit)
            st->header += w.pos - pos;
        pos = w.pos;
        pack(w, codes, b, mode, audit);
        if (audit)
            audit_segment(*st, w, pos, codes, b, mode, b0);
    }
}

void decode(Reader &r, Page &out, int n, Layout mode) {
    int64_t shift = int64_t(r.get(64));
    int m = r.get(16);
    require(m > 0 && m <= n, "bad segment count");
    std::vector<int> start(m + 1, n);
    for (int k = 0; k < m; k++)
        start[k] = r.get(32);
    require(start[0] == 0, "bad start");
    for (int k = 0; k < m; k++) {
        int l = start[k], end = start[k + 1];
        require(0 <= l && l < end && end <= n, "bad endpoints");
        int flag = r.get(8), b = flag & 63;
        auto type = Type(flag >> 6);
        std::optional<uint32_t> d;
        std::optional<float> t0;
        if (type == Type::Sqrt)
            d = r.get(32);
        if (type == Type::Quadratic)
            t0 = cast_bits<float>(uint32_t(r.get(32)));
        float t1 = cast_bits<float>(uint32_t(r.get(32)));
        double t2 = cast_bits<double>(r.get(64));
        auto f = Model::piecewise_non_linear_approximation::make_fun(type, l, d, t0, t1, t2);
        auto vals = unpack(r, end - l, b, mode);
        for (int j = l; j < end; ++j) {
            auto v = vals[j - l];
            auto e = int64_t(v) - radius(b);
            out[j] = predict(f, j) + e - shift;
        }
    }
}
uint64_t ns(Clock::duration v) {
    return std::chrono::duration_cast<std::chrono::nanoseconds>(v).count();
}

int main(int argc, char **argv) {
    require(argc == 8, "neats data label off count cap shift rounds");
    std::ifstream in(argv[1], std::ios::binary);
    const std::string name = argv[2];
    uint64_t off = std::stoull(argv[3]), count = std::stoull(argv[4]);
    int cap = std::stoi(argv[5]), rounds = std::stoi(argv[7]);
    int64_t shift = std::stoll(argv[6]);
    require(off % N == 0 && count && cap >= 2 && cap <= 32 && (rounds == 0 || rounds == 5),
            "input range");
    in.seekg(off * 8);
    Totals totals[3][6]{};
    Stats stats[3]{};
    for (uint64_t done = 0; done < count;) {
        int used = std::min<uint64_t>(N * PAGES, count - done), np = (used + N - 1) / N,
            last = used - (np - 1) * N;
        std::vector<Page> x(np), out(np);
        in.read(reinterpret_cast<char *>(x.data()), 8 * used);
        require(in.gcount() == 8 * used, "short input");
        for (int i = 0; i < used; ++i) {
            auto z = x[i / N][i % N];
            require(z >= INT32_MIN && z <= INT32_MAX && z + shift >= radius(cap), "invalid input/shift");
        }
        Values reference;
        Check checks[3];
        size_t expected[3] = {};
        // Check the three streams once, then rotate the order in the five timed rounds.
        for (int round = -1; round < rounds; ++round) {
            for (int k = 0; k < 3; ++k) {
                Layout h = Layout((round + 1 + k) % 3);
                Values trace;
                std::vector<Bytes> streams(np);
                auto a = Clock::now();
                for (int p = 0; p < np; p++) {
                    Writer w;
                    encode(w, x[p], p == np - 1 ? last : N, cap, shift, h,
                           round < 0 ? &checks[h] : nullptr, &stats[h], &trace);
                    streams[p] = std::move(w.buf);
                }
                auto b = Clock::now();
                for (int p = 0; p < np; p++) {
                    Reader r{streams[p]};
                    decode(r, out[p], p == np - 1 ? last : N, h);
                    require(r.pos == 8 * streams[p].size(), "trailing bytes");
                }
                auto d = Clock::now();
                require(x == out, "lossless check");
                size_t size = 0;
                for (auto &z : streams)
                    size += z.size();
                if (round < 0) {
                    expected[h] = size;
                    if (reference.empty())
                        reference = trace;
                    require(trace == reference, "segment, coefficients or signed residual mismatch");
                    require(checks[h].trace == checks[0].trace, "transform mismatch");
                }
                require(size == expected[h], "size drift");
                auto &t = totals[h][round + 1];
                t.bytes += size;
                if (round >= 0) {
                    t.enc += ns(b - a);
                    t.dec += ns(d - b);
                }
            }
        }
        done += used;
    }
    std::cout << "dataset,offset,group,layout,round,values,bytes,encode_ns,decode_ns,pages,segments,"
                 "nonzero,repaired,adjusted_points,zero,full,packs,payload_bits,descriptor_bits,header_"
                 "bits,pad_bits,smaller,equal,larger\n";
    for (int h = 0; h < 3; h++)
        for (int j = -1; j < rounds; j++) {
            auto &t = totals[h][j + 1];
            auto &s = stats[h];
            require(s.points == count && s.header + s.payload + s.descriptor + s.pad == 8 * t.bytes,
                    "total accounting");
            std::cout << name << ',' << off << ',' << 'A' << ',' << (h ? names[h] : "Fixed") << ',' << j
                      << ',' << count << ',' << t.bytes << ',' << t.enc << ',' << t.dec << ',' << s.pages
                      << ',' << s.segments << ',' << s.nonzero << ',' << s.repaired << ','
                      << s.adjusted_points << ',' << s.zero << ',' << s.full << ',' << s.packs << ','
                      << s.payload << ',' << s.descriptor << ',' << s.header << ',' << s.pad << ','
                      << s.smaller << ',' << s.equal << ',' << s.larger << '\n';
        }
}
