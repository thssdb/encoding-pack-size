#pragma once
// Matched scalar bit streams, not the native vectorized codec throughputs.
#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <limits>
#include <stdexcept>
#include <string>
#include <vector>
#include "page_pack_search.h"

namespace {
constexpr int N = 1024, PAGES = 32;

using Page = std::array<int64_t, N>;
using Values = std::vector<uint64_t>;
using Bytes = std::vector<uint8_t>;
using Clock = std::chrono::steady_clock;
enum Layout { Original, Pow2, RMQ };
const char* names[] = {"Original", "Prune-Pow2", "Prune-RMQ"};

void require(bool ok, const char* reason) {
    if (!ok) throw std::runtime_error(reason);
}
int width(uint64_t value) { return value ? 64 - __builtin_clzll(value) : 0; }

struct Writer {
    Bytes buf;
    size_t pos = 0;
    Writer() { buf.reserve(2*N); }
    void put(uint64_t x, int bits) {
        while (bits) {
            int off = pos % 8, step = std::min(bits, 8-off);
            if (!off) buf.push_back(0);
            buf.back() |= uint8_t((x & ((1u<<step)-1)) << off);
            x >>= step;
            bits -= step;
            pos += step;
        }
    }
    void align() { pos = buf.size()*8; }
};
struct Reader {
    const Bytes& buf;
    size_t pos = 0;
    uint64_t get(int bits) {
        uint64_t x = 0;
        for (int k=0; k<bits;) {
            int off = pos%8, step = std::min(bits-k, 8-off);
            require(pos/8 < buf.size(), "short stream");
            x |= uint64_t((buf[pos/8] >> off) & ((1u<<step)-1)) << k;
            k += step;
            pos += step;
        }
        return x;
    }
    void align() { pos = (pos+7)/8*8; }
};

// Independent of the selector's sparse table, bounds and candidate order.
int oracle(const Bytes& bits, int z, Layout how) {
    int n = bits.size(), best = 0, low = INT32_MAX;
    for (int s=1; s<=n; s = how==Pow2 ? 2*s : s+1) {
        int cost = 0;
        for (int i=0; i<n; i+=s) {
            int end=std::min(i+s,n), q=0;
            for (int j=i; j<end; ++j) q=std::max(q,int(bits[j]));
            cost += (end-i)*q + z;
        }
        if (cost<low) { best=s; low=cost; }
    }
    return best;
}

// Compare the transformed integers and all model fields, not just decoded values.
struct Check {
    Values trace;
    int searches = 0;
};
void pack(Writer& w, const Values& v, int b, Layout how, Check* audit) {
    if (audit) {
        audit->trace.insert(audit->trace.end(), {v.size(), uint64_t(b)});
        for (auto x:v) require(width(x)<=b, "width too small");
        audit->trace.insert(audit->trace.end(),v.begin(),v.end());
    }
    if (!b) return; // The native width already denotes an all-zero block.
    const int n=v.size(), z=width(b);
    int s=n;
    Bytes bits;
    if (how!=Original) {
        bits.reserve(n);
        for (auto x:v) bits.push_back(width(x));
        s=storage::optimal::page_pack_search(bits,z,how==Pow2,false);
        if (audit) {
            int expected=oracle(bits,z,how);
            if (expected!=s) {
                std::cerr<<"n="<<n<<" z="<<z<<" selected="<<s<<" expected="<<expected<<"\n";
                throw std::runtime_error("selector vs exhaustive");
            }
            ++audit->searches;
        }
        w.put(s-1,10);
    }
    for (int i=0; i<n; i+=s) {
        int end=std::min(n,i+s), q=b;
        if (how!=Original) {
            q=*std::max_element(bits.begin()+i,bits.begin()+end);
            w.put(q,z);
        }
        for (int j=i;j<end;++j) w.put(v[j],q);
    }
    w.align();
}
Values unpack(Reader& r, int n, int b, Layout how) {
    Values v(n);
    if (!b) return v;
    int s=how==Original ? n : int(r.get(10))+1;
    for (int i=0;i<n;i+=s) {
        int q=how==Original ? b : r.get(width(b));
        for (int j=i;j<std::min(n,i+s);++j) v[j]=r.get(q);
    }
    r.align();
    return v;
}
template<class To,class From> To cast_bits(From x) {
    static_assert(sizeof(To)==sizeof(From));
    To y;
    std::memcpy(&y,&x,sizeof(y));
    return y;
}
}
