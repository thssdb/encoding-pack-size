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
#include "alp/encoder.hpp"
#include "piecewise_cost_merge_integer_template_link.h"
#include "page_pack_search.h"

namespace {
constexpr int N = 1024, PAGES = 32;
static_assert(alp::config::VECTOR_SIZE == N);
using Page = std::array<int64_t, N>;
using Values = std::vector<uint64_t>;
using Bytes = std::vector<uint8_t>;
using Clock = std::chrono::steady_clock;
enum Layout { Original, Pow2, RMQ };
const char* names[] = {"Original", "Prune-Pow2", "Prune-RMQ"};
const char* codecs[] = {"ALP", "LeCo", "TS2Diff"};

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
void encode_alp(Writer& w, const Page& page, Layout how, Check* audit) {
    using E=alp::encoder<double>;
    double x[N],samples[N],exc[N];
    int64_t encoded[N],base;
    uint16_t pos[N], count=0;
    alp::bw_t b;
    for (int i=0;i<N;++i) x[i]=double(page[i]);
    alp::state<double> state;
    E::init(x,0,N,samples,state);
    require(state.scheme==alp::Scheme::ALP,"ALP-RD vector");
    E::encode(x,exc,pos,&count,encoded,state);
    E::analyze_ffor(encoded,b,&base);
    w.put(0,8); // scheme
    w.put(state.fac,8); w.put(state.exp,8); w.put(b,8);
    w.put(base,64); w.put(count,16);
    for (int i=0;i<count;++i) { w.put(pos[i],16); w.put(cast_bits<uint64_t>(exc[i]),64); }
    if (audit) audit->trace.insert(audit->trace.end(),w.buf.begin(),w.buf.end());
    Values v;
    for (auto a:encoded) v.push_back(uint64_t(a)-uint64_t(base));
    pack(w,v,b,how,audit);
}
void decode_alp(Reader& r, Page& page, Layout how) {
    require(r.get(8)==0,"scheme");
    const int fac=r.get(8),exp=r.get(8),b=r.get(8);
    auto base=r.get(64);
    double x[N],exc[N];
    uint16_t pos[N],count=r.get(16);
    for (int i=0;i<count;++i) { pos[i]=r.get(16); exc[i]=cast_bits<double>(r.get(64)); }
    auto v=unpack(r,N,b,how);
    int64_t encoded[N];
    for (int i=0;i<N;++i) encoded[i]=int64_t(v[i]+base);
    alp::decoder<double>::decode(encoded,fac,exp,x);
    alp::decoder<double>::patch_exceptions(x,exc,pos,&count);
    for (int i=0;i<N;++i) {
        page[i]=int64_t(x[i]);
        require(double(page[i])==x[i],"non-integer ALP output");
    }
}

// Same split/merge, raw cases and sign-magnitude residuals for all layouts.
void encode_leco(Writer& w, const Page& page, Layout how, Check* audit) {
    const auto base=*std::min_element(page.begin(),page.end());
    w.put(base,64);
    uint32_t data[N];
    for (int j=0;j<N;++j) data[j]=uint32_t(page[j]-base);
    Codecset::Leco_cost_merge_test_link<uint32_t> codec;
    codec.materialize_residual_payload=false;
    codec.init(1,N,128);
    uint8_t scratch[20*N];
    codec.encodeArray8_int(data,N,scratch,0);
    const auto& starts=codec.segment_index_total;
    int num=codec.block_start_vec_total.size();
    require(num>0 && starts[0]==0 && int(starts.size())==num,"LeCo segments");
    w.put(num,16);
    for (auto start:starts) w.put(start,32);
    for (int i=0;i<num;++i) {
        auto ptr=codec.block_start_vec_total[i];
        int start=starts[i],len=(i+1==num ? N : starts[i+1])-start;
        int flag=ptr[4],b=flag&127;
        w.put(flag,8);
        if (audit) audit->trace.insert(audit->trace.end(),{starts[i],uint64_t(flag)});
        if (flag>=254 || b==32) {
            for (int j=0;j<len;++j) w.put(data[start+j],32);
        } else {
            float a=0,d=0;
            std::memcpy(&a,ptr+5,4);
            if (flag&128) std::memcpy(&d,ptr+9,4);
            w.put(cast_bits<uint32_t>(a),32);
            if (flag&128) w.put(cast_bits<uint32_t>(d),32);
            if (audit) audit->trace.insert(audit->trace.end(),{cast_bits<uint32_t>(a),cast_bits<uint32_t>(d)});
            Values v(len);
            for (int j=0;j<len;++j) {
                int64_t diff=int64_t(data[start+j])-int64_t(a+double(j)*d);
                v[j]=std::abs(diff);
                if (diff>0 && b) v[j]|=uint64_t(1)<<(b-1);
            }
            pack(w,v,b,how,audit);
        }
        std::free(ptr);
    }
}
void decode_leco(Reader& r, Page& page, Layout how) {
    int64_t base=int64_t(r.get(64));
    int num=r.get(16);
    std::vector<int> starts(num+1,N);
    for (int i=0;i<num;++i) starts[i]=r.get(32);
    for (int i=0;i<num;++i) {
        int start=starts[i],len=starts[i+1]-start;
        int flag=r.get(8),b=flag&127;
        if (flag>=254 || b==32) {
            for (int j=0;j<len;++j) page[start+j]=base+int64_t(r.get(32));
            continue;
        }
        float a=cast_bits<float>(uint32_t(r.get(32)));
        float d=flag&128 ? cast_bits<float>(uint32_t(r.get(32))) : 0;
        auto codes=unpack(r,len,b,how);
        for (int j=0;j<len;++j) {
            int64_t diff=0;
            if (b) {
                uint64_t sign=uint64_t(1)<<(b-1);
                diff=int64_t(codes[j]&(sign-1));
                if (!(codes[j]&sign)) diff=-diff;
            }
            page[start+j]=base+int64_t(a+double(j)*d)+diff;
        }
    }
}

// TsFile's INT64 TS2DIFF layout: first value and up to 128 rebased deltas.
void encode_ts(Writer& w, const Page& x, Layout how, Check* audit) {
    for (int start=0;start<N;start+=129) {
        int n=std::min(128,N-start-1);
        int64_t lo=x[start+1]-x[start],hi=lo;
        for (int j=0;j<n;++j) {
            int64_t d=x[start+j+1]-x[start+j];
            lo=std::min(lo,d); hi=std::max(hi,d);
        }
        Values v(n);
        for (int j=0;j<n;++j) v[j]=x[start+j+1]-x[start+j]-lo;
        int b=width(hi-lo);
        w.put(n,32); w.put(b,32); w.put(lo,64); w.put(x[start],64);
        if (audit) audit->trace.insert(audit->trace.end(),{uint64_t(lo),uint64_t(x[start])});
        pack(w,v,b,how,audit);
    }
}
void decode_ts(Reader& r, Page& page, Layout how) {
    int i=0;
    while (i<N) {
        int n=r.get(32),b=r.get(32);
        int64_t lo=int64_t(r.get(64)),last=int64_t(r.get(64));
        page[i++]=last;
        for (auto v:unpack(r,n,b,how)) {
            last+=lo+int64_t(v);
            page[i++]=last;
        }
    }
}
} // namespace

int main(int argc,char**argv) {
    require(argc==3,"compare {check|time} inputs.tsv");
    bool timing=std::string(argv[1])=="time";
    std::ifstream inputs(argv[2]);
    std::string label,path;
    int sets=0;
    std::cout<<"dataset,codec,layout,round,values,bytes,ratio,encode_ns,decode_ns,searches\n";
    while (inputs>>label>>path) {
        ++sets;
        std::ifstream in(path,std::ios::binary);
        std::vector<Page> x(PAGES),out(PAGES);
        in.read(reinterpret_cast<char*>(x.data()),PAGES*N*8);
        require(in.gcount()==PAGES*N*8,"not 32 full pages");
        for (auto& page:x) for (auto a:page)
            require(a>=INT32_MIN && a<=INT32_MAX && double(a)==a,"input range");
        for (int c=0;c<3;++c) {
            auto encode=std::array{encode_alp,encode_leco,encode_ts}[c];
            auto decode=std::array{decode_alp,decode_leco,decode_ts}[c];
            Check checks[3];
            size_t expected[3]={};
            for (int round=-1;round<(timing?5:0);++round) {
                for (int k=0;k<3;++k) {
                    Layout h=Layout((round+1+k)%3);
                    std::vector<Bytes> streams(PAGES);
                    auto a=Clock::now();
                    for (int p=0;p<PAGES;++p) {
                        Writer w;
                        encode(w,x[p],h,round<0 ? &checks[h] : nullptr);
                        streams[p]=std::move(w.buf);
                    }
                    auto b=Clock::now();
                    for (int p=0;p<PAGES;++p) {
                        Reader r{streams[p]};
                        decode(r,out[p],h);
                        require(r.pos==8*streams[p].size(),"trailing bytes");
                    }
                    auto d=Clock::now();
                    require(x==out,"round-trip");
                    size_t size=0;
                    for (auto& stream:streams) size+=stream.size();
                    if (round<0) expected[h]=size;
                    require(expected[h]==size && checks[0].trace==checks[h].trace,"transform changed");
                    if (timing && round<0) continue;
                    auto ns=[](auto span){ return std::chrono::duration_cast<std::chrono::nanoseconds>(span).count(); };
                    std::cout<<label<<','<<codecs[c]<<','<<names[h]<<','<<round<<','<<N*PAGES<<','<<size
                             <<','<<std::setprecision(12)<<double(8*N*PAGES)/size<<',';
                    if (timing) std::cout<<ns(b-a)<<','<<ns(d-b);
                    else std::cout<<',';
                    std::cout<<','<<checks[h].searches<<std::endl;
                }
            }
        }
    }
    require(sets==10,"expected ten datasets");
}
