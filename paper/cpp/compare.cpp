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
    double x[N],exc[N];
    int64_t encoded[N],base;
    uint16_t pos[N], count=0;
    alp::bw_t b;
    for (int i=0;i<N;++i) x[i]=double(page[i]);
    alp::state<double> state;
    // ALP on exact integer inputs. The sole candidate also prevents second-level sampling.
    state.scheme=alp::Scheme::ALP;
    state.k_combinations=1;
    state.best_k_combinations.emplace_back(0,0);
    E::encode(x,exc,pos,&count,encoded,state);
    if (audit) {
        require(state.exp==0 && state.fac==0 && count==0, "unexpected ALP parameters or exceptions");
        require(std::equal(page.begin(),page.end(),encoded),"integer transform changed");
    }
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

// Keep the measured 1024-value kernels above separate from the variable-length
// tail kernels. Sharing a runtime length changes the generated code and timings.
// ALP repeats the last input in its scratch vector only. Pack just the valid values.
void tail_encode_alp(Writer& w, const Page& page, Layout how, Check* audit, int valid) {
    using E=alp::encoder<double>;
    double x[N],exc[N];
    int64_t encoded[N],base;
    uint16_t pos[N], count=0;
    alp::bw_t b;
    for (int i=0;i<N;++i) x[i]=double(page[std::min(i,valid-1)]);
    alp::state<double> state;
    // ALP on exact integer inputs. The sole candidate also prevents second-level sampling.
    state.scheme=alp::Scheme::ALP;
    state.k_combinations=1;
    state.best_k_combinations.emplace_back(0,0);
    E::encode(x,exc,pos,&count,encoded,state);
    if (audit) {
        require(state.exp==0 && state.fac==0 && count==0, "unexpected ALP parameters or exceptions");
        require(std::equal(page.begin(),page.begin()+valid,encoded),"integer transform changed");
    }
    E::analyze_ffor(encoded,b,&base);
    w.put(0,8); // scheme
    w.put(state.fac,8); w.put(state.exp,8); w.put(b,8);
    w.put(base,64); w.put(count,16);
    for (int i=0;i<count;++i) { w.put(pos[i],16); w.put(cast_bits<uint64_t>(exc[i]),64); }
    if (audit) audit->trace.insert(audit->trace.end(),w.buf.begin(),w.buf.end());
    Values v;
    for (int j=0;j<valid;++j) v.push_back(uint64_t(encoded[j])-uint64_t(base));
    pack(w,v,b,how,audit);
}
void tail_decode_alp(Reader& r, Page& page, Layout how, int valid) {
    require(r.get(8)==0,"scheme");
    const int fac=r.get(8),exp=r.get(8),b=r.get(8);
    auto base=r.get(64);
    double x[N],exc[N];
    uint16_t pos[N],count=r.get(16);
    for (int i=0;i<count;++i) { pos[i]=r.get(16); exc[i]=cast_bits<double>(r.get(64)); }
    auto v=unpack(r,valid,b,how);
    int64_t encoded[N];
    for (int i=0;i<N;++i) encoded[i]=int64_t(v[std::min(i,valid-1)]+base);
    alp::decoder<double>::decode(encoded,fac,exp,x);
    alp::decoder<double>::patch_exceptions(x,exc,pos,&count);
    for (int i=0;i<valid;++i) {
        page[i]=int64_t(x[i]);
        require(double(page[i])==x[i],"non-integer ALP output");
    }
}

// Same split/merge, raw cases and sign-magnitude residuals for all layouts.
void tail_encode_leco(Writer& w, const Page& page, Layout how, Check* audit, int valid) {
    const auto base=*std::min_element(page.begin(),page.begin()+valid);
    w.put(base,64);
    uint32_t data[N];
    for (int j=0;j<valid;++j) data[j]=uint32_t(page[j]-base);
    Codecset::Leco_cost_merge_test_link<uint32_t> codec;
    codec.materialize_residual_payload=false;
    require(valid>=3,"LeCo tail too short");
    codec.init(1,valid,128);
    uint8_t scratch[20*N];
    codec.encodeArray8_int(data,valid,scratch,0);
    const auto& starts=codec.segment_index_total;
    int num=codec.block_start_vec_total.size();
    require(num>0 && starts[0]==0 && int(starts.size())==num,"LeCo segments");
    w.put(num,16);
    for (auto start:starts) w.put(start,32);
    for (int i=0;i<num;++i) {
        auto ptr=codec.block_start_vec_total[i];
        int start=starts[i],len=(i+1==num ? valid : starts[i+1])-start;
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
void tail_decode_leco(Reader& r, Page& page, Layout how, int valid) {
    int64_t base=int64_t(r.get(64));
    int num=r.get(16);
    std::vector<int> starts(num+1,valid);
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
void tail_encode_ts(Writer& w, const Page& x, Layout how, Check* audit, int valid) {
    for (int start=0;start<valid;start+=129) {
        int n=std::min(128,valid-start-1);
        int64_t lo=n ? x[start+1]-x[start] : 0,hi=lo;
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
void tail_decode_ts(Reader& r, Page& page, Layout how, int valid) {
    int i=0;
    while (i<valid) {
        int n=r.get(32),b=r.get(32);
        int64_t lo=int64_t(r.get(64)),last=int64_t(r.get(64));
        page[i++]=last;
        for (auto v:unpack(r,n,b,how)) {
            last+=lo+int64_t(v);
            page[i++]=last;
        }
    }
}

struct Acc {
    uint64_t bytes=0, enc=0, dec=0, searches=0;
};
} // namespace

int main(int argc,char** argv) {
    require(argc==6,"compare {audit|time} label input offset_values count");
    const bool timing=std::string(argv[1])=="time";
    const std::string label=argv[2];
    std::ifstream input(argv[3],std::ios::binary);
    const uint64_t off=std::stoull(argv[4]),count=std::stoull(argv[5]);
    require(off%N==0 && count>0,"range");
    input.seekg(off*8);
    // Slot zero holds the checked warmup, followed by five timed rounds.
    Acc totals[3][3][6]{};
    for (uint64_t done=0;done<count;) {
        int used=std::min<uint64_t>(N*PAGES,count-done);
        int np=(used+N-1)/N, last=used-(np-1)*N;
        std::vector<Page> x(np),out(np);
        input.read(reinterpret_cast<char*>(x.data()),8*used);
        require(input.gcount()==8*used,"short input");
        for (const auto& pg:x) for (auto v:pg)
            require(v>=INT32_MIN && v<=INT32_MAX && double(v)==v,"integer range");
        for (int c=0;c<3;++c) {
            auto enc=std::array{encode_alp,encode_leco,encode_ts}[c];
            auto dec=std::array{decode_alp,decode_leco,decode_ts}[c];
            auto et=std::array{tail_encode_alp,tail_encode_leco,tail_encode_ts}[c];
            auto dt=std::array{tail_decode_alp,tail_decode_leco,tail_decode_ts}[c];
            Check checks[3];
            size_t expected[3]={};
            for (int round=-1;round<(timing?5:0);++round) {
                for (int k=0;k<3;++k) {
                    Layout h=Layout((round+1+k)%3);
                    std::vector<Bytes> streams(np);
                    auto a=Clock::now();
                    for (int p=0;p<np;++p) {
                        Writer w;
                        if (p==np-1 && last<N) et(w,x[p],h,round<0 ? &checks[h] : nullptr,last);
                        else enc(w,x[p],h,round<0 ? &checks[h] : nullptr);
                        streams[p]=std::move(w.buf);
                    }
                    auto b=Clock::now();
                    for (int p=0;p<np;++p) {
                        Reader r{streams[p]};
                        if (p==np-1 && last<N) dt(r,out[p],h,last);
                        else dec(r,out[p],h);
                        require(r.pos==8*streams[p].size(),"trailing bytes");
                    }
                    auto d=Clock::now();
                    // Unused positions in both arrays are zero-initialized.
                    require(out==x,"round-trip");
                    size_t size=0;
                    for (auto& stream:streams) {
                        size+=stream.size();
                        if (c==0) {
                            Reader r{stream};
                            require(r.get(8)==0 && r.get(8)==0 && r.get(8)==0,"ALP scheme/f/e");
                            r.get(8); r.get(64);
                            require(!r.get(16),"ALP exception");
                        }
                    }
                    if (round<0) expected[h]=size;
                    require(size==expected[h] && checks[0].trace==checks[h].trace,"size or transform mismatch");
                    auto& v=totals[c][h][round+1];
                    v.bytes+=size;
                    v.searches+=checks[h].searches;
                    if (round>=0) {
                        v.enc+=std::chrono::duration_cast<std::chrono::nanoseconds>(b-a).count();
                        v.dec+=std::chrono::duration_cast<std::chrono::nanoseconds>(d-b).count();
                    }
                }
            }
        }
        done+=used;
    }
    std::cout<<"dataset,codec,layout,round,values,bytes,ratio,encode_ns,decode_ns,searches\n";
    for (int c=0;c<3;++c) for (int h=0;h<3;++h) for (int r=-1;r<(timing?5:0);++r) {
        auto& v=totals[c][h][r+1];
        std::cout<<label<<','<<codecs[c]<<','<<names[h]<<','<<r<<','<<count<<','<<v.bytes<<','
            <<std::setprecision(15)<<double(8*count)/v.bytes<<',';
        if (r>=0) std::cout<<v.enc<<','<<v.dec;
        else std::cout<<',';
        std::cout<<','<<v.searches<<'\n';
    }
}
