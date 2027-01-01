// Figure 16 Sprintz adapter. The measured codec is Figure 18's V3 page stream.
// The extra constructor switch changes only the candidate set in the selector.
#include <algorithm>
#include <array>
#include <chrono>
#include <cstdint>
#include <cstdlib>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <sstream>
#include <stdexcept>
#include <vector>
#include <memory>
#include <cstring>
#include <string>
#include <openssl/evp.h>
#include "page_codec.h"

namespace {
constexpr int N=1024, PAGES=32, ROUNDS=50;
using Page=std::array<int64_t,N>;
using Clock=std::chrono::steady_clock;
enum Layout { Original, Pow2, RMQ };
constexpr const char* labels[]={"Original","Prune-Pow2","Prune-RMQ"};
inline void require(bool ok, const char* msg) {
    if (!ok) throw std::runtime_error(msg);
}

// Digest the warmup output, outside the measured intervals. Compare to on-disk
// Figure 18 streams via their exact byte ranges only after all measurements.
struct Hash {
    std::unique_ptr<EVP_MD_CTX,decltype(&EVP_MD_CTX_free)> ctx{EVP_MD_CTX_new(),EVP_MD_CTX_free};
    Hash() { require(ctx && EVP_DigestInit_ex(ctx.get(),EVP_sha256(),nullptr)==1,"hash init"); }
    void append(const void* data,size_t size) {
        require(EVP_DigestUpdate(ctx.get(),data,size)==1,"hash update");
    }
    std::string finish() {
        uint8_t b[EVP_MAX_MD_SIZE]; unsigned len=0;
        require(EVP_DigestFinal_ex(ctx.get(),b,&len)==1 && len==32,"hash length");
        std::ostringstream out; out<<std::hex<<std::setfill('0');
        for (unsigned i=0;i<len;++i) out<<std::setw(2)<<int(b[i]);
        return out.str();
    }
};

// Deliberately independent of TsFile's bit reader. Check each header and every
// payload bit against the original input; validate all final padding bits.
struct Cursor {
    const uint8_t* buf;
    size_t pos,limit;
    uint64_t get(unsigned n) {
        require(n<=64 && pos+n<=limit,"wire overrun");
        uint64_t v=0;
        while(n) {
            unsigned skip=pos%8, take=std::min(n,8-skip);
            v=(v<<take) | ((buf[pos/8]>>(8-skip-take))&((1u<<take)-1));
            pos+=take;
            n-=take;
        }
        return v;
    }
};

struct Check {
    Hash hash;
    uint64_t pages=0, searches=0, packs=0, header=0, payload=0, pad=0, opt_bits=0;
    uint64_t comparisons=0,all_zero=0,ties=0;
};

// Independently enumerate all legal sizes. This loop does no pruning.
// It is only entered during the checked warmup, never inside the timer.
int optimal(const uint8_t* widths,int n,Layout mode,Check& a) {
    if (!n) return 0;
    if (mode==Original) return std::min(8,n);
    ++a.searches;
    int best=0,minimum=INT32_MAX,nties=0;
    for (int s=1;s<=n;s=mode==Pow2?2*s:s+1) {
        int cost=0;
        for (int l=0;l<n;l+=s) {
            const int r=std::min(n,l+s);
            int q=0;
            for (int j=l;j<r;++j) q=std::max(q,int(widths[j]));
            cost+=88+(r-l)*q;
        }
        if (cost<minimum) {minimum=cost; best=s;nties=1;}
        else if(cost==minimum) ++nties;
        ++a.comparisons;
    }
    a.ties+=(nties>1);
    a.opt_bits+=minimum;
    return best;
}

void inspect_page(Cursor& r, const Page& x,int n,Layout mode,Check& a) {
    require(n>=1 && n<=N,"page length");
    const auto start=r.pos;
    require(r.get(16)==3,"bad V3 marker");
    ++a.pages;
    a.header+=16;
    const int m=n-1;
    if (!m) {
        require(r.get(24)==0 && r.get(64)==uint64_t(x[0]),"singleton");
        a.header+=88;++a.packs;
        return;
    }
    std::array<uint64_t,N> codes;
    std::array<uint8_t,N> widths;
    uint64_t used=0;
    for(int i=0;i<m;++i) {
        const int64_t delta=x[i+1]-x[i];
        const uint64_t code=delta>0 ? uint64_t(2*delta-1) : uint64_t(-2*delta);
        codes[i]=code;
        widths[i]=code ? 64-__builtin_clzll(code) : 0;
        used|=code;
    }
    a.all_zero+=(used==0);
    const int s=optimal(widths.data(),m,mode,a);
    require(s>0 && (mode!=Pow2 || !(s&(s-1))),"invalid candidate");
    for (int l=0;l<m;l+=s) {
        const int end=std::min(l+s,m);
        const int q=*std::max_element(widths.begin()+l,widths.begin()+end);
        require(r.get(16)==uint64_t(end-l),"pack size differs from exhaustive optimum");
        require(r.get(8)==uint64_t(q) && r.get(64)==uint64_t(x[l]),"header mismatch");
        a.header+=88; ++a.packs;
        for (int i=l;i<end;++i) require(r.get(q)==codes[i],"residual mismatch");
        a.payload+=uint64_t(q)*(end-l);
    }
    const int padding=(8-r.pos%8)%8;
    require(r.get(padding)==0 && r.pos>start,"padding");
    a.pad+=padding;
}

struct Acc { uint64_t bytes=0,enc=0,dec=0; };
void measure(bool timing,const std::string& label,const std::string& path,
             uint64_t offset,uint64_t count) {
    require(offset%N==0 && count>0,"range");
    std::ifstream input(path,std::ios::binary);
    require(bool(input),"input open");
    input.seekg(offset*8);
    Acc totals[3][ROUNDS+1]{};
    Check checks[3];
    uint64_t batches=0;
    for(uint64_t done=0;done<count;) {
        const int used=std::min<uint64_t>(N*PAGES,count-done);
        const int np=(used+N-1)/N, last=used-(np-1)*N;
        std::vector<Page> x(np),out(np);
        input.read(reinterpret_cast<char*>(x.data()),8*used);
        require(input.gcount()==8*used,"short read");
        for(const auto& row:x)for(auto value:row)
            require(value>=INT32_MIN && value<=INT32_MAX,"value outside Table 2 range");
        std::array<uint64_t,3> expected{};
        for(int round=-1;round<(timing?ROUNDS:0);++round) {
            for(int k=0;k<3;++k) {
                const Layout h=Layout((round+1+k)%3);
                // One in-memory stream per 32-page batch. Each flush independently
                // resets the predictor, writes the V3 marker, and pads the page.
                common::ByteStream wire(N,common::MOD_ENCODER_OBJ);
                storage::SprintzPageEncoder enc(h!=Original,8,"delta",512,false,N,true,h==Pow2);
                storage::SprintzPageDecoder dec("delta",true);
                const auto a=Clock::now();
                for(int p=0;p<np;++p) {
                    const int n=p==np-1?last:N;
                    for(int i=0;i<n;++i)
                        require(enc.encode(x[p][i],wire)==common::E_OK,"encode");
                    require(enc.flush(wire)==common::E_OK,"flush");
                }
                const auto b=Clock::now();
                for(int p=0;p<np;++p) {
                    const int n=p==np-1?last:N;
                    dec.reset();
                    for(int i=0;i<n;++i)
                        require(dec.read_int64(out[p][i],wire)==common::E_OK,"decode");
                    require(dec.page_finished(),"page boundary");
                }
                const auto d=Clock::now();
                require(!dec.has_remaining(wire) && wire.remaining_size()==0,"trailing bytes");
                require(x==out,"lossless check failed");
                const uint64_t bytes=wire.total_size();
                if(round<0) {
                    expected[h]=bytes;
                    std::unique_ptr<char,decltype(&std::free)> raw(common::get_bytes_from_bytestream(wire),std::free);
                    require(raw!=nullptr,"buffer");
                    checks[h].hash.append(raw.get(),bytes);
                    Cursor r{reinterpret_cast<const uint8_t*>(raw.get()),0,8*bytes};
                    for(int p=0;p<np;++p) inspect_page(r,x[p],p==np-1?last:N,h,checks[h]);
                    require(r.pos==r.limit,"wire length");
                } else {
                    require(bytes==expected[h],"unstable length");
                }
                auto& val=totals[h][round+1];
                val.bytes+=bytes;
                if(round>=0) {
                    val.enc+=std::chrono::duration_cast<std::chrono::nanoseconds>(b-a).count();
                    val.dec+=std::chrono::duration_cast<std::chrono::nanoseconds>(d-b).count();
                }
            }
        }
        done+=used;
        ++batches;
    }
    for(int h=0;h<3;++h) {
        auto& v=checks[h];
        const auto digest=v.hash.finish();
        require(v.pages==(count+N-1)/N && v.header+v.payload+v.pad==8*totals[h][0].bytes,"audit bytes");
        for(int round=-1;round<(timing?ROUNDS:0);++round) {
            auto& t=totals[h][round+1];
            std::cout<<label<<",Sprintz,"<<labels[h]<<','<<round<<','<<count<<','<<t.bytes<<','
                     <<std::setprecision(15)<<double(8*count)/t.bytes<<',';
            if(round>=0)std::cout<<t.enc<<','<<t.dec;else std::cout<<',';
            std::cout<<','<<v.searches<<','<<offset<<','<<v.pages<<','<<batches<<','<<v.header<<','
                     <<v.payload<<','<<v.pad<<','<<v.packs<<','<<v.comparisons<<','<<v.ties
                     <<','<<v.all_zero<<','<<digest<<'\n';
        }
    }
    std::cout.flush();
}
}
int main(int argc,char** argv) {
    try {
        require(argc==2 && (std::string(argv[1])=="audit" || std::string(argv[1])=="time"),"sprintz audit|time");
        std::cout<<"dataset,codec,layout,round,values,bytes,ratio,encode_ns,decode_ns,searches,offset,pages,batches,header_bits,payload_bits,pad_bits,packs,oracle_candidates,tied_pages,zero_delta_pages,verified_wire_sha256\n";
        uint64_t offset,count;
        std::string label,path;int jobs=0;
        while(std::cin>>label>>path>>offset>>count) {
            std::cerr<<"START "<<label<<" "<<offset<<" "<<count<<"\n";
            auto t=Clock::now();
            measure(std::string(argv[1])=="time",label,path,offset,count);++jobs;
            std::cerr<<"PASS "<<label<<" "<<offset<<" "<<count<<" "<<std::chrono::duration<double>(Clock::now()-t).count()<<std::endl;
        }
        require(jobs && std::cin.eof(),"input");
    } catch(const std::exception& e) { std::cerr<<"ERROR "<<e.what()<<"\n";return 1; }
}
