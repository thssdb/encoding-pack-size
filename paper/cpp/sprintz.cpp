// Scalar residual layout benchmark. A page is the Sprintz residual coding unit.
// Page length and layout are supplied by the caller, as for the ALP and NeaTS adapters.
#include "packing.hpp"
namespace {
void encode(Writer& w, const Page& page, Layout h, Check* audit, int n=N) {
    const int64_t base = *std::min_element(page.begin(), page.begin() + n);
    Values codes(n);
    uint64_t used = codes[0] = uint64_t(page[0] - base);
    for (int i=1; i<n; ++i) {
        // The common page minimum cancels in the first differences.
        const int64_t delta = page[i] - page[i-1];
        codes[i] = (uint64_t(delta) << 1) ^ uint64_t(-(delta < 0));
        used |= codes[i];
    }
    const int b = width(used);
    w.put(uint64_t(base),64);
    w.put(b,8);
    if (audit) audit->trace.push_back(uint64_t(base));
    pack(w,codes,b,h,audit);
}
void decode(Reader& r, Page& page, Layout h, int n=N) {
    const auto base = cast_bits<int64_t>(r.get(64));
    const int b = int(r.get(8));
    auto v = unpack(r,n,b,h);
    page[0] = base + int64_t(v[0]);
    for (int i=1; i<n; ++i) {
        const int64_t delta = int64_t(v[i] >> 1) ^ -int64_t(v[i] & 1);
        page[i] = page[i-1] + delta;
    }
}
struct Acc { uint64_t bytes=0, enc=0, dec=0, searches=0; };

// Keep the serialization and timing boundaries of the compare.cpp driver.
void measure(bool timing, const std::string& label, const std::string& path, uint64_t off, uint64_t count) {
    std::ifstream input(path,std::ios::binary);
    require(off%N==0 && count>0,"range");
    input.seekg(off*8);
    Acc totals[3][51]{};
    for (uint64_t done=0;done<count;) {
        int used=std::min<uint64_t>(N*PAGES,count-done);
        int np=(used+N-1)/N, last=used-(np-1)*N;
        std::vector<Page> x(np),out(np);
        input.read(reinterpret_cast<char*>(x.data()),8*used);
        require(input.gcount()==8*used,"short input");
        for (const auto& pg:x) for (auto v:pg)
            require(v>=INT32_MIN && v<=INT32_MAX && double(v)==v,"integer range");
        Check checks[3];
        size_t expected[3]={};
        for (int round=-1;round<(timing?50:0);++round) {
            for (int k=0;k<3;++k) {
                Layout h=Layout((round+1+k)%3);
                std::vector<Bytes> streams(np);
                auto a=Clock::now();
                for (int p=0;p<np;++p) {
                    Writer w;
                    if (p==np-1 && last<N) encode(w,x[p],h,round<0 ? &checks[h] : nullptr,last);
                    else encode(w,x[p],h,round<0 ? &checks[h] : nullptr);
                    streams[p]=std::move(w.buf);
                }
                auto b=Clock::now();
                for (int p=0;p<np;++p) {
                    Reader r{streams[p]};
                    if (p==np-1 && last<N) decode(r,out[p],h,last);
                    else decode(r,out[p],h);
                    require(r.pos==8*streams[p].size(),"trailing bytes");
                }
                auto d=Clock::now();
                require(out==x,"round-trip");
                size_t size=0;
                for (auto& stream:streams) size+=stream.size();
                if (round<0) expected[h]=size;
                require(size==expected[h] && checks[0].trace==checks[h].trace,"size or transform mismatch");
                auto& v=totals[h][round+1];
                v.bytes+=size;
                v.searches+=checks[h].searches;
                if (round>=0) {
                    v.enc+=std::chrono::duration_cast<std::chrono::nanoseconds>(b-a).count();
                    v.dec+=std::chrono::duration_cast<std::chrono::nanoseconds>(d-b).count();
                }
            }
        }
        done+=used;
    }
    for (int h=0;h<3;++h) for (int r=-1;r<(timing?50:0);++r) {
        auto& v=totals[h][r+1];
        std::cout<<label<<",Sprintz,"<<names[h]<<','<<r<<','<<count<<','<<v.bytes<<','
            <<std::setprecision(15)<<double(8*count)/v.bytes<<',';
        if (r>=0) std::cout<<v.enc<<','<<v.dec;
        else std::cout<<',';
        std::cout<<','<<v.searches<<','<<off<<','<<(count+N-1)/N<<'\n';
    }
    std::cout.flush();
}
} // namespace
int main(int argc, char** argv) {
    require(argc==2 && (std::string(argv[1])=="audit" || std::string(argv[1])=="time"),"sprintz audit|time < ranges");
    bool timing=std::string(argv[1])=="time";
    std::cout<<"dataset,codec,layout,round,values,bytes,ratio,encode_ns,decode_ns,searches,offset,pages\n";
    std::string dataset,path;
    uint64_t off,count;
    int index=0;
    while (std::cin>>dataset>>path>>off>>count) {
        ++index;
        const auto t=Clock::now();
        std::cerr<<"START "<<index<<" "<<dataset<<" "<<off<<" "<<count<<std::endl;
        measure(timing,dataset,path,off,count);
        std::cerr<<"PASS "<<index<<" "<<dataset<<" "<<off<<" "<<count<<" "
                 <<std::chrono::duration<double>(Clock::now()-t).count()<<std::endl;
    }
    require(index>0 && std::cin.eof(),"invalid ranges");
}
