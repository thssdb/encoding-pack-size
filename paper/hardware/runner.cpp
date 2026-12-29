#include "driver.hpp"
#include <sstream>
#include <memory>
unsigned batch_pages=32;
#ifndef GALP
thread_local unsigned* route_counts=nullptr;
thread_local int v3_mode=3; // Batch decoding and SIMD search enabled.
#endif
struct Batch {
    int size=0, expected=0;
    Buffer ref[2];
    vector<SearchPage> trace;
};
struct Time {
    uint64_t enc=0,dec=0,gpu=0,det=0,bytes=0,points=0,groups=0;
};
template<class F> uint64_t timed(F f){
    asm volatile("":::"memory");
    auto start=Clock::now();
    f();asm volatile("":::"memory");
    return chrono::duration_cast<chrono::nanoseconds>(Clock::now()-start).count();
}
int main(int argc,char**argv) try {
    check(argc==6,"codec inputs.tsv destination full|tail|first|last rounds");
    const string codec=argv[1],dest=argv[3],mode=argv[4];
    const bool tail=mode=="tail", probe=mode=="first"||mode=="last";
    const int rounds=stoi(argv[5]);
    check(tail||probe||mode=="full","mode");
    check(rounds==50||rounds==2,"rounds");
    auto file=[&](string name){
        string p=dest+"/"+name;
        check(access(p.c_str(),F_OK)!=0,"refusing existing file "+p);
        ofstream f; f.exceptions(ios::badbit|ios::failbit);f.open(p,ios::binary);return f;
    };
    auto raw=file("totals.csv"),pages=file("pages.csv");
    raw<<"codec,dataset,part,adaptive,simd,round,groups,points,bytes,encode_ns,host_decode_ns,cuda_decode_ns,search_ns\n";
    pages<<"dataset,page,kind,header_bits,s,body_and_headers_bits,candidates_evaluated\n";
    Raw values;Input x,y;
    Buffer buf(Capacity+64,0);
    mt19937 rng(20261220);
    ifstream inputs(argv[2]);string label,path;size_t real,index=0;
    check(inputs.good(),"cannot read input manifest");
    while(inputs>>label>>real>>std::ws && std::getline(inputs,path)){
        check(real>N,"expected a complete row group and a tail");
        ++index;
        size_t first=tail?real/N:(mode=="last"?real/N-1:0), groups=tail||probe?1:real/N;
        check(!tail||real%N,"needs nonempty tail");
        ifstream src(path,ios::binary|ios::ate);
        check(size_t(src.tellg())==real*8,"input size");
        vector<Batch> batches(groups);
        auto read_group=[&](size_t i){
            const size_t offset=(i+first)*N;
            size_t n=min(N,real-offset);
            batch_pages=(n+1023)/1024;
            check((tail||n==N)&&batch_pages>=1&&batch_pages<=32,"batch size");
            check(bool(src.read((char*)values.data(),n*8)),"read");
            fill(values.begin()+n,values.end(),int64_t(0));
            convert(values,x);
            return n;
        };
        auto reset=[&]{src.clear();src.seekg(first*N*8);check(src.good(),"seek");};
        auto poison=[&]{for(size_t j=0;j<N;++j)y[j]=~x[j];};
        auto equal=[&](){
            check(std::equal(x.begin(),x.begin()+batch_pages*1024,y.begin()),"roundtrip");
        };
        reset();
        cerr<<label<<" preflight "<<mode<<" batches="<<groups<<endl;
        for(size_t i=0;i<groups;++i){
            auto &b=batches[i]; b.size=read_group(i);
            for(int id=0;id<4;id++){
                int a=id/2,s=id%2;
                vector<SearchPage> trace;
                prmq_trace=&trace;
                size_t bytes=codec_encode(x.data(),buf.data(),a,s);
                prmq_trace=nullptr;
                check(bytes && bytes<=Capacity && all_of(buf.begin()+Capacity,buf.end(),[](uint8_t v){return v==0;}),"bytes");
                if(!s)b.ref[a].assign(buf.begin(),buf.begin()+bytes);
                check(bytes==b.ref[a].size() && !memcmp(b.ref[a].data(),buf.data(),bytes),"scalar/SIMD byte mismatch");
                for(int other:{0,1}){
                    poison();codec_decode(buf.data(),bytes,y.data(),a,other);equal();
                }
#ifdef GALP
                poison();codec_cuda_decode(buf.data(),bytes,y.data(),a,s);equal();
#endif
                check(trace.size()==a*batch_pages,"page count");
                if(!a)continue;
                if(!s)b.trace=trace;
                size_t bits=0;
                for(size_t p=0;p<trace.size();p++){
                    auto &q=trace[p],&t=b.trace[p];
                    check(t.s==q.s&&t.bits==q.bits&&t.values==q.values&&t.kind==q.kind&&t.z==q.z,"selector drift");
                    check(q.s>=1&&q.s<=1024&&q.bits%8==0,"invalid optimum");
                    bits+=q.bits;
                    if(!s){
                        b.expected+=q.s;
                        pages<<label<<','<<(first+i)*32+p<<','<<q.kind<<','<<q.z<<','<<q.s<<','<<q.bits<<','<<q.visited<<'\n';
                    }
                }
                if(codec=="sc")check(bytes==2*batch_pages+bits/8,"SC cost");
                if(codec=="galp"){
                    uint32_t words;memcpy(&words,buf.data(),4);
                    check(words*4==bits/8+batch_pages*4,"G-ALP cost");
                }
            }
            if(probe)for(int a=0;a<=1;++a){
                auto stream=file(label+"-"+to_string(a)+".bin");
                stream.write((char*)b.ref[a].data(),b.ref[a].size());
            }
            if((i+1)%4096==0)cerr<<label<<" checked "<<i+1<<"/"<<groups<<endl;
        }
        pages.flush();
        array<int,4> order{{0,1,2,3}};
        for(int r=0;r<rounds;r++){
            reset();
            Time t[4];
            for(size_t i=0;i<groups;i++){
                auto &b=batches[i];check(int(read_group(i))==b.size,"count");
                shuffle(order.begin(),order.end(),rng);
                for(int id:order){
                    const int a=id/2,s=id%2;
                    auto &z=t[id];size_t len=0;
                    z.enc+=timed([&]{len=codec_encode(x.data(),buf.data(),a,s);});
                    check(len==b.ref[a].size()&&!memcmp(buf.data(),b.ref[a].data(),len),"timed stream mismatch");
                    z.points+=b.size;z.bytes+=len;z.groups++;
                    poison();z.dec+=timed([&]{codec_decode(buf.data(),len,y.data(),a,s);});equal();
#ifdef GALP
                    poison();z.gpu+=timed([&]{codec_cuda_decode(buf.data(),len,y.data(),a,s);});equal();
#endif
                    if(a){
                        int selected=0;
                        z.det+=timed([&]{for(auto &q:b.trace)selected+=prmq_select(q.values.data(),s,q.kind,q.z);});
                        check(selected==b.expected,"selector replay");
                    }
                }
            }
            for(int id=0;id<4;id++){
                auto &z=t[id];
                check(z.points==(tail?real%N:groups*N)&&z.groups==groups,"coverage");
                raw<<codec<<','<<label<<','<<mode<<','<<id/2<<','<<id%2<<','<<r<<','<<z.groups<<','<<z.points<<','<<z.bytes<<','<<z.enc<<','<<z.dec<<','<<z.gpu<<','<<z.det<<'\n';
            }
            raw.flush();
            if(label=="NY"&&(r==0||(r+1)%5==0))cerr<<label<<" round "<<r+1<<" of "<<rounds<<" at "<<time(nullptr)<<endl;
        }
        cerr<<label<<" PASS "<<mode<<" "<<rounds<<" rounds"<<endl;
    }
    check(index>0 && inputs.eof(),"manifest incomplete");
    return 0;
} catch(const exception& e){cerr<<"FAIL "<<e.what()<<endl;return 1;}
