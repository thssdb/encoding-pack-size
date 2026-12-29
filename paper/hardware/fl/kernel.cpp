// FastLanes 32-bit vertical subpacks. Four complete lanes carry 32 inputs
// each; remaining inputs occupy a dense low-bit-first byte stream.
#include <algorithm>
#include <bit>
#include <cstdint>
#include <cstring>
#include <stdexcept>
#include "fls/ffor.hpp"
#include "fls/unffor.hpp"

extern "C" int prmq_select(const uint32_t*, int, int, int);
namespace PRMQ_FLS {
static uint32_t mask(unsigned w) { return w==32 ? UINT32_MAX : ((uint32_t(1)<<w)-1); }

static void pack(const uint32_t* v,int n,unsigned w,uint8_t* out) {
    if (!w) return;
    if (w==32) { std::memcpy(out,v,4*n); return; }
    while (n>=128) {
        uint32_t words[32][4]{};
        for (unsigned r=0;r<32;++r) {
            const unsigned pos=r*w, wi=pos/32, sh=pos%32;
            for (int lane=0;lane<4;++lane) words[wi][lane] |= v[4*r+lane]<<sh;
            if (sh+w>32)
                for(int lane=0;lane<4;++lane) words[wi+1][lane] |= v[4*r+lane]>>(32-sh);
        }
        std::memcpy(out,words,16*w); out+=16*w; v+=128; n-=128;
    }
    uint64_t acc=0; unsigned bits=0;
    for(int i=0;i<n;++i) {
        acc|=uint64_t(v[i])<<bits; bits+=w;
        while(bits>=8){*out++=uint8_t(acc);acc>>=8;bits-=8;}
    }
    if(bits) *out=uint8_t(acc);
}
static void unpack(const uint8_t* in,int n,unsigned w,uint32_t* v) {
    if (!w) { std::fill_n(v,n,0U); return; }
    if (w==32) { std::memcpy(v,in,4*n); return; }
    const auto m=mask(w);
    while(n>=128) {
        uint32_t words[32][4]; std::memcpy(words,in,16*w);
        for(unsigned r=0;r<32;++r) {
            const unsigned pos=r*w,wi=pos/32,sh=pos%32;
            for(int lane=0;lane<4;++lane) {
                uint32_t x=words[wi][lane]>>sh;
                if(sh+w>32) x|=words[wi+1][lane]<<(32-sh);
                v[4*r+lane]=x&m;
            }
        }
        in+=16*w;v+=128;n-=128;
    }
    uint64_t acc=0; unsigned bits=0;
    for(int i=0;i<n;++i) {
        while(bits<w) {acc|=uint64_t(*in++)<<bits;bits+=8;}
        v[i]=uint32_t(acc)&m;acc>>=w;bits-=w;
    }
}
void native_pack(const uint32_t* in,uint32_t* out,uint8_t w,const uint32_t* base) {
    fastlanes::generated::ffor::fallback::NATIVE_NS::ffor(in,out,w,base);
}
void native_unpack(const uint32_t* in,uint32_t* out,uint8_t w,const uint32_t* base) {
    fastlanes::generated::unffor::fallback::NATIVE_NS::unffor(in,out,w,base);
}
size_t encode(const uint32_t* in,uint32_t base,uint8_t* out) {
    alignas(64) uint32_t delta[1024];
    for(int i=0;i<1024;++i) delta[i]=in[i]-base;
    int s=prmq_select(delta,USE_SIMD,2,8);
    if(s<1 || s>1024) throw std::logic_error("invalid selected pack size");
    const uint16_t size=uint16_t(s);
    std::memcpy(out,&size,2);
    size_t off=2;
    for(int i=0;i<1024;i+=s) {
        const int len=std::min(s,1024-i);
        uint32_t bits=0;
        for(int j=0;j<len;++j) bits|=delta[i+j];
        const auto w=uint8_t(std::bit_width(bits));
        out[off++]=w;
        if(len==1024) {
            alignas(64) uint32_t buf[1024];
            native_pack(in,buf,w,&base);
            std::memcpy(out+off,buf,128*w);
        } else pack(delta+i,len,w,out+off);
        off+=(len*w+7)/8;
    }
    return off;
}
void decode(const uint8_t* in, uint32_t base, uint32_t* out) {
    uint16_t s;std::memcpy(&s,in,2);in+=2;
    if(!s || s>1024) throw std::runtime_error("invalid stored pack size");
    for(int i=0;i<1024;i+=s) {
        int len=std::min(int(s),1024-i);
        uint8_t w=*in++;
        if(w>32) throw std::runtime_error("invalid stored width");
        if(len==1024) {
            alignas(64) uint32_t buf[1024];
            std::memcpy(buf,in,128*w);native_unpack(buf,out,w,&base);
            return;
        }
        unpack(in,len,w,out+i);
        in+=(w*len+7)/8;
    }
    for(int i=0;i<1024;++i) out[i]+=base;
}
}
