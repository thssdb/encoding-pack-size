// FastLanes 32-bit vertical subpacks. Four complete lanes carry 32 inputs
// each; remaining inputs occupy a dense low-bit-first byte stream.
#include <algorithm>
#include <bit>
#include <cstdint>
#include <cstring>
#include <stdexcept>
#include <array>
#include <utility>
#include "fls/ffor.hpp"
#include "fls/unffor.hpp"

extern "C" int prmq_select(const uint32_t*, int, int, int);
extern thread_local int p0_mode;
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
template<bool FuseBase>
static void unpack(const uint8_t* in,int n,unsigned w,uint32_t* v,uint32_t base) {
    if constexpr (!FuseBase) base=0;
    if (!w) { std::fill_n(v,n,base); return; }
    if (w==32) {
        if constexpr (FuseBase) {
            for (int i=0;i<n;++i) {
                uint32_t delta;
                std::memcpy(&delta,in+4*i,sizeof(delta));
                v[i]=delta+base;
            }
        } else std::memcpy(v,in,4*n);
        return;
    }
    const auto m=mask(w);
    while(n>=128) {
        uint32_t words[32][4]; std::memcpy(words,in,16*w);
        for(unsigned r=0;r<32;++r) {
            const unsigned pos=r*w,wi=pos/32,sh=pos%32;
            for(int lane=0;lane<4;++lane) {
                uint32_t x=words[wi][lane]>>sh;
                if(sh+w>32) x|=words[wi+1][lane]<<(32-sh);
                v[4*r+lane]=(x&m)+base;
            }
        }
        in+=16*w;v+=128;n-=128;
    }
    uint64_t acc=0; unsigned bits=0;
    for(int i=0;i<n;++i) {
        while(bits<w) {acc|=uint64_t(*in++)<<bits;bits+=8;}
        v[i]=(uint32_t(acc)&m)+base;acc>>=w;bits-=w;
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
// The payload is little-endian and may end at a page boundary. Read the
// exact number of bytes in the last word, including for the final pack.
template<size_t Bytes>
static inline uint64_t load_word(const uint8_t* src) {
    static_assert(Bytes>0 && Bytes<=8);
    uint64_t word=0;
    std::memcpy(&word,src,Bytes);
    return word;
}

template<size_t PayloadBytes, size_t... J>
static inline auto load_words(const uint8_t* in, std::index_sequence<J...>) {
    return std::array<uint64_t,sizeof...(J)>{
        load_word<std::min(size_t{8},PayloadBytes-8*J)>(in+8*J)...};
}

template<unsigned Width, size_t Index, size_t Count>
static inline uint32_t extract(const std::array<uint64_t,Count>& words) {
    constexpr size_t bit=Index*Width;
    constexpr size_t word=bit/64;
    constexpr unsigned shift=bit%64;
    uint64_t value=words[word]>>shift;
    if constexpr (shift+Width>64) value|=words[word+1]<<(64-shift);
    return static_cast<uint32_t>(value)&((uint32_t{1}<<Width)-1);
}

template<size_t Length, unsigned Width, size_t... I>
static inline void short_unpack(const uint8_t* in,uint32_t* out,uint32_t base,
                                std::index_sequence<I...>) {
    if constexpr (Width==0) {
        std::fill_n(out,Length,base);
    } else if constexpr (Width==32) {
        // The payload may start on an odd byte.
        for(size_t i=0;i<Length;++i) {
            uint32_t value;
            std::memcpy(&value,in+4*i,sizeof(value));
            out[i]=value+base;
        }
    } else {
        constexpr size_t bytes=(Length*Width+7)/8;
        const auto words=load_words<bytes>(in,std::make_index_sequence<(bytes+7)/8>{});
        ((out[I]=extract<Width,I>(words)+base),...);
    }
}

// The compiler knows every field offset, extraction mask and store count.
// Selecting Length once per page also lets the loop advance output by a constant.
template<size_t Length,bool FuseBase>
static void short_page(const uint8_t* in,uint32_t base,uint32_t* out) {
    if constexpr (!FuseBase) base=0;
    for(size_t pos=0;pos<1024;pos+=Length) {
        const unsigned width=*in++;
#define SHORT_WIDTH(W) case W: short_unpack<Length,W>(in,out+pos,base,std::make_index_sequence<Length>{}); in+=(Length*W+7)/8; break
        switch(width) {
            SHORT_WIDTH(0);  SHORT_WIDTH(1);  SHORT_WIDTH(2);  SHORT_WIDTH(3);
            SHORT_WIDTH(4);  SHORT_WIDTH(5);  SHORT_WIDTH(6);  SHORT_WIDTH(7);
            SHORT_WIDTH(8);  SHORT_WIDTH(9);  SHORT_WIDTH(10); SHORT_WIDTH(11);
            SHORT_WIDTH(12); SHORT_WIDTH(13); SHORT_WIDTH(14); SHORT_WIDTH(15);
            SHORT_WIDTH(16); SHORT_WIDTH(17); SHORT_WIDTH(18); SHORT_WIDTH(19);
            SHORT_WIDTH(20); SHORT_WIDTH(21); SHORT_WIDTH(22); SHORT_WIDTH(23);
            SHORT_WIDTH(24); SHORT_WIDTH(25); SHORT_WIDTH(26); SHORT_WIDTH(27);
            SHORT_WIDTH(28); SHORT_WIDTH(29); SHORT_WIDTH(30); SHORT_WIDTH(31);
            SHORT_WIDTH(32);
            default: throw std::runtime_error("invalid stored width");
        }
#undef SHORT_WIDTH
    }
}

template<bool ShortKernels,bool FuseBase>
static void decode_page(const uint8_t* in,uint32_t base,uint32_t* out) {
    uint16_t s;
    std::memcpy(&s,in,2);
    in+=2;
    if(!s || s>1024) throw std::runtime_error("invalid stored pack size");
    if constexpr (ShortKernels) {
        switch(s) {
            case 2:  short_page<2,FuseBase>(in,base,out);  break;
            case 4:  short_page<4,FuseBase>(in,base,out);  break;
            case 8:  short_page<8,FuseBase>(in,base,out);  break;
            case 16: short_page<16,FuseBase>(in,base,out); break;
            default: goto generic;
        }
        if constexpr (!FuseBase) for(int i=0;i<1024;++i) out[i]+=base;
        return;
    }
generic:
    for(int i=0;i<1024;i+=s) {
        int len=std::min(int(s),1024-i);
        uint8_t w=*in++;
        if(w>32) throw std::runtime_error("invalid stored width");
        if(len==1024) {
            alignas(64) uint32_t buf[1024];
            std::memcpy(buf,in,128*w);native_unpack(buf,out,w,&base);
            return;
        }
        unpack<FuseBase>(in,len,w,out+i,base);
        in+=(w*len+7)/8;
    }
    if constexpr (!FuseBase) for(int i=0;i<1024;++i) out[i]+=base;
}

extern "C" void DECODER_NAME(const uint8_t* in,uint32_t base,uint32_t* out) {
    switch(::p0_mode) {
        case 0: return decode_page<false,false>(in,base,out);
        case 1: return decode_page<true,false>(in,base,out);
        case 2: return decode_page<false,true>(in,base,out);
        case 3: return decode_page<true,true>(in,base,out);
        default: throw std::runtime_error("unknown FastLanes decode mode");
    }
}
}
