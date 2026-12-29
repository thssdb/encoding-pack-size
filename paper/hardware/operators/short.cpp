// Decode dense FastLanes subpacks directly from the original interleaved
// [width,payload] stream. Each page contains 1024 uint32 values.
#include <algorithm>
#include <array>
#include <bit>
#include <cstdint>
#include <cstring>
#include <stdexcept>
#if defined(__AVX2__)
#include <immintrin.h>
#endif

namespace {
static_assert(std::endian::native==std::endian::little);

struct Pack {
    const uint8_t* data;
    unsigned width;
    unsigned bytes;
};

template<unsigned S>
inline Pack read_pack(const uint8_t*& in) {
    const unsigned w=*in++;
    if (w>32) throw std::runtime_error("invalid FastLanes width");
    const unsigned bytes=(S*w+7)/8;
    Pack pack{in,w,bytes};
    in+=bytes;
    return pack;
}

inline uint64_t load64(const uint8_t* p) {
    uint64_t v;
    std::memcpy(&v,p,8);
    return v;
}

// For a possibly final pack, read only bytes inside its payload. The fixed
// copies let clang inline the load on x86, including odd lengths.
inline uint64_t load_tail(const uint8_t* p,unsigned n) {
    if (n>=8) return load64(p);
    uint64_t v=0;
    if(n&4) { uint32_t a; std::memcpy(&a,p,4); v=a; p+=4; }
    if(n&2) { uint16_t a; std::memcpy(&a,p,2); v|=uint64_t(a)<<(8*(n&4)); p+=2; }
    if(n&1) v|=uint64_t(*p)<<(8*(n&6));
    return v;
}

template<bool Interior>
inline uint64_t load_payload(const uint8_t* p,unsigned available) {
    if constexpr (Interior) return load64(p);
    return load_tail(p,available);
}

inline uint32_t width_mask(unsigned w) {return static_cast<uint32_t>((uint64_t{1}<<w)-1);}

template<unsigned S,bool Interior>
inline void scalar_fields(Pack p,uint32_t base,uint32_t* dst) {
    const uint32_t mask=width_mask(p.width);
    if (p.bytes<=8 && (S==2 || (S==4 && p.width<=16))) {
        uint64_t word=load_payload<Interior>(p.data,p.bytes);
        for(unsigned i=0;i<S;++i) {
            dst[i]=base+(static_cast<uint32_t>(word)&mask); word>>=p.width;
        }
        return;
    }
    for(unsigned i=0;i<S;++i) {
        const unsigned bit=i*p.width,off=bit/8;
        const uint64_t word=load_payload<Interior>(p.data+off,p.bytes-off);
        dst[i]=base+(static_cast<uint32_t>(word>>(bit%8))&mask);
    }
}

#if defined(__AVX2__)
inline __m256i pair_fields(__m256i word,__m256i widths,__m256i masks) {
    // One 64-bit lane per pack; each lane produces two consecutive uint32s.
    const auto high=_mm256_slli_epi64(_mm256_srlv_epi64(word,widths),32);
    return _mm256_and_si256(_mm256_blend_epi32(word,high,0xaa),masks);
}

template<unsigned S,bool Interior>
inline void mixed_four(const std::array<Pack,4>& p,uint32_t base,uint32_t* out) {
    if constexpr(S==4) {
        if (p[0].width>16 || p[1].width>16 || p[2].width>16 || p[3].width>16) {
            for(unsigned j=0;j<4;++j) scalar_fields<S,Interior>(p[j],base,out+j*S);
            return;
        }
    }
    const auto word=_mm256_setr_epi64x(load_payload<Interior>(p[0].data,p[0].bytes),
                                      load_payload<Interior>(p[1].data,p[1].bytes),
                                      load_payload<Interior>(p[2].data,p[2].bytes),
                                      load_payload<Interior>(p[3].data,p[3].bytes));
    const auto widths=_mm256_setr_epi64x(p[0].width,p[1].width,p[2].width,p[3].width);
    const auto one=_mm256_set1_epi64x(1);
    const auto mask64=_mm256_sub_epi64(_mm256_sllv_epi64(one,widths),one);
    const auto masks=_mm256_shuffle_epi32(mask64,_MM_SHUFFLE(2,2,0,0));
    const auto add=_mm256_set1_epi32(base);
    auto ab=_mm256_add_epi32(pair_fields(word,widths,masks),add);
    if constexpr(S==2) {
        _mm256_storeu_si256(reinterpret_cast<__m256i*>(out),ab);
    } else {
        const auto upper=_mm256_srlv_epi64(word,_mm256_add_epi64(widths,widths));
        auto cd=_mm256_add_epi32(pair_fields(upper,widths,masks),add);
        const auto even=_mm256_unpacklo_epi64(ab,cd);
        const auto odd=_mm256_unpackhi_epi64(ab,cd);
        _mm256_storeu_si256(reinterpret_cast<__m256i*>(out),_mm256_permute2x128_si256(even,odd,0x20));
        _mm256_storeu_si256(reinterpret_cast<__m256i*>(out+8),_mm256_permute2x128_si256(even,odd,0x31));
    }
}

struct alignas(32) Shuffle {
    std::array<uint8_t,32> bytes{};
    std::array<uint32_t,8> shifts{};
};
constexpr auto shuffle_by_width=[] {
    std::array<Shuffle,26> table{};
    for(unsigned w=0;w<table.size();++w) {
        for(unsigned k=0;k<8;++k) {
            const unsigned bit=k*w,offset=bit/8;
            const unsigned origin=(k>=4 && w>16)?(4*w)/8:0;
            table[w].shifts[k]=bit%8;
            for(unsigned b=0;b<4;++b) {
                const bool needed=b<(w+bit%8+7)/8;
                table[w].bytes[4*k+b]=needed?uint8_t(offset-origin+b):uint8_t(0x80);
            }
        }
    }
    return table;
}();

template<bool Interior>
inline void shuffle_eight(Pack p,uint32_t base,uint32_t* out,unsigned following) {
    if(p.width>25) { scalar_fields<8,Interior>(p,base,out); return; }
    // 16 following headers guarantee a wide load in the hot body, even when
    // subsequent payloads are empty. Pad the final iterations locally.
    alignas(32) uint8_t padded[32];
    const uint8_t* src=p.data;
    if constexpr(!Interior) {
        const unsigned span=16+(p.width>16?p.width/2:0);
        if(p.bytes+following<span) {
            std::memset(padded,0,sizeof(padded));
            std::memcpy(padded,p.data,p.bytes);
            src=padded;
        }
    }
    const auto lo=_mm_loadu_si128(reinterpret_cast<const __m128i*>(src));
    auto words=_mm256_broadcastsi128_si256(lo);
    if(p.width>16) {
        const auto hi=_mm_loadu_si128(reinterpret_cast<const __m128i*>(src+p.width/2));
        words=_mm256_inserti128_si256(words,hi,1);
    }
    const auto& ctl=shuffle_by_width[p.width];
    const auto pick=_mm256_load_si256(reinterpret_cast<const __m256i*>(ctl.bytes.data()));
    const auto shifts=_mm256_load_si256(reinterpret_cast<const __m256i*>(ctl.shifts.data()));
    const auto shifted=_mm256_srlv_epi32(_mm256_shuffle_epi8(words,pick),shifts);
    const auto values=_mm256_and_si256(shifted,_mm256_set1_epi32(width_mask(p.width)));
    _mm256_storeu_si256(reinterpret_cast<__m256i*>(out),_mm256_add_epi32(values,_mm256_set1_epi32(base)));
}
#endif

template<unsigned S,bool SIMD,bool Interior>
void part(const uint8_t*& in,uint32_t* out,int packs,uint32_t base) {
    if constexpr (S==8) {
        for(int g=0;g<packs;++g) {
            auto p=read_pack<8>(in);
#if defined(__AVX2__)
            if constexpr (SIMD) shuffle_eight<Interior>(p,base,out+8*g,unsigned(packs-1-g));
            else
#endif
            scalar_fields<8,Interior>(p,base,out+8*g);
        }
    } else {
        for(int g=0;g<packs;g+=4) {
            std::array<Pack,4> p{read_pack<S>(in),read_pack<S>(in),
                                 read_pack<S>(in),read_pack<S>(in)};
#if defined(__AVX2__)
            if constexpr (SIMD) mixed_four<S,Interior>(p,base,out+S*g);
            else
#endif
            for(unsigned j=0;j<4;++j) scalar_fields<S,Interior>(p[j],base,out+S*(g+j));
        }
    }
}

template<unsigned S,bool SIMD>
void decode(const uint8_t* in,uint32_t base,uint32_t* out) {
    constexpr int tail=S==8?16:8;
    constexpr int body=1024/S-tail;
    part<S,SIMD,true>(in,out,body,base);
    part<S,SIMD,false>(in,out+body*S,tail,base);
}
template<bool SIMD>
void dispatch(unsigned s,const uint8_t* in,uint32_t base,uint32_t* out) {
    switch(s) {
        case 2: return decode<2,SIMD>(in,base,out);
        case 4: return decode<4,SIMD>(in,base,out);
        case 8: return decode<8,SIMD>(in,base,out);
        default: throw std::runtime_error("unsupported short pack length");
    }
}
}
extern "C" void short_decode(const uint8_t* page,uint32_t base,uint32_t* out,int simd) {
    const unsigned s=unsigned(page[0])+256*unsigned(page[1]);
    if(simd) return dispatch<true>(s,page+2,base,out);
    return dispatch<false>(s,page+2,base,out);
}
