// Reuse the mixed-width four-pack and eight-value AVX2 kernels from v2.
#define short_decode __attribute__((internal_linkage)) included_v2_decode
#include "short.cpp"
#undef short_decode

namespace {
inline unsigned page_size(const uint8_t* src) {
    uint16_t s;
    std::memcpy(&s,src,sizeof(s));
    return s;
}

void dense_scalar(const uint8_t* src,unsigned count,unsigned width,uint32_t base,uint32_t* out) {
    uint64_t word=0;
    unsigned bits=0;
    const uint32_t mask=width_mask(width);
    for(unsigned i=0;i<count;++i) {
        while(bits<width) { word|=uint64_t(*src++)<<bits; bits+=8; }
        out[i]=(uint32_t(word)&mask)+base;
        word>>=width;
        bits-=width;
    }
}

#if defined(__AVX2__)
template<bool High>
void dense_groups(const uint8_t* src,unsigned count,unsigned width,uint32_t base,
                  unsigned following,uint32_t* out) {
    const auto& control=shuffle_by_width[width];
    const auto pick=_mm256_load_si256(reinterpret_cast<const __m256i*>(control.bytes.data()));
    const auto shifts=_mm256_load_si256(reinterpret_cast<const __m256i*>(control.shifts.data()));
    const auto mask=_mm256_set1_epi32(width_mask(width)), add=_mm256_set1_epi32(base);
    const unsigned span=16+(High?width/2:0);
    auto eight=[&](const uint8_t* in,uint32_t* dst) {
        auto words=_mm256_broadcastsi128_si256(_mm_loadu_si128(reinterpret_cast<const __m128i*>(in)));
        if constexpr(High) {
            const auto hi=_mm_loadu_si128(reinterpret_cast<const __m128i*>(in+width/2));
            words=_mm256_inserti128_si256(words,hi,1);
        }
        const auto v=_mm256_srlv_epi32(_mm256_shuffle_epi8(words,pick),shifts);
        _mm256_storeu_si256(reinterpret_cast<__m256i*>(dst),_mm256_add_epi32(_mm256_and_si256(v,mask),add));
    };
    // Every remaining pack supplies at least its width header. For the last
    // wide load, pad locally if its required bytes exceed the readable suffix.
    unsigned bytes=(count*width+7)/8;
    while(count>=8 && bytes+following>=span) {
        eight(src,out);
        out+=8; src+=width; count-=8; bytes-=width;
    }
    if(count>=8) {
        alignas(32) uint8_t padded[64]{};
        std::memcpy(padded,src,bytes);
        unsigned used=0;
        do {
            eight(padded+used,out);
            out+=8; used+=width; count-=8;
        } while(count>=8);
        src+=used;
    }
    dense_scalar(src,count,width,base,out);
}
#endif

template<bool Vector>
void unpack_general(const uint8_t* src,unsigned n,unsigned w,uint32_t base,
                    unsigned following,uint32_t* out) {
    if(w==0) {std::fill_n(out,n,base);return;}
    // Keep the v1 fused raw-word and vertical-block algorithms for all pages.
    if(w==32) {
        for(unsigned i=0;i<n;++i) {
            uint32_t delta;
            std::memcpy(&delta,src+4*i,sizeof(delta));
            out[i]=delta+base;
        }
        return;
    }
    const uint32_t mask=width_mask(w);
    while(n>=128) {
        uint32_t words[32][4];
        std::memcpy(words,src,16*w);
        for(unsigned row=0;row<32;++row) {
            const unsigned pos=row*w, wi=pos/32, sh=pos%32;
            for(unsigned lane=0;lane<4;++lane) {
                uint32_t x=words[wi][lane]>>sh;
                if(sh+w>32) x|=words[wi+1][lane]<<(32-sh);
                out[4*row+lane]=(x&mask)+base;
            }
        }
        src+=16*w; out+=128; n-=128;
    }
#if defined(__AVX2__)
    if constexpr(Vector) if(n>=8 && w<=25) {
        if(w<=16) dense_groups<false>(src,n,w,base,following,out);
        else dense_groups<true>(src,n,w,base,following,out);
        return;
    }
#endif
    dense_scalar(src,n,w,base,out);
}

template<bool Vector>
void general_page(const uint8_t* page,uint32_t base,uint32_t* out) {
    const unsigned size=page_size(page);
    if(!size || size>=1024)throw std::logic_error("unsupported dense pack size");
    const unsigned packs=(1023/size)+1;
    const uint8_t* src=page+2;
    unsigned left=1024;
    for(unsigned i=0;i<packs;++i) {
        const unsigned n=std::min(size,left),w=*src++;
        if(w>32)throw std::runtime_error("invalid stored width");
        unpack_general<Vector>(src,n,w,base,packs-i-1,out);
        src+=(n*w+7)/8;
        out+=n;left-=n;
    }
}

template<unsigned S,unsigned Pages,bool Vector,bool Interior>
void interleave_part(std::array<const uint8_t*,Pages>& next,const uint32_t* base,
                     uint32_t* const* out,unsigned first,unsigned end) {
    constexpr unsigned batch=(S==8)?1:4;
    for(unsigned i=first;i<end;i+=batch) {
        std::array<std::array<Pack,batch>,Pages> packs;
        // Load one width from every page before following the next
        // variable-length pointer on any page. Page writes stay contiguous.
        #pragma clang loop unroll(full)
        for(unsigned j=0;j<batch;++j) {
            #pragma clang loop unroll(full)
            for(unsigned p=0;p<Pages;++p) packs[p][j]=read_pack<S>(next[p]);
        }
        #pragma clang loop unroll(full)
        for(unsigned p=0;p<Pages;++p) {
            uint32_t* dst=out[p]+i*S;
#if defined(__AVX2__)
            if constexpr(Vector) {
                if constexpr(S==8) shuffle_eight<Interior>(packs[p][0],base[p],dst,1024/S-i-1);
                else mixed_four<S,Interior>(packs[p],base[p],dst);
            } else
#endif
            for(unsigned j=0;j<batch;++j) scalar_fields<S,Interior>(packs[p][j],base[p],dst+j*S);
        }
    }
}

template<unsigned S,unsigned Pages,bool Vector>
void interleaved(const uint8_t* const* page,const uint32_t* base,uint32_t* const* dst) {
    std::array<const uint8_t*,Pages> next;
    for(unsigned p=0;p<Pages;++p) {
        if(page_size(page[p])!=S)throw std::logic_error("unequal interleaved pack sizes");
        next[p]=page[p]+2;
    }
    constexpr unsigned total=1024/S,tail=(S==8)?16:8;
    interleave_part<S,Pages,Vector,true>(next,base,dst,0,total-tail);
    interleave_part<S,Pages,Vector,false>(next,base,dst,total-tail,total);
}

template<unsigned Pages,bool Vector>
void select_interleaved(const uint8_t* const* page,const uint32_t* base,uint32_t* const* dst) {
    switch(page_size(page[0])) {
        case 2: return interleaved<2,Pages,Vector>(page,base,dst);
        case 4: return interleaved<4,Pages,Vector>(page,base,dst);
        case 8: return interleaved<8,Pages,Vector>(page,base,dst);
        default: throw std::logic_error("unsupported interleaved pack size");
    }
}
}

extern "C" void dense_decode(const uint8_t* page,uint32_t base,uint32_t* dst,int simd) {
    if(simd)general_page<true>(page,base,dst);
    else general_page<false>(page,base,dst);
}
extern "C" void interleave_decode(const uint8_t* const* page,const uint32_t* base,
                                  uint32_t* const* dst,int simd,int count) {
    if(count==2) {
        if(simd)return select_interleaved<2,true>(page,base,dst);
        return select_interleaved<2,false>(page,base,dst);
    }
    if(count==4) {
        if(simd)return select_interleaved<4,true>(page,base,dst);
        return select_interleaved<4,false>(page,base,dst);
    }
    throw std::logic_error("unsupported interleaved page count");
}
