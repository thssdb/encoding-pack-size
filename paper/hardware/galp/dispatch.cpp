#include <cstddef>
#include <cstdint>
extern "C" {
size_t galp_encode0(const uint32_t*,unsigned char*,int);
size_t galp_encode1(const uint32_t*,unsigned char*,int);
void galp_decode0(const unsigned char*,size_t,uint32_t*);
void galp_decode1(const unsigned char*,size_t,uint32_t*);
size_t codec_encode(const uint32_t* src,unsigned char* dst,int adaptive,int simd) {
    return (simd?galp_encode1:galp_encode0)(src,dst,adaptive);
}
void codec_decode(const unsigned char* src,size_t bytes,uint32_t* dst,int,int simd) {
    (simd?galp_decode1:galp_decode0)(src,bytes,dst);
}
}
