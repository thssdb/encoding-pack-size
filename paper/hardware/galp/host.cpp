#include <algorithm>
#include <iterator>
#include "alp/alp-bindings.cuh"
#include "alp/decoder.hpp"
#include "alp/prmq_galp.hpp"
#include "frame.hpp"
extern "C" size_t GALP_ENCODE(const uint32_t *src,unsigned char *dst,int adaptive) {
#ifdef HARDWARE_TAIL
    galp_frame::n = batch_pages * 1024;
#endif
    alp::prmq_enabled=adaptive;
    alp::prmq_simd=GALP_SIMD;
    auto col=alp::encode(reinterpret_cast<const float*>(src),galp_frame::n);
    auto ext=col.create_extended_column();
    galp_frame::Cursor cur{dst,galp_frame::capacity};
    cur.column<true>(ext);
    flsgpu::host::free_column(ext);
    flsgpu::host::free_column(col);
    return cur.pos;
}
extern "C" void GALP_DECODE(const unsigned char* src,size_t bytes,uint32_t* dst) {
#ifdef HARDWARE_TAIL
    galp_frame::n = batch_pages * 1024;
#endif
    auto col=galp_frame::read(src,bytes);
    alp::decode(col,reinterpret_cast<float*>(dst));
}
