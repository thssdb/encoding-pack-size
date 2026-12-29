#pragma once
// Hook the adaptive branch of FastLanes' INT32 FFOR expression without changing
// its object layout, the materializer or the compressed stream.
#include <cstdint>
#include <cstring>
#include <stdexcept>
extern thread_local int v3_mode;
extern thread_local unsigned* route_counts;
extern "C" void short_decode(const uint8_t*,uint32_t,uint32_t*,int);
extern "C" void dense_decode(const uint8_t*,uint32_t,uint32_t*,int);
extern "C" void interleave_decode(const uint8_t* const*,const uint32_t*,uint32_t* const*,int,int);
extern "C" void p0_vector_decode(const uint8_t*,uint32_t,uint32_t*);
extern "C" void p0_scalar_decode(const uint8_t*,uint32_t,uint32_t*);

namespace fastlanes::prmq_batch {
using Op = dec_unffor_opr<uint32_t>;
struct Pending {
    const Op* owner;
    const uint8_t* payload[4];
    uint32_t* current;
    n_t start;
    unsigned next,count;
    alignas(64) uint32_t values[3][1024];
};
static thread_local Pending pending{};
inline unsigned length(const uint8_t* p) {
    uint16_t s;
    std::memcpy(&s,p,2);
    return s;
}
// One expression per row group. Its materializer always requests vectors in
// order, starting at zero. No pending result survives a new traversal.
inline bool batch(Op& op,n_t idx,unsigned s,const uint8_t* p,uint32_t base,bool simd,int mode) {
    auto& c=pending;
    if(idx && c.owner==&op && c.next<c.count && idx==c.start+c.next && p==c.payload[c.next]) {
        c.current=c.values[c.next-1];
        ++c.next;
        return true;
    }
    c.owner=nullptr;
    c.count=0;
    auto& bits=op.bitpacked_segment_view;
    auto& bases=op.base_segment_view;
    auto& widths=op.bw_segment_view;
    const unsigned width=mode>=4?4:2;
    // The final group of fewer than four pages may still contain a pair.
    const auto end=get_size(bits.entry_point_view);
    if(idx+1>=end) return false;
    uint32_t base_arr[4]={base};
    c.payload[0]=p;
    unsigned n=1;
    for(;n<width && idx+n<end;++n) {
        const n_t j=idx+n;
        const auto* ptr=reinterpret_cast<const uint8_t*>(bits.data_span.data())+get_offset(bits.entry_point_view,j);
        if(length(ptr)!=s || widths.data_span[get_offset(widths.entry_point_view,j)]!=std::byte{255}) break;
        c.payload[n]=ptr;
        std::memcpy(&base_arr[n],bases.data_span.data()+get_offset(bases.entry_point_view,j),4);
    }
    if(n<2) return false;
    if(n==3) n=2;
    uint32_t* dst[]={op.unffored_data,c.values[0],c.values[1],c.values[2]};
    interleave_decode(c.payload,base_arr,dst,simd,n);
    c.owner=&op;c.current=op.unffored_data;c.start=idx;c.next=1;c.count=n;
    if(route_counts) ++route_counts[n==2?1:2];
    return true;
}
inline void decode(Op& op,n_t idx,const uint8_t* p,uint32_t base) {
    const bool simd=prmq_fls_hook::simd;
    const int mode=v3_mode;
    const unsigned s=length(p);
    if(mode>=2 && idx==0)pending.owner=nullptr;
    if(s==2||s==4||s==8) {
        if(mode>=2 && batch(op,idx,s,p,base,simd,mode))return;
        return short_decode(p,base,op.unffored_data,simd);
    }
    if(mode>=2)pending.owner=nullptr;
    // Scalar control keeps the old fused scalar code for all pack lengths.
    if((mode&1) && simd && s>=8 && s<1024) {
        if(route_counts)++route_counts[0];
        return dense_decode(p,base,op.unffored_data,1);
    }
    if(simd) p0_vector_decode(p,base,op.unffored_data);
    else p0_scalar_decode(p,base,op.unffored_data);
}
} // namespace fastlanes::prmq_batch
