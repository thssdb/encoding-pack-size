#include <algorithm>
#include <cstdint>
#include "src/engine/kernels.cuh"
#include "src/flsgpu/prmq_gpu.cuh"
#include "frame.hpp"

using DColumn=flsgpu::device::ALPExtendedColumn<float>;
using F=flsgpu::device::ALPFunctor<float,1>;
using P=flsgpu::device::NaiveALPExceptionPatcher<float,1,1>;
using Fixed=flsgpu::device::ALPDecompressor<float,1,
    flsgpu::device::BitUnpackerStatefulBranchless<float,1,1,F>,P,DColumn>;
using Adaptive=flsgpu::device::PruneALPDecompressor;

// Same per-lane decoder, same grid: use one active thread per warp to execute
// all 32 logical lanes. The official block-to-vector map remains unchanged.
template<class Decoder> __global__ void serialized_lanes(DColumn c,float *out) {
    unsigned lane=threadIdx.x&31u;
    if(lane) return;
    unsigned page=(blockIdx.x*blockDim.x+threadIdx.x)/32;
    for(unsigned l=0;l<32;++l) {
        Decoder dec(c,page,l);
        for(unsigned j=0;j<32;++j) dec.unpack_next_into(out+page*1024+l+j*32);
    }
}

struct Buffers {
    unsigned char* input{};
    float *output{}, *fractions{};
    int32_t *factors{};
    Buffers() {
        CUDA_SAFE_CALL(cudaMalloc(&input,galp_frame::capacity+512));
        CUDA_SAFE_CALL(cudaMemset(input,0,galp_frame::capacity+512));
        CUDA_SAFE_CALL(cudaMalloc(&output,32768*sizeof(float)));
        CUDA_SAFE_CALL(cudaMalloc(&factors,sizeof(alp::Constants<float>::FACT_ARR)));
        CUDA_SAFE_CALL(cudaMemcpy(factors,alp::Constants<float>::FACT_ARR,sizeof(alp::Constants<float>::FACT_ARR),cudaMemcpyHostToDevice));
        CUDA_SAFE_CALL(cudaMalloc(&fractions,sizeof(alp::Constants<float>::FRAC_ARR)));
        CUDA_SAFE_CALL(cudaMemcpy(fractions,alp::Constants<float>::FRAC_ARR,sizeof(alp::Constants<float>::FRAC_ARR),cudaMemcpyHostToDevice));
    }
    ~Buffers() { cudaFree(input); cudaFree(output); cudaFree(fractions); cudaFree(factors); }
};

template<class T> T* device_view(T* field,const unsigned char* host,unsigned char* device) {
    return reinterpret_cast<T*>(device+(reinterpret_cast<const unsigned char*>(field)-host));
}
template<class Decoder> void launch(int parallel,DColumn column,float *out) {
#ifdef HARDWARE_TAIL
    const int blocks=1, threads=32*galp_frame::pages;
#else
    ThreadblockMapping<float> mapping(1,galp_frame::pages);
    const auto blocks=mapping.n_blocks;
    const auto threads=mapping.N_THREADS_PER_BLOCK;
#endif
    if(parallel) {
        kernels::device::decompress_column<float,1,1,Decoder,DColumn>
            <<<blocks,threads>>>(column,out);
    } else {
        serialized_lanes<Decoder><<<blocks,threads>>>(column,out);
    }
}
extern "C" void codec_cuda_decode(const unsigned char* src,size_t bytes,uint32_t* dst,int adaptive,int simd) {
#ifdef HARDWARE_TAIL
    galp_frame::n = batch_pages * 1024;
#endif
    static thread_local Buffers b;
    auto h=galp_frame::read(src,bytes);
    auto hp=h.ffor.bp;
    auto to_device=[&](auto *p){return device_view(p,src,b.input);};
    DColumn c{};
    c.n_values=galp_frame::n; c.ffor.n_values=galp_frame::n;
    c.ffor.bp={galp_frame::n,galp_frame::pages,to_device(hp.packed_array),
               to_device(hp.bit_widths),to_device(hp.vector_offsets)};
    c.ffor.bases=to_device(h.ffor.bases);
    c.factors=b.factors;c.fractions=b.fractions;
    c.fraction_indices=to_device(h.fraction_indices);c.factor_indices=to_device(h.factor_indices);
    c.n_exceptions=h.n_exceptions;c.exceptions_offsets=to_device(h.exceptions_offsets);
    c.exceptions=to_device(h.exceptions);c.positions=to_device(h.positions);c.offsets_counts=to_device(h.offsets_counts);
    CUDA_SAFE_CALL(cudaMemcpy(b.input,src,bytes,cudaMemcpyHostToDevice));
    if(adaptive) launch<Adaptive>(simd,c,b.output);else launch<Fixed>(simd,c,b.output);
    CUDA_SAFE_CALL(cudaGetLastError());
    CUDA_SAFE_CALL(cudaMemcpy(dst,b.output,galp_frame::n*sizeof(float),cudaMemcpyDeviceToHost));
}
