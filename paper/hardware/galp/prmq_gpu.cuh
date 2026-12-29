#pragma once
#include "alp.cuh"

namespace flsgpu { namespace device {
// Implements the official decompressor iterator interface for variable packs.
// Each warp still materializes a full 1024-value vector with the ALP exception patcher.
struct PruneALPDecompressor {
    using Column = ALPExtendedColumn<float>;
    const uint32_t *words;
    const uint32_t step;
    uint32_t index;
    ALPFunctor<float,1> process;
    NaiveALPExceptionPatcher<float,1,1> patcher;
    __device__ __forceinline__ PruneALPDecompressor(Column c,vi_t vector,lane_t lane)
        : words(c.ffor.bp.packed_array + c.ffor.bp.vector_offsets[vector]),
          step(words[0]), index(lane),
          process(c.ffor.bases+vector,c.factors,c.factor_indices+vector,c.fractions,c.fraction_indices+vector),
          patcher(c,vector,lane) {}
    __device__ __forceinline__ void unpack_next_into(float *out) {
        uint32_t group=index/step, local=index-group*step;
        uint32_t rec=words[1+group], width=rec&255u;
        uint32_t residual=0;
        if(width) {
            uint32_t bit=local*width, shift=bit&31;
            const uint32_t *p=words+(rec>>8)+(bit>>5);
            residual=*p>>shift;
            if(shift+width>32) residual|=p[1]<<(32-shift);
            if(width<32) residual&=(1u<<width)-1;
        }
        out[0]=process(residual,0);
        patcher.patch_if_needed(out);
        index+=32;
    }
};
}}
