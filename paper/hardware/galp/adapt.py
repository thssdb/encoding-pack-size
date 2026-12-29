from pathlib import Path
import sys
root=Path(sys.argv[1])
def sub(path,old,new,count=1):
    p=root/path
    s=p.read_text()
    if s.count(old)!=count: raise SystemExit(f"Unexpected upstream code in {p}: {old[:65]}")
    p.write_text(s.replace(old,new))
a='src/alp/alp-bindings.cu'
sub(a,'#include "rd.hpp"','#include "rd.hpp"\n#include "prmq_galp.hpp"')
sub(a,'    fls::ffor(reinterpret_cast<UINT_T *>(encoded_array), packed_array,\n              bit_widths[vi], &bases[vi]);','''    const size_t word_start = v_packed_array.size();
    bool selected = false;
    if constexpr (std::is_same_v<T, float>) {
      if (alp::prmq_enabled) {
        alp::pack_variable(encoded_array, bases[vi], v_packed_array);
        selected = true;
      }
    }
    if (!selected) {
      fls::ffor(reinterpret_cast<UINT_T *>(encoded_array), packed_array,
                bit_widths[vi], &bases[vi]);
    }''')
sub(a,'    v_packed_array.insert(v_packed_array.end(), packed_array,\n                          packed_array + compressed_values_size);','''    if (selected) {
      compressed_values_size = v_packed_array.size() - word_start;
      bit_widths[vi] = alp::prmq_marker;
    } else {
      v_packed_array.insert(v_packed_array.end(), packed_array,
                            packed_array + compressed_values_size);
    }''')
sub(a,'alp::get_bytes_vector_compressed_size_without_overhead<T>(\n            bit_widths[vi], counts[vi]);','compressed_values_size * sizeof(UINT_T) + counts[vi] * (sizeof(T) + sizeof(uint16_t));')
sub(a,'    generated::falp::fallback::scalar::falp(','    bool selected = false;\n    if constexpr (std::is_same_v<T,float>) {\n      if (column.ffor.bp.bit_widths[vi] == alp::prmq_marker) {\n        alp::decode_variable(column.ffor.bp.packed_array + column.ffor.bp.vector_offsets[vi], column.ffor.bases[vi], c_output_array, column.factor_indices[vi], column.fraction_indices[vi]);\n        selected = true;\n      }\n    }\n    if (!selected) generated::falp::fallback::scalar::falp(',2)
# Keep host headers compilable by the standard C++ compiler with no CUDA SDK.
sub('src/alp/alp-bindings.cuh','#include "../flsgpu/flsgpu-api.cuh"','#ifdef GALP_HOST_ONLY\n#include "../flsgpu/structs.cuh"\n#else\n#include "../flsgpu/flsgpu-api.cuh"\n#endif')
sub('src/flsgpu/structs.cuh','#include "host-utils.cuh"','''#ifdef GALP_HOST_ONLY
#define __device__
#define __forceinline__ inline
template<class T> class GPUArray { public: GPUArray(size_t,const T*); GPUArray(size_t,size_t,const T*); T* release(); };
template<class T> void free_device_pointer(T*&);
#else
#include "host-utils.cuh"
#endif''')
# Official converter releases these allocations through delete[].
sroot='src/flsgpu/structs.cuh'
sub(sroot,'reinterpret_cast<T *>(malloc(sizeof(T) * n_exceptions))','new T[n_exceptions]')
sub(sroot,'reinterpret_cast<uint16_t *>(malloc(sizeof(uint16_t) * n_exceptions))','new uint16_t[n_exceptions]')
sub(sroot,'reinterpret_cast<uint16_t *>(\n        malloc(sizeof(uint16_t) * ffor.get_n_vecs() * N_LANES))','new uint16_t[ffor.get_n_vecs() * N_LANES]')
# Use the same explicitly modulo-2^32 product as generated upstream FALP and ALPFunctor.
sub('src/alp/decoder.hpp','const PT decoded_value = encoded_value *','if constexpr (std::is_same_v<PT, float>) return PT(int32_t(uint32_t(encoded_value) * uint32_t(Constants<PT>::FACT_ARR[factor]))) * Constants<PT>::FRAC_ARR[exponent];\n\t\tconst PT decoded_value = encoded_value *')
p='src/alp/encoder.hpp'
sub(p,'int8_t factor_idx = exp_ref;', 'int8_t factor_idx = std::min<int>(exp_ref, std::size(Constants<PT>::FACT_ARR) - 1);')
sub(p,'if constexpr (SAFE) {','if constexpr (std::is_same_v<PT,float>) {\n            if (!(tmp_encoded_value >= -2147483648.f && tmp_encoded_value < 2147483648.f)) return INT32_MIN;\n        } else if constexpr (SAFE) {')
sub(p,'return static_cast<ST>(tmp_encoded_value);','if constexpr (std::is_same_v<PT,float>) if (!(tmp_encoded_value >= -2147483648.f && tmp_encoded_value < 2147483648.f)) return INT32_MIN;\n        return static_cast<ST>(tmp_encoded_value);')
sub(a,'  std::memcpy(exceptions, v_exceptions.data(),','  if (!v_exceptions.empty()) std::memcpy(exceptions, v_exceptions.data(),')
sub(a,'  std::memcpy(positions, v_positions.data(),','  if (!v_positions.empty()) std::memcpy(positions, v_positions.data(),')
