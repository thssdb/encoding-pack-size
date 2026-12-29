#pragma once
#include <cstddef>
#include <cstdint>
namespace prmq_fls_hook {extern thread_local bool adaptive, simd;}
#define DECLARE_VARIANT(ns) namespace ns { \
  std::size_t encode(const uint32_t*,uint32_t,uint8_t*); \
  void decode(const uint8_t*,uint32_t,uint32_t*); \
  void native_pack(const uint32_t*,uint32_t*,uint8_t,const uint32_t*); \
  void native_unpack(const uint32_t*,uint32_t*,uint8_t,const uint32_t*); }
DECLARE_VARIANT(prmq_fl_scalar)
DECLARE_VARIANT(prmq_fl_vector)
#undef DECLARE_VARIANT
