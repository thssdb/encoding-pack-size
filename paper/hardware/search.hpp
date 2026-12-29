#pragma once
#include <cstdint>
#include <vector>
#include <array>
struct SearchPage {
    std::array<uint32_t,1024> values;
    int kind,z,s,bits,visited;
};
// When enabled, validate the actual encoder's input and decision by enumeration.
// The timed path leaves this null and never consults a cached decision.
extern thread_local std::vector<SearchPage>* prmq_trace;
extern "C" int prmq_select(const uint32_t*,int simd,int kind,int header_bits);
extern thread_local bool prmq_scalar_search;
