#include <cstdint>
thread_local int p0_mode=3;
thread_local int v2_mode=3;
#ifndef FL_PATH
extern thread_local int v3_mode;
extern "C" int selected_search(const uint32_t*,int,int,int);
extern "C" int v2_select(const uint32_t*,int,int,int);
extern "C" int prmq_select(const uint32_t* x,int v,int k,int z) {
    if(!v3_mode)return v2_select(x,v,k,z);
    return selected_search(x,v,k,z);
}
#endif
