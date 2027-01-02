#include "search.hpp"
#include <random>
#include <array>
#include <iostream>
#include <cassert>
thread_local int v3_mode=3;
int main() {
    std::vector<SearchPage> trace;
    prmq_trace=&trace;
    std::mt19937 rng(20270101);
    constexpr int N=1024;
    uint32_t v[N];
    int pairs=0;
    auto verify=[&](int k,int z){
        trace.clear();
        auto x=prmq_select(v,0,k,z);auto y=prmq_select(v,1,k,z);
        assert(x==y && trace.size()==2 && trace[0].s==trace[1].s && trace[0].bits==trace[1].bits);
        ++pairs;
    };
    for (int a=0;a<640;++a) {
        auto draw=[&](int width){return width==32?uint32_t(1)<<31:width?(uint32_t(1)<<(width-1)):0u;};
        int peak=2+rng()%31,low=rng()%peak;
        for(int i=0;i<N;++i)v[i]=draw(rng()%(low+1));
        int x=rng()%512;
        switch(a%10) {
            case 0: v[x]=draw(peak);v[N-1]=draw(low);break;
            case 1: v[x]=draw(peak-1);v[N-1]=draw(peak);break;
            case 2: v[x]=v[N-1]=draw(peak);break;
            case 3: v[x]=v[512+rng()%510]=draw(peak);v[N-1]=draw(low);break;
            case 4: v[512+rng()%510]=draw(peak);v[N-1]=draw(low);break;
            case 5: v[x]=draw(32);v[N-1]=draw(31);break;
            case 6: for(auto &b:v)b=draw(rng()%33);break;
            case 7: for(auto &b:v)b=draw(peak);break;
            case 8: for(auto &b:v)b=0;v[N-1]=draw(peak);break;
            case 9: v[x]=draw(peak);v[700]=draw(peak-1);v[N-1]=draw(peak-2);break;
        }
#ifdef SC_TEST
        verify(1,8);
#else
        verify(2,8);verify(3,32);
#endif
    }
    std::cout<<"PASS "<<pairs<<" paired scalar/SIMD exhaustive checks\n";
}
