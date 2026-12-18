#include <algorithm>
#include <cstdint>
#include <iostream>
#include <random>
#include <stdexcept>
#include <vector>
#include "page_pack_search.h"
#ifdef FROZEN_HEADER
#undef ENCODING_OPTIMAL_PAGE_PACK_SEARCH_H
#define storage frozen_storage
#include FROZEN_HEADER
#undef storage
#endif

static int checks=0;
static void verify(const std::vector<uint8_t>& y,int last) {
    int n=y.size();
    int maxq=*std::max_element(y.begin(),y.end());
    for (bool padded:{false,true}) {
        int z=padded ? 88 : maxq ? 32-__builtin_clz(static_cast<unsigned>(maxq)) : 0;
        for (bool pow2:{false,true}) {
            int best=0, minimum=INT32_MAX;
            for (int s=1;s<=last;s=pow2 ? 2*s : s+1) {
                int cost=0;
                for (int l=0;l<n;l+=s) {
                    int end=std::min(n,l+s);
                    int b=(end-l)*(*std::max_element(y.begin()+l,y.begin()+end));
                    cost+=z+(padded ? ((b+7)/8)*8 : b);
                }
                if (cost<minimum) { minimum=cost; best=s; }
            }
            auto result=storage::optimal::page_pack_search(y,z,pow2,padded,last);
            if (result!=best) throw std::logic_error("minimum or smallest tie differs");
#ifdef FROZEN_HEADER
            if (padded && result!=frozen_storage::optimal::page_pack_search(y,z,pow2,true,last))
                throw std::logic_error("frozen byte selector differs");
#endif
            ++checks;
        }
    }
}

int main() {
    for (int n=1;n<=8;++n) {
        for (int mask=0;mask<(1<<(2*n));++mask) {
            std::vector<uint8_t> y(n);
            for (int i=0;i<n;++i) y[i]=(mask>>(2*i))&3;
            verify(y,n);
        }
    }
    std::mt19937 rng(20261214);
    for (int i=0;i<256;++i) {
        int n=i<16 ? 1024 : 1+rng()%1024;
        std::vector<uint8_t> y(n);
        for (auto& x:y) x=rng()%65;
        if (i%4==0) std::fill(y.begin()+n/2,y.end(),0);
        verify(y,n);
        verify(y,std::min(n,32));
    }
    verify({1,1,1,1,1,19,1,1},8);
    std::cout<<"PASS "<<checks<<" search cases\n";
}
