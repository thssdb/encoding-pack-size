#include "search.hpp"
#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#ifdef __AVX2__
#include <immintrin.h>
#endif
thread_local std::vector<SearchPage>* prmq_trace=nullptr;
thread_local bool prmq_scalar_search=false;
namespace {
constexpr int N=1024;
inline int bw(uint32_t x) {return x?32-__builtin_clz(x):0;}
struct Plan {
    int count,block,tail,tailblock;
    constexpr Plan(int n=1) :count((N+n-1)/n),block(1<<(31-__builtin_clz(unsigned(n)))),
        tail(N-(count-1)*n),tailblock(1<<(31-__builtin_clz(unsigned(tail)))){}
};
struct Plans {
    Plan p[N+1];
    constexpr Plans():p{} {for(int i=1;i<=N;i++)p[i]=Plan(i);}
};
constexpr Plans table{};
// Physical cost in bits, including the short final pack's actual rounding.
template<int K> inline int body(int n,int w) {
    if constexpr(K==1) return w==32?32*n:128*((((n+3)>>2)*w+31)>>5);
    if constexpr(K==2) return (n*w+7)&~7;
    if constexpr(K==3) return (n*w+31)&~31;
    return n*w;
}
#ifdef __AVX2__
// Dropping the bit immediately below the leading one prevents FP32 rounding
// across a power of two. Values with bit 31 set map to INT_MIN, exponent 31.
inline __m256i widths(__m256i x) {
    const auto y=_mm256_min_epu32(_mm256_andnot_si256(_mm256_srli_epi32(x,1),x),_mm256_set1_epi32(INT32_MIN));
    auto exp=_mm256_srli_epi32(_mm256_castps_si256(_mm256_cvtepi32_ps(y)),23);
    exp=_mm256_and_si256(exp,_mm256_set1_epi32(255));
    return _mm256_max_epi32(_mm256_sub_epi32(exp,_mm256_set1_epi32(126)),_mm256_setzero_si256());
}
inline __m256i wload(const uint32_t *p){return widths(_mm256_loadu_si256((const __m256i*)p));}
inline void init32(const uint32_t *x,uint8_t *out) {
    auto a=_mm256_packs_epi32(wload(x),wload(x+8));
    auto b=_mm256_packs_epi32(wload(x+16),wload(x+24));
    auto bytes=_mm256_packus_epi16(a,b);
    _mm256_store_si256((__m256i*)out,_mm256_permutevar8x32_epi32(bytes,_mm256_setr_epi32(0,4,1,5,2,6,3,7)));
}
// Prefix sums and maxima in eight 16-bit lanes. Carries cross chunks once,
// rather than creating a scalar dependency chain across all 1024 values.
inline void prefix_avx(const uint8_t *y,uint16_t *waste,int &sum,int &w,int &first,int &last){
    auto pos=_mm_setr_epi16(1,2,3,4,5,6,7,8);
    auto used=_mm_setzero_si128(),high=used;
    for(int i=0;i<N;i+=8){
        auto b=_mm_cvtepu8_epi16(_mm_loadl_epi64((const __m128i*)(y+i)));
        auto c=b;
        b=_mm_add_epi16(b,_mm_slli_si128(b,2));
        c=_mm_max_epu16(c,_mm_slli_si128(c,2));
        b=_mm_add_epi16(b,_mm_slli_si128(b,4));
        c=_mm_max_epu16(c,_mm_slli_si128(c,4));
        b=_mm_add_epi16(b,_mm_slli_si128(b,8));
        c=_mm_max_epu16(c,_mm_slli_si128(c,8));
        b=_mm_add_epi16(b,used);
        c=_mm_max_epu16(c,high);
        used=_mm_shuffle_epi32(_mm_shufflehi_epi16(b,255),255);
        high=_mm_shuffle_epi32(_mm_shufflehi_epi16(c,255),255);
        auto d=_mm_sub_epi16(_mm_mullo_epi16(c,pos),b);
        _mm_storeu_si128((__m128i*)(waste+1+i),d);
        pos=_mm_add_epi16(pos,_mm_set1_epi16(8));
    }
    sum=_mm_extract_epi16(used,0);w=_mm_extract_epi16(high,0);
    auto equal=[&](int i){
        return unsigned(_mm256_movemask_epi8(_mm256_cmpeq_epi8(
            _mm256_load_si256((const __m256i*)(y+i)),_mm256_set1_epi8(char(w)))));
    };
    for(int i=0;i<N;i+=32)if(auto mask=equal(i)){first=i+__builtin_ctz(mask);break;}
    for(int i=N-32;i>=0;i-=32)if(auto mask=equal(i)){last=i+31-__builtin_clz(mask);break;}
}
#endif
struct Result {int s,cost,visits;};
template<int K,bool V> __attribute__((noinline))
Result select_size(const uint32_t *x,int z) {
    alignas(64) uint8_t rmq[11][N];
    auto *y=rmq[0];
#ifdef __AVX2__
    if constexpr(V) {for(int i=0;i<N;i+=32)init32(x+i,y+i);}
    else
#endif
    for(int i=0;i<N;i++)y[i]=bw(x[i]);
    // Prefix bound: a first full pack, the true widths of the remaining
    // values, and at least one descriptor. Prefix waste is nondecreasing.
    uint16_t waste[N+1];
    int sum=0,w=0,first=0,last=0;
#ifdef __AVX2__
    if constexpr(V) prefix_avx(y,waste,sum,w,first,last);
    else
#endif
    for(int i=0;i<N;i++) {
        int a=y[i];
        if(a>w){first=i;w=a;}
        if(a==w)last=i;
        sum+=a;
        waste[i+1]=(i+1)*w-sum;
    }
    Result r{N,N*w+z,1};
    if (r.cost<sum+2*z) return r;
    // The last full-length row is never queried: s=N is already evaluated.
    for(int k=1;k<10;k++) {
        const int half=1<<(k-1),length=N-2*half+1;
        auto *d=rmq[k]; auto *p=rmq[k-1];
        int j=0;
#ifdef __AVX2__
        if constexpr(V) {
            for(;j+32<=length;j+=32) {
                auto a=_mm256_loadu_si256((const __m256i*)(p+j));
                auto b=_mm256_loadu_si256((const __m256i*)(p+j+half));
                _mm256_storeu_si256((__m256i*)(d+j),_mm256_max_epu8(a,b));
            }
            if(j!=length) {
                j=length-32;
                auto a=_mm256_loadu_si256((const __m256i*)(p+j));
                auto b=_mm256_loadu_si256((const __m256i*)(p+j+half));
                _mm256_storeu_si256((__m256i*)(d+j),_mm256_max_epu8(a,b));
                j=length;
            }
        }
#endif
        for(;j<length;j++)d[j]=std::max(p[j],p[j+half]);
    }
    // Descend below the bound intersection, then ascend above it. Seed the
    // search with the page length. Use unpadded cost to prune multiples.
    bool skip[N+1]={};
    auto lower=[&](int s){return sum+table.p[s].count*z;};
    auto visit=[&](int s){
        if(skip[s])return;
        auto q=table.p[s];
        int head=q.count*z;
        if(sum+waste[s]+head>r.cost)return;
        const auto *row=rmq[31-__builtin_clz(unsigned(s))];
        const int end=N-q.tail;
        int cost=head,raw=0;
        ++r.visits;
        int i=0;
#ifdef __AVX2__
        // One batch handles eight equal-sized full packs. The last pack
        // is separate. With >=16 full packs, all gather reads (4 bytes
        // each) necessarily stay inside their RMQ row, except for s=1,2
        // where the last batch is left for scalar evaluation.
        if constexpr(V) if(q.count>=17) {
            auto groups=_mm256_mullo_epi32(_mm256_set1_epi32(s),_mm256_setr_epi32(0,1,2,3,4,5,6,7));
            auto total=_mm256_setzero_si256(),billed=total;
            auto span=_mm256_set1_epi32(K==1?(s+3)/4:s);
            int step=8*s;
            for(;i+step<=end && i+step-q.block+4<=N;i+=step) {
                auto a=_mm256_i32gather_epi32((const int*)(row+i),groups,1);
                auto b=_mm256_i32gather_epi32((const int*)(row+i+s-q.block),groups,1);
                auto widths=_mm256_and_si256(_mm256_max_epu8(a,b),_mm256_set1_epi32(255));
                total=_mm256_add_epi32(total,widths);
                auto v=_mm256_mullo_epi32(widths,span);
                constexpr int u=K==2?8:K==0?1:32;
                auto rounded=_mm256_and_si256(_mm256_add_epi32(v,_mm256_set1_epi32(u-1)),_mm256_set1_epi32(-u));
                if constexpr(K==1)
                    rounded=_mm256_blendv_epi8(_mm256_slli_epi32(rounded,2),_mm256_set1_epi32(32*s),
                                              _mm256_cmpeq_epi32(widths,_mm256_set1_epi32(32)));
                billed=_mm256_add_epi32(billed,rounded);
            }
            auto reduce=[](__m256i a){
                auto b=_mm_add_epi32(_mm256_castsi256_si128(a),_mm256_extracti128_si256(a,1));
                b=_mm_add_epi32(b,_mm_srli_si128(b,8));
                return _mm_cvtsi128_si32(_mm_add_epi32(b,_mm_srli_si128(b,4)));
            };
            raw+=s*reduce(total);
            cost+=reduce(billed);
        }
#endif
        for(;i<end;i+=s) {
            int a=std::max(row[i],row[i+s-q.block]);
            cost+=body<K>(s,a);
            raw+=s*a;
        }
        const auto *t=rmq[31-__builtin_clz(unsigned(q.tail))];
        int a=std::max(t[end],t[N-q.tailblock]);
        cost+=body<K>(q.tail,a);
        raw+=q.tail*a;
        if(cost<r.cost||(cost==r.cost&&s<r.s)){r.s=s;r.cost=cost;}
        if(raw+z>r.cost)for(int j=2*s;j<N;j+=s)skip[j]=true;
    };
    int lo=1,hi=N;
    while(lo<hi) {
        int m=(lo+hi)/2;
        if(waste[m]+z<z*table.p[m].count)lo=m+1;
        else hi=m;
    }
    // For two packs whose maxima both equal the global maximum, their
    // unpadded cost alone plus two headers exceeds the initial incumbent.
    auto check=[&](int s){ if(s<=N/2 || s<=first || s>last)visit(s); };
    for(int s=lo-1;s>=1 && lower(s)<=r.cost;--s)check(s);
    // A raw two-pack lower bound remains valid under physical rounding.
    // Only a bound that proves dominance, or an endpoint attaining the
    // lower bound, can replace the entire suffix. Preserve the smallest tie.
    const int start=std::max(lo,N/2);
    int cutoff=N,chosen=0,endpoint_cost=0;
    if (start<N && (first<start || first==N-1)) {
        const int tail_width=y[N-1];
        // Prefix waste reconstructs the maximum on [0,N-1).
        const int peak=(int(waste[N-1])+sum-tail_width)/(N-1);
        bool ok=true;
        if (first==N-1) {
            // Only the last item reaches W. One prefix lookup tests P5.
            // 512 <= start < 1024, so k=9. No interior RMQ is needed.
            ok=std::max(rmq[9][0],rmq[9][start-512])==peak;
        } else if (peak>tail_width && start<N-1) {
            // The first maximum is already inside the prefix. Test P4.
            const int nmid=N-1-start,k=31-__builtin_clz(unsigned(nmid));
            ok=std::max(rmq[k][start],rmq[k][N-1-(1<<k)])<=tail_width;
        }
        if (ok) {
            const int e=(peak>=tail_width?start:N-1);
            const int low=2*z+e*peak+(N-e)*tail_width;
            const int actual=2*z+body<K>(e,peak)+body<K>(N-e,tail_width);
            if (low>r.cost || (low==r.cost && r.s<=start)) cutoff=start;
            else if (actual==low) {
                cutoff=start;chosen=e;endpoint_cost=actual;
            }
        }
    }
    for(int s=lo;s<cutoff && sum+waste[s]+z<=r.cost;++s){
        if(s>N/2 && s>first && s<=last){s=last;continue;}
        visit(s);
    }
    if(chosen) {
        ++r.visits;
        if (endpoint_cost<r.cost || (endpoint_cost==r.cost && chosen<r.s)) {
            r.s=chosen;r.cost=endpoint_cost;
        }
    }
    return r;
}
template<int K> Result run(const uint32_t* x,int simd,int z) {
    return simd?select_size<K,true>(x,z):select_size<K,false>(x,z);
}
// Independent direct scans. The four-lane case rounds each lane separately.
Result oracle(const uint32_t* x,int k,int z){
    Result r{0,INT32_MAX,N};
    for(int s=1;s<=N;s++){
        int cost=0;
        for(int i=0;i<N;i+=s){
            int n=std::min(N-i,s);
            uint32_t m=0;
            for(int j=i;j<i+n;++j)m=std::max(m,x[j]);
            int b=0;
            for(;m;m>>=1)++b;
            int align=k==2?8:k==3?32:1;
            int bits=n*b;
            if(k==1 && b!=32)bits=128*((((n+3)/4)*b+31)/32);
            cost+=z+(bits+align-1)/align*align;
        }
        if(cost<r.cost)r={s,cost,N};
    }
    return r;
}
}
extern "C" int prmq_select(const uint32_t *x,int simd,int k,int z){
    Result r;
    if(prmq_scalar_search)simd=0;
    switch(k){
        case 0:r=run<0>(x,simd,z);break;
        case 1:r=run<1>(x,simd,z);break;
        case 2:r=run<2>(x,simd,z);break;
        case 3:r=run<3>(x,simd,z);break;
        default:std::abort();
    }
    if(prmq_trace){
        auto a=oracle(x,k,z);
        if(a.s!=r.s||a.cost!=r.cost){
            std::fprintf(stderr,"oracle disagreement k=%d z=%d simd=%d got %d/%d expected %d/%d\n",k,z,simd,r.s,r.cost,a.s,a.cost);
            std::abort();
        }
        prmq_trace->emplace_back();
        auto &v=prmq_trace->back();
        std::copy_n(x,N,v.values.begin());
        v.kind=k;v.z=z;v.s=r.s;v.bits=r.cost;v.visited=r.visits;
    }
    return r.s;
}
