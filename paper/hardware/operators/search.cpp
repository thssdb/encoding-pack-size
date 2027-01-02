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
extern thread_local int v3_mode;
#ifdef P0_COUNTS
static thread_local uint64_t counters[12];
extern "C" void prmq_read_counts(uint64_t out[12]) {
    std::copy_n(counters,12,out);
}
#define P0_ADD(slot, n) (counters[slot] += (n))
#else
#define P0_ADD(slot, n) ((void)0)
#endif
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
template<int K> constexpr int body(int n,int w) {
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
template<bool Early,bool KeepMax>
inline void prefix_avx(const uint8_t *y,uint16_t *waste,int &sum,int &w,int &first,int &last,uint16_t* prefix16,uint8_t* prefix_max){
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
        if constexpr(Early) {
            if(i%16==8)prefix16[(i+8)/16]=_mm_extract_epi16(used,0);
        }
        if constexpr(KeepMax) _mm_storel_epi64(reinterpret_cast<__m128i*>(prefix_max+i+1),_mm_packus_epi16(c,c));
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
// Only full packs up to the longest interval without W need ordinary RMQ.
// A 32-value mask lets us skip long runs of zeros and dense runs of maxima.
template<bool V>
int longest_gap(const uint8_t *width,int w,int first,int last) {
    int longest=std::max(first,N-1-last);
    int previous=first;
#ifdef __AVX2__
    if constexpr(V) {
        for(int i=first & ~31;i<=last;i+=32) {
            auto a=_mm256_load_si256(reinterpret_cast<const __m256i*>(width+i));
            uint32_t peaks=_mm256_movemask_epi8(_mm256_cmpeq_epi8(a,_mm256_set1_epi8(char(w))));
            if(!peaks)continue;
            int first_bit=__builtin_ctz(peaks);
            int last_bit=31-__builtin_clz(peaks);
            longest=std::max(longest,i+first_bit-previous-1);
            previous=i+last_bit;
            // Inside this 32-value block a longer run of missing maxima
            // can only appear between its first and last maximum.
            if(last_bit-first_bit-1>longest && __builtin_popcount(~peaks)>longest) {
                uint32_t missing=~peaks & (UINT32_MAX<<first_bit) & (UINT32_MAX>>(31-last_bit));
                int run=0;
                while(missing) {missing &= missing<<1; ++run;}
                longest=std::max(longest,run);
            }
        }
        return longest;
    }
#endif
    for(int i=first+1;i<=last;++i) {
        if(width[i]==w) {
            longest=std::max(longest,i-previous-1);
            previous=i;
        }
    }
    return longest;
}
// Identical numbers of full pre-tail packs correspond to contiguous s.
struct QuotientRange {
    uint16_t first, last;
    constexpr QuotientRange(int s=1): first((N-1)/((N-1)/s+1)+1),
        last(s<N?(N-1)/((N-1)/s):N) {}
};
constexpr auto quotient_ranges() {
    std::array<QuotientRange,N+1> a{};
    for(int s=1;s<=N;++s)a[s]=QuotientRange(s);
    return a;
}
constexpr auto ranges=quotient_ranges();

// For an s-value full pack, store each upward change of the physical
// cost curve. Width 32 copies raw words, so its cost can fall below the
// previous step. The monotone lower envelope is min(B(s,h),32*s) then.
struct Steps {
    uint8_t count=0, threshold[16]{}, increment[16]{};
};
struct HistPlans {
    Steps steps[2][65]{};
    int reciprocal[65]{};
    constexpr HistPlans() {
        for(int s=1;s<=64;++s) {
            reciprocal[s]=(65536+s-1)/s;
            for(int raw32=0;raw32<=1;++raw32) {
                auto &plan=steps[raw32][s];
                int previous=0;
                for(int h=1;h<=31+raw32;++h) {
                    int cost=body<1>(s,h);
                    if(raw32)cost=std::min(cost,32*s);
                    if(cost>previous) {
                        plan.threshold[plan.count]=h;
                        plan.increment[plan.count++]=cost-previous;
                    }
                    previous=cost;
                }
            }
        }
    }
};
constexpr HistPlans histogram{};
template<int Limit,bool Vector>
void count_below(const uint8_t *width,uint16_t *below) {
#ifdef __AVX2__
    if constexpr(Vector && Limit==16) {
        // Exactly six distinct step thresholds across lengths 1..16.
        constexpr int h[]={1,9,11,17,22,25};
        __m256i total[6]{};
        for(int i=0;i<N;i+=32) {
            auto x=_mm256_load_si256(reinterpret_cast<const __m256i*>(width+i));
            #pragma clang loop unroll(full)
            for(int j=0;j<6;++j)
                total[j]=_mm256_sub_epi8(total[j],_mm256_cmpgt_epi8(_mm256_set1_epi8(h[j]),x));
        }
        for(int j=0;j<6;++j) {
            auto sums=_mm256_sad_epu8(total[j],_mm256_setzero_si256());
            auto pair=_mm_add_epi64(_mm256_castsi256_si128(sums),_mm256_extracti128_si256(sums,1));
            below[h[j]]=_mm_cvtsi128_si32(_mm_add_epi64(pair,_mm_srli_si128(pair,8)));
        }
        return;
    }
#endif
    // Independent counters break store dependencies on repeated widths.
    uint16_t freq[4][33]{};
    for(int i=0;i<N;i+=4)for(int lane=0;lane<4;++lane)++freq[lane][width[i+lane]];
    int sum=0;
    for(int h=1;h<=32;++h) {
        for(int lane=0;lane<4;++lane)sum+=freq[lane][h-1];
        below[h]=sum;
    }
}
inline int full_pack_bound(const uint16_t *below,int s,int full,int max_width) {
    const auto &steps=histogram.steps[max_width==32][s];
    int lower=0;
    for(int i=0;i<steps.count;++i) {
        // For H<=1024 and s<=64 the reciprocal error is <1/64,
        // hence (H*ceil(65536/s))>>16 equals floor(H/s) exactly.
        const int low_packs=(below[steps.threshold[i]]*histogram.reciprocal[s])>>16;
        lower+=(full-low_packs)*steps.increment[i];
    }
    return lower;
}
// Index the common intersections of up to four consecutive candidate sizes.
// Every group has one pack count. The final pack and the first use suffix
// and prefix maxima. Each middle pack supplies one RMQ on [j*b,(j+1)*a).
struct SharedInterval {
    uint16_t layer, left, right;
};
struct CandidateGroup {
    uint16_t low,high,offset,interiors,tail;
};
struct GroupDirectory {
    std::array<uint16_t,N> id{};
    std::array<CandidateGroup,272> plan{};
    std::array<SharedInterval,1400> query{};
    constexpr GroupDirectory() {
        int count=0, offset=0;
        for(int a=64;a<N;){
            const int q=table.p[a].count;
            const int b=std::min(int(ranges[a].last),((a-1)/4+1)*4);
            plan[count]={uint16_t(a),uint16_t(b),uint16_t(offset),uint16_t(q-2),uint16_t(N-(q-1)*b)};
            for(int s=a;s<=b;++s)id[s]=count;
            for(int j=1;j<q-1;++j) {
                int left=j*b, end=(j+1)*a;
                int level=31-__builtin_clz(unsigned(end-left));
                query[offset++]={uint16_t(level),uint16_t(left),uint16_t(end-(1<<level))};
            }
            ++count;
            a=b+1;
        }
    }
};
constexpr GroupDirectory grouped{};
inline int body_lower_bound(int n,int lower_width,int page_width) {
    const int padded=body<1>(n,lower_width);
    return page_width==32 ? std::min(padded,32*n) : padded;
}
#ifdef __AVX2__
inline int minimum_byte(__m256i v) {
    auto a=_mm_min_epu8(_mm256_castsi256_si128(v),_mm256_extracti128_si256(v,1));
    a=_mm_min_epu8(a,_mm_srli_si128(a,8));
    a=_mm_min_epu8(a,_mm_srli_si128(a,4));
    a=_mm_min_epu8(a,_mm_srli_si128(a,2));
    a=_mm_min_epu8(a,_mm_srli_si128(a,1));
    return _mm_extract_epi8(a,0);
}
#endif
struct Result {int s,cost,visits;};
template<int K,bool V,bool Gap=false,bool Early=false,bool Jump=false,int Hist=0,bool Group=false,bool Layer=false> __attribute__((noinline))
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
    uint8_t prefix_max[Group||Layer ? N+1 : 1];
    uint8_t minimum[Layer ? 10 : 1];
    constexpr int min_levels=Group?6:10;
    uint16_t prefix16[Early ? N/16+1 : 1];
    int sum=0,w=0,first=0,last=0;
#ifdef __AVX2__
    if constexpr(V) prefix_avx<Early,Group||Layer>(y,waste,sum,w,first,last,prefix16,prefix_max);
    else
#endif
    for(int i=0;i<N;i++) {
        int a=y[i];
        if(a>w){first=i;w=a;}
        if(a==w)last=i;
        sum+=a;
        waste[i+1]=(i+1)*w-sum;
        if constexpr(Group||Layer)prefix_max[i+1]=w;
        if constexpr(Early) {
            if(i%16==15)prefix16[(i+1)/16]=sum;
        }
    }
    Result r{N,N*w+z,1};
    if (r.cost<sum+2*z) return r;
    int gap=N;
    uint8_t tail_max[Gap ? N : 1];
    if constexpr(Gap) {
        gap=longest_gap<V>(y,w,first,last);
        // Longer suffixes reach the last peak and have width W.
        tail_max[0]=0;
        for(int t=1;t<N-last;++t)tail_max[t]=std::max(tail_max[t-1],y[N-t]);
    }
    if constexpr(Layer) {
#ifdef __AVX2__
        if constexpr(V) {
            auto low=_mm256_set1_epi8(32);
            for(int i=0;i<N;i+=32)low=_mm256_min_epu8(low,_mm256_load_si256((const __m256i*)(y+i)));
            minimum[0]=minimum_byte(low);
        } else
#endif
        minimum[0]=*std::min_element(y,y+N);
    }
    // The last full-length row is never queried: s=N is already evaluated.
    for(int k=1;k<10;k++) {
        if constexpr(Gap) {if((1<<k)>gap)break;}
        const int half=1<<(k-1),length=N-2*half+1;
        auto *d=rmq[k]; auto *p=rmq[k-1];
        int j=0;
#ifdef __AVX2__
        if constexpr(V) {
            auto low=_mm256_set1_epi8(32);
            auto build=[&](int j){
                auto a=_mm256_loadu_si256((const __m256i*)(p+j));
                auto b=_mm256_loadu_si256((const __m256i*)(p+j+half));
                auto v=_mm256_max_epu8(a,b);
                _mm256_storeu_si256((__m256i*)(d+j),v);
                if constexpr(Layer) if(k<min_levels)low=_mm256_min_epu8(low,v);
            };
            for(;j+32<=length;j+=32)build(j);
            if(j!=length)build(length-32);
            if constexpr(Layer) if(k<min_levels)minimum[k]=minimum_byte(low);
            continue;
        }
#endif
        int low=32;
        for(;j<length;++j) {
            d[j]=std::max(p[j],p[j+half]);
            if constexpr(Layer) if(k<min_levels)low=std::min(low,int(d[j]));
        }
        if constexpr(Layer) if(k<min_levels)minimum[k]=low;
    }
    // Descend below the bound intersection, then ascend above it. Seed the
    // search with the page length. Use unpadded cost to prune multiples.
    bool skip[N+1]={};
    bool hist_ready=false;
    uint16_t below[Hist ? 33 : 1];
    auto lower=[&](int s){return sum+table.p[s].count*z;};
    int cached_group=-1, group_bound=0;
    auto suffix_width=[&](int len){return N-len<=last ? w : int(tail_max[len]);};
    auto visit=[&](int &cursor,bool descending){
        const int s=cursor;
        if(skip[s])return;
        auto q=table.p[s];
        int head=q.count*z;
        if(sum+waste[s]+head>r.cost)return;
        const int end=N-q.tail;
        int cost=head,raw=0;
        ++r.visits;
        auto prune_multiples=[&](int raw_lower_bound) {
            if(raw_lower_bound+z>r.cost)
                for(int j=2*s;j<N;j+=s)skip[j]=true;
        };
        auto update=[&] {
            if(cost<r.cost||(cost==r.cost&&s<r.s)){r.s=s;r.cost=cost;}
            prune_multiples(raw);
        };
        if constexpr(Gap) {
            if(s>gap) {
                P0_ADD(1,1);
                if(end<=last && z>0) {
                    // All packs have width W. Their extra headers make
                    // this candidate strictly worse than s=N.
                    prune_multiples(N*w);
                } else {
                    const int tail_width=end<=last ? w : tail_max[q.tail];
                    cost+=(q.count-1)*body<K>(s,w)+body<K>(q.tail,tail_width);
                    raw=end*w+q.tail*tail_width;
                    update();
                }
                return;
            }
        }
        if constexpr(Hist) {
            if(s<=Hist) {
                if(!hist_ready) {
                    count_below<Hist,V>(y,below);
                    hist_ready=true;
                }
                const bool partial=(q.tail<s);
                const int full=q.count-int(partial);
                const int tail_bits=partial ? body<1>(q.tail,end<=last?w:tail_max[q.tail]) : 0;
                // At most floor(H_h/s) full packs consist entirely of widths
                // below h. Every other full pack pays the increment at h.
                const int bound=head+tail_bits+full_pack_bound(below,s,full,w);
                P0_ADD(6,1);
                if(bound>r.cost || (bound==r.cost && s>=r.s)) {
                    P0_ADD(7,1);
                    return;
                }
            }
        }
        if constexpr(Group) {
            if(s>=64) {
                const int id=grouped.id[s];
                const CandidateGroup &g=grouped.plan[id];
                if(id!=cached_group) {
                    cached_group=id;
                    const int span=g.low;
                    // The payload of a larger (or wider) pack can take the raw
                    // 32-bit branch. The envelope stays valid across that drop.
                    group_bound=head+body_lower_bound(span,prefix_max[span],w)
                                    +body_lower_bound(g.tail,suffix_width(g.tail),w);
                    for(int j=0;j<g.interiors;++j) {
                        const auto &i=grouped.query[g.offset+j];
                        const auto *level=rmq[i.layer];
                        group_bound+=body_lower_bound(span,std::max(level[i.left],level[i.right]),w);
                    }
                    P0_ADD(0,g.interiors);
                    P0_ADD(8,1);
                }
                if(group_bound>r.cost || (group_bound==r.cost && g.low>=r.s)) {
                    int target=descending?g.low:g.high;
                    P0_ADD(9,1+std::abs(cursor-target));
                    cursor=target;
                    return;
                }
            }
        }
        const int level=31-__builtin_clz(unsigned(s));
        if constexpr(Layer) {
            if(!Group || s<64) {
                const int low=minimum[level], mid=body_lower_bound(s,low,w);
                const int fw=prefix_max[s],tw=suffix_width(q.tail);
                const int middle=q.count-2;
                int bound=head+body<1>(s,fw)+body<1>(q.tail,tw)+middle*mid;
                int raw_bound=s*fw+q.tail*tw+s*(middle*low);
                if(s<=first && first<end) {
                    bound+=body<1>(s,w)-mid;
                    raw_bound+=s*(w-low);
                }
                P0_ADD(10,1);
                if(bound>r.cost || (bound==r.cost && s>=r.s)) {
                    P0_ADD(11,1);
                    prune_multiples(raw_bound);
                    return;
                }
            }
        }
        const auto *row=rmq[level];
        constexpr int interval=16;
        int next_check=interval*s;
        auto stop_early=[&](int done,int billed_bits,int raw_bits) {
            // Each untouched value must consume at least its own width,
            // even when the physical layout has padding or width 32.
            P0_ADD(3,1);
            const int remaining=sum-prefix16[done/interval];
            const int bound=head+billed_bits+remaining;
            if(bound>r.cost || (bound==r.cost && s>=r.s)) {
                P0_ADD(2,1);
                prune_multiples(raw_bits+remaining);
                return true;
            }
            next_check+=interval*s;
            return false;
        };
        int i=0;
        if constexpr(Layer) {
            if(s>=64) {
                const int fw=prefix_max[s];
                cost+=body<1>(s,fw);
                raw+=s*fw;
                i=s;
            }
        }
#ifdef __AVX2__
        // One batch handles eight equal-sized full packs. The last pack
        // is separate. With >=16 full packs, all gather reads (4 bytes
        // each) necessarily stay inside their RMQ row, except for s=1,2
        // where the last batch is left for scalar evaluation.
        if constexpr(V) if(q.count>=17) {
            auto groups=_mm256_mullo_epi32(_mm256_set1_epi32(s),_mm256_setr_epi32(0,1,2,3,4,5,6,7));
            auto total=_mm256_setzero_si256(),billed=total;
            auto span=_mm256_set1_epi32(K==1?(s+3)/4:s);
            auto reduce=[](__m256i a){
                auto b=_mm_add_epi32(_mm256_castsi256_si128(a),_mm256_extracti128_si256(a,1));
                b=_mm_add_epi32(b,_mm_srli_si128(b,8));
                return _mm_cvtsi128_si32(_mm_add_epi32(b,_mm_srli_si128(b,4)));
            };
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
                P0_ADD(0,8);
                if constexpr(Early) {
                    if(i+step==next_check && stop_early(i+step,reduce(billed),s*reduce(total)))
                        return;
                }
            }
            raw+=s*reduce(total);
            cost+=reduce(billed);
        }
#endif
        for(;i<end;i+=s) {
            int a=std::max(row[i],row[i+s-q.block]);
            cost+=body<K>(s,a);
            raw+=s*a;
            P0_ADD(0,1);
            if constexpr(Early) {
                if(i+s==next_check && stop_early(i+s,cost-head,raw))return;
            }
        }
        int a;
        if constexpr(Layer) a=suffix_width(q.tail);
        else {
            const auto *t=rmq[31-__builtin_clz(unsigned(q.tail))];
            a=std::max(t[end],t[N-q.tailblock]);
            P0_ADD(0,1);
        }
        cost+=body<K>(q.tail,a);
        raw+=q.tail*a;
        update();
    };
    int lo=1,hi=N;
    while(lo<hi) {
        int m=(lo+hi)/2;
        if(waste[m]+z<z*table.p[m].count)lo=m+1;
        else hi=m;
    }
    // For two packs whose maxima both equal the global maximum, their
    // unpadded cost alone plus two headers exceeds the initial incumbent.

    for(int s=lo-1;s>=1 && lower(s)<=r.cost;--s) {
        if constexpr(Jump) {
            if(s>gap && z>0 && N-table.p[s].tail<=last) {
                // At fixed q, earlier sizes end their full packs even sooner.
                int low=std::max(gap+1,last==N-1?1:int(ranges[s].first));
                P0_ADD(4,1);P0_ADD(5,s-low+1);
                s=low;
                continue;
            }
        }
        if(s<=N/2 || s<=first || s>last)visit(s,true);
    }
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
            if constexpr(Group||Layer) ok=prefix_max[start]==peak;
            else ok=gap>=512 && std::max(rmq[9][0],rmq[9][start-512])==peak;
        } else if (peak>tail_width && start<N-1) {
            // The first maximum is already inside the prefix. Test P4.
            const int nmid=N-1-start,k=31-__builtin_clz(unsigned(nmid));
            if constexpr(Gap) ok=suffix_width(N-start)<=tail_width;
            else ok=std::max(rmq[k][start],rmq[k][N-1-(1<<k)])<=tail_width;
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
        if constexpr(Jump) {
            if(s>gap && z>0 && N-table.p[s].tail<=last) {
                // At fixed q the final pack contains W through floor(last/(q-1)).
                int high=N-1;
                if(last!=N-1) {
                    const int groups=table.p[s].count-1;
                    high=ranges[s].last;
                    if(high*groups>last)high=last/groups;
                }
                P0_ADD(4,1);P0_ADD(5,high-s+1);
                s=high;
                continue;
            }
        }
        visit(s,false);
    }
    if(chosen) {
        ++r.visits;
        if (endpoint_cost<r.cost || (endpoint_cost==r.cost && chosen<r.s)) {
            r.s=chosen;r.cost=endpoint_cost;
        }
    }
    return r;
}
template<int K,bool Gap=false,bool Early=false,bool Jump=false,int Hist=0,bool Group=false,bool Layer=false> Result run(const uint32_t* x,int simd,int z) {
    return simd?select_size<K,true,Gap,Early,Jump,Hist,Group,Layer>(x,z):select_size<K,false,Gap,Early,Jump,Hist,Group,Layer>(x,z);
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
#ifdef P0_COUNTS
// Differential-test hook. Tests compare the full-pack lower bound with
// direct physical packing for every supported length, including unvisited s.
extern "C" void prmq_test_bounds(const uint8_t *width,int simd,int limit,int out[65]) {
    uint16_t below[33];
    if(limit==16) {
        if(simd)count_below<16,true>(width,below);
        else count_below<16,false>(width,below);
    } else {
        if(simd)count_below<64,true>(width,below);
        else count_below<64,false>(width,below);
    }
    const int w=*std::max_element(width,width+N);
    for(int s=1;s<=limit;++s)out[s]=full_pack_bound(below,s,N/s,w);
}
#endif
extern "C" int prmq_select(const uint32_t *x,int simd,int k,int z){
    Result r;
#ifdef P0_COUNTS
    std::fill_n(counters,12,0);
#endif
    if(prmq_scalar_search)simd=0;
    switch(k){
        case 0:r=run<0>(x,simd,z);break;
        case 1:
            switch(v3_mode) {
                case 0:r=run<1,true,true,true,16>(x,simd,z);break;
                case 1:r=run<1,true,true,true,16,true,false>(x,simd,z);break;
                case 2:r=run<1,true,true,true,16,false,true>(x,simd,z);break;
                case 3:r=run<1,true,true,true,16,true,true>(x,simd,z);break;
                default:std::abort();
            }
            break;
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
