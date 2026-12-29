#pragma once
#include "search.hpp"
#include <algorithm>
#include <chrono>
#include <climits>
#include <cstring>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <numeric>
#include <random>
#include <stdexcept>
#include <string>
#include <vector>
#include <fcntl.h>
#include <unistd.h>
extern "C" size_t codec_encode(const uint32_t*,unsigned char*,int,int);
extern "C" void codec_decode(const unsigned char*,size_t,uint32_t*,int,int);
#ifdef GALP
extern "C" void codec_cuda_decode(const unsigned char*,size_t,uint32_t*,int,int);
#endif
using namespace std;
using Clock=chrono::steady_clock;
constexpr size_t N=32768,Capacity=2u<<20;
using Input=array<uint32_t,N>;
using Raw=array<int64_t,N>;
using Buffer=vector<unsigned char>;
static void check(bool x,const string &why){if(!x)throw runtime_error(why);}
void convert(const Raw& raw,Input& x){
    for(size_t i=0;i<N;++i) {
        if(raw[i]<INT32_MIN || raw[i]>INT32_MAX) throw runtime_error("outside int32");
#ifdef GALP
        float f=static_cast<float>(raw[i]);
        if(double(f)!=double(raw[i]))throw runtime_error("inexact FP32");
        memcpy(&x[i],&f,4);
#else
        x[i]=uint32_t(raw[i]);
#endif
    }
}
