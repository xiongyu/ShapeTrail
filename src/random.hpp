#pragma once
#include "normal_constants.hpp"
#include <bit>
#include <cmath>
#include <cstdint>

namespace shapetrail::detail {
// PCG64 and double-precision Ziggurat sampling compatible with NumPy default_rng(913).
// A fixed per-instance initial state supports reproducible experiments; this is not cryptographic.
class ShapeRandom {
public:
    uint64_t next() {
        constexpr uint64_t mh=2549297995355413924ULL, ml=4865540595714422341ULL;
        const uint64_t a=lo_&0xffffffff, b=lo_>>32, c=ml&0xffffffff, d=ml>>32;
        const uint64_t ac=a*c, bc=b*c, ad=a*d;
        const uint64_t middle=(ac>>32)+(bc&0xffffffff)+(ad&0xffffffff);
        const uint64_t high=b*d+(bc>>32)+(ad>>32)+(middle>>32);
        const uint64_t product=lo_*ml, next=product+0x2e5c8a0e3f3a5759ULL;
        hi_=hi_*ml+lo_*mh+high+0x92bd4c675de5eac9ULL+uint64_t(next<product);lo_=next;
        return std::rotr(hi_^lo_,int(hi_>>58));
    }
    double uniform() {return (next()>>11)*(1./9007199254740992.);}
    double normal() {
        using namespace normal_constants;
        while(true){
            auto bits=next();const auto index=bits&255;bits>>=8;const auto sign=bits&1;
            const auto magnitude=(bits>>1)&0x000fffffffffffffULL;
            double x=magnitude*wi_double[index];if(sign)x=-x;
            if(magnitude<ki_double[index])return x;
            if(index==0){
                while(true){const auto a=-ziggurat_nor_inv_r*std::log1p(-uniform()), b=-std::log1p(-uniform());
                    if(b+b>a*a)return ((magnitude>>8)&1)?-(ziggurat_nor_r+a):ziggurat_nor_r+a;}
            }else if((fi_double[index-1]-fi_double[index])*uniform()+fi_double[index]<std::exp(-.5*x*x))return x;
        }
    }
private:
    uint64_t hi_=0xe11e532d2c3097a3ULL,lo_=0x3e891125efd2476dULL;
};
} // namespace shapetrail::detail
