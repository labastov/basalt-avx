// src/kernels/cpu/q8k_avx1.cpp - the Q8_K activation quantizer in 128-bit lanes, for the x86-64 CPUs that have AVX
// but no AVX2 (Sandy Bridge through Ivy Bridge Xeons).  The AVX floor of the engine, the same rung Strata built with
// STRATA_ISA_FLOOR=avx: the ggml dots and the router run their AVX builds there, and this file keeps the Q8_K
// activations - quantized before every expert call - off the scalar reference.
//
// The arithmetic is quantize_q8_K_avx2's (iq_avx2.cpp), the same kernel in half the lane width: ggml's
// quantize_row_q8_K bit for bit - the signed value of the first element of largest magnitude fixes the scale, codes
// round to nearest-even and cap at 127, and each 16 codes are summed.  An all-zero block writes d = 0 and zero codes
// and sums; a NaN anywhere in a block writes d = NaN and zeroes, like the AVX-2 one.  The only arithmetic difference
// from an AVX2 CPU is the lane width of the reduction trees, which is exact integer addition (the codes and their
// sums), so no bit depends on it.
//
// One inherited divergence, documented rather than papered over: when a code's product is not a finite number in
// [-127, 127] - an infinite activation, or a scale so small that iscale overflows to infinity (every |x| subnormal) -
// the scalar reference's magic-number rounding yields an integer whose low byte is zero, so the stored code is 0,
// while both vector rungs convert the infinity to the indefinite integer and their saturating packs store -128.
// quantize_q8_K_avx2 has done the latter since before this file existed, and this kernel matches it: the two vector
// rungs agree bit for bit on every input, degenerate ones included, and the row's d is garbage there anyway (1
// over an overflowing scale), so its codes cannot rescue the dot.  q8k_avx1_test pins both halves of that claim.
//
// Compiled with -msse4.2 -mavx -mno-avx2 -mno-fma -mno-f16c (CMakeLists.txt, the _isa_avx1_flags pattern) and called
// only behind cpu_avx1_ok() && !cpu_avx2_ok(), so no CPU that lacks AVX can reach it - and no CPU that has AVX2
// changes what it runs.
#include "basalt/kernels/cpu/q8k_avx1.hpp"

#define GGML_COMMON_DECL_CPP
#include "basalt/ggml/ggml_common.h"
#include "basalt/platform/compiler.hpp"

#include <immintrin.h>

#include <bit>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <limits>

#if !defined(__AVX__) || defined(__AVX2__) || defined(__FMA__) || defined(__F16C__)
#error "q8k_avx1.cpp must be compiled with AVX and without AVX2, FMA and F16C (see the per-source flags in CMakeLists.txt)"
#endif

namespace basalt::kernels::cpu {

void quantize_q8_K_avx1(const float* x, void* dst, int64_t k) {
    block_q8_K* y = (block_q8_K*) dst;
    const int64_t nb = k / QK_K;
    const __m128 absmask = _mm_castsi128_ps(_mm_set1_epi32(0x7fffffff));
    const __m128i top = _mm_set1_epi32(127), ones = _mm_set1_epi16(1);
    for (int64_t i = 0; i < nb; ++i, x += QK_K) {
        __m128 v[QK_K / 4];
        __m128 am = _mm_setzero_ps();
        __m128 has_nan = _mm_setzero_ps();
        for (int j = 0; j < QK_K / 4; j += 2) {
            v[j]     = _mm_loadu_ps(x + 4 * j);
            v[j + 1] = _mm_loadu_ps(x + 4 * (j + 1));
            am = _mm_max_ps(am, _mm_and_ps(v[j], absmask));
            am = _mm_max_ps(am, _mm_and_ps(v[j + 1], absmask));
            has_nan = _mm_or_ps(has_nan, _mm_cmp_ps(v[j], v[j + 1], _CMP_UNORD_Q));
        }
        if (_mm_movemask_ps(has_nan) != 0) {
            y[i].d = std::numeric_limits<float>::quiet_NaN();
            std::memset(y[i].qs, 0, QK_K);
            std::memset(y[i].bsums, 0, sizeof(y[i].bsums));
            continue;
        }
        __m128 h = _mm_max_ps(am, _mm_movehl_ps(am, am));
        h = _mm_max_ss(h, _mm_movehdup_ps(h));
        const float amax = _mm_cvtss_f32(h);
        if (amax == 0.f) {
            y[i].d = 0;
            std::memset(y[i].qs, 0, QK_K);
            std::memset(y[i].bsums, 0, sizeof(y[i].bsums));
            continue;
        }
        const __m128 amv = _mm_set1_ps(amax);
        float mx = 0.f;
        for (int j = 0; j < QK_K / 4; ++j) {
            const int m = _mm_movemask_ps(_mm_cmp_ps(_mm_and_ps(v[j], absmask), amv, _CMP_EQ_OQ));
            if (m != 0) { mx = x[4 * j + platform::ctz32((unsigned) m)]; break; }
        }
        const float iscale = -127.f / mx;
        // The AVX-2 rung's degenerate-scale guard, mirrored: an infinite mx makes iscale -+0, a subnormal mx
        // overflows it to -inf; both write d = 1/iscale and zero codes instead of packing the products.
        const uint32_t is_bits = std::bit_cast<uint32_t>(iscale) & 0x7fffffffu;
        if (is_bits - 1u >= 0x7f7fffffu) {
            y[i].d = 1.f / iscale;
            std::memset(y[i].qs, 0, QK_K);
            std::memset(y[i].bsums, 0, sizeof(y[i].bsums));
            continue;
        }
        const __m128 is = _mm_set1_ps(iscale);
        for (int j = 0; j < QK_K / 16; ++j) {
            __m128i q[4];
            for (int t = 0; t < 4; ++t)
                q[t] = _mm_min_epi32(_mm_cvtps_epi32(_mm_mul_ps(is, v[4 * j + t])), top);
            // 16 codes in order as int16, then as bytes: packs_epi32 takes each operand's four in order, and so on
            const __m128i p1 = _mm_packs_epi32(q[0], q[1]);
            const __m128i p2 = _mm_packs_epi32(q[2], q[3]);
            _mm_storeu_si128((__m128i*) (y[i].qs + 16 * j), _mm_packs_epi16(p1, p2));
            // The 16 codes sum exactly in integers whatever the tree: two 8-code halves (at most 8 * 127 each),
            // then four int32 pairs, then two - the AVX-2 kernel's reduction in narrower lanes.
            __m128i s = _mm_madd_epi16(_mm_add_epi16(p1, p2), ones);
            s = _mm_add_epi32(s, _mm_shuffle_epi32(s, 0x4E));
            s = _mm_add_epi32(s, _mm_shuffle_epi32(s, 0xB1));
            y[i].bsums[j] = (int16_t) _mm_cvtsi128_si32(s);
        }
        y[i].d = 1 / iscale;
    }
}

}  // namespace basalt::kernels::cpu
