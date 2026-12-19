// src/vision/gemm_cpu_generic.cpp - basalt-avx: the run-time dispatch and the generic build of the encoder's
// matrix products.  gemm_cpu.cpp compiles with AVX2+FMA (see tools/vision/CMakeLists.txt) and its two entry
// points arrive here renamed to gemm_f32w_avx2 / gemm_bf16w_avx2; this file compiles with the fork's generic
// flags (SSE4.2 + AVX with AVX2, FMA and F16C off - the same set as the ggml dots' AVX floor) and provides
//   - gemm_f32w / gemm_bf16w: the run-time probe (basalt::platform::cpu_has_avx2(), which also covers FMA and
//     F16C) sends an AVX2 host to the tiled build and every other x86-64 CPU to the scalar fallback below;
//   - the scalar fallback itself: the same shapes and degenerate cases, the same bf16 rounding as the AVX2
//     build's scalar tail, single-threaded.  The CPU encoder on an AVX-only machine is the fallback path
//     (images normally go to the card), so it keeps the reference's semantics, not its speed.
#include "gemm_cpu.hpp"

#include <basalt/platform/compiler.hpp>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <vector>

namespace basalt::vision {

// The AVX2 build's entry points (gemm_cpu.cpp compiled with -Dgemm_f32w=gemm_f32w_avx2 -Dgemm_bf16w=...).
void gemm_f32w_avx2(const float* X, const float* W, float* Y, int M, int N, int K, int threads);
void gemm_bf16w_avx2(const float* X, const uint16_t* W, float* Y, int M, int N, int K, int threads, bool round_x);

namespace {

// The same rounding as gemm_cpu.cpp's bf16_round (round-to-nearest-even into the top 16 bits).
float bf16_round(float f) {
    uint32_t u;
    std::memcpy(&u, &f, 4);
    u = (u + 0x7fffu + ((u >> 16) & 1u)) & 0xffff0000u;
    std::memcpy(&f, &u, 4);
    return f;
}

// The reference's exact order (gemm_cpu_test.cpp's ref_gemm_8lane): 8 FMA lanes, then (lo+hi) pairwise,
// (a0+a2)+(a1+a3), then the scalar tail as separate multiply and add.  std::fmaf compiles to a libm call
// without -mfma, and one correctly rounded multiply-add is bit-identical to the hardware's, so the
// generic build stays bit-exact with gemm_cpu.cpp's FMA lanes and gemm_cpu_neon.cpp.
inline float bf16_to_f32(uint16_t w) {
    const uint32_t u = static_cast<uint32_t>(w) << 16;
    float f;
    std::memcpy(&f, &u, 4);
    return f;
}

float dot(const float* x, const float* w, int K) {
    float acc[8] = {};
    int k = 0;
    for (; k + 8 <= K; k += 8)
        for (int b = 0; b < 8; ++b) acc[b] = std::fmaf(x[k + b], w[k + b], acc[b]);
    const float a0 = acc[0] + acc[4], a1 = acc[1] + acc[5], a2 = acc[2] + acc[6], a3 = acc[3] + acc[7];
    float s = (a0 + a2) + (a1 + a3);
    for (; k < K; ++k) s += x[k] * w[k];
    return s;
}

float unpack_and_dot(const float* x, const uint16_t* w, int K) {
    float acc[8] = {};
    int k = 0;
    for (; k + 8 <= K; k += 8)
        for (int b = 0; b < 8; ++b) acc[b] = std::fmaf(x[k + b], bf16_to_f32(w[k + b]), acc[b]);
    const float a0 = acc[0] + acc[4], a1 = acc[1] + acc[5], a2 = acc[2] + acc[6], a3 = acc[3] + acc[7];
    float s = (a0 + a2) + (a1 + a3);
    for (; k < K; ++k) s += x[k] * bf16_to_f32(w[k]);
    return s;
}

}  // namespace

void gemm_f32w(const float* X, const float* W, float* Y, int M, int N, int K, int threads) {
    if (M <= 0 || N <= 0 || K < 0) return;
    if (K == 0) {
        std::fill_n(Y, static_cast<size_t>(M) * N, 0.0f);
        return;
    }
    if (basalt::platform::cpu_has_avx2()) {
        gemm_f32w_avx2(X, W, Y, M, N, K, threads);
        return;
    }
    (void) threads;
    for (int m = 0; m < M; ++m) {
        const float* x = X + static_cast<size_t>(m) * K;
        float* y = Y + static_cast<size_t>(m) * N;
        for (int n = 0; n < N; ++n) y[n] = dot(x, W + static_cast<size_t>(n) * K, K);
    }
}

void gemm_bf16w(const float* X, const uint16_t* W, float* Y, int M, int N, int K, int threads, bool round_x) {
    if (M <= 0 || N <= 0 || K < 0) return;
    if (K == 0) {
        std::fill_n(Y, static_cast<size_t>(M) * N, 0.0f);
        return;
    }
    if (basalt::platform::cpu_has_avx2()) {
        gemm_bf16w_avx2(X, W, Y, M, N, K, threads, round_x);
        return;
    }
    (void) threads;
    std::vector<float> xr;
    const float* xsrc = X;
    if (round_x) {
        xr.resize(static_cast<size_t>(M) * K);
        for (size_t i = 0; i < xr.size(); ++i) xr[i] = bf16_round(X[i]);
        xsrc = xr.data();
    }
    for (int m = 0; m < M; ++m) {
        const float* x = xsrc + static_cast<size_t>(m) * K;
        float* y = Y + static_cast<size_t>(m) * N;
        for (int n = 0; n < N; ++n) y[n] = unpack_and_dot(x, W + static_cast<size_t>(n) * K, K);
    }
}

}  // namespace basalt::vision
