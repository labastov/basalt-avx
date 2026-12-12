// include/basalt/kernels/cpu/q8k_avx1.hpp - the Q8_K activation quantizer for x86-64 CPUs with AVX but no AVX2.
//
// The AVX floor of the engine (Strata's STRATA_ISA_FLOOR=avx rung): the release requires AVX, so a CPU that has
// AVX2 or AVX-512 quantizes through those kernels; this one is what an Ivy Bridge / Sandy Bridge Xeon runs, and
// it replaces the scalar reference that used to run there on every expert call.
#pragma once

#include <cstdint>

namespace basalt::kernels::cpu {

/// quantize_q8_K_avx2's arithmetic in 128-bit lanes: ggml's quantize_row_q8_K bit for bit (the same NaN, zero-block
/// and rounding behaviour as iq_avx2.cpp's), callable only where cpu_avx1_ok() and not cpu_avx2_ok().
void quantize_q8_K_avx1(const float* x, void* dst, int64_t k);

}  // namespace basalt::kernels::cpu
