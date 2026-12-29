// tests/kernels/cpu/q8k_avx1_test.cpp - the Q8_K activation quantizer's AVX floor (q8k_avx1.cpp): ggml's bits, or
// nothing at all.
//
//     build/q8k_avx1_test [--bench]
//
// The check is on the BYTES of every block (d, qs, bsums), against the generic scalar build - the reference the
// engine ran before the AVX floor existed (ggml_quants.c's quantize_row_q8_K_ref through ggml's generic table).
// Where the CPU also has AVX-2, the AVX-2 quantizer is compared the same way, so the two rungs of the same kernel
// are pinned to one reference.  Cases: random floats over the model's activation widths, all-zero and all-zero-except-
// one blocks (every position of the maximum, positive and negative), tied maxima, -0.0, subnormals, extreme
// magnitudes, and NaN in the first or a later block (a NaN anywhere in a block is the whole block's).  Skips (77)
// on a CPU without AVX.  --bench times the scalar reference, the AVX-2 quantizer (where present) and the AVX floor
// at the decode geometry.
//
// The degenerate-product cases (infinite activations, or every |x| subnormal so iscale overflows) are the one
// documented exception, spelled out in q8k_avx1.cpp's header: there the scalar reference stores code 0 while BOTH
// vector rungs saturate to -128 (quantize_q8_K_avx2 has done so since before the AVX floor existed).  For those
// cases the test pins what both rungs must agree on instead: d against the scalar reference, and the two vector
// rungs against each other byte for byte (the latter wherever the CPU has AVX-2; on an AVX-only CPU it checks d
// alone and reports the degenerate blocks as such).
#define GGML_COMMON_DECL_CPP
#include "basalt/ggml/ggml_common.h"

#include "basalt/ggml/ggml.h"
#include "basalt/kernels/cpu/expert_layout.hpp"
#include "basalt/kernels/cpu/iq_avx2.hpp"
#include "basalt/kernels/cpu/q8k_avx1.hpp"
#include "basalt/platform/clock.hpp"   // basalt-avx: the clocks without <format> and <locale> (tools/check_heavy_headers.py)
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <random>
#include <vector>

namespace cpu = basalt::kernels::cpu;

namespace {

int g_failures = 0;

void fail(const char* what, int64_t block, const char* detail) {
    std::printf("FAIL: %s, block %lld: %s\n", what, (long long) block, detail);
    ++g_failures;
}

// The reference and both vector quantizers over one input; every block compared byte for byte.  degenerate marks
// the cases whose codes may leave [-127, 127] (see the header): there d is still compared against the scalar
// reference, the codes against the AVX-2 rung's saturation instead.
void check_case(const char* name, const std::vector<float>& x, bool degenerate = false) {
    const int64_t n = (int64_t) x.size();
    const int64_t nb = n / QK_K;
    std::vector<uint8_t> ref((size_t) nb * sizeof(block_q8_K), 0), avx1((size_t) nb * sizeof(block_q8_K), 0);
    std::vector<uint8_t> avx2;
    const bool have_avx2 = cpu::cpu_avx2_ok();
    if (have_avx2) avx2.assign((size_t) nb * sizeof(block_q8_K), 0);

    ggml_get_type_traits_cpu_generic(GGML_TYPE_Q8_K)->from_float(x.data(), ref.data(), n);
    cpu::quantize_q8_K_avx1(x.data(), avx1.data(), n);
    if (have_avx2) cpu::quantize_q8_K_avx2(x.data(), avx2.data(), n);

    for (int64_t b = 0; b < nb; ++b) {
        const uint8_t* r = &ref[(size_t) b * sizeof(block_q8_K)];
        const uint8_t* a1 = &avx1[(size_t) b * sizeof(block_q8_K)];
        if (std::memcmp(r, a1, sizeof(float)) != 0)
            fail(name, b, "avx1's d differs from the scalar reference");
        if (!degenerate && std::memcmp(r, a1, sizeof(block_q8_K)) != 0)
            fail(name, b, "avx1 differs from the scalar reference");
        if (degenerate && have_avx2 && std::memcmp(&avx2[(size_t) b * sizeof(block_q8_K)], a1, sizeof(block_q8_K)) != 0)
            fail(name, b, "avx1 differs from the AVX-2 rung on a degenerate block");
        if (have_avx2 && !degenerate && std::memcmp(r, &avx2[(size_t) b * sizeof(block_q8_K)], sizeof(block_q8_K)) != 0)
            fail(name, b, "avx2 differs from the scalar reference");
    }
    if (g_failures == 0)
        std::printf("ok: %s (%lld blocks%s)\n", name, (long long) nb, degenerate ? ", degenerate" : "");
}

const float NaNf = std::numeric_limits<float>::quiet_NaN();
const float Inff = std::numeric_limits<float>::infinity();

std::vector<float> random_block(uint64_t seed, float lo, float hi) {
    std::mt19937_64 rng(seed);
    std::uniform_real_distribution<float> d(lo, hi);
    std::vector<float> v(QK_K);
    for (float& f : v) f = d(rng);
    return v;
}

std::vector<float> concat(std::initializer_list<std::vector<float>> parts) {
    std::vector<float> v;
    for (const auto& p : parts) v.insert(v.end(), p.begin(), p.end());
    return v;
}

void bench(const char* name, double (*fn)(const float*, void*, int64_t), int64_t n, double seconds) {
    std::vector<float> x((size_t) n);
    std::mt19937_64 rng(7);
    std::normal_distribution<float> d(0.f, 1.f);
    for (float& f : x) f = d(rng);
    std::vector<uint8_t> y((size_t) (n / QK_K) * sizeof(block_q8_K), 0);
    double best = 1e30;
    const auto t_end = std::chrono::steady_clock::now() + std::chrono::duration<double>(seconds);
    while (std::chrono::steady_clock::now() < t_end) {
        const auto t0 = std::chrono::steady_clock::now();
        for (int it = 0; it < 200; ++it) fn(x.data(), y.data(), n);
        const double ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
        if (ms < best) best = ms;
    }
    std::printf("%-28s n=%lld: %7.3f ms per pass, %6.2f GB/s read\n", name, (long long) n, best / 200.0,
                (double) n * 4.0 / (best / 200.0 * 1e6));
}

double bench_scalar(const float* x, void* y, int64_t n) {
    ggml_get_type_traits_cpu_generic(GGML_TYPE_Q8_K)->from_float(x, y, n);
    return 0;
}
double bench_avx1(const float* x, void* y, int64_t n) {
    cpu::quantize_q8_K_avx1(x, y, n);
    return 0;
}
double bench_avx2(const float* x, void* y, int64_t n) {
    cpu::quantize_q8_K_avx2(x, y, n);
    return 0;
}

}  // namespace

int main(int argc, char** argv) {
    if (!cpu::cpu_avx1_ok()) {
        std::printf("skipped: this CPU has no AVX\n");
        return 77;
    }
    const bool do_bench = argc > 1 && std::strcmp(argv[1], "--bench") == 0;
    if (do_bench) {
        std::printf("Q8_K activation quantizer, one thread (best of 0.5 s windows):\n");
        for (const int64_t n : {2560LL, 512LL}) {
            bench("scalar reference", bench_scalar, n, 0.5);
            if (cpu::cpu_avx2_ok()) bench("AVX-2", bench_avx2, n, 0.5);
            bench("AVX floor (128-bit lanes)", bench_avx1, n, 0.5);
        }
        return g_failures == 0 ? 0 : 1;
    }

    // The decode geometry's activation widths and a couple of others.
    for (const int64_t nb : {1LL, 2LL, 10LL, 11LL}) {
        std::vector<float> x((size_t) nb * QK_K);
        std::mt19937_64 rng((uint64_t) nb);
        std::normal_distribution<float> d(0.f, 3.f);
        for (float& f : x) f = d(rng);
        check_case("random N(0,3)", x);
    }
    check_case("wide random", random_block(11, -1000.f, 1000.f));
    check_case("huge random", random_block(13, -1e30f, 1e30f));
    // Subnormal-range blocks: with every |x| below ~1.2e-36 the scale -127/mx overflows to infinity and the codes
    // are the degenerate product case (see the header); with a normal maximum among them they are ordinary ones.
    check_case("tiny random (iscale overflows)", random_block(12, -1e-38f, 1e-38f), true);
    check_case("tiny among normals", [] {
                   std::vector<float> x = random_block(14, -1e-38f, 1e-38f);
                   x[9] = 2.f;
                   return x;
               }());

    // Zero and one-element blocks: every position of the maximum matters - the scale comes from the first element
    // of largest magnitude, and the reference and the kernels must pick the same one.
    for (int pos : {0, 1, 4, 127, 128, 254, 255}) {
        for (float sign : {1.f, -1.f}) {
            std::vector<float> x(QK_K, 0.f);
            x[(size_t) pos] = sign * 2.5f;
            char name[64];
            std::snprintf(name, sizeof name, "one %s element at %d", sign > 0 ? "+" : "-", pos);
            check_case(name, x);
        }
    }
    {
        std::vector<float> x(QK_K, -0.f);
        check_case("all -0.0", x);
        x[5] = 0.f;
        check_case("mixed zeros", x);
    }
    {   // tied maxima: the first of them fixes the scale in both the reference and the kernels
        std::vector<float> x(QK_K, 0.f);
        x[3] = 4.f;
        x[200] = 4.f;
        x[201] = -4.f;
        check_case("tied maxima", x);
    }
    {   // subnormals among normals, and the largest finite magnitudes
        std::vector<float> x = random_block(21, -1.f, 1.f);
        x[0] = 1e-42f;
        x[1] = -1e-42f;
        x[100] = std::numeric_limits<float>::max();
        x[101] = -std::numeric_limits<float>::max();
        check_case("subnormals and extremes", x);
    }
    {   // a NaN anywhere in a block is the whole block's: d = qNaN, zero codes and sums
        std::vector<float> x = random_block(31, -1.f, 1.f);
        x[0] = NaNf;
        check_case("NaN first", x);
        x[255] = NaNf;
        check_case("NaN last", x);
    }
    check_case("NaN in a later block", concat({random_block(41, -1.f, 1.f), [] {
                   std::vector<float> x(QK_K, 1.f);
                   x[77] = NaNf;
                   return x;
               }()}));
    check_case("infinities", concat({[] {
                   std::vector<float> x(QK_K, 0.f);
                   x[0] = Inff;
                   x[255] = -Inff;
                   return x;
               }()}), true);
    check_case("overflow to infinity", concat({[] {
                   std::vector<float> x(QK_K, 0.f);
                   x[0] = 3.4f * std::numeric_limits<float>::max();   // past FLT_MAX: +inf on the way in
                   return x;
               }()}), true);

    if (g_failures) {
        std::printf("%d failures\n", g_failures);
        return 1;
    }
    std::printf("all cases bitwise equal to the scalar reference\n");
    return 0;
}
