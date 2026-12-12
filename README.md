# basalt-avx — a basalt build for CPUs without AVX2

**Why this fork exists.** Upstream [basalt](https://github.com/jesdga95/basalt) refuses to start on
x86-64 CPUs without AVX2 ("does not support AVX2 with FMA and F16C"): the release strips the full
ggml-cpu down to its AVX2/AVX-512 dot products and gates the engine on them. Pre-AVX2 hardware —
Sandy Bridge through Ivy Bridge Xeons, and virtual machines whose hypervisor masks AVX2/FMA — has
nowhere to go. This fork restores a working path for those CPUs: the engine's floor is **AVX**
(the same rung Strata builds with `STRATA_ISA_FLOOR=avx`), and the engine starts and serves.

## What was done

- **Generic ggml dots for the AVX floor.** The `_generic` dot products (from the frozen
  ggml-base/ggml-cpu of llama.cpp `3cf03257`, the same origin upstream's AVX2 dots came from) are
  compiled at two levels — bare x86-64 and `-msse4.2 -mavx -mno-avx2 -mno-fma -mno-f16c` — and the
  runtime dispatch walks AVX-512 → AVX2 → AVX → SSE2. The AVX-only CPU lands on the AVX rung.
- **Q8_K activation quantizer in 128-bit lanes** (`src/kernels/cpu/q8k_avx1.cpp`) — activations are
  quantized before every expert call; on an AVX-only CPU this was scalar before the patch.
  **4.6×** faster than the scalar reference (7.25 vs 1.56 GB/s at n=2560).
- **AVX1 compile flags in the Strata pattern** (`-msse4.2 -mavx -mno-avx2 -mno-fma -mno-f16c` plus
  `#error` guards) so a `-march=native` build host cannot leak AVX2 code into AVX1 files.
- **Startup gate.** No AVX → refused with a clear error (the floor is AVX, 2011 and later). AVX2 or
  better → a warning to use the original basalt, which runs faster kernels on such CPUs. AVX-only →
  runs silently; that is this build's purpose.
- **Pool pinning: which cores the workers use.** The expert pool counts physical cores but upstream
  leaves placement to the OS — the scheduler can put two workers on one core's SMT siblings while
  another core idles. This fork pins every worker to one logical processor per physical core (Strata
  pins its pool the same way), reserving the host's core.
- **`--pool-affinity smt` (config `pool-affinity: smt`)** — the alternative placement: one worker per
  *logical* processor, SMT siblings included (40 threads on a 20-core/40-thread machine, the host
  core and its sibling left out).

## Results (measured, not estimated)

Hardware: **Intel Xeon E5-2680 v2** (Ivy Bridge-EP: AVX, no AVX2, FMA masked by the hypervisor),
**RTX 5060 Ti 16 GiB**, 125 GiB RAM. Model: **Qwen4-35B-A3B-NVFP4** (.basalt, 33 GiB, experts in a
RAM tier), context 1M, `max-running: 2`.

| Scenario | Result |
| --- | --- |
| Single stream, 2000 completion tokens | 110–150 t/s (parity with the AVX2-less Strata build on the same host) |
| Two streams, different domains, 5–8K prompts | ~167 t/s aggregate with one worker per physical core |
| Same, with `pool-affinity: smt` | ~179 t/s aggregate (**+7–8%**, three-iteration average; the worst SMT run no worse than the baseline average) |
| Q8_K activation quantizer | 4.6× the scalar reference |
| Expert cache | hit 98–99%, PCIe 0.0% |

The SMT option helps when two streams run on different domains (the expert cache stops covering both
and the CPU tier works for real); it changes nothing for a single stream, which is GPU-bound here.

## Not tested

**Everything above is one model: Qwen4-35B-A3B-NVFP4.** The patch touches generic CPU paths (ggml
dots, the Q8_K quantizer, the router dot, pool placement) and passes the engine's CPU test suite
(179/181; the two failures predate the patch and are unrelated), but it has **not been run against
other models** — other packs' quantization formats, native expert paths (EXL3/STQ/Q2_0 rows) and
vision towers were not exercised on AVX-only hardware. Expect untested behaviour there.

## Build

```bash
cmake -S . -B build -G Ninja -DCMAKE_BUILD_TYPE=Release
cmake --build build
ctest --test-dir build -L cpu        # the CPU suite; q8k_avx1_test and pool_pin_test cover this fork
```

## License

MIT, as upstream (see `LICENSE`). The patched-in generic dots carry their ggml attribution
(llama.cpp, MIT); the AVX1 kernels follow the codebase's established attribution pattern.
