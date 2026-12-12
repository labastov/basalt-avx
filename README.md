# basalt-avx — a basalt build for CPUs without AVX2

**English** | [Русский](README-ru.md)

A fork of [basalt](https://github.com/jesdga95/basalt) that runs on x86-64 CPUs **without AVX2** —
Sandy Bridge through Ivy Bridge Xeons, and virtual machines whose hypervisor masks AVX2/FMA.
Upstream refuses to start on such CPUs ("does not support AVX2 with FMA and F16C"): the release keeps
only its AVX2/AVX-512 dot products and gates the engine on them. This fork restores a working path
for those CPUs; the engine's floor is **AVX** (2011 and later).

Everything not described here — models, the web console, the API, building on Windows/Arm64 — is
documented by upstream: see [README-basalt.md](README-basalt.md) (the original readme) and `docs/`.

## What was done

- **Generic ggml dots for the AVX floor.** The `_generic` dot products (from the frozen
  ggml-base/ggml-cpu of llama.cpp `3cf03257`, the same origin upstream's AVX2 dots came from) are
  compiled at two levels — bare x86-64 and `-msse4.2 -mavx -mno-avx2 -mno-fma -mno-f16c` — and the
  runtime dispatch walks AVX-512 → AVX2 → AVX → SSE2. An AVX-only CPU lands on the AVX rung.
- **Q8_K activation quantizer in 128-bit lanes** (`src/kernels/cpu/q8k_avx1.cpp`): activations are
  quantized before every expert call; on an AVX-only CPU this was scalar before the patch.
- **AVX1 compile flags in the Strata pattern** (`-msse4.2 -mavx -mno-avx2 -mno-fma -mno-f16c` plus
  `#error` guards) so a `-march=native` build host cannot leak AVX2 code into AVX1 files.
- **Startup gate.** No AVX → refused with a clear error. AVX2 or better → a warning to use the
  original basalt, which runs faster kernels on such CPUs. AVX-only → runs silently; that is this
  build's purpose.
- **Pool pinning: which cores the workers use.** Upstream counts physical cores but leaves placement
  to the OS — the scheduler can put two workers on one core's SMT siblings while another core idles.
  This fork pins every worker to one logical processor per physical core (Strata pins its pool the
  same way), reserving the host's core.
- **`--pool-affinity smt`** (config `pool-affinity: smt`) — the alternative placement: one worker per
  *logical* processor, SMT siblings included; the host core and its sibling are left out.

## Requirements

Same as upstream (an NVIDIA Blackwell GPU, CUDA 13, CMake 3.24+, GCC 13+, Python 3.12+ —
[upstream readme](README-basalt.md#requirements)), with one change on the CPU side: this build needs
**AVX** instead of AVX2. An AVX2/AVX-512 CPU runs it too — and is told to use the original basalt.

## Quick start

```sh
git clone https://github.com/labastov/basalt-avx && cd basalt-avx
cmake -S . -B build -G Ninja -DCMAKE_BUILD_TYPE=Release -DBASALT_MODELS=all
cmake --build build
pip install -r requirements.txt
```

Then follow the [upstream quick start](README-basalt.md#quick-start) for the model pack and serving;
this fork adds one engine option (`pool-affinity`).

## Measured results

Hardware: **Intel Xeon E5-2680 v2** (Ivy Bridge-EP: AVX, no AVX2, FMA masked by the hypervisor),
**RTX 5060 Ti 16 GiB**, 125 GiB RAM, Linux. Model: **Qwen4-35B-A3B-NVFP4** (.basalt, 33 GiB, experts
in a RAM tier). The config the numbers below were taken with:

```json
{
  "version": 2,
  "models": [{ "model": "models/Qwen4-35B-A3B-NVFP4.basalt", "gpu": "0",
               "max-context": 1048576, "kv": "int8", "vision": "dynamic",
               "video-max-tokens": 32768, "reasoning-budget-tokens": 40960, "max-running": 2 }],
  "engine": { "resident-experts": true, "ple-io": "ram", "vram-reserve-mib": 128,
              "pool-affinity": "smt" },
  "server": { "host": "0.0.0.0", "port": 8383 }
}
```

| Scenario | Result |
| --- | --- |
| Single stream, 2000 completion tokens | 110–150 t/s |
| Two streams, different domains, 5–8K prompts (one worker per physical core) | ~167 t/s aggregate |
| Same, with `pool-affinity: smt` | ~179 t/s aggregate (**+7–8%**, three-iteration average) |
| Q8_K activation quantizer | 4.6× the scalar reference (7.25 vs 1.56 GB/s) |
| Expert cache | hit 98–99%, PCIe 0.0% |

The SMT option helps when two streams run on different domains (the expert cache stops covering both
and the CPU tier works for real); it changes nothing for a single stream, which is GPU-bound here.

## Not tested

**Everything above is one model: Qwen4-35B-A3B-NVFP4.** The patch touches generic CPU paths (ggml
dots, the Q8_K quantizer, the router dot, pool placement) and passes the engine's CPU test suite
(179/181; the two failures predate the patch and are unrelated), but it has **not been run against
other models** — other packs' quantization formats, native expert paths (EXL3/STQ/Q2_0 rows) and
vision towers were not exercised on AVX-only hardware. Expect untested behaviour there.

## Credits

- [Basalt](https://github.com/jesdga95/basalt) — Jesús Gulfo (jesdga95): the engine this fork patches.
- [Strata](https://github.com/Niko1221/Strata) — Niko1221 and the Strata contributors: the parent
  project; the `STRATA_ISA_FLOOR=avx` pattern and the per-core pool pinning follow their work.
- rwkeyes' Strata_Dirigo fork: the AVX1 kernels and the flags pattern this fork follows.
- The ggml authors (llama.cpp, MIT): the generic dot products, from the frozen ggml-base/ggml-cpu
  (commit `3cf03257`).

## License

MIT, as upstream — see [LICENSE](LICENSE). The patched-in code carries its origin in file headers.
