# basalt-avx — a basalt build for CPUs without AVX2

**English** | [Русский](README-ru.md)

**Synced with upstream:** [basalt v0.8.0](https://github.com/jesdga95/basalt/releases/tag/v0.8.0) (commit `bb70ebecd`, 2026-12-15).

A fork of [basalt](https://github.com/jesdga95/basalt) that runs on x86-64 CPUs **without AVX2** — Xeon Sandy Bridge — Ivy Bridge and virtual machines whose hypervisor masks AVX2/FMA. The original refuses to start on such CPUs ("does not support AVX2 with FMA and F16C"): the basalt release keeps only its AVX2/AVX-512 dots. This fork makes those CPUs work. The instruction-set floor in this fork is **AVX** (2011 and newer), such as:
- Intel Sandy Bridge and newer (2nd-generation Core, Xeon E5 v1, E5-2680 v2 Ivy Bridge-EP),
- AMD Bulldozer/Piledriver and newer (FX, A-series, Opteron 4300/6300; then Zen and all successors).

Everything not described in this file — models, the web console, the API, building on Windows/Arm64 — is documented in the basalt project's files: see [README-basalt.md](README-basalt.md) (the original readme) and `docs/` there.

## What was done in this fork

- **Generic-dots ggml for the AVX-floor.** The `_generic` dots are compiled at two levels — bare x86-64 and `-msse4.2 -mavx -mno-avx2 -mno-fma -mno-f16c` — and the runtime dispatch walks AVX-512 → AVX2 → AVX → SSE2. A CPU without AVX2 lands on the AVX rung.
- **Q8_K activation quantizer in 128-bit lanes** (`src/kernels/cpu/q8k_avx1.cpp`): activations are quantized before every expert call; on a CPU without AVX2 this ran scalar before the patch.
- **AVX1 compile flags in the Strata pattern** (`-msse4.2 -mavx -mno-avx2 -mno-fma -mno-f16c` plus `#error` guards) — the build host's `-march=native`.
- **Startup gate.** No AVX → refused with a clear error. AVX2 or better → a warning to use the original basalt (its kernels are faster). AVX-only → runs silently: that is this fork's purpose.
- **Binding the CPU core pool to child threads.** The original counts physical cores but leaves child-thread placement to the OS scheduler — which can put two threads on one physical core's SMT siblings while others idle. This fork can bind every child thread to one logical processor of a physical core (as the [Strata](https://github.com/Niko1221/Strata) project does); the placement is the `pool-affinity` key's job (default `"all"`, see below), and one physical CPU core stays reserved for the host's own processes.
- **`--pool-affinity smt`** (config key `pool-affinity: smt`) — the alternative placement: one child thread per *logical* CPU, the SMT set included; one physical core with its children stays reserved for the host's own processes.

## Requirements

Same as upstream (NVIDIA Blackwell GPU, CUDA 13, CMake 3.24+, GCC 13+, Python 3.12+ — [the original readme](README-basalt.md#requirements)), with one change in the CPU requirements: this build needs **AVX** instead of AVX2. A CPU with AVX2/AVX-512 will also run it, but will print a warning to use the original basalt.

## Quick start

```sh
git clone https://github.com/labastov/basalt-avx && cd basalt-avx
cmake --workflow --preset release       # every model: bin/basalt and .venv (uv is fetched when missing)
```

Then follow the [upstream quick start](README-basalt.md#quick-start) (the model pack and serving); this fork adds one engine option (`pool-affinity`).

### The `pool-affinity` key — how child threads are placed on CPU cores

Set in the config's `engine` section (`"pool-affinity": "..."`) or by the `--pool-affinity` flag; the values:

| Value    | How child threads are placed |
| -------- | ---------------------------- |
| `"all"`     | (default) one child thread per physical CPU core; on hybrid Intel processors all cores are treated alike |
| `"auto"`    | for hybrid Intel processors: P-cores first, then their SMT siblings, then half of the E-cores; on ordinary processors the same as `"all"` |
| `"p-cores"` | only the hybrid processors' P-cores and their SMT siblings; E-cores are not used |
| `"smt"`     | one child thread per *logical* CPU (the SMT set included); one physical core with its children stays reserved for the host |

On CPUs without SMT (and without hybrid cores) `"all"` and `"auto"` coincide. This fork's practical choice: `"all"` by default, `"smt"` when two or more streams run on different domains (see "Measured results").

## Measured results (basalt v0.7.3, 2026-12-11)

The machine:
- **2× Intel Xeon E5-2680 v2** (Ivy Bridge-EP: AVX, no AVX2, FMA masked by the hypervisor),
- **RTX 5060 Ti 16 GiB**,
- **125 GiB RAM**,
- **Linux** Ubuntu 26.04.
- Model: **Qwen4-35B-A3B-NVFP4** (.basalt, 33 GiB, experts in a RAM tier).

The config the numbers below were taken with:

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
| -------- | ------ |
| **Single stream**, 2000 completion tokens (one child thread per physical core — `pool-affinity` unset or `"all"`) | 110–150 t/s |
| **Two streams**, different domains, 5–8K prompts (one child thread per physical core — `pool-affinity` unset or `"all"`) | ~167 t/s aggregate |
| **Two streams**, different domains, 5–8K prompts (one child thread per logical CPU, `pool-affinity: smt`) | ~179 t/s aggregate (**+7–8%**, three-iteration average) |
| Q8_K activation quantizer, in all tests | 4.6× the scalar reference (7.25 vs 1.56 GB/s) |
| Expert cache, in all tests | hit 98–99%, PCIe 0.0% |

The SMT option helps when two streams run on different domains (the expert cache stops covering both and the CPU tier works for real); `pool-affinity: smt` gives no gain for a single stream.

## Measured results on basalt v0.8.0 (2026-12-16)

The same machine and the same protocol as above; the config is the one above with `pool-affinity: smt`.

| Scenario | Result |
| --- | --- |
| **Single stream**, 2000 completion tokens | 112–166 t/s (runs 112 / 166 / 153; v0.7.3 was 117–150) |
| **Two streams**, different domains, 5–8K prompts (`pool-affinity: smt`) | 166–179 t/s aggregate, ~171 average (v0.7.3: ~179 average — equal within the dflash2 acceptance spread: 28–58% here against 43–62% there) |
| Expert cache, in all tests | hit 98.6–99.4%, PCIe 0.0% |

Single stream is ~+8% over v0.7.3 (0.8.0 speeds Qwen4-35B-A3B's verify windows); the two-stream
aggregate is equal within the drafter-acceptance variance.

## Not tested

**All the tests listed above were run on one model: Qwen4-35B-A3B-NVFP4.** The patch changes the CPU paths that do not depend on AVX2 (ggml dots, the Q8_K quantizer, the router dot, pool placement) and passes the engine's CPU test suite.

**This fork has not been run with other models** — other packs' quantization formats, native expert paths (EXL3/STQ/Q2_0) and vision towers were not exercised on AVX-only hardware. Expect untested behaviour there.

## Credits

- [Basalt](https://github.com/jesdga95/basalt) — Jesús Gulfo (jesdga95): the engine this fork patches.
- [Strata](https://github.com/Niko1221/Strata) — Niko1221 and the Strata contributors: the parent project; the `STRATA_ISA_FLOOR=avx` pattern and the per-core pool allocation follow their work.
- rwkeyes' Strata_Dirigo fork: the AVX1 kernels and the flags pattern this fork follows.
- The ggml authors (llama.cpp, MIT): the generic dots, from the frozen ggml-base/ggml-cpu (commit `3cf03257`).

## License

MIT, [LICENSE](LICENSE).
