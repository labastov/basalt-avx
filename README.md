# basalt-avx — a basalt build for CPUs without AVX2

**English** | [Русский](README-ru.md)

**Synced with upstream:** [basalt v0.11.0](https://github.com/jesdga95/basalt/releases/tag/v0.11.0) (merge `07260e61c`, 2026-12-23; the previous sync was v0.10.0, `e7c768d65`).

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

- **Generic CPU build for the vision encoder** (`src/vision/gemm_cpu_generic.cpp`): upstream compiles the vision GEMM unconditionally under AVX2+FMA with no run-time check, so on a CPU without AVX2 the image path died with SIGILL. This fork renames upstream's entries to `*_avx2` and adds a run-time dispatch (`cpu_has_avx2()`) with a scalar fallback that is bit-exact with upstream's 8-lane FMA order.
- **`adapter_builtin_test` updated for Mistral 5 Nano.** Upstream v0.9.0 added the model but not its test coverage (registration count and the docs kv-row map), so the test failed on a clean upstream tree too. Fixed here; worth reporting upstream.

## Requirements

Same as upstream (NVIDIA Blackwell GPU, CUDA 13, CMake 3.24+, GCC 13+, Python 3.12+ — [the original readme](README-basalt.md#requirements)), with one change in the CPU requirements: this build needs **AVX** instead of AVX2. A CPU with AVX2/AVX-512 will also run it, but will print a warning to use the original basalt.

## Quick start

Every command, from clone to the first answer. The model pack and the settings format are upstream's — this section only restates them for this fork's branches:

```sh
git clone https://github.com/labastov/basalt-avx && cd basalt-avx
git checkout v0.11.0                    # the tag synced with upstream; main tracks the latest sync
```

Build — every model, the binary at `bin/basalt`, and the server's `.venv` (uv is fetched when missing):

```sh
cmake --workflow --preset release
```

Only some models (faster build), e.g. just Qwen4:

```sh
cmake --preset release -DBASALT_MODELS=qwen4exp
cmake --build --preset release
```

Check the machine and the binary, then the tests:

```sh
bin/basalt --version
bin/basalt doctor                       # names each missing piece (driver, GPU, cuBLAS, Python) with its fix
ctest --test-dir build --output-on-failure   # optional; AVX-only hosts fail the GPU-labelled tests without a free card
```

Download the model pack (Qwen4 NVFP4; others under [docs/models](docs/models/)):

```sh
uv tool run --from huggingface-hub hf download jesdga/Qwen4-35B-A3B-Basalt Qwen4-35B-A3B-NVFP4.basalt --local-dir models
```

Settings — `basalt_config.json`; the fork's addition is the `pool-affinity` key (see below):

```json
{
  "version": 2,
  "models": [{ "model": "models/Qwen4-35B-A3B-NVFP4.basalt", "alias": "qwen4", "gpu": 0, "kv": "int8", "max-context": 8192 }],
  "engine": { "pool-affinity": "smt" },
  "server": { "port": 8080 }
}
```

Run and send the first message:

```sh
bin/basalt serve --config basalt_config.json
curl -sS http://127.0.0.1:8080/v1/chat/completions -H 'Content-Type: application/json' \
  -d '{"model":"qwen4","messages":[{"role":"user","content":"Reply with the word ready."}],"max_tokens":32,"reasoning_effort":"none"}'
```

### The `pool-affinity` key — how child threads are placed on CPU cores

Set in the config's `engine` section (`"pool-affinity": "..."`) or by the `--pool-affinity` flag; the values:

| Value       | How child threads are placed                                                                                                              |
| ----------- | ----------------------------------------------------------------------------------------------------------------------------------------- |
| `"all"`     | (default) one child thread per physical CPU core; on hybrid Intel processors all cores are treated alike                                  |
| `"auto"`    | for hybrid Intel processors: P-cores first, then their SMT siblings, then half of the E-cores; on ordinary processors the same as `"all"` |
| `"p-cores"` | only the hybrid processors' P-cores and their SMT siblings; E-cores are not used                                                          |
| `"smt"`     | one child thread per *logical* CPU (the SMT set included); one physical core with its children stays reserved for the host                |

On CPUs without SMT (and without hybrid cores) `"all"` and `"auto"` coincide. This fork's practical choice: `"all"` by default, `"smt"` when two or more streams run on different domains (see "Measured results").

## Measured results

The hardware for all the tests below, unless otherwise noted:
- **2× Intel Xeon E5-2680 v2** (Ivy Bridge-EP: AVX present, no AVX2, FMA masked by the hypervisor),
- **RTX 5060 Ti 16 GiB**,
- **125 GiB RAM**,
- **Linux** Ubuntu 26.04.
- Model: **Qwen4-35B-A3B-NVFP4** (.basalt, 33 GiB, experts in a RAM tier).

### basalt v0.11.0 (2026-12-23): the upgrade and the long-context series, two cards

Upstream updated to v0.11.0 (781 changes; merged into the fork keeping the AVX floor, commit 07260e61c;
the build completed all 1705 targets without errors and the CPU-side checks passed). The same
long-context series as the sections below. A confounding factor surfaced during the run: production
has run on `kv=nvfp4` since 21.12 while the v0.10.0 series was measured on `kv=int8` — a naive
version-to-version comparison would mix the two changes, so v0.11.0 was measured in both
configurations: kv=int8 (two rounds) and kv=nvfp4 (a full ten rounds).

Medians, tok/s (prompt read / generation):

| Prompt    | v0.10.0 + int8        | v0.11.0 + int8          | v0.11.0 + nvfp4         |
| --------- | --------------------- | ----------------------- | ----------------------- |
| 120K      | 17 668 / 191          | 17 331 / 110 and 283    | 16 941 / 285            |
| 311K      | 18 774 / 174          | 16 324 and 18 651 / 82 and 148 | 9 940 / 63 (bimodal, see below) |
| 491K      | 12 519 / 112          | 11 151 and 11 232 / 92 and 86 | 20 338 / 128       |
| 631K      | 16 367 / 242          | 14 608 and 16 991 / 238 and 238 | 17 331 / 101      |
| 950K      | 1 916 / 182           | 1 980 and 1 878 / 160 and 166 | 15 833 / 237         |

Findings:

- **The upgrade itself barely moves the long context at equal kv**: on int8 every cell lands within
  the spread of the v0.10.0 series (the 950K read 1.9K against 1.9K, the 631K generation 238
  against 242). No performance regression — the upgrade is safe.
- **The large shifts came from the nvfp4 cache format**: the 491K read ×1.8 (11.2K → 20.3K),
  the 950K read ×8.3 (1.9K → 15.8K, expert hit 100% against 98.5–99.2%), the 120K generation
  +49% (191 → 285). The price is generation at 311–631K: 631K falls 242 → 101 stably across all
  ten rounds, a property of the format, not of the version.
- **311K + nvfp4 is bimodal**: eight of ten rounds read ~8.7–10.4K tok/s, two read ~21K; it
  reproduces without outside traffic and its cause is not established.
- nvfp4 stays the production choice deliberately: agent tasks read long prompts more than they
  write and gain 1.5–8× on reads; the price is generation at 300–700K of context.

Full distributions and details — in `benchmark.md` (Part 3).

### basalt v0.11.0 (2026-12-24): the engine crash (GPU Xid 31) and recommendations — NOT VERIFIED

After the update to v0.11.0, three engine crashes happened in one day (24.12, at 11:49, 12:34, 14:46)
with the same picture:

- a GPU fault, **NVRM Xid 31 (MMU Fault)** — the engine kernel touched video memory it may not —
  on the main card (RTX 5070 Ti, bus 42:00);
- all three during a prompt read at the moment experts were copied or routed
  (`expert copy event` / `waiting for expert routing failed`); the first right after a request
  carrying eight images;
- the engine process exited with code 1, the server process restarted it automatically and reloaded
  the model (~7 minutes): to clients it looked like a crash or an unload;
- v0.10.0 shows no such entries in the logs, and no exact match exists in the upstream tracker —
  this looks like a new v0.11.0 fault.

Background: less than a gigabyte of video memory was free on either card (the main one ~0.2–0.6 GiB
depending on load; the engine's own reserve at the time — `vram-reserve-mib: 64`).

**Prevention recommendations — not verified** (no proof they help; they are considerations):

1. Raise `vram-reserve-mib` so expert copies do not run at the very edge of memory
   (tried 64 → 128; up to 512 if it repeats). The price: the main card's expert cache shrinks a
   little. The key is read at start — an edit in the web console needs a service restart.
2. If the crashes continue, roll back to v0.10.0 (the backups are in place: `bin/basalt.v0.10.0.bak`
   and the `backup-v0.10.0/` directory, with instructions in `ОТКАТ-v0.11.0.md` of the working
   installation).
3. Report upstream with the diagnostics: Xid 31, the event sequence, the configuration
   (two cards in peer mode, kv=nvfp4, vision, `vram-reserve-mib`).

How to check after an incident: `sudo dmesg | grep Xid` (the hardware side), `grep 'the engine exited'
logs/basalt.log` (the fact and time of the engine restart), the "Conversation cache" panel and the
`/metrics` endpoint (cache states).

### basalt v0.10.0 (2026-12-20): the long-context series, two cards

Same protocol as the v0.9.0 table (seeded word soup, one request at a time, 10 s between requests, ten rounds of all five sizes in steady state, decode timed over 560-token answers). The hardware and setup changed since v0.9.0:

#### RTX 5070 Ti 16 GiB + RTX 5060 Ti 16 GiB

- RTX 5070 Ti 16 GiB (main: weights, KV, workspace) + RTX 5060 Ti 16 GiB (peer: expert tier), `gpu: "1,0"`, `gpu-mode: peer`
- **KV cache int8** (`"kv": "int8"`), max context 1M
- Model: Qwen4-35B-A3B-NVFP4, unchanged

Each cell is the mean of ten measurements, the range in brackets:

| Prompt (tokens) | prefill t/s        | decode t/s        | expert hit        |
| --------------- | ------------------ | ----------------- | ----------------- |
| 120K            | 17668 (17583–17885) | 191.4 (69.5–284.1) | 100.0% (99.9–100.0) |
| 311K            | 18774 (18698–18951) | 174.1 (143.5–231.9) | 100.0% (99.9–100.0) |
| 491K            | 12519 (10931–18155) | 112.4 (83.6–203.7) | 100.0% (100.0–100.0) |
| 631K            | 16367 (15065–16570) | 242.1 (173.1–268.9) | 100.0% (100.0–100.0) |
| 950K            | 1916 (1451–2070)    | 181.5 (157.1–194.0) | 99.7% (98.4–100.0)  |

Versus the v0.9.0 single-card table, every regime rose — prefill 2.2× at 120K (7962 → 17668) and 2.6× at 631K (6421 → 16367); decode at 950K rose from 9.2 to 181.5 t/s and its expert hit from 77.8% to 99.7% — the peer card holds the expert tier beside the KV cells, so the longest context no longer evicts experts. The gain is a mix of three changes at once (engine 0.9.0 → 0.10.0, one card → two, kv nvfp4 → int8) and is not attributable to any single one. The 950K prefill (~8 min a read, 1916 t/s) stays the slow regime, but 181.5 t/s decode makes it usable in steady state where v0.9.0 called it impractical; the working ceiling moved up accordingly. The 491K cell is the noisiest (10931–18155 prefill): expert staging between prompt passes dominates its spread.

#### RTX 5060 Ti 16 GiB

Control run, same engine, one card (2026-12-20, five rounds): to separate the engine change from the hardware one, v0.10.0 was re-measured on the v0.9.0 setup — a single RTX 5060 Ti, `kv: nvfp4`, no peer card:

| Prompt (tokens) | prefill t/s      | decode t/s        | expert hit        |
| ---------------- | ---------------- | ----------------- | ----------------- |
| 120K             | 8455 (6477–9129) | 76.3 (60.7–104.9) | 99.0% (98.3–99.5) |
| 311K             | 8604 (8585–8613) | 97.3 (93.2–104.1) | 98.6% (98.4–98.8) |
| 491K             | 7890 (7881–7898) | 59.8 (15.9–71.9)  | 94.4% (81.2–98.3) |
| 631K             | 6532 (6518–6566) | 39.8 (12.2–61.2)  | 87.8% (72.5–97.9) |

Against the v0.9.0 single-card table (same card, same kv), the engine change is within noise: prefill differs by ≤2% everywhere except 120K (+6%, its five-round spread is wide), decode moves both ways inside the ranges (311K 89.6 → 97.3, 491K equal, 631K 49.0 → 39.8 with overlapping ranges; five rounds per cell, not ten). The v0.10.0 gains in the two-card table above therefore come from the peer card and the kv switch, not from the engine version on one card.

### Mistral 5 Nano pack on this machine (2026-12-20): an experiment

The Mistral 5 Nano Preview pack (95B-A7B, MXFP4, 55.15 GiB, `jesdga/Mistral-5-Nano-Basalt`) was run on this machine to try it as a Qwen4 alternative. Config: `max-context 1048576`, `kv fp8` (model default), MTP drafter default, `expert-cache auto`, `vram-reserve-mib 128`, `pool-affinity smt`, `max-running 2`.

Two cards (5070 Ti main + 5060 Ti peer, host-mediated exchange — the cards have no direct P2P link): peer exchange through the host, prompt path limited to 8192-row chunks (the main card is ~4.6 GiB short for wider ones), expert placement 986 slots on the fast card / 4727 on the peer / 5713 in RAM, decode expert hit 47–62%, 63% of expert reads over PCIe/host. Prefill measured on long prompts: 218K tokens at 2113 t/s, 82K at 1790 t/s.

One fast card (5070 Ti alone, no peer): decode 21.3 t/s on the first request after start (drafter acceptance 90%, expert cache cold at 45%).

Conclusion: the pack works and the 1M context is affordable (the KV cache is tiny — DeltaProduct state plus ~6.4 KiB a position), but on this PCIe 3.0 platform the peer adds little (host-mediated exchange), and decode speeds sit far below the Qwen4-35B-A3B on the same machine (~300 t/s). The pack stays downloaded for future comparisons.

### Muse Glimmer 1.5 pack on this machine (2026-12-21): dense 30B, split only

The Muse Glimmer 1.5 pack (30B dense, NVFP4, 17.98 GiB, `jesdga/Muse-Glimmer-1.5-Basalt`, DFlash 2 drafter) is dense, so it runs in split mode only — one card cannot hold it (the pack exceeds the 16 GiB VRAM). Config: `gpu "1,0"`, `gpu-mode split`, `max-context 1048576`, `kv nvfp4`, `vision dynamic`, `video-max-tokens 32768`, `max-running 4`, `vram-reserve-mib 64`, `pool-affinity smt`.

Cold seeded word-soup prompts, two rounds per size, decode 256 tokens. Drafter on (`spec 16`, the model default) vs off (`spec 0`):

| Prompt | Prefill spec 16 | Prefill spec 0 | Decode spec 16 | Decode spec 0 |
|---|---|---|---|---|
| 8k | 4634 t/s | 5390 t/s | 285 t/s | 38 t/s |
| 64k | 2971 t/s | 3340 t/s | 215–251 t/s | 36 t/s |
| 100k | 2410 t/s | 2674 t/s | 226–238 t/s | 34 t/s |
| 200k | 1579 t/s | 1720 t/s | 193–196 t/s | 30 t/s |
| 500k | 776 t/s | 830 t/s | 25 t/s | 6 t/s |

In a real chat (~36k tokens of history): spec 16 gives prefill ~2700 t/s and decode 60–75 t/s (drafter acceptance 10–12%); spec 0 gives prefill ~4000 t/s and decode 36 t/s. The soup decode numbers with the drafter on are flattered (accepted draft runs dl≈10 on predictable text); the raw split decode rate is 30–38 t/s.

PCIe utilization stays at 5–21% — the split bottleneck is per-layer synchronization latency, not bus bandwidth. Prefill falls with length (attention over the KV cache); at 500k decode collapses either way (25 t/s with the drafter, 6 t/s without).

Conclusion: `spec 0` is faster on prefill everywhere (+7% at 500k, +17% at 8k, ~+45% on chat history) and `spec 16` is faster on decode everywhere. For agent-style fresh long prompts the TTFT win of `spec 0` dominates; for chat with a growing history the cached prefill is cheap and the drafter's decode win dominates. 64–100k prompts are usable; 500k is not. The pack stays downloaded for future comparisons.

#### Concurrency on this machine (2026-12-21): prefill batches, decode collapses

Single-stream GPU utilization is ~50% (nvidia-smi mean), so 2 and 4 simultaneous requests were tried at 64k/100k/200k (`spec 0`, decode 256 tokens). Per-request prefill speed is unchanged at any concurrency (3340 / 2673 / 1720 t/s — prefill batches well), but decode does not share: aggregate decode throughput falls instead of growing, and one slot starves the others.

| Prompt | Concurrency | Batch wall | Mean TTFT | Mean decode | Decode range |
|---|---|---|---|---|---|
| 64k | 1 | 21.5 s | 17.6 s | 35.6 t/s | — |
| 64k | 2 | 39.5 s | 26.4 s | 19.5 t/s | 6.3–32.8 t/s |
| 64k | 4 | 136.9 s | 57.9 s | 2.8 t/s | 2.0–4.0 t/s |
| 100k | 1 | 38.5 s | 34.3 s | 34.3 t/s | — |
| 100k | 2 | 73.8 s | 68.7 s | 16.4 t/s | 3.5–29.3 t/s |
| 100k | 4 | 227.2 s | 112.5 s | 2.0 t/s | 1.3–3.5 t/s |
| 200k | 1 | 111.4 s | 106.6 s | 30.2 t/s | — |
| 200k | 2 | 231.4 s | 159.8 s | 4.3 t/s | 1.1–7.6 t/s |
| 200k | 4 | 677.5 s | 275.1 s | 0.8 t/s | 0.4–1.1 t/s |

Mean GPU utilization stays at 42–64% even at ×4 (100% bursts only during prefill). Conclusion: for this dense split model parallelism is not a throughput lever — it is a latency tax on everyone. `max-running 1–2` is the sane range; ×4 makes decode 10–37× slower than a single stream. Sizes above 200k were not tested in parallel — single-stream is already unusable there.

### basalt v0.9.0 (2026-12-19): the long-context series

The same synthetic prompts as the 0.8.0 table (seeded word soup, one request at a time, 10 s between requests), now ten rounds of all five sizes in steady state. Each cell is the mean of ten measurements, the range in brackets:

| Prompt (tokens) | prefill t/s      | decode t/s        | expert hit        |
| --------------- | ---------------- | ----------------- | ----------------- |
| 120K            | 7962 (6900–8529) | 97.2 (40.1–108.5) | 98.5% (97.4–98.9) |
| 311K            | 8568 (8561–8579) | 89.6 (84.2–93.9)  | 98.1% (97.7–98.4) |
| 491K            | 7839 (7834–7847) | 59.6 (22.9–66.4)  | 95.7% (89.2–96.9) |
| 631K            | 6421 (6358–6495) | 49.0 (46.8–56.1)  | 94.6% (93.6–95.7) |
| 950K            | 606 (602–613)    | 9.2 (8.7–9.6)     | 77.8% (73.4–80.4) |

Decode is timed over 512-token answers so every point is a real sample, not a 14-token stub. Against the v0.8.0 single-shot numbers: 631K decode rose from 16.7 to 49.0 t/s and its expert hit from 66.3% to 94.6% — v0.9.0 keeps the whole expert tier page-locked in RAM (the 45% cap was Windows-only and no longer applies on native Linux), so long prompts stop evicting the expert cache. The 950K regime stays impractical in steady state (prefill ~606 t/s, ~27 min a read) — the same conclusion the 0.8.0 measurements reached; a one-off 5882 t/s reading on a freshly restarted engine does not survive repetition. The working ceiling remains around 768K (631K tokens actual): 49 t/s decode at 94.6% hit.

### basalt v0.8.0 (2026-12-16)

The same hardware and the same protocol (three runs) as above; the config is the one above with `pool-affinity: smt`.

| Scenario                                                                | Result                                                                                                                                    |
| ----------------------------------------------------------------------- | ----------------------------------------------------------------------------------------------------------------------------------------- |
| **Single stream**, 2000 completion tokens                               | 112–166 t/s (runs 112 / 166 / 153; v0.7.3 was 117–150)                                                                                    |
| **Two streams**, different domains, 5–8K prompts (`pool-affinity: smt`) | 166–179 t/s aggregate, ~171 average (v0.7.3: ~179 average — equal within the dflash2 acceptance spread: 28–58% here against 43–62% there) |
| Expert cache, in all tests                                              | hit 98.6–99.4%, PCIe 0.0%                                                                                                                 |

Single stream is ~+8% over v0.7.3 (0.8.0 speeds Qwen4-35B-A3B's verify windows); the two-stream
aggregate is equal within the drafter-acceptance variance.

#### Long contexts: the KV cache format v0.8.0 (2026-12-18)

On this machine the decode speed collapses on long contexts (100–600K tokens): the conversation's KV cache pushes the expert cache out of VRAM, the expert hit falls from 95–99% to 50–87%, and the experts stream instead of hitting.

##### The fix
- changing the KV format: `"kv": "nvfp4"` in the model entry (7.0 KB a token against int8's 11.8; the KV ceiling grows from 979,712 to 1,633,792 cells)
- setting `"vram-reserve-mib": 64`. The cost is small and documented upstream: about +0.004 to +0.008 KLD against int8 (suite v2).

##### The measurements
The same synthetic prompts, measured the same way (thinking-token timing, one request at a time) before and after the switch:

| Prompt (tokens) | int8: prefill / decode / hit | **nvfp4: prefill / decode / hit** |
| --------------- | ---------------------------- | --------------------------------- |
| 120K            | 3420 t/s / 3.1 t/s / 86.6%   | **4951 / 4.0 / 92.8%**            |
| 311K            | 5618 / 25.5 / 82.9%          | **6672 / 49.8 / 91.6%**           |
| 491K            | —                            | **7862 / 29.8 / 81.3%**           |
| 631K            | 3456 / noisy / 50–62%        | **6549 / 16.7 / 66.3%**           |

The two-stream aggregate on real conversations improves the same way: a live 557K-token session decoded 4.8 t/s (hit 51.2%) on int8 and 22.7 t/s (hit 76.9%) after the switch. The ~950K regime stays impractical in both formats (prefill ~800 t/s, hit ~51%): the working ceiling remains around 768K — `max-context: 786432` refuses the pathological reads with honest numbers instead.

The config the long-context numbers were taken with (the rest as in the block above):

```json
"models": [{ ..., "kv": "nvfp4", ... }],
"engine": { ..., "vram-reserve-mib": 64, ... }
```

### basalt v0.7.3 (2026-12-11)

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

| Scenario                                                                                                                 | Result                                                  |
| ------------------------------------------------------------------------------------------------------------------------ | ------------------------------------------------------- |
| **Single stream**, 2000 completion tokens (one child thread per physical core, `pool-affinity: all`)        | 110–150 t/s                                             |
| **Two streams**, different domains, 5–8K prompts (one child thread per physical core, `pool-affinity: all`) | ~167 t/s aggregate                                      |
| **Two streams**, different domains, 5–8K prompts (one child thread per logical CPU, `pool-affinity: smt`)                | ~179 t/s aggregate (**+7–8%**, three-iteration average) |
| Q8_K activation quantizer, in all tests                                                                                  | 4.6× the scalar reference (7.25 vs 1.56 GB/s)           |
| Expert cache, in all tests                                                                                               | hit 98–99%, PCIe 0.0%                                   |

The SMT option helps when two streams run on different domains (the expert cache stops covering both and the CPU tier works for real); `pool-affinity: smt` gives no gain for a single stream.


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
