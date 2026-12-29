# glimmer-385

An extremely narrow, hardware-specific inference engine for **Meta Muse Glimmer 1.5 30B (`INT4`) + DFlash-2 Drafter (`INT4-assistant`)** targeting exclusively the **AMD Ryzen AI Max Pro 385 ("Strix Halo")** — using **Radeon 8050S (`gfx1151`, RDNA 3.5)** and **XDNA 2 (`aie2p`, 50 TOPS)** directly through **ROCm 10.2 HIP + zero-XRT HSA (`hsa_ext_amd_aie.h`)** with zero weight duplication in unified memory.

## Why `glimmer-385`?

- **100.00% Bit-Exact Meta QAT Weights (`.g385` container):** Stores Meta's exact `fractional_q4 (gs=256)` (`w = (q + offset) * scale`, `4.125 bpw`, `13.42 GiB` 52-layer LLM + `1.63 GiB` 5-layer DFlash-2 + `1.54 GiB` lazy Vision = `15.05 GiB` active text footprint) with **0 mismatches out of 27,854,780,928 target weights** (vs GGUF `Q4_K` at `96.59%` LLM / `77.57%` DFlash-2) and exact `bf16(w + 1)` sandwich RMSNorm numerics.
- **Native `gfx1151` W4A8 + W4A16 Kernels (`0` Register Spills Across All 262 Library/Engine Kernels):**
  - Target decode `M=1` (`v_dot4_i32_iu8` / `sudot4`) + **`M=1` `hipGraph` capture** + **fused `A4+K1` (`post_norm_residual_add_rmsnorm_quant_i8`)**: **`94.3%–104.7%`** of measured cold-L3 LPDDR5X Read Roofline (`237.63 GB/s`), **`9.03×`** faster than `rocBLAS i8_r`.
  - Target verify `M=16` (`v_wmma_i32_16x16x16_iu8`, `ld_u4_nt` streaming weights, XOR-swizzled `As`, `2176 B` stride-padded `o_proj`, `hipGraph` capture, precomputed `__constant__` RoPE `inv_freq`, Split-KV early-exit + fused `combine_gated_quant_i8`, and GPU two-stage `extract_topk_softcap_rows` cutting stochastic D2H `12.93 MB → 8 KB`): up to **`152.24 tok/s`** repetitive and **`-8.40 ms/cycle` (`-9.75%`)** verify trim over M6.
  - Exact **W4A16** (`v_wmma_f32_16x16x16_bf16_w32`, direct global `uint4` loads, fused `qkv_proj`/`kv_proj`) matching Meta's `int4-assistant` training spec, plus **SWA-4096** wraparound-safe sliding-window ring buffers (`window=2048`) and **lossless stochastic** (`temp > 0`) DFlash-2 rejection sampling.
- **Day-1 Zero-XRT XDNA 2 (`aie2p`) NPU via ROCm 10.2 HSA:**
  - Dispatched directly via `hsa_amd_aie_kernel_dispatch_packet_t` on `/dev/accel/accel0` with compiled `mlir-aie 1.5.0` / Peano kernels (`0` DM/stack overlaps across all `12` kernels / `384` CoreTiles).
  - **Zero-Copy Unified Memory:** Read-only `.g385` weights reside once in `cpu_coarse` (`alloc_shared_buffer()`, full GPU L2 caching) while mutable NPU↔GPU activation scratch uses `cpu_fine` (`alloc_shared_coherent_buffer()`, hardware-coherent).
  - **Zero-PDI-Switch Hybrid GPU+NPU Prefill (`--npu-prefill`):** Runs single-PDI `fq4_xstat_mlp_up` across all 104 `gate_proj`/`up_proj` calls (55% of prefill FLOPs, **`0` PDI switches**), delivering **32/32 bit-exact greedy parity** vs GPU-only and up to **`1.30×–1.42×`** shape-level speedup (`+9–14%` end-to-end 30B prefill speedup) at identical APU power.
  - **NPU kept strictly idle during decode** (empirically avoiding the `-9.14%` LPDDR5X bus contention penalty measured in M1B).
- **Zero-Dependency OpenAI-Compatible Local Server (`glimmer-server`):** POSIX HTTP/1.1 + SSE streaming (`/health`, `/v1/models`, `/v1/chat/completions`, `/v1/completions`), strict RFC 9112 framing, RFC 3629 UTF-8 sanitization, `poll()` slowloris protection, bounded RAII worker pool, and clean `SIGTERM` teardown.

---

## Benchmarks vs. `llama.cpp` ROCm (`gfx1151`)

Measured on **AMD Ryzen AI Max Pro 385** (32 GB LPDDR5X-8000, Radeon 8050S `gfx1151`, XDNA 2 `aie2p`, ROCm 10.2.0, `ttm.pages_limit=6291456` = 24 GiB). See [BENCHMARKS.md](BENCHMARKS.md) for full rooflines, kernel progressions, and clock/power telemetry.

### Head-to-Head End-to-End 30B (Matched `40–43 W` Envelope | Peak `~60 W` Envelope)

| Workload (Muse Glimmer 1.5 30B) | `llama.cpp` ROCm (`UD-Q4_K_XL` + `dflash Q4_K_M`, `-ngl 99 -fa 1`) | **`glimmer-385`** (`.g385` Exact QAT + W4A16 DFlash-2 + `aie2p` Hybrid) | Speedup vs. `llama.cpp` |
| :--- | :---: | :---: | :---: |
| **Unassisted Decode (`tg128`)** | `12.79 tok/s` *(14.62 @ ~60 W)* | **`14.45 tok/s`** *(**`15.57`** @ ~60 W = **94.4% Read Roofline**)* | **`1.13×`** *(+6.5% @ ~60 W)* |
| **DFlash-2 Coding (`n=512`, `temp=0`)** | `23.4 tok/s` *(28.0 @ ~60 W)* | **`39.29 tok/s`** *(**`59.46–71.08`** @ ~60 W; 512/512 deterministic)* | **`1.68×`** *(**`2.12×`** @ ~60 W)* |
| **DFlash-2 Prose (`n=256`, `temp=0`)** | `17.2 tok/s` *(21.1 @ ~60 W)* | **`21.94 tok/s`** *(**`30.46`** @ ~60 W; stochastic `temp=1.0`: `23.53`)* | **`1.28×`** *(**`1.44×`** @ ~60 W)* |
| **DFlash-2 Repetitive Continuation** | — | **`152.24 tok/s`** (`15.50 tok/cycle`, `96.7%` acceptance) | **`10.4×` vs `tg128`** |
| **Prefill `pp1024` (Hybrid `--npu-prefill`)** | `252.35 tok/s` *(322.96 @ ~60 W)* | **`275.1 tok/s`** *(GPU-only: `263.2`; `380.4` @ ~60 W; **`286.5`** @ 2258 tok; 32/32 parity, `0` PDI switches)* | **`1.09×`** *(**`1.14×`** @ 2258 tok)* |

---

## Building

Prerequisites: ROCm 10.2 (`hipcc`, `rocblas`, `hsa-runtime64`), CMake ≥ 3.24, Python 3.12 venv with `mlir-aie 1.5.0` + `llvm-aie` (Peano) for rebuilding NPU `.pdi`/`.bin` artifacts, and kernel parameter `ttm.pages_limit=6291456` (24 GiB) for full 30B loading.

```bash
# 1. Configure & build C++/HIP/HSA libraries, CLI, server, tests, and benchmarks
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release
cmake --build build -j$(nproc)

# 2. Run all unit & kernel parity tests (4/4 CTest suites)
ctest --test-dir build --output-on-failure

# 3. (Optional) Rebuild AIE2P NPU prefill & vision artifacts into build/npu_kernels/
source .venv/bin/activate
python tools/npu_kernels/build_fq4_xstat.py --name fq4_xstat_mlp_up_m256 --M 256 --K 6656 --N 19968 --n-iters 13 --nt 64 --wt-packed4
python tools/npu_kernels/build_fq4_xstat.py --name fq4_xstat_mlp_up_m128 --M 128 --K 6656 --N 19968 --n-iters 13 --nt 64 --wt-packed4
```

## Converting Official Meta INT4 Weights to `.g385`

```bash
python tools/convert_to_g385.py --role target  --input /home/leo/models/muse-glimmer-1.5/int4           --output /home/leo/models/muse-glimmer-1.5/g385/muse-glimmer-1.5-30b-int4.g385 --verify
python tools/convert_to_g385.py --role dflash2 --input /home/leo/models/muse-glimmer-1.5/int4-assistant --output /home/leo/models/muse-glimmer-1.5/g385/dflash2-muse-glimmer-1.5-30b-int4.g385 --verify
python tools/convert_to_g385.py --role vision  --input /home/leo/models/muse-glimmer-1.5/int4           --output /home/leo/models/muse-glimmer-1.5/g385/vision-muse-glimmer-1.5-30b-int4.g385 --verify
```

## Running `glimmer-cli` & `glimmer-server`

```bash
# CLI with W4A16 DFlash-2 + hipGraph + Zero-Copy Hybrid GPU+NPU Prefill
./build/src/engine/glimmer-cli \
  --model /home/leo/models/muse-glimmer-1.5/g385/muse-glimmer-1.5-30b-int4.g385 \
  --draft /home/leo/models/muse-glimmer-1.5/g385/dflash2-muse-glimmer-1.5-30b-int4.g385 \
  --tokenizer /home/leo/models/muse-glimmer-1.5/int4/tokenizer.json \
  --npu-prefill --chat --temp 0 --max-tokens 512 \
  --prompt "Write a clean Python implementation of Dijkstra's algorithm using heapq."

# OpenAI-compatible local HTTP/SSE server (http://127.0.0.1:8080/v1/chat/completions)
./build/src/engine/glimmer-server \
  --model /home/leo/models/muse-glimmer-1.5/g385/muse-glimmer-1.5-30b-int4.g385 \
  --draft /home/leo/models/muse-glimmer-1.5/g385/dflash2-muse-glimmer-1.5-30b-int4.g385 \
  --tokenizer /home/leo/models/muse-glimmer-1.5/int4/tokenizer.json \
  --npu-prefill --host 127.0.0.1 --port 8080
```

## Architecture & Milestones

See [DESIGN.md](DESIGN.md) for the full quantization derivation, hardware placement map, and memory budget. Every milestone was implemented by `Gemini Helium (High)` and signed off via adversarial Ralph-loop review by `Gemini Neon (High)` and `Gemini Neon (XHigh)`:

- `m1-baselines-pass` — `gfx1151` rooflines, `rocBLAS` baselines, Day-1 zero-XRT `aie2p` HSA runtime & hybrid scaling
- `m2-g385-pass` — Bit-exact `.g385` container, row-chunked converter (`0 / 27.85B` mismatches), zero-copy loader
- `m3-w4a8-pass` — Production `gfx1151` `fractional_q4` W4A8 kernels (`0/146` spills, `3.32×` `o_proj` win)
- `m4-npu-hybrid-pass` — Production `aie2p` FQ4 v4 + single-PDI `down_proj` + Vision v3.2 + `cpu_coarse`/`cpu_fine` Hybrid Prefill (`0/384` CoreTile overlaps)
- `m5-engine-server-pass` — Full 52-layer LLM + W4A16 DFlash-2 engine, SWA-4096, `hipGraph`, lossless stochastic speculative decoding, Hybrid GPU+NPU prefill integration, and OpenAI `glimmer-server` (`0/250` GPU spills)
- `m6-release-pass` — Matched-power & peak head-to-head benchmarks vs `llama.cpp` ROCm, documentation, and final verification
- `m7-trim-pass` — Meta INT4 QAT latency trim (`A2` `6.1×` RoPE table, `A3` Split-KV early-exit + fused combine-quant `-40.4%` attn, fused `A4+K1` `2.2×`, `K4` `ld_u4_nt` `-8.4 ms/cyc` verify, DFlash-2 `M=15` fused-softcap `lm_head`, `M=1` `hipGraph`, GPU top-K stochastic `-1,600×` D2H; `0/262` spills, `152.24 tok/s` peak)
