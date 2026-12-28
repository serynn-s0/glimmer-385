# glimmer-385 Benchmarks Log

**Machine:** AMD Ryzen AI Max Pro 385 (Strix Halo) — Radeon 8050S (`gfx1151`, 32 CUs), XDNA 2 (`aie2p`, 50 TOPS), Zen 5 (8C/16T), 32 GB LPDDR5X-8000 (256 GB/s theoretical), Arch Linux 7.3.10, ROCm 10.2.0.

All benchmarks must:
- Flush L3/MALL cache (working set ≥ 256 MB for bandwidth tests)
- Include warmup iterations and explicit hardware synchronization (`hipDeviceSynchronize` / `hsa_signal_wait_scacquire`)
- Compare directly against the recorded hardware roofline and baseline engine (`rocBLAS` / `llama.cpp`)

---

## 1. Hardware Rooflines (Measured on This Machine — Uncontended)

| Metric | Theoretical Peak | Measured Baseline (Batched \| Median \| Min) | Notes |
| :--- | :---: | :---: | :--- |
| `gfx1151` LPDDR5X Read Bandwidth | 256.0 GB/s | **`236.79` \| `237.63` \| `244.62` GB/s** (**92.5% / 95.6%**) | 512 MiB (`16×` MALL), `waveSeq 1024`, post-250 ms burn-in (`fclk=1850 MHz`) |
| `gfx1151` LPDDR5X R+W Copy Bandwidth | 256.0 GB/s | `207.88` \| `211.24` \| `213.71` GB/s (81.2% / 83.5%) | 512 MiB (`stride 1024`), poisoned-buffer verified |
| `gfx1151` LPDDR5X Write Bandwidth | 256.0 GB/s | `136.17` \| `133.76` \| `149.99` GB/s (53.2% / 58.6%) | 512 MiB (`uint4 1024`), full-buffer verified |
| `gfx1151` `v_wmma_i32_16x16x16_iu8` Peak | ~45.9 TOPS @ 2.8 GHz | **`35.46` \| `35.66` \| `36.09` TOPS** | 512 waves, 32 back-to-back WMMAs (`neg_lo:[1,0,0]`), TDP-clamped ~2.2 GHz |
| `gfx1151` `v_dot4_i32_iu8` (`sudot4`) Peak | — | `17.93` \| `16.20` \| `17.11` TOPS | 512 waves, non-cancelling accumulators |
| `aie2p` NPU HSA Dispatch Latency | — | **`53.65` min / `61.33` med µs** (single)<br>**`19.15` min / `20.59` med µs/disp** (chained b=32) | Zero-XRT ROCm 10.2 `hsa_ext_amd_aie.h`; 10/10 multi-PDI switch stress PASS (50 queue recreations, 0 timeouts) |
| `aie2p` NPU DMA Bandwidth (cold-MALL) | ≤256 GB/s | **`34.78` med / `35.47` peak GB/s R+W** (8-ch, `128 MiB in + 128 MiB out = 256 MiB R+W`)<br>`34.96` med / `35.31` peak GB/s R+W (16-ch, `128 MiB in + 128 MiB out = 256 MiB R+W`) | Saturates at ~35 GB/s R+W on ShimDMA (8-ch ≈ 16-ch) |
| `aie2p` NPU INT8 GEMM (Silicon Peak) | 50.0 TOPS | **`40.14` med / `40.19` peak TOPS** (**80.3% / 80.4%**) | 32-core custom `vmac` reg-resident (`gemm_i8_regpeak_r1024`, outer `volatile` trip-count guard, 0/131,072 mismatches; 1.69× faster than AMD `mm_aie2p.h` `23.80 TOPS`) |
| `aie2p` NPU INT8 GEMM (Streaming `1024×4096×2048`) | 50.0 TOPS | `12.78` med / `12.84` peak TOPS (25.7%) | DMA-bound on 8-bit weights (`20 MiB` < 32 MiB MALL → ~44 GB/s MALL-warm effective traffic); M4 `W4` weights halve traffic |
| **Zero-Copy Shared Pool (`alloc_shared_buffer`)** | 256.0 GB/s | **`244.88 GB/s`** GPU `M=1` GEMV (**`+1.54%`** vs `hipMalloc` `241.16 GB/s`) | CPU `FINE_GRAINED` pinned vmem mapped RW to `{CPU, gfx1151, aie2p}`; `0/19968` verified; **zero GPU bandwidth penalty** |
| **Hybrid `gfx1151` + `aie2p` Simultaneous Peak Compute** | ~85–96 TOPS | **`61.18 TOPS`** (`GPU 32.87` + `NPU 28.31`)<br>**`1.91×` vs GPU-only** (`84.9%` of ideal sum `72.05 TOPS`) | Matched 500 ms same-mode pre-burn + 1000 ms timed windows, mid-window clocks (`57.0 W`, `68°C`), post-concurrent verify PASS |
| **Hybrid `gfx1151` + `aie2p` Simultaneous Tiled GEMM (`1024×4096×2048`)** | — | **`35.00 TOPS`** (`GPU 27.33 [98.3% solo]` + `NPU 7.67`)<br>**`1.26×` vs GPU-only** (`86.2%` of ideal sum) | Zero meaningful GPU slowdown; post-concurrent verify PASS (`0/2,097,152` NPU, `0` GPU) |
| **GPU Decode + Concurrent NPU DMA Contention** | — | GPU solo `241.16` → **`219.12 GB/s` (`-9.14%`)** + NPU `17.19 GB/s` (`236.31 GB/s` total) | Cold-L3 `531.6 MB` (`507.0 MiB`) `M=1` W4A8 GEMV + `128 MiB in + 128 MiB out = 256 MiB` NPU R+W DMA; empirically locks **NPU-idle-during-decode** rule |

---

## 2. External Baselines (`rocBLAS` / `llama.cpp`)

| Engine / Kernel | Shape / Model | Throughput (Time) | % of Measured Roofline | Notes |
| :--- | :--- | :---: | :---: | :--- |
| `rocBLAS f16_r` (compute `f32_r`) | `M=1, N=19968, K=6656` | `0.212 TFLOPS` (`1.253 ms`) | — | Reference FP16 BLAS |
| `rocBLAS i8_r -> i32_r` | `M=1, N=19968, K=6656` | `0.104 TOPS` (`2.565 ms`) | — | Reference INT8 BLAS |
| `rocBLAS f16_r` (compute `f32_r`) | `M=16, N=19968, K=6656` | `2.43 TFLOPS` (`1.751 ms`) | — | Reference FP16 DFlash-2 verify shape |
| `rocBLAS i8_r -> i32_r` | `M=16, N=19968, K=6656` | `3.82 TOPS` (`1.113 ms`) | — | Reference INT8 DFlash-2 verify shape |
| `rocBLAS f16_r` (compute `f32_r`) | `M=512, N=19968, K=6656` | `22.31 TFLOPS` (`6.101 ms`) | — | Reference FP16 prefill shape |
| `rocBLAS i8_r -> i32_r` | `M=512, N=19968, K=6656` | **`31.88 TOPS` (`4.268 ms`)** | **89.9% of 35.46 TOPS WMMA peak** | **+43% faster than FP16** — confirms `W4A8` bet! |
| `rocBLAS i8_r -> i32_r` | `M=512, N=6656, K=19968` | **`30.51 TOPS` (`4.461 ms`)** | 86.0% of WMMA peak | `down_proj` prefill shape |
| `llama.cpp` (ROCm `gfx1151`, `llama-bench`, `-ngl 99 -fa 1`) | Muse Glimmer 1.5 `UD-Q4_K_XL` (`14.60 GiB`) | **`pp512: 326.67 ± 5.99 tok/s`**<br>**`pp1024: 322.96 ± 1.60 tok/s`**<br>**`tg128: 14.62 ± 0.04 tok/s`** | 88.6% Read BW (`tg128`) | Official `llama-bench` ROCm baseline (`r=3`) |
| `llama.cpp` (ROCm `gfx1151`, `llama-cli` DFlash-2) | `UD-Q4_K_XL` + `dflash Q4_K_M` (`reasoning_effort=low`, `temp=0`) | Coding (`n=512`): **`28.0 tok/s`**<br>Prose (`n=256`): **`21.1 tok/s`** | — | Apples-to-apples ROCm DFlash-2 baseline (`-ngl 99 -ngld 99 -fa on`) |

---

## 3. `glimmer-385` Kernel & Engine Progression

| Milestone | Component / Optimization | Metric | vs. Roofline | vs. Baseline | Review Status |
| :--- | :--- | :---: | :---: | :---: | :---: |
| **M1A** | Prototype `M=1` raw `4.0 bpw` W4A8 `sudot4` GEMV (`19968×6656`, cold-L3) | **`0.277 ms` bat (`240.09 GB/s`) / `0.282 ms` med (`236.05 GB/s`)** | **99.3% med Read BW** | **9.26× faster than `rocBLAS i8_r`**, **4.52× vs `f16_r`** | **PASS** (Neon High) |
| **M1A** | Prototype `M=16` `int8×uint8` WMMA GEMM (`19968×6656`, coalesced `BK=128`) | **`0.587 ms` bat (`228.79 GB/s`, `7.25 TOPS`)** | **96.6% bat Read BW** | **1.90× faster than `rocBLAS i8_r`**, **2.98× vs `f16_r`** | **PASS** (Neon High) |
| **M1A** | Prototype `M=512` `int8×uint8` WMMA GEMM (`19968×6656`, `BM64/BN128/BK128`) | `7.018 ms` bat (`19.39 TOPS`) / `6.574 ms` min (`20.70 TOPS`) | 54.7% WMMA peak | 0.61× vs `rocBLAS i8_r` (target >85% in M3!) | **PASS** (Neon High) |
| **M1B** | Zero-XRT ROCm 10.2 HSA `aie2p` runtime + 32-core `vmac` INT8 GEMM (`regpeak_r1024`) | **`40.14` med / `40.19` peak TOPS**; `19.15 µs` chained disp | **80.4% of 50 TOPS** | **1.69× faster than AMD `mm_aie2p.h`** (`23.80 TOPS`) | **PASS** (Neon XHigh) |
| **M1B** | Zero-copy `{CPU, gfx1151, aie2p}` shared pool + Hybrid GPU+NPU Compute (`bench_hybrid_gpu_npu`) | **`61.18 TOPS` peak** (`1.91×` GPU); **`35.00 TOPS` tiled** (`1.26×` GPU); **`244.88 GB/s`** shared GPU GEMV | **84.9%–86.2% ideal scaling**; **103.1% Read BW** | Zero GPU penalty on shared weights; `-9.14%` decode contention confirms NPU-idle decode | **PASS** (Neon XHigh) |
| **M3** | K1/K2 Fused `rmsnorm_quant_i8` & single-pass `swiglu_quant_i8` (`0` spills) | K1 `M=512` `0.1057 ms` (`96.8 GB/s`); K2 `M=1` `0.0071 ms` (`3.6×` vs 2-pass K2), `M=16` `0.0077 ms` (`207.4 GB/s`), `M=512` `0.2473 ms` (`206.7 GB/s`) | 87% Read BW on K2 | Eliminates double `expf` pass & standalone quant kernel launches | **PASS** (Neon XHigh) |
| **M3** | K3 `M=1` `fractional_q4 gs=256` (`4.125 bpw`) `sudot4` GEMV (cold-L3) | `mlp_up` **`0.284 ms` (`241.30 GB/s`)**; `down_proj` **`0.299 ms` (`229.44 GB/s`)**; `qkv_gate` **`0.131 ms` (`228.57 GB/s`)**; `o_proj` padded `2176 B` **`0.063 ms` (`224.08 GB/s`)**; `lm_head` **`2.788 ms` (`248.84 GB/s`)** | **94.3%–104.7% Read BW** | **`9.03×` faster than `rocBLAS i8_r`**; `o_proj` **`1.63×`** vs unpadded `2048 B` | **PASS** (Neon XHigh) |
| **M3** | K4 `M=16` DFlash-2 Verify `fractional_q4 gs=256` WMMA + Split-K (cold-L3) | `mlp_up` **`0.312 ms` (`222.10 GB/s`)**; `down_proj` SK=2 **`0.339 ms` (`203.70 GB/s`)**; `qkv_gate` **`0.143 ms` (`211.47 GB/s`)**; `o_proj` padded `2176 B` (`bn=32, sk=1`) **`0.073 ms` (`196.69 GB/s`)**; `lm_head` **`2.967 ms` (`235.93 GB/s`)** | **82.8%–99.3% Read BW** | **`3.57×` faster than `rocBLAS i8_r`**; `o_proj` **`3.32×`** vs unpadded `bn=64` (saves `~8.8 ms` / 52 layers) | **PASS** (Neon XHigh) |
| **M3** | K5 Prefill `fractional_q4 gs=256` WMMA (zero-pad XOR swizzle `As` + `tn` streaming) | `M=512` `mlp_up` **`4.736 ms` (`28.74` bat / `29.23` min TOPS)**; `q/gate` **`0.942 ms` (`29.65` / `30.08` TOPS)**; `M=64` `mlp_up` **`0.790 ms` (`21.53 TOPS`)** | **81.0%–83.6% WMMA peak** | **`1.48×` vs M1A**, **`90.2%` of `rocBLAS i8_r`** while unpacking 4-bit + fractional offsets live (`1.78×` at `M=64`) | **PASS** (Neon XHigh) |
| **M4** | `aie2p` NPU FQ4 v4 (`NT=64`, `II=4` 2×2 microkernel, 2-stage 6-term fold, single-PDI `down_proj`) | `mlp_up_m256` **`8.63 TOPS`** (`7.89 ms`); `qkv_gate_m256` **`8.92 TOPS`**; `o_proj_m256` **`8.46 TOPS`**; single-PDI `down_proj_m256` **`32.6×` faster** (`503.7 → 15.46 ms` under 35W cap; `0` DM/stack overlaps, `cos >= 0.999998`, `max_ulp <= 1`) | **100% MAC `II=4`** in `kb` loop | **`5.9×` vs M4 v1** (`1.51 TOPS`); zero PDI switching on all 4 LLM shapes | **PASS** (Neon XHigh) |
| **M4** | `aie2p` NPU Vision `ViT-G/14` v3.2 (`bfp16ebs8` direct integer mantissas, `sum(x_bfp)`, flipped `nb/mb/gb`) | Real `.g385` `4/4` PASS: `qproj` **`1.62T`** (`cos=0.999965`), `vproj` **`2.23T`** (`0.999975`), `fc1` **`1.75T`** (`0.999956`), `fc2` **`2.08T`** (`0.999980`); `vis_prep_x` **`0 B` stack** | 0 DM/stack overlaps | **`3.2×–4.7×` vs M4 v1** (`0.47–0.69 TFLOPS`), `0` `jl fp16_to_f32_scalar` | **PASS** (Neon XHigh) |
| **M4** | Zero-Copy `cpu_coarse`/`cpu_fine` Pools + `HybridPrefillExecutor` (`bench_hybrid_prefill`, cold-MALL ≥256 MiB) | Warm-L2 `GPU→NPU→GPU` coherency **`4/4` PASS**; `cpu_coarse` recovers **`4.16×`** K5 vs `cpu_fine`; Hybrid beats GPU-only on **4/4 shapes** (`M=1024`, `max_ulp=0`): `mlp_up` **`1.30×`**, `qkv_gate` **`1.29×`**, `o_proj` **`1.23×–1.32×`**, `down_proj` **`1.42×`** | Same-watt **`+20%–42%`** TOPS/W under 35–44 W APU cap | Zero weight duplication in unified RAM; beats GPU-only across all `M ∈ {512, 768, 1024}` | **PASS** (Neon XHigh) |
