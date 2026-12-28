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
| `aie2p` NPU HSA Dispatch Latency | — | *In progress (M1B)* | Empty / minimal AQL packet round-trip |
| `aie2p` NPU INT8 / BFP16 GEMM | 50.0 TOPS | *In progress (M1B)* | Via `hsa_ext_amd_aie.h` + `mlir-aie 1.5.0` |
| `aie2p` NPU DMA Bandwidth | ≤256 GB/s | *In progress (M1B)* | Shared LPDDR5X via ShimTiles |
| **Hybrid `gfx1151` + `aie2p` Simultaneous GEMM** | ~85–96 TOPS | *Pending M1B* | Proves combined prefill compute scaling |
| **GPU Decode + Concurrent NPU Traffic** | — | *Pending M1B* | Verifies shared-bus contention penalty |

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
| `llama.cpp` (ROCm `gfx1151`) | Muse Glimmer 1.5 `UD-Q4_K_XL` | *Pending download + GTT* | *TBD* | Binaries built (`build-rocm/bin/llama-bench`) |

---

## 3. `glimmer-385` Kernel & Engine Progression

| Milestone | Component / Optimization | Metric | vs. Roofline | vs. Baseline | Review Status |
| :--- | :--- | :---: | :---: | :---: | :---: |
| **M1A** | Prototype `M=1` raw `4.0 bpw` W4A8 `sudot4` GEMV (`19968×6656`, cold-L3) | **`0.277 ms` bat (`240.09 GB/s`) / `0.282 ms` med (`236.05 GB/s`)** | **99.3% med Read BW** | **9.26× faster than `rocBLAS i8_r`**, **4.52× vs `f16_r`** | **PASS** (Neon High) |
| **M1A** | Prototype `M=16` `int8×uint8` WMMA GEMM (`19968×6656`, coalesced `BK=128`) | **`0.587 ms` bat (`228.79 GB/s`, `7.25 TOPS`)** | **96.6% bat Read BW** | **1.90× faster than `rocBLAS i8_r`**, **2.98× vs `f16_r`** | **PASS** (Neon High) |
| **M1A** | Prototype `M=512` `int8×uint8` WMMA GEMM (`19968×6656`, `BM64/BN128/BK128`) | `7.018 ms` bat (`19.39 TOPS`) / `6.574 ms` min (`20.70 TOPS`) | 54.7% WMMA peak | 0.61× vs `rocBLAS i8_r` (target >85% in M3!) | **PASS** (Neon High) |
