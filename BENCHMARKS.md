# glimmer-385 Benchmarks Log

**Machine:** AMD Ryzen AI Max Pro 385 (Strix Halo) — Radeon 8050S (`gfx1151`, 32 CUs), XDNA 2 (`aie2p`, 50 TOPS), Zen 5 (8C/16T), 32 GB LPDDR5X-8000 (256 GB/s theoretical), Arch Linux 7.3.10, ROCm 10.2.0.

All benchmarks must:
- Flush L3/MALL cache (working set ≥ 256 MB for bandwidth tests)
- Include warmup iterations and explicit hardware synchronization (`hipDeviceSynchronize` / `hsa_signal_wait_scacquire`)
- Compare directly against the recorded hardware roofline and baseline engine (`rocBLAS` / `llama.cpp`)

---

## 1. Hardware Rooflines (Measured on This Machine)

| Metric | Theoretical Peak | Measured Baseline | Notes |
| :--- | :---: | :---: | :--- |
| `gfx1151` LPDDR5X Read Bandwidth | 256.0 GB/s | *TBD (M1)* | Cache-flushed 256 MB+ streaming read |
| `gfx1151` LPDDR5X R+W Bandwidth | 256.0 GB/s | *TBD (M1)* | Cache-flushed copy |
| `gfx1151` `v_wmma_i32_16x16x16_iu8` | ~46 TOPS | *TBD (M1)* | Dense INT8 WMMA GEMM |
| `gfx1151` `v_dot4_i32_iu8` (`sudot4`) | — | *TBD (M1)* | Decode GEMV path |
| `aie2p` NPU HSA Dispatch Latency | — | *TBD (M1)* | Empty / minimal AQL packet round-trip |
| `aie2p` NPU INT8 / BFP16 GEMM | 50.0 TOPS | *TBD (M1)* | Via `hsa_ext_amd_aie.h` + `mlir-aie 1.5.0` |
| `aie2p` NPU DMA Bandwidth | ≤256 GB/s | *TBD (M1)* | Shared LPDDR5X via ShimTiles |
| **Hybrid `gfx1151` + `aie2p` Simultaneous GEMM** | ~96 TOPS | *TBD (M1)* | Proves combined prefill compute scaling |
| **GPU Decode + Concurrent NPU Traffic** | — | *TBD (M1)* | Verifies shared-bus contention penalty |

---

## 2. External Baselines (`llama.cpp` / `rocBLAS`)

| Engine / Kernel | Shape / Model | Throughput | % of Measured Roofline | Notes |
| :--- | :--- | :---: | :---: | :--- |
| `rocBLAS` INT8 / FP16 GEMM | Glimmer shapes (`6656×19968`, `M=16, 512`) | *TBD (M1)* | *TBD* | Reference BLAS |
| `llama.cpp` (ROCm `gfx1151`) | Muse Glimmer 1.5 GGUF | *TBD* | *TBD* | Note: full 30B requires `ttm.pages_limit >= 6291456` |
| `llama.cpp` (Vulkan) | Muse Glimmer 1.5 GGUF | *TBD* | *TBD* | Cross-check backend |

---

## 3. `glimmer-385` Kernel & Engine Progression

| Milestone | Component / Optimization | Metric | vs. Roofline | vs. Baseline | Review Status |
| :--- | :--- | :---: | :---: | :---: | :---: |
| *Pending M1+* | — | — | — | — | — |
