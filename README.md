# glimmer-385

An ultra-narrow, hardware-specific inference engine for **Meta Muse Glimmer 1.5 (30B) + DFlash-2 (2.8B)** built exclusively for the **AMD Ryzen AI Max Pro 385** ("Strix Halo": Radeon 8050S `gfx1151` + XDNA 2 `aie2p` NPU + Zen 5 CPU, 32 GB LPDDR5X-8000).

See [DESIGN.md](DESIGN.md) for the full architecture, quantization math (`fractional_q4 gs=256` / `INT8a` / `bf16(w+1)` norms / hybrid `gfx1151`+`aie2p` HSA execution), and Ralph-loop development roadmap, and [BENCHMARKS.md](BENCHMARKS.md) for all measured rooflines and optimization comparisons.

## Build Requirements
- Linux with `amdgpu` + `amdxdna` (`/dev/kfd`, `/dev/accel/accel0`)
- ROCm 10.2+ (`/opt/rocm` with HIP + `hsa-runtime64` + `hsa_ext_amd_aie.h`)
- CMake 3.24+
- Python venv with `mlir-aie 1.5.0` + `llvm-aie` (Peano) for compiling `aie2p` NPU kernels
- For full 30B local execution on 32 GB unified RAM: set kernel cmdline `ttm.pages_limit=6291456` (24 GiB) or `6815744` (26 GiB).
