# glimmer-385

Narrow, hardware-specific inference engine for **Meta Muse Glimmer 1.5 30B INT4 + DFlash-2** on **AMD Ryzen AI Max Pro 385 ("Strix Halo")** — Radeon 8050S (`gfx1151`, RDNA 3.5) and XDNA 2 (`aie2p`, 50 TOPS) via ROCm 10.2 HIP and zero-XRT HSA (`hsa_ext_amd_aie.h`).

Pre-converted bit-exact `.g385` checkpoints are hosted on Hugging Face: [`duckking032/glimmer-385`](https://huggingface.co/duckking032/glimmer-385).

---

## Quick Start

```bash
# 1. Build (requires ROCm 10.2 + CMake >= 3.24)
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release
cmake --build build -j$(nproc)

# 2. Install the `glimmer-385` CLI onto PATH
mkdir -p ~/.local/bin
ln -sf "$(pwd)/bin/glimmer-385" ~/.local/bin/glimmer-385

# 3. Download bit-exact .g385 checkpoints from Hugging Face (~15.1 GiB text + DFlash-2)
glimmer-385 download
```

*(For full 30B unified-memory loading on 32 GB Strix Halo, ensure `ttm.pages_limit=6291456` [24 GiB] is set in your kernel boot parameters.)*

---

## Usage (`glimmer-385`)

### One-Shot Generation
```bash
# Direct chat prompt (DFlash-2 + Hybrid GPU+NPU prefill + xhigh reasoning + hipGraph enabled by default)
glimmer-385 "Explain RDNA 3.5 wave32 WMMA in 3 bullets."

# Control context, sampling, reasoning effort, KV cache format, and NPU prefill
glimmer-385 run \
  --ctx 16384 \
  --max-tokens 4096 \
  --reasoning xhigh \
  --temp 1.0 --top-p 0.95 --top-k 64 \
  --kv fq4 \
  "Write a clean Python implementation of Dijkstra's algorithm using heapq."
```

### Launch Inside the `pi` Harness
Starts a local `glimmer-server` in the background (with DFlash-2, Hybrid GPU+NPU prefill, and `xhigh` thinking on by default), registers the `glimmer-385` provider in `~/.pi/agent/models.json` with your exact context length, launches `pi`, and cleanly shuts down the server on exit:
```bash
glimmer-385 pi
```
Pass any extra `pi` flags directly (or after `--`), e.g. `glimmer-385 pi --ctx 32768 --no-tools -- -p "Summarize this repo"`.

### Local OpenAI-Compatible Server
```bash
glimmer-385 serve --ctx 16384 --host 127.0.0.1 --port 8080
```
Exposes `/v1/chat/completions`, `/v1/completions`, `/v1/models`, and `/health` with SSE streaming.

### Key CLI Options

| Flag | Default | Description |
| :--- | :---: | :--- |
| `--ctx`, `--max-ctx <n>` | `131072` (128K) | KV cache context length |
| `--kv`, `--kv-format <fq4\|q8>` | `fq4` | Global NoPE KV cache quantization (13 global layers; 39 SWA layers stay BF16) |
| `--max-tokens <n>` | `4096` (`run`) / `8192` (`pi`) | Max output tokens |
| `--temp <f>` / `--top-p <f>` / `--top-k <n>` | `1.0` / `0.95` / `64` | Sampling (`--temp 0` for deterministic greedy) |
| `--reasoning <none\|low\|medium\|high\|xhigh>` | `xhigh` | Muse Glimmer reasoning effort (`--thinking` in `pi`; aliases `off`, `minimal`, `max`) |
| `--prefill-chunk <n>` | `1024` (or `512` w/ `--no-npu`) | Prefill chunk size (`1..2048`) |
| `--no-npu`, `--no-npu-prefill` | on (Hybrid NPU) | Disable zero-copy Hybrid GPU+NPU prefill (GPU-only prefill) |
| `--no-dflash` / `--no-graph` / `--mmap` | off (DFlash-2 & graph on) | Disable DFlash-2 drafter, `hipGraph`, or HSA `SHARED_POOL` |
| `--model-dir` / `--model` / `--draft` / `--tokenizer` | auto | Override checkpoint/tokenizer paths (or set `GLIMMER385_MODEL_DIR`) |

---

## Benchmarks vs. `llama.cpp` ROCm (`gfx1151`)

Measured on **AMD Ryzen AI Max Pro 385** (32 GB LPDDR5X-8000, Radeon 8050S `gfx1151`, XDNA 2 `aie2p`, ROCm 10.2.0). Full rooflines, kernel progressions, and telemetry are in [BENCHMARKS.md](BENCHMARKS.md).

### End-to-End 30B (Matched `40–43 W` Envelope | Peak `~60 W` Envelope)

| Workload (Muse Glimmer 1.5 30B) | `llama.cpp` ROCm (`UD-Q4_K_XL` + `dflash Q4_K_M`, `-ngl 99 -fa 1`) | **`glimmer-385`** (`.g385` Exact QAT + W4A16 DFlash-2 + `aie2p` Hybrid) | Speedup vs. `llama.cpp` |
| :--- | :---: | :---: | :---: |
| **Unassisted Decode (`tg128`)** | `12.79 tok/s` *(14.62 @ ~60 W)* | **`14.45 tok/s`** *(**`15.55–15.57`** @ ~60 W = **94–95% Read Roofline**)* | **`1.13×`** *(+6.5% @ ~60 W)* |
| **DFlash-2 Coding (`n=512`, `temp=0`)** | `23.4 tok/s` *(28.0 @ ~60 W)* | **`39.29 tok/s`** *(**`59.46–71.08`** @ ~60 W; bit-exact deterministic)* | **`1.68×`** *(**`2.12×`** @ ~60 W)* |
| **DFlash-2 Prose (`n=256`, `temp=0`)** | `17.2 tok/s` *(21.1 @ ~60 W)* | **`21.94 tok/s`** *(**`26.18–30.46`** @ ~60 W)* | **`1.28×`** *(**`1.44×`** @ ~60 W)* |
| **DFlash-2 Repetitive Continuation** | — | **`152.24 tok/s`** (`15.50 tok/cycle`, `96.7%` acceptance) | **`10.4×` vs `tg128`** |
| **Prefill `pp1024` (`--npu-prefill` / GPU)** | `252.35 tok/s` *(322.96 @ ~60 W)* | **`275.1 tok/s`** @ 40 W (`--npu`) / **`380–407 tok/s`** @ 60 W (GPU) | **`1.09×–1.26×`** |

---

## Building From Source & Converting Weights

```bash
# Build & run all 4 CTest kernel/engine suites
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release
cmake --build build -j$(nproc)
ctest --test-dir build --output-on-failure

# (Optional) Rebuild AIE2P NPU prefill kernels into build/npu_kernels/ (requires mlir-aie 1.5.0 + llvm-aie)
source .venv/bin/activate
python tools/npu_kernels/build_fq4_xstat.py --name fq4_xstat_mlp_up_m256 --M 256 --K 6656 --N 19968 --n-iters 13 --nt 64 --wt-packed4
python tools/npu_kernels/build_fq4_xstat.py --name fq4_xstat_mlp_up_m128 --M 128 --K 6656 --N 19968 --n-iters 13 --nt 64 --wt-packed4

# (Optional) Convert official Meta safetensors directly instead of `glimmer-385 download`
python tools/converter/convert_to_g385.py --role target  --input-dir <meta-int4-dir>           --output muse-glimmer-1.5-30b-int4.g385
python tools/converter/convert_to_g385.py --role dflash2 --input-dir <meta-int4-assistant-dir> --output dflash2-muse-glimmer-1.5-30b-int4.g385
python tools/converter/convert_to_g385.py --role vision  --input-dir <meta-int4-dir>           --output vision-muse-glimmer-1.5-30b-int4.g385
```
