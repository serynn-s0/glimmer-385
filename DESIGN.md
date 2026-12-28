# glimmer-385: Architecture & Engineering Plan

**Target Hardware (exclusive):** AMD Ryzen AI Max Pro 385 ("Strix Halo")
- **iGPU:** Radeon 8050S (`gfx1151`, RDNA 3.5, 32 CUs, Wave32, native `v_wmma_i32_16x16x16_iu8`, `v_dot4_i32_iu8`, ~46 TFLOPS FP16/INT8 WMMA)
- **NPU:** AMD XDNA 2 (`aie2p`, 4×8 tile array, 50 TOPS INT8 / BFP16 `bfp16ebs8`, 100 TOPS INT4, native ROCm 10.2 HSA AQL dispatch via `hsa_ext_amd_aie.h` + `/dev/accel/accel0` with 30.6 GiB shared HSA global pool — **no XRT required**)
- **CPU:** Zen 5 (8C/16T, AVX-512 VNNI/VBMI/BF16)
- **Memory:** 32 GB unified LPDDR5X-8000 (256-bit bus, 256 GB/s theoretical / ~215 GB/s sustained shared across GPU, NPU, CPU)

**Target Model (exclusive):** Meta Muse Glimmer 1.5 30B (`meta-models/Muse-Glimmer-1.5-30B-INT4`) + DFlash-2 Drafter (`meta-models/Muse-Glimmer-1.5-30B-INT4-assistant`)

**Goal:** Reach **≥95% of hardware roofline** on decode and maximum combined GPU+NPU throughput on prefill with a zero-bloat, hardware-specific C++/HIP/HSA/AIE2P engine, using the **XDNA 2 NPU from Day 1** and benchmarking every optimization against measured hardware rooflines and `llama.cpp` baselines.

---

## 1. Quantization Strategy & Evaluation of Unsloth's QAT Report

### Decision: Exact Meta QAT `INT4w (gs=256) / INT8a` as Primary Format (with `gs ∈ {32, 64, 256}` Format Support)

We evaluated [Unsloth's Muse Glimmer INT4/NVFP4 QAT Analysis](https://unsloth.ai/docs/models/muse-glimmer#int4-nvfp4-qat-analysis) against Meta's official `qat_quantization_spec.json` and model card:

1. **Why Unsloth's BF16-KLD chart is not a reason to discard Meta's INT4 QAT:**
   - Unsloth measured KLD *against the BF16 checkpoint* (`0.0668` for Meta INT4 vs `0.0311` for PTQ `UD-IQ4_XS`), noting themselves that QAD shifts logits toward the distillation objective/teacher. Unsloth did **not** run downstream coding/math/agentic accuracy benchmarks comparing `UD-IQ4_XS` vs Meta INT4.
   - Meta reports only **2.0% average accuracy degradation** across their full agentic/coding/reasoning suite for `INT4 (INT4w / INT8a / Q4-global-KV)`.
   - Crucially, `UD-IQ4_XS` uses non-linear 4-bit lookup tables (`IQ4`) that **cannot** execute on native integer `W4A8` (`v_wmma_i32_16x16x16_iu8`, `v_dot4_i32_iu8`, or XDNA 2 `INT8` MACs) without dequantizing to FP16/BF16 in registers, and it was **not** trained for `INT8` activations (which adds `+0.011` KLD on non-QAT weights per Unsloth's own measurements).
   - Meta's official INT4 checkpoint was **quantization-aware trained specifically for `INT4w (gs=256) + dynamic per-token symmetric INT8a + Q4 global KV`** — the exact native instruction set of `gfx1151` + `aie2p`.
   - At `group_size = 256` (`uint4` + FP16 `scale` + FP16 `offset`), effective weight size is **4.125 bpw (~14.4 GB for the entire 27.8B LLM + ~1.45 GB for DFlash-2 = ~15.9 GB total)** — ~10% smaller and faster to stream over LPDDR5X than `gs=32` (4.5 bpw).
2. **Two critical accuracy bugs caught from Unsloth's report and baked in from Day 1:**
   - **100.00% bit-exact `fractional_q4`:** GGUF `Q4_K` cannot represent `(q + offset) * scale` exactly (Meta's GGUF matched only `96.59%` of LLM weights and `77.57%` of DFlash-2!). Our `.g385` format stores the exact `uint4` codes + FP16 `scale` + FP16 `offset` natively — **0 mismatches out of 27.85B weights**.
   - **Exact `bf16(w + 1)` norm numerics:** Meta's training uses `bf16(w + 1)` for sandwich RMSNorm weights; using `fp32(w + 1)` adds `+0.0037` mean KLD on its own. We preserve exact `bf16(w + 1)`.
3. **Escape hatch built in:** Our `.g385` container supports `group_size ∈ {32, 64, 256}` in the exact same affine `uint4` + FP16 scale/offset kernel (`offset = 0` for symmetric), so a custom BF16 PTQ (e.g., QuaRot/Hadamard `gs=32/64` via RunPod) can drop straight into the engine later without rewriting a single kernel if downstream evals ever favor it.

---

## 2. Exact Model Spec (`Muse Glimmer 1.5` + `DFlash-2`)

Verified directly from `config.json`, `packed_quant_config.json`, and `qat_quantization_spec.json`:

### Target LLM (`meta-models/Muse-Glimmer-1.5-30B-INT4`)
- **Dimensions:** `hidden_size = 6656`, `intermediate_size = 19968` (`3 × 6656`), `vocab_size = 202048`, `num_hidden_layers = 52`, `head_dim = 128`
- **Embedding Norm:** Weightless RMSNorm (`rms_norm_eps = 1e-5`, no weight) applied immediately after `embed_tokens` (`embd_norm`) before Layer 0!
- **GQA:** `32` Q heads, `2` KV heads (`16:1` ratio)
- **Attention pattern:** `[sliding_attention, sliding_attention, sliding_attention, full_attention]` × 13
  - **39 Sliding layers** (`l % 4 != 3`): `sliding_window = 2048`, **RoPE** ($\theta = 500000.0$, HF `rotate_half`), **BF16 KV cache** (**78 MB total fixed** regardless of context!)
  - **13 Global layers** (`l % 4 == 3`, indices `3,7,...,51`): **NoPE** (`layer_rope_theta = 0`), full context (up to 1M), **`fractional_q4` (gs=32) KV cache** (~3.7 KB/tok → 0.9 GB @ 256K) with runtime option for **`Q8_0` KV** (~7.1 KB/tok → 1.8 GB @ 256K)
- **Attention details:**
  - Weightless FP32 QK RMSNorm (`rms_norm_eps = 1e-5`) before RoPE; `Q` is scaled by `qk_scale_factor = 3.87` (`K` stays unit-RMSNormed before RoPE/KV cache!); SDPA uses `1 / sqrt(128)`.
  - Attention output gate: `attn_out = attn_out * sigmoid(self_attn.gate_proj(x_norm))` (`gate_proj` shape `[4096, 6656]`) before `o_proj`.
- **Sandwich RMSNorms:**
  - Pre-norms (`input_layernorm`, `pre_feedforward_layernorm`): `rms_norm_eps = 1e-5`, applied as `bf16(w + 1)` (`plus_one = true`)
  - Post-norms (`post_attention_layernorm`, `post_feedforward_layernorm`): `post_norm_eps = 1e-8`, applied as `bf16(w + 1)` (`plus_one = true`)
  - Final norm (`model.language_model.norm`): `rms_norm_eps = 1e-5`, applied directly as `w` (`plus_one = false`, **no `+1` shift!**)
- **Activations (QAT exact):** Dynamic per-token symmetric `INT8` (`scale = fp16(max(amax / 127, 2^-24))`, `q = clamp(rtne(x / scale), -127, 127)`) before `q/k/v/gate_proj`, `o_proj`, `mlp.gate/up_proj`, `mlp.down_proj`, and `lm_head`.
- **Logits:** `logits = 20.0 * tanh((lm_head(x) * output_multiplier) / 20.0)` with `output_multiplier = 0.19611613513818404` and `final_logit_softcapping = 20.0`.
- **Hidden state export for DFlash-2:** `config.json` lists HF layer **output** indices `target_layer_ids = [1, 13, 25, 37, 49]`, which correspond to target layer **input** residual indices `[2, 14, 26, 38, 50]` (`id + 1`).

### DFlash-2 Drafter (`meta-models/Muse-Glimmer-1.5-30B-INT4-assistant`)
- **Dimensions:** `5` layers, `hidden_size = 6656`, `intermediate_size = 19968`, `32` Q heads, `8` KV heads (`head_dim = 128`), `block_size = 16` (`n_draft = 15`), `mask_token_id = 201818`
- **Target conditioning:** Extracts target hidden states at HF layer outputs `[1, 13, 25, 37, 49]` (= input residuals `[2, 14, 26, 38, 50]`), concatenates & projects via `fc` (`fractional_q4 gs=256`) + `hidden_norm`, injects into KV of all 5 non-causal sliding-window (`2048`) layers (BF16 KV). All DFlash-2 norms use `plus_one = false` (no `+1` shift).
- **DFlash-2 extras (45 BF16 tensors):**
  - `attention_conv` & `mlp_conv`: 2-sided dynamic causal conv (`conv_kernel_size = 2`, `conv_group_size = 16`, `base_kernel + dynamic_proj`), applied around attention/MLP inside each block.
  - `q_norm` & `k_norm` (per-head RMSNorm weights).
  - `candidate_selector`: low-rank (`rank = 256`, `top_k = 16`) pairwise transition lattice (`predecessor_codebook`, `successor_codebook`, `hidden_projection`) scored over top-16 candidates per block slot for CPU Viterbi/greedy walk.
- **Shared embeddings & `lm_head`:** Reuses target's `embed_tokens` and `lm_head` directly (`output_multiplier = 1.0`, NO logit softcapping).
- **Hardware synergy:** `block_size = 16` (`M = 16`) fills **100% of a `gfx1151` `v_wmma_i32_16x16x16_iu8` M-tile with zero padding waste**!

### Vision Encoder (Shard 4 of `Muse-Glimmer-1.5-30B-INT4`, ~1.8B ViT-G/14)
- 50 layers, `hidden_size = 1536`, `intermediate_size = 8960`, `16` heads, `patch_size = 14`, lazy-mmapped only on multimodal inputs.
- Quantized by Meta as `int4_affine gs=32` (`q/k/proj/fc1`) + `int8_symmetric gs=32` (`v/fc2`), BF16 activations — ideal for **XDNA 2 NPU (`aie2p`) `BFP16` / `INT8` / `INT4`**.

---

## 3. Hardware-Native Math & Placement (GPU + NPU Day 1)

### The Exact Fractional-Q4 × INT8 Algebraic Kernel
For any 256-element weight group $w_k = (q_k + \text{offset}) \cdot \text{scale}$ ($q_k \in [0, 15]$) and dynamic symmetric INT8 activation $x_k \approx s_x \cdot x_{q,k}$ ($x_{q,k} \in [-127, 127]$):

$$\sum_{k=0}^{255} w_k x_k = \text{scale} \cdot s_x \cdot \left( \underbrace{\sum_{k=0}^{255} q_k x_{q,k}}_{\text{16× } \texttt{v\_wmma\_i32\_16x16x16\_iu8} \text{ or } \texttt{v\_dot4\_i32\_iu8}} + \text{offset} \cdot \underbrace{\sum_{k=0}^{255} x_{q,k}}_{\text{precomputed once per activation group!}} \right)$$

- Zero-point subtraction is completely hoisted out of the inner loop into **one scalar FMA per 256 weights**!
- Because $q_k \in [0, 15]$ (unsigned 4-bit) and $x_{q,k} \in [-127, 127]$ (signed 8-bit), `v_wmma_i32_16x16x16_iu8` (with `signA=0, signB=1`) and `__builtin_amdgcn_sudot4` execute **natively with zero sign-extension bias**!
- On **XDNA 2 (`aie2p`)**, the exact same group-256 `uint4` weight layout unpacks inside AIE2P tile SRAM into `int8`/`uint8` or `bfp16ebs8` vectors for **512 MACs/cycle/core (50 TOPS)** without duplicating weights in RAM!

### Execution Map Across All Three Engines

| Phase & Workload | Engine | ISA / Dispatch | Rationale |
| :--- | :--- | :--- | :--- |
| **Prefill — Text (52 LLM layers)** | **Hybrid iGPU (`gfx1151`) + NPU (`aie2p`)** | GPU: HIP `v_wmma_i32_16x16x16_iu8`<br>NPU: HSA `hsa_amd_aie_kernel_dispatch_packet_t` (`mlir-aie` + Peano ELF) | At chunk size ≥ 512, prefill uses <10% of the 215 GB/s LPDDR5X bus per engine → splitting chunks/layers across GPU (~46 TFLOPS) + NPU (50 TOPS) combines ~96 TFLOPS with negligible bus contention. |
| **Prefill — Vision (ViT-G/14)** | **XDNA 2 NPU (`aie2p`)** | HSA AIE2P (`INT4/INT8` × `BFP16`) | Compute-bound patch processing offloaded completely off GPU CUs; lazy-mmapped. |
| **Decode — Target Verify (`M=16` block)** | **Radeon 8050S iGPU (`gfx1151`) ONLY** | HIP `v_wmma_i32_16x16x16_iu8` (`M=16` exact tile!) | 100% bandwidth-bound (~215 GB/s sustained). NPU stays idle during decode to avoid the ~13–15% shared LPDDR5X contention penalty. |
| **Decode — DFlash-2 Draft (5 layers + shared `lm_head`)** | **Radeon 8050S iGPU (`gfx1151`) ONLY** | HIP `W4A16` / `W4A8` + shared `lm_head` | Direct zero-copy access to the 5 target hidden states `[1,13,25,37,49]` and shared `lm_head`; ~8 ms/draft, zero GPU↔NPU barrier. |
| **Control / Sampling / Spec Verify** | **Zen 5 CPU (8C/16T)** | Scalar + AVX-512 | Tokenization, deterministic greedy/stochastic verification, rollback, grammar/tool parsing, async I/O. Zero CPU GEMMs. |

---

## 4. Memory Budget (32 GB Unified RAM, Target `ttm.pages_limit` = 24–26 GiB)

- Target LLM (`fractional_q4 gs=256`, 4.125 bpw, all 27.85B weights): **~14.4 GB**
- DFlash-2 Drafter (`fractional_q4 gs=256` + 45 BF16 tensors): **~1.6 GB**
- Local SWA-2048 KV Cache (39 layers, BF16): **0.08 GB** (fixed)
- Global NoPE KV Cache (13 layers, `fractional_q4 gs=32`): **0.46 GB @ 128K** / **0.92 GB @ 256K** (or **1.8 GB @ 256K** in `Q8_0`)
- Activations, WMMA/HSA scratchpads, FlashAttention workspaces: **~1.2 GB**
- Vision Encoder (lazy-mmapped on NPU): **0 GB (text)** / **~1.1 GB (multimodal)**
- **Total Active Engine Footprint (Text @ 256K):** **~18.2 GB** (fits comfortably in 24 GiB GTT, leaving 8 GB for Arch Linux + desktop!).

*(Note: Current boot has `ttm.pages_limit=4013148` = 15.3 GiB. Full 30B model loading requires raising `ttm.pages_limit=6291456` (24 GiB) or `6815744` (26 GiB) in kernel cmdline + reboot. All microbenchmarks, NPU HSA kernels, single/multi-layer benchmarks, and DFlash-2 tests run immediately within 15.3 GiB.)*

---

## 5. Engineering Process: Ralph Loop & Benchmarking Discipline

Every milestone follows a strict **Ralph Loop**:
1. **Baseline First:** Measure hardware roofline and/or reference engine (`rocBLAS`, `llama.cpp`) and log results in `BENCHMARKS.md`.
2. **Implement (`implementer` — Gemini Helium High):** Build code, unit/parity tests, and hardware benchmarks.
3. **Adversarial Review (`reviewer` — Gemini Neon High):** Audit math exactness, ISA efficiency, memory safety, and benchmark rigor (`PASS` / `REVISE`).
4. **Iterate:** Feed all findings back to `implementer` until `reviewer` emits `PASS` and targets (≥95% roofline on decode, verified parity) are met.
5. **Final Milestone Sign-Off (`reviewer` — Gemini Neon XHigh):** Deep final audit before tagging/pushing each major milestone.

---

## 6. Milestones

- **M0 (Scaffold & Toolchains):** Repo + private GitHub `serynn-s0/glimmer-385`, `DESIGN.md`, `BENCHMARKS.md`, CMake HIP+HSA build, `mlir-aie 1.5.0` + Peano (`llvm-aie`) venv, download official INT4 + INT4-assistant + GGUF baseline weights.
- **M1 (Day-1 GPU + NPU Hardware Baselines):**
  - `gfx1151` sustained LPDDR5X bandwidth benchmark (cache-flushed, >32 MB MALL bypass) → establishes true 100% decode roofline.
  - `gfx1151` peak `v_wmma_i32_16x16x16_iu8` & `v_dot4_i32_iu8` TOPS microbenchmark.
  - **Day-1 `aie2p` NPU bring-up via ROCm 10.2 HSA (`hsa_ext_amd_aie.h`)** + `mlir-aie` / Peano compiled kernel: verified compute dispatch on `/dev/accel/accel0`, measured NPU TOPS & DMA bandwidth, AND **measured simultaneous GPU + NPU compute-bound GEMM** proving hybrid prefill scaling!
  - `llama.cpp` ROCm/Vulkan baseline (on downloaded GGUF / layer benchmarks).
- **M2 (`.g385` Container & Bit-Exact Converter):** Swizzled tile layout for `gfx1151` + `aie2p` supporting `gs ∈ {32, 64, 256}`, exact Meta `fractional_q4` repack (`0` mismatches verified against BF16 dequant), exact `bf16(w+1)` norms.
- **M3 (`gfx1151` Core `W4A8` Kernels):**
  - Decode `M=1` GEMV (`v_dot4_i32_iu8`, ≥95% of measured sustained LPDDR5X bandwidth).
  - Verify `M=16` skinny-GEMM (`v_wmma_i32_16x16x16_iu8`, matching `DFlash-2` `block_size=16` with zero padding waste).
  - Prefill `M=64..1024` tiled `v_wmma_i32_16x16x16_iu8` GEMM.
  - Fused `RMSNorm (bf16(w+1)) + dynamic INT8 quant + group-256 x_sum` kernel and fused `SwiGLU + INT8 quant + x_sum` kernel.
- **M4 (`aie2p` NPU HSA Prefill & Vision Kernels):**
  - Compiled AIE2P `W4A8` / `W4 × BFP16` tiled GEMM (`mlir-aie` + Peano) dispatched via `hsa_amd_aie_kernel_dispatch_packet_t` directly on shared `.g385` buffers.
  - Zero-copy HSA signal-synchronized hybrid GPU + NPU chunked prefill scheduler (benchmarked vs GPU-only prefill).
  - ViT-G/14 NPU vision encoder path.
- **M5 (Full Muse Glimmer 1.5 + DFlash-2 Runtime):**
  - Hybrid `[SWA-2048 BF16, Global-NoPE Q4/Q8]` FlashAttention + QK-norm (`3.87`) + `self_attn.gate_proj` sigmoid gate.
  - Full 52-layer target forward pass + 5-layer DFlash-2 block-diffusion drafter (`[1,13,25,37,49]` hidden states, `attention_conv`/`mlp_conv`, `candidate_selector`, shared `lm_head`, deterministic verification).
  - CLI & OpenAI-compatible local server.
- **M6 (Parity, End-to-End Benchmarks vs `llama.cpp` & Neon XHigh Final Review).**
