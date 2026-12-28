#!/usr/bin/env python3
"""Compile 32-core (4x8) Vision Encoder (ViT-G/14) GEMM kernels for npu2 (aie2p, v3.2).

Key v3.2 upgrades over v3.1 (0.95-1.53 TFLOPS):
  - Hoists BOTH weight packing (T32_4x4/T64_4x2 -> compact 64B mantissa-only wt_mant)
    AND w_meta FP16 decode OUTSIDE the m_sub loop (4x fewer unpacks & decodes!).
  - Single fused `vis_accum_m_sub_batch` per m_sub: zero sub-calls, zero tmp2x64 reloads!
  - Direct integer-mantissa `v64bfp16ebs8` (E_INT=0x85): zero weight dequant, zero double-quant!
  - NT = 64 for q/k/v/proj & fc2 (N=1536 = 3x512), NT = 56 for fc1 (N=8960 = 20x448).
  - Pre-transposed w_meta ([NT, G_CHUNK] -> [G_CHUNK, NT]) with branchless SIMD decode.
  - Chunked w_meta (G_CHUNK = 40 for fc2) keeps %wm <= 12 KiB cleanly inside 64 KiB CoreTile SRAM.
"""

from __future__ import annotations

import argparse
import json
import math
import subprocess
from pathlib import Path

from npu_build import compile_mlir_to_pdi_insts, find_peano_dir


def compile_vision_core(
    out_dir: Path,
    mode: str,
    mt_sub: int,
    m_subs: int,
    nt: int,
    g_chunk: int,
    k_batch: int = 4,
    k_grp: int = 32,
) -> str:
    import aie

    inc_dir = Path(aie.__file__).resolve().parent.parent.parent / "include"
    src = Path(__file__).resolve().parent / "vision_core.cc"
    peano = find_peano_dir() / "bin" / "clang++"
    vmode = 0 if mode == "int4_affine" else 1
    obj_name = f"vis_v3_{mode}_m{mt_sub}x{m_subs}_n{nt}_gc{g_chunk}_kb{k_batch}.o"
    obj_path = out_dir / obj_name
    out_dir.mkdir(parents=True, exist_ok=True)
    cmd = [
        str(peano),
        str(src),
        "-c",
        "-o",
        str(obj_path),
        f"-I{inc_dir}",
        "-std=c++20",
        "-O2",
        "-DNDEBUG",
        "-D__AIE_API_AIE_ADF_HPP__",
        "--target=aie2p-none-unknown-elf",
        "-Wno-deprecated-declarations",
        "-ffunction-sections",
        "-fdata-sections",
        "-fstack-size-section",
        f"-DMT_SUB={mt_sub}",
        f"-DM_SUBS={m_subs}",
        f"-DNT={nt}",
        f"-DK_GRP={k_grp}",
        f"-DK_BATCH={k_batch}",
        f"-DG_CHUNK={g_chunk}",
        f"-DVISION_MODE={vmode}",
    ]
    print(f"[peano] {obj_name}")
    subprocess.run(cmd, check=True)
    return obj_name


def emit_vision_mlir(
    M: int,
    K: int,
    N_total: int,
    mode: str,
    mt_sub: int,
    nt: int,
    obj_name: str,
    n_iters: int = 1,
    x_stationary: bool = False,
    k_batch: int = 4,
    g_chunk: int = 48,
    k_grp: int = 32,
    n_rows: int = 4,
    n_cols: int = 8,
) -> str:
    assert M % (n_rows * mt_sub) == 0
    assert K % (k_grp * k_batch) == 0
    n_blk = n_cols * nt
    assert N_total % (n_iters * n_blk) == 0
    assert mt_sub % 8 == 0
    assert nt % 8 == 0
    k_groups = K // k_grp
    assert k_groups % g_chunk == 0
    assert g_chunk % k_batch == 0 and g_chunk % 2 == 0
    n_chunks = k_groups // g_chunk
    batches_per_chunk = g_chunk // k_batch
    k_batches = k_groups // k_batch
    k_tile = k_grp * k_batch  # 128

    m_per_core = M // n_rows
    m_subs = m_per_core // mt_sub
    mb_blocks = mt_sub // 8
    row_grp_bytes = (k_grp // 2) if mode == "int4_affine" else k_grp
    row_batch_bytes = k_batch * row_grp_bytes  # 32/64 B (int4) or 64 B (int8)
    w_row_stride_bytes = (K // 2) if mode == "int4_affine" else K

    # v3.2 vis_prep_w_batch consumes one full-NT token per batch (<= 4096 B).
    w_tok_cols = nt
    w_toks_per_batch = 1
    w_tok_bytes = w_tok_cols * row_batch_bytes
    assert w_tok_bytes <= 4096, (
        f"v3.2 requires nt * row_batch_bytes <= 4096 B, got {w_tok_bytes} B "
        f"(nt={nt}, k_batch={k_batch}, mode={mode})"
    )

    x_tok_elems = mt_sub * k_tile
    mt_x_elems = m_per_core * K
    if x_stationary:
        assert mt_x_elems * 2 + 16384 <= 524288, f"MemTile X overflow: {mt_x_elems * 2} B"

    y_out_elems = mt_sub * nt
    y_fp32_elems = m_per_core * nt
    xb_bfp_bytes = mb_blocks * k_batch * (k_grp // 8) * 128
    wt_mant_bytes = k_batch * (nt // 8) * (k_grp // 8) * 64
    w_meta_half_u16 = nt * g_chunk
    w_meta_total_u16 = (2 * w_meta_half_u16) if mode == "int4_affine" else w_meta_half_u16
    w_meta_total_bytes = w_meta_total_u16 * 2
    n_meta_toks = math.ceil(w_meta_total_bytes / w_tok_bytes)
    wm_pad_bytes = n_meta_toks * w_tok_bytes - w_meta_total_bytes
    meta_row_stride = ((nt + 31) // 32) * 32
    w_meta_dec_grp_u16 = (4 * meta_row_stride) if mode == "int4_affine" else (2 * meta_row_stride)
    w_meta_dec_batch_u16 = k_batch * w_meta_dec_grp_u16
    x_sum_u16 = max(16, 2 * mt_sub * k_batch)

    need_wm_tmp = n_chunks > 1
    assert need_wm_tmp or (y_fp32_elems * 4 >= w_meta_total_bytes), "y_fp32 too small for w_meta transpose scratch"

    est_sram = (
        y_fp32_elems * 4
        + 2 * x_tok_elems * 2
        + xb_bfp_bytes
        + wt_mant_bytes
        + w_meta_total_bytes * (2 if need_wm_tmp else 1)
        + w_meta_dec_batch_u16 * 2
        + x_sum_u16 * 2
        + 2 * w_tok_bytes
        + 2 * y_out_elems * 2
    )
    y_depth = 2 if est_sram <= 60416 else 1
    est_sram -= (2 - y_depth) * y_out_elems * 2
    print(f"[sram] {mode} nt={nt} k_batch={k_batch} g_chunk={g_chunk} y_depth={y_depth} est_dm={est_sram} B (free={65536 - est_sram} B)")

    w_data_total_bytes = N_total * w_row_stride_bytes
    w_meta_arg_u16 = N_total * k_groups
    x_total_bf16 = M * K
    y_total_bf16 = M * N_total

    lines: list[str] = []
    a = lines.append
    a("module {")
    a("  aie.device(npu2) {")

    for r in range(n_rows):
        for c in range(n_cols):
            a(f"    %core_{c}_{r+2} = aie.logical_tile<CoreTile>({c}, {r+2})")
    for c in range(n_cols):
        a(f"    %shim_{c} = aie.logical_tile<ShimNOCTile>({c}, 0)")
        a(f"    %mt_{c} = aie.logical_tile<MemTile>({c}, 1)")

    # W objectfifo: Shim(c,0) MM2S:0 -> Cores(c,2..5) S2MM:0
    for c in range(n_cols):
        cons = ", ".join(f"%core_{c}_{r+2}" for r in range(n_rows))
        a(f"    aie.objectfifo @of_w_{c}(%shim_{c}, {{{cons}}}, 2 : i32) : !aie.objectfifo<memref<{w_tok_bytes}xi8>>")

    # Y objectfifo: Cores(c,2..5) MM2S:0 -> MemTile(c,1) -> Shim(c,0) S2MM:0
    for c in range(n_cols):
        a(f"    aie.objectfifo @of_y_col_{c}(%mt_{c}, {{%shim_{c}}}, {y_depth} : i32) : !aie.objectfifo<memref<{n_rows * y_out_elems}xbf16>>")
        in_names = ", ".join(f"@of_y_{r}_{c}" for r in range(n_rows))
        offsets = ", ".join(str(r * y_out_elems) for r in range(n_rows))
        for r in range(n_rows):
            a(f"    aie.objectfifo @of_y_{r}_{c}(%core_{c}_{r+2}, {{%mt_{c}}}, {y_depth} : i32) : !aie.objectfifo<memref<{y_out_elems}xbf16>>")
        a(f"    aie.objectfifo.link [{in_names}] -> [@of_y_col_{c}]([{offsets}] [])")

    # X path
    for r in range(n_rows):
        a(f"    aie.shim_dma_allocation @alloc_x_{r}(%shim_{r}, MM2S, 1)")
        if x_stationary:
            a(f"    aie.flow(%shim_{r}, DMA : 1, %mt_{r}, DMA : 4)")
            for c in range(n_cols):
                a(f"    aie.flow(%mt_{r}, DMA : 4, %core_{c}_{r+2}, DMA : 1)")
            a(f"    %mt_xq_{r} = aie.buffer(%mt_{r}) : memref<{mt_x_elems}xbf16>")
            a(f"    %mt_x_prod_{r} = aie.lock(%mt_{r}) {{init = {n_iters} : i32}}")
            a(f"    %mt_x_cons_{r} = aie.lock(%mt_{r}) {{init = 0 : i32}}")
            a(f"    %mtdma_{r} = aie.memtile_dma(%mt_{r}) {{")
            a("      %c1_i32 = arith.constant 1 : i32")
            a(f"      %cn_i32 = arith.constant {n_iters} : i32")
            a("      %s2mm = aie.dma_start(S2MM, 4, ^s0, ^m_start)")
            a("    ^s0:")
            a(f"      aie.use_lock(%mt_x_prod_{r}, AcquireGreaterEqual, %cn_i32)")
            a(f"      aie.dma_bd(%mt_xq_{r} : memref<{mt_x_elems}xbf16> offset = 0 len = {mt_x_elems})")
            a(f"      aie.use_lock(%mt_x_cons_{r}, Release, %cn_i32)")
            a("      aie.next_bd ^s0")
            a("    ^m_start:")
            a("      %mm2s = aie.dma_start(MM2S, 4, ^m0, ^end)")
            a("    ^m0:")
            a(f"      aie.use_lock(%mt_x_cons_{r}, AcquireGreaterEqual, %c1_i32)")
            a(f"      aie.dma_bd(%mt_xq_{r} : memref<{mt_x_elems}xbf16> offset = 0 len = {mt_x_elems} sizes = [1, {k_batches}, {m_per_core}, {k_tile}] strides = [0, {k_tile}, {K}, 1])")
            a(f"      aie.use_lock(%mt_x_prod_{r}, Release, %c1_i32)")
            a("      aie.next_bd ^m0")
            a("    ^end:")
            a("      aie.end")
            a("    }")
        else:
            for c in range(n_cols):
                a(f"    aie.flow(%shim_{r}, DMA : 1, %core_{c}_{r+2}, DMA : 1)")

    # External functions (v3.2!)
    tmp_ty = f"memref<{w_meta_total_u16}xi16>" if need_wm_tmp else f"memref<{y_fp32_elems}xf32>"
    a(f'    func.func private @vis_zero_y(memref<{y_fp32_elems}xf32>) attributes {{link_with = "{obj_name}"}}')
    a(f'    func.func private @vis_save_w_meta(memref<{w_tok_bytes}xi8>, memref<{w_meta_total_u16}xi16>, i32, i32) attributes {{link_with = "{obj_name}"}}')
    a(f'    func.func private @vis_transpose_w_meta(memref<{w_meta_total_u16}xi16>, {tmp_ty}) attributes {{link_with = "{obj_name}"}}')
    a(f'    func.func private @vis_prep_w_batch(memref<{w_tok_bytes}xi8>, memref<{w_meta_total_u16}xi16>, i32, memref<{wt_mant_bytes}xi8>, memref<{w_meta_dec_batch_u16}xi16>) attributes {{link_with = "{obj_name}"}}')
    a(f'    func.func private @vis_prep_x_batch(memref<{x_tok_elems}xbf16>, memref<{xb_bfp_bytes}xi8>, memref<{x_sum_u16}xi16>) attributes {{link_with = "{obj_name}"}}')
    a(f'    func.func private @vis_accum_m_sub_batch(memref<{wt_mant_bytes}xi8>, memref<{w_meta_dec_batch_u16}xi16>, memref<{xb_bfp_bytes}xi8>, memref<{x_sum_u16}xi16>, memref<{y_fp32_elems}xf32>, i32) attributes {{link_with = "{obj_name}"}}')
    a(f'    func.func private @vis_finalize_m_sub(memref<{y_fp32_elems}xf32>, i32, memref<{y_out_elems}xbf16>) attributes {{link_with = "{obj_name}"}}')

    mb_elems = 8 * k_tile  # 1024 bf16 = 2048 B
    for r in range(n_rows):
        for c in range(n_cols):
            # CoreTile S2MM:1 ping-pong 3D BD pre-tiling X[MT_SUB, 128] -> [mb, 16 kb, 8, 8] bf16!
            a(f"    %cx0_{r}_{c} = aie.buffer(%core_{c}_{r+2}) : memref<{x_tok_elems}xbf16>")
            a(f"    %cx1_{r}_{c} = aie.buffer(%core_{c}_{r+2}) : memref<{x_tok_elems}xbf16>")
            a(f"    %cx_prod_{r}_{c} = aie.lock(%core_{c}_{r+2}) {{init = {2 * mb_blocks} : i32}}")
            a(f"    %cx_cons_{r}_{c} = aie.lock(%core_{c}_{r+2}) {{init = 0 : i32}}")
            a(f"    %cmem_{r}_{c} = aie.mem(%core_{c}_{r+2}) {{")
            a("      %c1_i32 = arith.constant 1 : i32")
            a("      %s = aie.dma_start(S2MM, 1, ^b0_0, ^e)")
            for mb in range(mb_blocks):
                nxt = f"b0_{mb+1}" if mb + 1 < mb_blocks else "b1_0"
                a(f"    ^b0_{mb}:")
                a(f"      aie.use_lock(%cx_prod_{r}_{c}, AcquireGreaterEqual, %c1_i32)")
                a(f"      aie.dma_bd(%cx0_{r}_{c} : memref<{x_tok_elems}xbf16> offset = {mb * mb_elems} len = {mb_elems} sizes = [8, {k_tile // 8}, 8] strides = [8, 64, 1])")
                a(f"      aie.use_lock(%cx_cons_{r}_{c}, Release, %c1_i32)")
                a(f"      aie.next_bd ^{nxt}")
            for mb in range(mb_blocks):
                nxt = f"b1_{mb+1}" if mb + 1 < mb_blocks else "b0_0"
                a(f"    ^b1_{mb}:")
                a(f"      aie.use_lock(%cx_prod_{r}_{c}, AcquireGreaterEqual, %c1_i32)")
                a(f"      aie.dma_bd(%cx1_{r}_{c} : memref<{x_tok_elems}xbf16> offset = {mb * mb_elems} len = {mb_elems} sizes = [8, {k_tile // 8}, 8] strides = [8, 64, 1])")
                a(f"      aie.use_lock(%cx_cons_{r}_{c}, Release, %c1_i32)")
                a(f"      aie.next_bd ^{nxt}")
            a("    ^e:")
            a("      aie.end")
            a("    }")

            a(f"    %y_fp32_{r}_{c} = aie.buffer(%core_{c}_{r+2}) : memref<{y_fp32_elems}xf32>")
            a(f"    %xb_{r}_{c} = aie.buffer(%core_{c}_{r+2}) : memref<{xb_bfp_bytes}xi8>")
            a(f"    %wt_mant_{r}_{c} = aie.buffer(%core_{c}_{r+2}) : memref<{wt_mant_bytes}xi8>")
            a(f"    %wm_{r}_{c} = aie.buffer(%core_{c}_{r+2}) : memref<{w_meta_total_u16}xi16>")
            a(f"    %wmd_{r}_{c} = aie.buffer(%core_{c}_{r+2}) : memref<{w_meta_dec_batch_u16}xi16>")
            a(f"    %xsum_{r}_{c} = aie.buffer(%core_{c}_{r+2}) : memref<{x_sum_u16}xi16>")
            if need_wm_tmp:
                a(f"    %wm_tmp_{r}_{c} = aie.buffer(%core_{c}_{r+2}) : memref<{w_meta_total_u16}xi16>")

            a(f"    %core_op_{r}_{c} = aie.core(%core_{c}_{r+2}) {{")
            a("      %c0 = arith.constant 0 : index")
            a("      %c1 = arith.constant 1 : index")
            a(f"      %cmb_i32 = arith.constant {mb_blocks} : i32")
            a(f"      %cnit = arith.constant {n_iters} : index")
            a(f"      %cnch = arith.constant {n_chunks} : index")
            a(f"      %cnch_last = arith.constant {n_chunks - 1} : index")
            a(f"      %cbpc = arith.constant {batches_per_chunk} : index")
            a(f"      %cbpc_last = arith.constant {batches_per_chunk - 1} : index")
            a(f"      %ckb = arith.constant {k_batch} : index")
            a(f"      %cms = arith.constant {m_subs} : index")
            a("      scf.while (%slot = %c0) : (index) -> (index) {")
            a("        %true = arith.constant true")
            a("        scf.condition(%true) %slot : index")
            a("      } do {")
            a("        ^bb0(%s_in: index):")
            a("        %s_out = scf.for %ni = %c0 to %cnit step %c1 iter_args(%sn = %s_in) -> (index) {")
            if not need_wm_tmp:
                # Single chunk: receive w_meta FIRST, transpose using idle y_fp32, THEN zero y_fp32!
                for ti in range(n_meta_toks):
                    off_b = ti * w_tok_bytes
                    cpy_b = min(w_tok_bytes, w_meta_total_bytes - off_b)
                    a(f"          %wmt_{ti} = aie.objectfifo.acquire @of_w_{c}(Consume, 1) : memref<{w_tok_bytes}xi8>")
                    a(f"          %wmo_{ti} = arith.constant {off_b} : i32")
                    a(f"          %wmc_{ti} = arith.constant {cpy_b} : i32")
                    a(f"          func.call @vis_save_w_meta(%wmt_{ti}, %wm_{r}_{c}, %wmo_{ti}, %wmc_{ti}) : (memref<{w_tok_bytes}xi8>, memref<{w_meta_total_u16}xi16>, i32, i32) -> ()")
                    a(f"          aie.objectfifo.release @of_w_{c}(Consume, 1)")
                a(f"          func.call @vis_transpose_w_meta(%wm_{r}_{c}, %y_fp32_{r}_{c}) : (memref<{w_meta_total_u16}xi16>, memref<{y_fp32_elems}xf32>) -> ()")
                a(f"          func.call @vis_zero_y(%y_fp32_{r}_{c}) : (memref<{y_fp32_elems}xf32>) -> ()")
            else:
                a(f"          func.call @vis_zero_y(%y_fp32_{r}_{c}) : (memref<{y_fp32_elems}xf32>) -> ()")

            a("          %s_ch = scf.for %ch = %c0 to %cnch step %c1 iter_args(%sc = %sn) -> (index) {")
            a("            %is_last_ch = arith.cmpi eq, %ch, %cnch_last : index")
            if need_wm_tmp:
                for ti in range(n_meta_toks):
                    off_b = ti * w_tok_bytes
                    cpy_b = min(w_tok_bytes, w_meta_total_bytes - off_b)
                    a(f"            %wmt_{ti} = aie.objectfifo.acquire @of_w_{c}(Consume, 1) : memref<{w_tok_bytes}xi8>")
                    a(f"            %wmo_{ti} = arith.constant {off_b} : i32")
                    a(f"            %wmc_{ti} = arith.constant {cpy_b} : i32")
                    a(f"            func.call @vis_save_w_meta(%wmt_{ti}, %wm_{r}_{c}, %wmo_{ti}, %wmc_{ti}) : (memref<{w_tok_bytes}xi8>, memref<{w_meta_total_u16}xi16>, i32, i32) -> ()")
                    a(f"            aie.objectfifo.release @of_w_{c}(Consume, 1)")
                a(f"            func.call @vis_transpose_w_meta(%wm_{r}_{c}, %wm_tmp_{r}_{c}) : (memref<{w_meta_total_u16}xi16>, memref<{w_meta_total_u16}xi16>) -> ()")

            a("            %s_b = scf.for %bi = %c0 to %cbpc step %c1 iter_args(%sb = %sc) -> (index) {")
            a("              %is_last_b = arith.cmpi eq, %bi, %cbpc_last : index")
            a("              %is_last = arith.andi %is_last_ch, %is_last_b : i1")
            a("              %bi_g0 = arith.muli %bi, %ckb : index")
            a("              %bi_g0_i32 = arith.index_cast %bi_g0 : index to i32")
            a(f"              %wtok_0 = aie.objectfifo.acquire @of_w_{c}(Consume, 1) : memref<{w_tok_bytes}xi8>")
            # v3.2: pack weights + decode meta ONCE per batch BEFORE the m_sub loop!
            a(f"              func.call @vis_prep_w_batch(%wtok_0, %wm_{r}_{c}, %bi_g0_i32, %wt_mant_{r}_{c}, %wmd_{r}_{c}) : (memref<{w_tok_bytes}xi8>, memref<{w_meta_total_u16}xi16>, i32, memref<{wt_mant_bytes}xi8>, memref<{w_meta_dec_batch_u16}xi16>) -> ()")
            # Release w_tok immediately so ShimDMA can prefetch the next batch during m_subs!
            a(f"              aie.objectfifo.release @of_w_{c}(Consume, 1)")
            a("              %s_m = scf.for %ms = %c0 to %cms step %c1 iter_args(%sm = %sb) -> (index) {")
            a("                %ms_i32 = arith.index_cast %ms : index to i32")
            a(f"                aie.use_lock(%cx_cons_{r}_{c}, AcquireGreaterEqual, %cmb_i32)")
            a("                %is_s0 = arith.cmpi eq, %sm, %c0 : index")
            a("                scf.if %is_s0 {")
            a(f"                  func.call @vis_prep_x_batch(%cx0_{r}_{c}, %xb_{r}_{c}, %xsum_{r}_{c}) : (memref<{x_tok_elems}xbf16>, memref<{xb_bfp_bytes}xi8>, memref<{x_sum_u16}xi16>) -> ()")
            a("                } else {")
            a(f"                  func.call @vis_prep_x_batch(%cx1_{r}_{c}, %xb_{r}_{c}, %xsum_{r}_{c}) : (memref<{x_tok_elems}xbf16>, memref<{xb_bfp_bytes}xi8>, memref<{x_sum_u16}xi16>) -> ()")
            a("                }")
            a(f"                aie.use_lock(%cx_prod_{r}_{c}, Release, %cmb_i32)")
            a(f"                func.call @vis_accum_m_sub_batch(%wt_mant_{r}_{c}, %wmd_{r}_{c}, %xb_{r}_{c}, %xsum_{r}_{c}, %y_fp32_{r}_{c}, %ms_i32) : (memref<{wt_mant_bytes}xi8>, memref<{w_meta_dec_batch_u16}xi16>, memref<{xb_bfp_bytes}xi8>, memref<{x_sum_u16}xi16>, memref<{y_fp32_elems}xf32>, i32) -> ()")
            a("                scf.if %is_last {")
            a(f"                  %y_tok = aie.objectfifo.acquire @of_y_{r}_{c}(Produce, 1) : memref<{y_out_elems}xbf16>")
            a(f"                  func.call @vis_finalize_m_sub(%y_fp32_{r}_{c}, %ms_i32, %y_tok) : (memref<{y_fp32_elems}xf32>, i32, memref<{y_out_elems}xbf16>) -> ()")
            a(f"                  aie.objectfifo.release @of_y_{r}_{c}(Produce, 1)")
            a("                }")
            a("                %sm_next = arith.subi %c1, %sm : index")
            a("                scf.yield %sm_next : index")
            a("              }")
            a("              scf.yield %s_m : index")
            a("            }")
            a("            scf.yield %s_b : index")
            a("          }")
            a("          scf.yield %s_ch : index")
            a("        }")
            a("        scf.yield %s_out : index")
            a("      }")
            a("      aie.end")
            a("    }")

    # Uniform 5-arg runtime_sequence: (W_data, W_scale, W_min, X_bf16, Y_bf16)
    a(
        f"    aie.runtime_sequence("
        f"%arg0: memref<{w_data_total_bytes}xi8>, "
        f"%arg1: memref<{w_meta_arg_u16}xi16>, "
        f"%arg2: memref<{w_meta_arg_u16}xi16>, "
        f"%arg3: memref<{x_total_bf16}xbf16>, "
        f"%arg4: memref<{y_total_bf16}xbf16>) {{"
    )

    tid = 0
    if x_stationary:
        x_tasks: list[str] = []
        for r in range(n_rows):
            t_x = f"%t{tid}"; tid += 1
            a(f"      {t_x} = aiex.dma_configure_task_for @alloc_x_{r} {{")
            a(f"        aie.dma_bd(%arg3 : memref<{x_total_bf16}xbf16> offset = {r * m_per_core * K} len = {mt_x_elems} sizes = [1, 1, 1, {mt_x_elems}] strides = [0, 0, 0, 1])")
            a("        aie.end")
            a("      } {issue_token = true}")
            a(f"      aiex.dma_start_task({t_x})")
            x_tasks.append(t_x)
        for tx in x_tasks:
            a(f"      aiex.dma_await_task({tx})")
        for tx in x_tasks:
            a(f"      aiex.dma_free_task({tx})")

        batch_n = 2
        inflight_w: list[list[str]] = []
        inflight_y: list[list[str]] = []
        for ni in range(n_iters):
            if len(inflight_w) == batch_n:
                for tw in inflight_w.pop(0):
                    a(f"      aiex.dma_await_task({tw})")
                    a(f"      aiex.dma_free_task({tw})")
                for ty in inflight_y.pop(0):
                    a(f"      aiex.dma_await_task({ty})")
                    a(f"      aiex.dma_free_task({ty})")
            cur_w: list[str] = []
            cur_y: list[str] = []
            for c in range(n_cols):
                n_row_start = ni * n_blk + c * nt
                ws_off = n_row_start * k_groups
                wp_off = n_row_start * w_row_stride_bytes
                t_wm = f"%t{tid}"; tid += 1
                a(f"      {t_wm} = aiex.dma_configure_task_for @of_w_{c} {{")
                a(f"        aie.dma_bd(%arg1 : memref<{w_meta_arg_u16}xi16> offset = {ws_off} len = {w_meta_half_u16} sizes = [1, 1, 1, {w_meta_half_u16}] strides = [0, 0, 0, 1])")
                bd_i = 1
                if mode == "int4_affine":
                    a(f"        aie.next_bd ^wb{bd_i}")
                    a(f"      ^wb{bd_i}:")
                    a(f"        aie.dma_bd(%arg2 : memref<{w_meta_arg_u16}xi16> offset = {ws_off} len = {w_meta_half_u16} sizes = [1, 1, 1, {w_meta_half_u16}] strides = [0, 0, 0, 1])")
                    bd_i += 1
                if wm_pad_bytes > 0:
                    a(f"        aie.next_bd ^wb{bd_i}")
                    a(f"      ^wb{bd_i}:")
                    a(f"        aie.dma_bd(%arg0 : memref<{w_data_total_bytes}xi8> offset = 0 len = {wm_pad_bytes} sizes = [1, 1, 1, {wm_pad_bytes}] strides = [0, 0, 0, 1])")
                a("        aie.end")
                a("      } {issue_token = true}")
                a(f"      aiex.dma_start_task({t_wm})")
                cur_w.append(t_wm)

                t_wp = f"%t{tid}"; tid += 1
                a(f"      {t_wp} = aiex.dma_configure_task_for @of_w_{c} {{")
                if w_toks_per_batch == 1:
                    w_len = k_batches * w_tok_bytes
                    a(f"        aie.dma_bd(%arg0 : memref<{w_data_total_bytes}xi8> offset = {wp_off} len = {w_len} sizes = [1, {k_batches}, {nt}, {row_batch_bytes}] strides = [0, {row_batch_bytes}, {w_row_stride_bytes}, 1])")
                    a("        aie.end")
                    a("      } {issue_token = true}")
                    a(f"      aiex.dma_start_task({t_wp})")
                else:
                    a(f"        aie.dma_bd(%arg0 : memref<{w_data_total_bytes}xi8> offset = {wp_off} len = {w_toks_per_batch * w_tok_bytes} sizes = [{k_batches}, {w_toks_per_batch}, {w_tok_cols}, {row_batch_bytes}] strides = [{row_batch_bytes}, {w_tok_cols * w_row_stride_bytes}, {w_row_stride_bytes}, 1])")
                    a("        aie.end")
                    a("      } {issue_token = true}")
                    a(f"      aiex.dma_start_task({t_wp}) {{repeat_count = {k_batches - 1} : i32}}")
                cur_w.append(t_wp)

            for c in range(n_cols):
                y_off = ni * n_blk + c * nt
                y_len_3d = n_rows * y_out_elems
                t_y = f"%t{tid}"; tid += 1
                a(f"      {t_y} = aiex.dma_configure_task_for @of_y_col_{c} {{")
                a(f"        aie.dma_bd(%arg4 : memref<{y_total_bf16}xbf16> offset = {y_off} len = {y_len_3d} sizes = [{m_subs}, {n_rows}, {mt_sub}, {nt}] strides = [{mt_sub * N_total}, {m_per_core * N_total}, {N_total}, 1])")
                a("        aie.end")
                a("      } {issue_token = true}")
                a(f"      aiex.dma_start_task({t_y}) {{repeat_count = {m_subs - 1} : i32}}")
                cur_y.append(t_y)

            inflight_w.append(cur_w)
            inflight_y.append(cur_y)

        while inflight_w:
            for tw in inflight_w.pop(0):
                a(f"      aiex.dma_await_task({tw})")
                a(f"      aiex.dma_free_task({tw})")
            for ty in inflight_y.pop(0):
                a(f"      aiex.dma_await_task({ty})")
                a(f"      aiex.dma_free_task({ty})")
    else:
        assert n_iters == 1
        y_tasks: list[str] = []
        for ch in range(n_chunks):
            g0 = ch * g_chunk
            ch_w_tasks: list[str] = []
            for c in range(n_cols):
                n_row_start = c * nt
                ws_off = n_row_start * k_groups + g0
                wp_off = n_row_start * w_row_stride_bytes + g0 * row_grp_bytes
                t_wm = f"%t{tid}"; tid += 1
                a(f"      {t_wm} = aiex.dma_configure_task_for @of_w_{c} {{")
                a(f"        aie.dma_bd(%arg1 : memref<{w_meta_arg_u16}xi16> offset = {ws_off} len = {w_meta_half_u16} sizes = [1, 1, {nt}, {g_chunk}] strides = [0, 0, {k_groups}, 1])")
                bd_i = 1
                if mode == "int4_affine":
                    a(f"        aie.next_bd ^cm{bd_i}")
                    a(f"      ^cm{bd_i}:")
                    a(f"        aie.dma_bd(%arg2 : memref<{w_meta_arg_u16}xi16> offset = {ws_off} len = {w_meta_half_u16} sizes = [1, 1, {nt}, {g_chunk}] strides = [0, 0, {k_groups}, 1])")
                    bd_i += 1
                if wm_pad_bytes > 0:
                    a(f"        aie.next_bd ^cm{bd_i}")
                    a(f"      ^cm{bd_i}:")
                    a(f"        aie.dma_bd(%arg0 : memref<{w_data_total_bytes}xi8> offset = 0 len = {wm_pad_bytes} sizes = [1, 1, 1, {wm_pad_bytes}] strides = [0, 0, 0, 1])")
                a("        aie.end")
                a("      } {issue_token = true}")
                a(f"      aiex.dma_start_task({t_wm})")
                ch_w_tasks.append(t_wm)

                t_wp = f"%t{tid}"; tid += 1
                a(f"      {t_wp} = aiex.dma_configure_task_for @of_w_{c} {{")
                if w_toks_per_batch == 1:
                    w_len = batches_per_chunk * w_tok_bytes
                    a(f"        aie.dma_bd(%arg0 : memref<{w_data_total_bytes}xi8> offset = {wp_off} len = {w_len} sizes = [1, {batches_per_chunk}, {nt}, {row_batch_bytes}] strides = [0, {row_batch_bytes}, {w_row_stride_bytes}, 1])")
                    a("        aie.end")
                    a("      } {issue_token = true}")
                    a(f"      aiex.dma_start_task({t_wp})")
                else:
                    a(f"        aie.dma_bd(%arg0 : memref<{w_data_total_bytes}xi8> offset = {wp_off} len = {w_toks_per_batch * w_tok_bytes} sizes = [{batches_per_chunk}, {w_toks_per_batch}, {w_tok_cols}, {row_batch_bytes}] strides = [{row_batch_bytes}, {w_tok_cols * w_row_stride_bytes}, {w_row_stride_bytes}, 1])")
                    a("        aie.end")
                    a("      } {issue_token = true}")
                    a(f"      aiex.dma_start_task({t_wp}) {{repeat_count = {batches_per_chunk - 1} : i32}}")
                ch_w_tasks.append(t_wp)

            ch_x_tasks: list[str] = []
            for r in range(n_rows):
                xq_off = r * m_per_core * K + g0 * k_grp
                x_len_3d = m_subs * x_tok_elems
                t_x = f"%t{tid}"; tid += 1
                a(f"      {t_x} = aiex.dma_configure_task_for @alloc_x_{r} {{")
                a(f"        aie.dma_bd(%arg3 : memref<{x_total_bf16}xbf16> offset = {xq_off} len = {x_len_3d} sizes = [{batches_per_chunk}, {m_subs}, {mt_sub}, {k_tile}] strides = [{k_tile}, {mt_sub * K}, {K}, 1])")
                a("        aie.end")
                a("      } {issue_token = true}")
                a(f"      aiex.dma_start_task({t_x}) {{repeat_count = {batches_per_chunk - 1} : i32}}")
                ch_x_tasks.append(t_x)

            if ch == n_chunks - 1:
                y_len_3d = n_rows * y_out_elems
                for c in range(n_cols):
                    y_off = c * nt
                    t_y = f"%t{tid}"; tid += 1
                    a(f"      {t_y} = aiex.dma_configure_task_for @of_y_col_{c} {{")
                    a(f"        aie.dma_bd(%arg4 : memref<{y_total_bf16}xbf16> offset = {y_off} len = {y_len_3d} sizes = [{m_subs}, {n_rows}, {mt_sub}, {nt}] strides = [{mt_sub * N_total}, {m_per_core * N_total}, {N_total}, 1])")
                    a("        aie.end")
                    a("      } {issue_token = true}")
                    a(f"      aiex.dma_start_task({t_y}) {{repeat_count = {m_subs - 1} : i32}}")
                    y_tasks.append(t_y)

            for tx in ch_x_tasks:
                a(f"      aiex.dma_await_task({tx})")
                a(f"      aiex.dma_free_task({tx})")
            for tw in ch_w_tasks:
                a(f"      aiex.dma_await_task({tw})")
                a(f"      aiex.dma_free_task({tw})")

        for ty in y_tasks:
            a(f"      aiex.dma_await_task({ty})")
            a(f"      aiex.dma_free_task({ty})")

    a("    }")
    a("  }")
    a("}")
    return "\n".join(lines) + "\n"


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--name", required=True)
    ap.add_argument("--mode", choices=["int4_affine", "int8_sym"], required=True)
    ap.add_argument("--M", type=int, default=256)
    ap.add_argument("--K", type=int, default=1536)
    ap.add_argument("--N", type=int, default=1536)
    ap.add_argument("--n-iters", type=int, default=1)
    ap.add_argument("--x-stationary", action="store_true")
    ap.add_argument("--mt-sub", type=int, default=16)
    ap.add_argument("--nt", type=int, default=64)
    ap.add_argument("--k-batch", type=int, default=4)
    ap.add_argument("--g-chunk", type=int, default=48)
    ap.add_argument("--out-root", type=Path, default=Path("/home/leo/projects/glimmer-385/build/npu_kernels"))
    args = ap.parse_args()

    out_dir = args.out_root / args.name
    out_dir.mkdir(parents=True, exist_ok=True)
    m_subs = (args.M // 4) // args.mt_sub
    k_groups = args.K // 32
    obj_name = compile_vision_core(
        out_dir, args.mode, args.mt_sub, m_subs, args.nt, args.g_chunk, args.k_batch, 32
    )
    mlir = emit_vision_mlir(
        args.M, args.K, args.N, args.mode, args.mt_sub, args.nt, obj_name,
        n_iters=args.n_iters, x_stationary=args.x_stationary,
        k_batch=args.k_batch, g_chunk=args.g_chunk, k_grp=32,
    )
    mlir_path = out_dir / "design.mlir"
    mlir_path.write_text(mlir)
    meta = {
        "M": args.M,
        "K": args.K,
        "N_total": args.N,
        "mode": args.mode,
        "mt_sub": args.mt_sub,
        "m_subs": m_subs,
        "nt": args.nt,
        "n_blk": 8 * args.nt * args.n_iters,
        "n_iters": args.n_iters,
        "k_grp": 32,
        "k_groups": k_groups,
        "k_batch": args.k_batch,
        "g_chunk": args.g_chunk,
        "n_rows": 4,
        "n_cols": 8,
    }
    (out_dir / "meta.json").write_text(json.dumps(meta, indent=2) + "\n")
    compile_mlir_to_pdi_insts(mlir_path, out_dir, extra_aiecc_flags=["--reclaim-runtime-bds"])
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
