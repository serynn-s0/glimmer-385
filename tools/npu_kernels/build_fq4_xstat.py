#!/usr/bin/env python3
"""Compile a 32-core (4x8) X-MemTile-Stationary FQ4 (gs=256) W4A8 -> BF16 prefill GEMM for npu2 (v4).

Key v4 upgrades over v3 (5.88 TOPS -> target 16-22+ TOPS):
  - CRITICAL #1 fix: passes exact (dst_off_bytes, copy_bytes) clamped to w_meta_total_bytes into
    `fq4x_save_w_meta` so ZERO bytes ever write past %wm.
  - NT=64 (breaks the 12.5 TOPS X-stream ceiling -> 25.0 TOPS ceiling) with `w_tok_bytes=4096`
    (2 tokens/group of 32 cols each, saving 8 KiB CoreTile SRAM vs 8192 B tokens!) + WT_PACKED4=1.
  - One-shot `fq4x_transpose_w_meta` ([NT, K_GROUPS] -> [K_GROUPS, NT]) using idle %y_fp32 as
    scratch -> contiguous vector FP16 decode (`~35 cyc/grp` vs `~914 cyc/grp`).
  - Pre-split `x_sum` int32 -> exact bf16 (hi, lo) pair packed into uint32 once per dispatch.
  - 2x2 register-tiled `kb` microkernel (`MT_SUB=16`, 2 mb x 2 nb = 4 dm accumulators) +
    2-row x 16-col fold (`fold_tile_8x16_2row`) eliminating stack spills.
  - Sliding-window depth-`batch_n` DMA pipelining (eliminates full-Y drain bubbles!).
"""

from __future__ import annotations

import argparse
import json
import math
import subprocess
from pathlib import Path

from npu_build import compile_mlir_to_pdi_insts, find_peano_dir


def compile_xstat_core(
    out_dir: Path,
    core_src: Path,
    obj_name: str,
    mt_sub: int,
    m_subs: int,
    nt: int,
    k_groups: int,
    k_grp: int = 256,
    extra_defs: list[str] | None = None,
) -> str:
    import aie

    inc_dir = Path(aie.__file__).resolve().parent.parent.parent / "include"
    peano = find_peano_dir() / "bin" / "clang++"
    obj_path = out_dir / obj_name
    out_dir.mkdir(parents=True, exist_ok=True)
    cmd = [
        str(peano),
        str(core_src),
        "-c",
        "-o",
        str(obj_path),
        f"-I{inc_dir}",
        "-std=c++20",
        "-O2",
        "-DNDEBUG",
        "-D__AIE_API_AIE_ADF_HPP__",
        "--target=aie2p-none-unknown-elf",
        "-ffunction-sections",
        "-fdata-sections",
        "-fstack-size-section",
        f"-DMT_SUB={mt_sub}",
        f"-DM_SUBS={m_subs}",
        f"-DNT={nt}",
        f"-DK_GRP={k_grp}",
        f"-DK_GROUPS={k_groups}",
    ] + (extra_defs or [])
    print(f"[peano] {obj_name}")
    subprocess.run(cmd, check=True)
    return obj_name


def emit_xstat_mlir(
    M: int,
    K: int,
    N_total: int,
    packed_stride: int,
    n_iters: int,
    mt_sub: int,
    nt: int,
    k_grp: int,
    obj_name: str,
    k_chunk: int = 0,
    k_chunks: int = 1,
    k_mode: int = 0,  # 0=single-K -> bf16 (if k_chunks > 1: single-PDI ni-outer/kc-inner!), 1..3=legacy 3-PDI
    wt_packed4: bool = True,
    n_rows: int = 4,
    n_cols: int = 8,
    batch_n: int = 2,
) -> str:
    assert M % (n_rows * mt_sub) == 0
    assert K % k_grp == 0
    assert mt_sub == 16, "v4 2x2 microkernel requires MT_SUB=16"
    assert nt in (32, 64)
    assert wt_packed4, "v4 kernel uses WT_PACKED4=1"
    n_blk = n_cols * nt
    assert N_total >= n_iters * n_blk and N_total % (n_iters * n_blk) == 0
    assert packed_stride >= K // 2 and packed_stride % 4 == 0
    assert 1 <= n_iters <= 64
    assert K % k_chunks == 0
    k_sub = K // k_chunks
    assert k_sub % k_grp == 0

    m_per_core = M // n_rows
    m_subs = m_per_core // mt_sub
    k_groups_total = K // k_grp
    k_groups = k_sub // k_grp
    assert k_groups % 2 == 0, "transpose_u16_nt_x_kg requires even k_groups"
    g_start = k_chunk * k_groups

    # Keep w_tok_bytes = 4096 B (32 cols/token -> 2 tokens/grp for NT=64), saving 8 KiB CoreTile SRAM!
    w_tok_cols = 32
    w_tok_bytes = w_tok_cols * (k_grp // 2)  # 4096 B
    w_toks_per_grp = nt // w_tok_cols        # 1 for NT=32, 2 for NT=64
    x_tok_bytes = mt_sub * k_grp             # 4096 B
    mt_x_bytes = m_per_core * k_sub          # 416 KiB for M=256, k_sub=6656
    assert mt_x_bytes + 4096 + 16384 <= 524288, f"MemTile SRAM overflow: {mt_x_bytes} B"

    w_meta_half_u16 = nt * k_groups
    w_meta_total_u16 = 2 * w_meta_half_u16
    w_meta_total_bytes = w_meta_total_u16 * 2
    w_meta_toks = math.ceil(w_meta_total_bytes / w_tok_bytes)

    x_sum_row_bytes = m_per_core * k_groups * 4
    x_scale_row_bytes = m_per_core * 2
    x_sum_toks_per_row = math.ceil(x_sum_row_bytes / w_tok_bytes)
    x_scale_in_last_sum = (x_sum_row_bytes % w_tok_bytes != 0) and (
        (x_sum_row_bytes % w_tok_bytes) + x_scale_row_bytes <= w_tok_bytes
    )

    y_out_elems = mt_sub * nt
    y_fp32_elems = m_per_core * nt
    wt_bytes = nt * (k_grp // 2)  # 8192 B for NT=64, 4096 B for NT=32
    single_pdi_kc = (k_chunks > 1 and k_mode == 0)
    if single_pdi_kc:
        assert wt_bytes >= w_meta_total_bytes, (
            f"single-PDI kc requires wt_bytes ({wt_bytes}) >= w_meta_total_bytes ({w_meta_total_bytes})"
        )
        assert x_scale_in_last_sum, "single-PDI kc expects x_scale packed in last x_sum token"
    else:
        assert y_fp32_elems * 4 >= w_meta_total_bytes, "y_fp32 must fit w_meta transpose scratch"

    load_y_partial = k_mode in (2, 3)
    write_y_fp32 = k_mode in (1, 2)
    y_partial_core_bytes = y_fp32_elems * 4
    assert (not load_y_partial) or (y_partial_core_bytes % w_tok_bytes == 0)
    y_partial_toks_per_row = y_partial_core_bytes // w_tok_bytes if load_y_partial else 0
    y_partial_tok_f32 = w_tok_bytes // 4

    w_packed_total_bytes = N_total * packed_stride
    w_meta_arg_u16 = N_total * k_groups_total
    x_q_total_bytes = M * K
    x_sum_total_i32 = M * k_groups_total
    x_scale_total_u16 = M
    y_total_elems = M * N_total
    y_out_ty = "f32" if write_y_fp32 else "bf16"
    y_elem_bytes = 4 if write_y_fp32 else 2

    # ShimTile BD budget (16 BDs max shared across MM2S:0 + S2MM:0).
    # W_meta: arg1 (1) + arg2 (1) + optional pad (1) + W_packed (1) + optional Y_partial (1)
    wm_pad_bytes = w_meta_toks * w_tok_bytes - w_meta_total_bytes
    bds_per_strip_w = 2 + (1 if wm_pad_bytes > 0 else 0) + 1 + (1 if load_y_partial else 0)
    max_batch = max(1, 14 // (bds_per_strip_w + 1))
    batch_n = min(batch_n, max_batch)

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

    # W objectfifo: Shim(c,0) MM2S:0 -> Cores(c,2..5) S2MM:0 (4096 B tokens!)
    for c in range(n_cols):
        cons = ", ".join(f"%core_{c}_{r+2}" for r in range(n_rows))
        a(f"    aie.objectfifo @of_w_{c}(%shim_{c}, {{{cons}}}, 2 : i32) : !aie.objectfifo<memref<{w_tok_bytes}xi8>>")

    # Y objectfifo: Cores(c,2..5) MM2S:0 -> MemTile(c,1) -> Shim(c,0) S2MM:0
    for c in range(n_cols):
        a(f"    aie.objectfifo @of_y_col_{c}(%mt_{c}, {{%shim_{c}}}, 2 : i32) : !aie.objectfifo<memref<{n_rows * y_out_elems}x{y_out_ty}>>")
        in_names = ", ".join(f"@of_y_{r}_{c}" for r in range(n_rows))
        offsets = ", ".join(str(r * y_out_elems) for r in range(n_rows))
        for r in range(n_rows):
            y_depth = 1 if write_y_fp32 else 2
            a(f"    aie.objectfifo @of_y_{r}_{c}(%core_{c}_{r+2}, {{%mt_{c}}}, {y_depth} : i32) : !aie.objectfifo<memref<{y_out_elems}x{y_out_ty}>>")
        a(f"    aie.objectfifo.link [{in_names}] -> [@of_y_col_{c}]([{offsets}] [])")

    # X MemTile-stationary DMA
    for r in range(n_rows):
        a(f"    aie.shim_dma_allocation @alloc_x_{r}(%shim_{r}, MM2S, 1)")
        a(f"    aie.flow(%shim_{r}, DMA : 1, %mt_{r}, DMA : 4)")
        for c in range(n_cols):
            a(f"    aie.flow(%mt_{r}, DMA : 4, %core_{c}_{r+2}, DMA : 1)")

        a(f"    %mt_xq_{r} = aie.buffer(%mt_{r}) : memref<{mt_x_bytes}xi8>")
        mt_lock_init = 1 if single_pdi_kc else n_iters
        a(f"    %mt_x_prod_{r} = aie.lock(%mt_{r}) {{init = {mt_lock_init} : i32}}")
        a(f"    %mt_x_cons_{r} = aie.lock(%mt_{r}) {{init = 0 : i32}}")

        a(f"    %mtdma_{r} = aie.memtile_dma(%mt_{r}) {{")
        a("      %c1_i32 = arith.constant 1 : i32")
        a(f"      %cn_i32 = arith.constant {mt_lock_init} : i32")
        a("      %s2mm = aie.dma_start(S2MM, 4, ^s0, ^m_start)")
        a("    ^s0:")
        a(f"      aie.use_lock(%mt_x_prod_{r}, AcquireGreaterEqual, %cn_i32)")
        a(f"      aie.dma_bd(%mt_xq_{r} : memref<{mt_x_bytes}xi8> offset = 0 len = {mt_x_bytes})")
        a(f"      aie.use_lock(%mt_x_cons_{r}, Release, %cn_i32)")
        a("      aie.next_bd ^s0")
        a("    ^m_start:")
        a("      %mm2s = aie.dma_start(MM2S, 4, ^m0, ^end)")
        a("    ^m0:")
        a(f"      aie.use_lock(%mt_x_cons_{r}, AcquireGreaterEqual, %c1_i32)")
        a(f"      aie.dma_bd(%mt_xq_{r} : memref<{mt_x_bytes}xi8> offset = 0 len = {mt_x_bytes} sizes = [1, {k_groups}, {m_per_core}, {k_grp}] strides = [0, {k_grp}, {k_sub}, 1])")
        a(f"      aie.use_lock(%mt_x_prod_{r}, Release, %c1_i32)")
        a("      aie.next_bd ^m0")
        a("    ^end:")
        a("      aie.end")
        a("    }")

    # External CoreTile functions (v4!)
    a(f'    func.func private @fq4x_zero_y(memref<{y_fp32_elems}xf32>) attributes {{link_with = "{obj_name}"}}')
    a(f'    func.func private @fq4x_save_w_meta(memref<{w_tok_bytes}xi8>, memref<{w_meta_total_u16}xi16>, i32, i32) attributes {{link_with = "{obj_name}"}}')
    if single_pdi_kc:
        a(f'    func.func private @fq4x_transpose_w_meta_i8(memref<{w_meta_total_u16}xi16>, memref<{wt_bytes}xi8>) attributes {{link_with = "{obj_name}"}}')
    else:
        a(f'    func.func private @fq4x_transpose_w_meta(memref<{w_meta_total_u16}xi16>, memref<{y_fp32_elems}xf32>) attributes {{link_with = "{obj_name}"}}')
    a(f'    func.func private @fq4x_save_x_sum_slice(memref<{w_tok_bytes}xi8>, memref<{m_per_core * k_groups}xi32>, i32, i32) attributes {{link_with = "{obj_name}"}}')
    a(f'    func.func private @fq4x_save_x_scale_from_tok(memref<{w_tok_bytes}xi8>, i32, memref<{m_per_core}xi16>) attributes {{link_with = "{obj_name}"}}')
    a(f'    func.func private @fq4x_unpack_w_half(memref<{w_tok_bytes}xi8>, memref<{wt_bytes}xi8>, i32) attributes {{link_with = "{obj_name}"}}')
    a(f'    func.func private @fq4x_decode_w_meta_grp(memref<{w_meta_total_u16}xi16>, i32, memref<{nt}xf32>, memref<{nt}xf32>) attributes {{link_with = "{obj_name}"}}')
    a(f'    func.func private @fq4x_accum_m_sub(memref<{wt_bytes}xi8>, memref<{nt}xf32>, memref<{nt}xf32>, memref<{x_tok_bytes}xi8>, memref<{m_per_core * k_groups}xi32>, memref<{y_fp32_elems}xf32>, i32, i32) attributes {{link_with = "{obj_name}"}}')
    if write_y_fp32:
        a(f'    func.func private @fq4x_store_fp32_sub(memref<{y_fp32_elems}xf32>, i32, memref<{y_out_elems}xf32>) attributes {{link_with = "{obj_name}"}}')
    else:
        a(f'    func.func private @fq4x_finalize_m_sub(memref<{m_per_core}xi16>, memref<{y_fp32_elems}xf32>, i32, memref<{y_out_elems}xbf16>) attributes {{link_with = "{obj_name}"}}')
    if load_y_partial:
        a(f'    func.func private @fq4x_save_y_partial_slice(memref<{w_tok_bytes}xi8>, memref<{y_fp32_elems}xf32>, i32, i32) attributes {{link_with = "{obj_name}"}}')

    mb_blocks = mt_sub // 8
    mb_bytes = 8 * k_grp  # 2048 B
    for r in range(n_rows):
        for c in range(n_cols):
            a(f"    %cx0_{r}_{c} = aie.buffer(%core_{c}_{r+2}) : memref<{x_tok_bytes}xi8>")
            a(f"    %cx1_{r}_{c} = aie.buffer(%core_{c}_{r+2}) : memref<{x_tok_bytes}xi8>")
            a(f"    %cx_prod_{r}_{c} = aie.lock(%core_{c}_{r+2}) {{init = {2 * mb_blocks} : i32}}")
            a(f"    %cx_cons_{r}_{c} = aie.lock(%core_{c}_{r+2}) {{init = 0 : i32}}")
            a(f"    %cmem_{r}_{c} = aie.mem(%core_{c}_{r+2}) {{")
            a("      %c1_i32 = arith.constant 1 : i32")
            a("      %s = aie.dma_start(S2MM, 1, ^b0_0, ^e)")
            for mb in range(mb_blocks):
                nxt = f"b0_{mb+1}" if mb + 1 < mb_blocks else "b1_0"
                a(f"    ^b0_{mb}:")
                a(f"      aie.use_lock(%cx_prod_{r}_{c}, AcquireGreaterEqual, %c1_i32)")
                a(f"      aie.dma_bd(%cx0_{r}_{c} : memref<{x_tok_bytes}xi8> offset = {mb * mb_bytes} len = {mb_bytes} sizes = [8, {k_grp // 8}, 8] strides = [8, 64, 1])")
                a(f"      aie.use_lock(%cx_cons_{r}_{c}, Release, %c1_i32)")
                a(f"      aie.next_bd ^{nxt}")
            for mb in range(mb_blocks):
                nxt = f"b1_{mb+1}" if mb + 1 < mb_blocks else "b0_0"
                a(f"    ^b1_{mb}:")
                a(f"      aie.use_lock(%cx_prod_{r}_{c}, AcquireGreaterEqual, %c1_i32)")
                a(f"      aie.dma_bd(%cx1_{r}_{c} : memref<{x_tok_bytes}xi8> offset = {mb * mb_bytes} len = {mb_bytes} sizes = [8, {k_grp // 8}, 8] strides = [8, 64, 1])")
                a(f"      aie.use_lock(%cx_cons_{r}_{c}, Release, %c1_i32)")
                a(f"      aie.next_bd ^{nxt}")
            a("    ^e:")
            a("      aie.end")
            a("    }")

            a(f"    %y_fp32_{r}_{c} = aie.buffer(%core_{c}_{r+2}) : memref<{y_fp32_elems}xf32>")
            a(f"    %wt_{r}_{c} = aie.buffer(%core_{c}_{r+2}) : memref<{wt_bytes}xi8>")
            a(f"    %ws_{r}_{c} = aie.buffer(%core_{c}_{r+2}) : memref<{nt}xf32>")
            a(f"    %wb_{r}_{c} = aie.buffer(%core_{c}_{r+2}) : memref<{nt}xf32>")
            a(f"    %wm_{r}_{c} = aie.buffer(%core_{c}_{r+2}) : memref<{w_meta_total_u16}xi16>")
            a(f"    %xsum_{r}_{c} = aie.buffer(%core_{c}_{r+2}) : memref<{m_per_core * k_groups}xi32>")
            a(f"    %xsc_{r}_{c} = aie.buffer(%core_{c}_{r+2}) : memref<{m_per_core}xi16>")

            a(f"    %core_op_{r}_{c} = aie.core(%core_{c}_{r+2}) {{")
            a("      %c0 = arith.constant 0 : index")
            a("      %c1 = arith.constant 1 : index")
            a(f"      %cmb_i32 = arith.constant {mb_blocks} : i32")
            a(f"      %cnit = arith.constant {n_iters} : index")
            a(f"      %ckg = arith.constant {k_groups} : index")
            a(f"      %ckg_last = arith.constant {k_groups - 1} : index")
            a(f"      %ckc = arith.constant {k_chunks} : index")
            a(f"      %ckc_last = arith.constant {k_chunks - 1} : index")
            a(f"      %cms = arith.constant {m_subs} : index")
            a("      scf.while (%slot = %c0) : (index) -> (index) {")
            a("        %true = arith.constant true")
            a("        scf.condition(%true) %slot : index")
            a("      } do {")
            a("        ^bb0(%s_in: index):")

            if single_pdi_kc:
                # Single-PDI ni-outer / kc-inner: %y_fp32 stays 100% on-chip across ALL kc = 0..k_chunks-1!
                a("        %s_out = scf.for %ni = %c0 to %cnit step %c1 iter_args(%sn = %s_in) -> (index) {")
                a(f"          func.call @fq4x_zero_y(%y_fp32_{r}_{c}) : (memref<{y_fp32_elems}xf32>) -> ()")
                a("          %s_kc = scf.for %kc = %c0 to %ckc step %c1 iter_args(%sk = %sn) -> (index) {")
                a("            %is_last_kc = arith.cmpi eq, %kc, %ckc_last : index")
                # Receive x_sum[kc] (+ x_scale on last kc)
                for rr in range(n_rows):
                    for tk in range(x_sum_toks_per_row):
                        off = tk * w_tok_bytes
                        cpy = min(w_tok_bytes, x_sum_row_bytes - off)
                        a(f"            %xm_{rr}_{tk} = aie.objectfifo.acquire @of_w_{c}(Consume, 1) : memref<{w_tok_bytes}xi8>")
                        if rr == r:
                            a(f"            %xm_off_{rr}_{tk} = arith.constant {off} : i32")
                            a(f"            %xm_len_{rr}_{tk} = arith.constant {cpy} : i32")
                            a(f"            func.call @fq4x_save_x_sum_slice(%xm_{rr}_{tk}, %xsum_{r}_{c}, %xm_off_{rr}_{tk}, %xm_len_{rr}_{tk}) : (memref<{w_tok_bytes}xi8>, memref<{m_per_core * k_groups}xi32>, i32, i32) -> ()")
                            if tk == x_sum_toks_per_row - 1:
                                a("            scf.if %is_last_kc {")
                                a(f"              %xsc_off_{rr} = arith.constant {cpy} : i32")
                                a(f"              func.call @fq4x_save_x_scale_from_tok(%xm_{rr}_{tk}, %xsc_off_{rr}, %xsc_{r}_{c}) : (memref<{w_tok_bytes}xi8>, i32, memref<{m_per_core}xi16>) -> ()")
                                a("            }")
                        a(f"            aie.objectfifo.release @of_w_{c}(Consume, 1)")
                # Receive w_meta[ni, kc] & transpose using idle %wt (preserves %y_fp32!)
                for wt_i in range(w_meta_toks):
                    wm_off = wt_i * w_tok_bytes
                    wm_cpy = min(w_tok_bytes, w_meta_total_bytes - wm_off)
                    a(f"            %wm_tok_{wt_i} = aie.objectfifo.acquire @of_w_{c}(Consume, 1) : memref<{w_tok_bytes}xi8>")
                    a(f"            %wm_off_{wt_i} = arith.constant {wm_off} : i32")
                    a(f"            %wm_cpy_{wt_i} = arith.constant {wm_cpy} : i32")
                    a(f"            func.call @fq4x_save_w_meta(%wm_tok_{wt_i}, %wm_{r}_{c}, %wm_off_{wt_i}, %wm_cpy_{wt_i}) : (memref<{w_tok_bytes}xi8>, memref<{w_meta_total_u16}xi16>, i32, i32) -> ()")
                    a(f"            aie.objectfifo.release @of_w_{c}(Consume, 1)")
                a(f"            func.call @fq4x_transpose_w_meta_i8(%wm_{r}_{c}, %wt_{r}_{c}) : (memref<{w_meta_total_u16}xi16>, memref<{wt_bytes}xi8>) -> ()")

                a("            %s_g = scf.for %g = %c0 to %ckg step %c1 iter_args(%sg = %sk) -> (index) {")
                a("              %g_i32 = arith.index_cast %g : index to i32")
                a("              %is_last_g = arith.cmpi eq, %g, %ckg_last : index")
                a("              %is_final = arith.andi %is_last_kc, %is_last_g : i1")
                for h in range(w_toks_per_grp):
                    a(f"              %wp_tok_{h} = aie.objectfifo.acquire @of_w_{c}(Consume, 1) : memref<{w_tok_bytes}xi8>")
                    a(f"              %h_i32_{h} = arith.constant {h} : i32")
                    a(f"              func.call @fq4x_unpack_w_half(%wp_tok_{h}, %wt_{r}_{c}, %h_i32_{h}) : (memref<{w_tok_bytes}xi8>, memref<{wt_bytes}xi8>, i32) -> ()")
                    a(f"              aie.objectfifo.release @of_w_{c}(Consume, 1)")
                a(f"              func.call @fq4x_decode_w_meta_grp(%wm_{r}_{c}, %g_i32, %ws_{r}_{c}, %wb_{r}_{c}) : (memref<{w_meta_total_u16}xi16>, i32, memref<{nt}xf32>, memref<{nt}xf32>) -> ()")

                a("              %s_m = scf.for %ms = %c0 to %cms step %c1 iter_args(%sm = %sg) -> (index) {")
                a("                %ms_i32 = arith.index_cast %ms : index to i32")
                a(f"                aie.use_lock(%cx_cons_{r}_{c}, AcquireGreaterEqual, %cmb_i32)")
                a("                %is_s0 = arith.cmpi eq, %sm, %c0 : index")
                a("                scf.if %is_s0 {")
                a(f"                  func.call @fq4x_accum_m_sub(%wt_{r}_{c}, %ws_{r}_{c}, %wb_{r}_{c}, %cx0_{r}_{c}, %xsum_{r}_{c}, %y_fp32_{r}_{c}, %ms_i32, %g_i32) : (memref<{wt_bytes}xi8>, memref<{nt}xf32>, memref<{nt}xf32>, memref<{x_tok_bytes}xi8>, memref<{m_per_core * k_groups}xi32>, memref<{y_fp32_elems}xf32>, i32, i32) -> ()")
                a("                } else {")
                a(f"                  func.call @fq4x_accum_m_sub(%wt_{r}_{c}, %ws_{r}_{c}, %wb_{r}_{c}, %cx1_{r}_{c}, %xsum_{r}_{c}, %y_fp32_{r}_{c}, %ms_i32, %g_i32) : (memref<{wt_bytes}xi8>, memref<{nt}xf32>, memref<{nt}xf32>, memref<{x_tok_bytes}xi8>, memref<{m_per_core * k_groups}xi32>, memref<{y_fp32_elems}xf32>, i32, i32) -> ()")
                a("                }")
                a(f"                aie.use_lock(%cx_prod_{r}_{c}, Release, %cmb_i32)")
                a("                scf.if %is_final {")
                a(f"                  %yb_tok = aie.objectfifo.acquire @of_y_{r}_{c}(Produce, 1) : memref<{y_out_elems}x{y_out_ty}>")
                a(f"                  func.call @fq4x_finalize_m_sub(%xsc_{r}_{c}, %y_fp32_{r}_{c}, %ms_i32, %yb_tok) : (memref<{m_per_core}xi16>, memref<{y_fp32_elems}xf32>, i32, memref<{y_out_elems}xbf16>) -> ()")
                a(f"                  aie.objectfifo.release @of_y_{r}_{c}(Produce, 1)")
                a("                }")
                a("                %sm_next = arith.subi %c1, %sm : index")
                a("                scf.yield %sm_next : index")
                a("              }")
                a("              scf.yield %s_m : index")
                a("            }")
                a("            scf.yield %s_g : index")
                a("          }")
                a("          scf.yield %s_kc : index")
                a("        }")
                a("        scf.yield %s_out : index")
                a("      }")
                a("      aie.end")
                a("    }")
                continue

            # Phase 1: Receive X_meta ONCE per dispatch (x_sum converted in-place to bf16 (hi,lo) pairs!).
            for rr in range(n_rows):
                for tk in range(x_sum_toks_per_row):
                    off = tk * w_tok_bytes
                    cpy = min(w_tok_bytes, x_sum_row_bytes - off)
                    a(f"        %xm_{rr}_{tk} = aie.objectfifo.acquire @of_w_{c}(Consume, 1) : memref<{w_tok_bytes}xi8>")
                    if rr == r:
                        a(f"        %xm_off_{rr}_{tk} = arith.constant {off} : i32")
                        a(f"        %xm_len_{rr}_{tk} = arith.constant {cpy} : i32")
                        a(f"        func.call @fq4x_save_x_sum_slice(%xm_{rr}_{tk}, %xsum_{r}_{c}, %xm_off_{rr}_{tk}, %xm_len_{rr}_{tk}) : (memref<{w_tok_bytes}xi8>, memref<{m_per_core * k_groups}xi32>, i32, i32) -> ()")
                        if x_scale_in_last_sum and tk == x_sum_toks_per_row - 1:
                            a(f"        %xsc_off_{rr} = arith.constant {cpy} : i32")
                            a(f"        func.call @fq4x_save_x_scale_from_tok(%xm_{rr}_{tk}, %xsc_off_{rr}, %xsc_{r}_{c}) : (memref<{w_tok_bytes}xi8>, i32, memref<{m_per_core}xi16>) -> ()")
                    a(f"        aie.objectfifo.release @of_w_{c}(Consume, 1)")
                if not x_scale_in_last_sum:
                    a(f"        %xs_tok_{rr} = aie.objectfifo.acquire @of_w_{c}(Consume, 1) : memref<{w_tok_bytes}xi8>")
                    if rr == r:
                        a("        %xsc_zero = arith.constant 0 : i32")
                        a(f"        func.call @fq4x_save_x_scale_from_tok(%xs_tok_{rr}, %xsc_zero, %xsc_{r}_{c}) : (memref<{w_tok_bytes}xi8>, i32, memref<{m_per_core}xi16>) -> ()")
                    a(f"        aie.objectfifo.release @of_w_{c}(Consume, 1)")

            # Phase 2: Loop over n_iters strips.
            a("        %s_out = scf.for %ni = %c0 to %cnit step %c1 iter_args(%sn = %s_in) -> (index) {")

            # Receive W_meta FIRST (clamped copy_bytes -> CRITICAL #1 fix!), transpose using idle %y_fp32!
            for wt_i in range(w_meta_toks):
                wm_off = wt_i * w_tok_bytes
                wm_cpy = min(w_tok_bytes, w_meta_total_bytes - wm_off)
                a(f"          %wm_tok_{wt_i} = aie.objectfifo.acquire @of_w_{c}(Consume, 1) : memref<{w_tok_bytes}xi8>")
                a(f"          %wm_off_{wt_i} = arith.constant {wm_off} : i32")
                a(f"          %wm_cpy_{wt_i} = arith.constant {wm_cpy} : i32")
                a(f"          func.call @fq4x_save_w_meta(%wm_tok_{wt_i}, %wm_{r}_{c}, %wm_off_{wt_i}, %wm_cpy_{wt_i}) : (memref<{w_tok_bytes}xi8>, memref<{w_meta_total_u16}xi16>, i32, i32) -> ()")
                a(f"          aie.objectfifo.release @of_w_{c}(Consume, 1)")
            a(f"          func.call @fq4x_transpose_w_meta(%wm_{r}_{c}, %y_fp32_{r}_{c}) : (memref<{w_meta_total_u16}xi16>, memref<{y_fp32_elems}xf32>) -> ()")

            # NOW initialize/load y_fp32 (after transpose used it as scratch!).
            if load_y_partial:
                for rr in range(n_rows):
                    for tk in range(y_partial_toks_per_row):
                        a(f"          %yp_{rr}_{tk} = aie.objectfifo.acquire @of_w_{c}(Consume, 1) : memref<{w_tok_bytes}xi8>")
                        if rr == r:
                            a(f"          %yp_off_{rr}_{tk} = arith.constant {tk * y_partial_tok_f32} : i32")
                            a(f"          %yp_len_{rr}_{tk} = arith.constant {w_tok_bytes} : i32")
                            a(f"          func.call @fq4x_save_y_partial_slice(%yp_{rr}_{tk}, %y_fp32_{r}_{c}, %yp_off_{rr}_{tk}, %yp_len_{rr}_{tk}) : (memref<{w_tok_bytes}xi8>, memref<{y_fp32_elems}xf32>, i32, i32) -> ()")
                        a(f"          aie.objectfifo.release @of_w_{c}(Consume, 1)")
            else:
                a(f"          func.call @fq4x_zero_y(%y_fp32_{r}_{c}) : (memref<{y_fp32_elems}xf32>) -> ()")

            a("          %s_g = scf.for %g = %c0 to %ckg step %c1 iter_args(%sg = %sn) -> (index) {")
            a("            %g_i32 = arith.index_cast %g : index to i32")
            a("            %is_last = arith.cmpi eq, %g, %ckg_last : index")
            for h in range(w_toks_per_grp):
                a(f"            %wp_tok_{h} = aie.objectfifo.acquire @of_w_{c}(Consume, 1) : memref<{w_tok_bytes}xi8>")
                a(f"            %h_i32_{h} = arith.constant {h} : i32")
                a(f"            func.call @fq4x_unpack_w_half(%wp_tok_{h}, %wt_{r}_{c}, %h_i32_{h}) : (memref<{w_tok_bytes}xi8>, memref<{wt_bytes}xi8>, i32) -> ()")
                a(f"            aie.objectfifo.release @of_w_{c}(Consume, 1)")
            a(f"            func.call @fq4x_decode_w_meta_grp(%wm_{r}_{c}, %g_i32, %ws_{r}_{c}, %wb_{r}_{c}) : (memref<{w_meta_total_u16}xi16>, i32, memref<{nt}xf32>, memref<{nt}xf32>) -> ()")

            a("            %s_m = scf.for %ms = %c0 to %cms step %c1 iter_args(%sm = %sg) -> (index) {")
            a("              %ms_i32 = arith.index_cast %ms : index to i32")
            a(f"              aie.use_lock(%cx_cons_{r}_{c}, AcquireGreaterEqual, %cmb_i32)")
            a("              %is_s0 = arith.cmpi eq, %sm, %c0 : index")
            a("              scf.if %is_s0 {")
            a(f"                func.call @fq4x_accum_m_sub(%wt_{r}_{c}, %ws_{r}_{c}, %wb_{r}_{c}, %cx0_{r}_{c}, %xsum_{r}_{c}, %y_fp32_{r}_{c}, %ms_i32, %g_i32) : (memref<{wt_bytes}xi8>, memref<{nt}xf32>, memref<{nt}xf32>, memref<{x_tok_bytes}xi8>, memref<{m_per_core * k_groups}xi32>, memref<{y_fp32_elems}xf32>, i32, i32) -> ()")
            a("              } else {")
            a(f"                func.call @fq4x_accum_m_sub(%wt_{r}_{c}, %ws_{r}_{c}, %wb_{r}_{c}, %cx1_{r}_{c}, %xsum_{r}_{c}, %y_fp32_{r}_{c}, %ms_i32, %g_i32) : (memref<{wt_bytes}xi8>, memref<{nt}xf32>, memref<{nt}xf32>, memref<{x_tok_bytes}xi8>, memref<{m_per_core * k_groups}xi32>, memref<{y_fp32_elems}xf32>, i32, i32) -> ()")
            a("              }")
            a(f"              aie.use_lock(%cx_prod_{r}_{c}, Release, %cmb_i32)")
            a("              scf.if %is_last {")
            a(f"                %yb_tok = aie.objectfifo.acquire @of_y_{r}_{c}(Produce, 1) : memref<{y_out_elems}x{y_out_ty}>")
            if write_y_fp32:
                a(f"                func.call @fq4x_store_fp32_sub(%y_fp32_{r}_{c}, %ms_i32, %yb_tok) : (memref<{y_fp32_elems}xf32>, i32, memref<{y_out_elems}xf32>) -> ()")
            else:
                a(f"                func.call @fq4x_finalize_m_sub(%xsc_{r}_{c}, %y_fp32_{r}_{c}, %ms_i32, %yb_tok) : (memref<{m_per_core}xi16>, memref<{y_fp32_elems}xf32>, i32, memref<{y_out_elems}xbf16>) -> ()")
            a(f"                aie.objectfifo.release @of_y_{r}_{c}(Produce, 1)")
            a("              }")
            a("              %sm_next = arith.subi %c1, %sm : index")
            a("              scf.yield %sm_next : index")
            a("            }")
            a("            scf.yield %s_m : index")
            a("          }")
            a("          scf.yield %s_g : index")
            a("        }")
            a("        scf.yield %s_out : index")
            a("      }")
            a("      aie.end")
            a("    }")

    # Runtime sequence
    arg_sig = (
        f"%arg0: memref<{w_packed_total_bytes}xi8>, "
        f"%arg1: memref<{w_meta_arg_u16}xi16>, "
        f"%arg2: memref<{w_meta_arg_u16}xi16>, "
        f"%arg3: memref<{x_q_total_bytes}xi8>, "
        f"%arg4: memref<{x_sum_total_i32}xi32>, "
        f"%arg5: memref<{x_scale_total_u16}xi16>, "
        f"%arg6: memref<{y_total_elems}x{y_out_ty}>"
    )
    if load_y_partial:
        arg_sig += f", %arg7: memref<{y_total_elems}xf32>"
    a(f"    aie.runtime_sequence({arg_sig}) {{")

    tid = 0
    if single_pdi_kc:
        # Single-PDI ni-outer / kc-inner runtime sequence:
        # For each ni = 0..n_iters-1, for each kc = 0..k_chunks-1:
        #   1) Start X_q[kc] push into MemTile(r,1) (mt_x_prod init=1)
        #   2) Push x_sum[kc] (+ x_scale on kc==k_chunks-1) -> await & free (frees <=12 BDs immediately!)
        #   3) Push w_meta[ni, kc] (3 BDs) + w_packed[ni, kc] (1 BD)
        #   4) On kc==k_chunks-1, launch Y_bf16[ni] (1 BD)
        #   5) Await & free X_q, w_meta, w_packed (and Y_bf16 on last kc)
        assert m_per_core * N_total * y_elem_bytes <= 4_194_000, "Y exceeds 3D BD 4 MiB stride range"
        for ni in range(n_iters):
            for kc in range(k_chunks):
                g0_kc = kc * k_groups
                is_last_kc = (kc == k_chunks - 1)
                x_tasks: list[str] = []
                for r in range(n_rows):
                    m_row_start = r * m_per_core
                    x_off = m_row_start * K + kc * k_sub
                    t_x = f"%t{tid}"; tid += 1
                    a(f"      {t_x} = aiex.dma_configure_task_for @alloc_x_{r} {{")
                    a(f"        aie.dma_bd(%arg3 : memref<{x_q_total_bytes}xi8> offset = {x_off} len = {mt_x_bytes} sizes = [1, 1, {m_per_core}, {k_sub}] strides = [0, 0, {K}, 1])")
                    a("        aie.end")
                    a("      } {issue_token = true}")
                    a(f"      aiex.dma_start_task({t_x})")
                    x_tasks.append(t_x)

                xm_tasks: list[str] = []
                for c in range(n_cols):
                    t_xm = f"%t{tid}"; tid += 1
                    a(f"      {t_xm} = aiex.dma_configure_task_for @of_w_{c} {{")
                    bd_i = 0
                    for rr in range(n_rows):
                        xs_off_base = rr * m_per_core * k_groups_total + g0_kc
                        if bd_i > 0:
                            a(f"        aie.next_bd ^xmb{bd_i}")
                            a(f"      ^xmb{bd_i}:")
                        a(f"        aie.dma_bd(%arg4 : memref<{x_sum_total_i32}xi32> offset = {xs_off_base} len = {m_per_core * k_groups} sizes = [1, 1, {m_per_core}, {k_groups}] strides = [0, 0, {k_groups_total}, 1])")
                        bd_i += 1
                        rem = x_sum_row_bytes % w_tok_bytes
                        if is_last_kc:
                            a(f"        aie.next_bd ^xmb{bd_i}")
                            a(f"      ^xmb{bd_i}:")
                            a(f"        aie.dma_bd(%arg5 : memref<{x_scale_total_u16}xi16> offset = {rr * m_per_core} len = {m_per_core} sizes = [1, 1, 1, {m_per_core}] strides = [0, 0, 0, 1])")
                            bd_i += 1
                            pad_b = w_tok_bytes - rem - x_scale_row_bytes
                            if pad_b > 0:
                                a(f"        aie.next_bd ^xmb{bd_i}")
                                a(f"      ^xmb{bd_i}:")
                                a(f"        aie.dma_bd(%arg0 : memref<{w_packed_total_bytes}xi8> offset = 0 len = {pad_b} sizes = [1, 1, 1, {pad_b}] strides = [0, 0, 0, 1])")
                                bd_i += 1
                        elif rem > 0:
                            pad_b = w_tok_bytes - rem
                            a(f"        aie.next_bd ^xmb{bd_i}")
                            a(f"      ^xmb{bd_i}:")
                            a(f"        aie.dma_bd(%arg0 : memref<{w_packed_total_bytes}xi8> offset = 0 len = {pad_b} sizes = [1, 1, 1, {pad_b}] strides = [0, 0, 0, 1])")
                            bd_i += 1
                    assert bd_i <= 16, f"single-PDI x_meta BD overflow: {bd_i} > 16"
                    a("        aie.end")
                    a("      } {issue_token = true}")
                    a(f"      aiex.dma_start_task({t_xm})")
                    xm_tasks.append(t_xm)
                for tm in xm_tasks:
                    a(f"      aiex.dma_await_task({tm})")
                for tm in xm_tasks:
                    a(f"      aiex.dma_free_task({tm})")

                w_tasks: list[str] = []
                for c in range(n_cols):
                    n_row_start = ni * n_blk + c * nt
                    ws_off = n_row_start * k_groups_total + g0_kc
                    wp_off = n_row_start * packed_stride + kc * (k_sub // 2)
                    t_w = f"%t{tid}"; tid += 1
                    a(f"      {t_w} = aiex.dma_configure_task_for @of_w_{c} {{")
                    a(f"        aie.dma_bd(%arg1 : memref<{w_meta_arg_u16}xi16> offset = {ws_off} len = {w_meta_half_u16} sizes = [1, 1, {nt}, {k_groups}] strides = [0, 0, {k_groups_total}, 1])")
                    bd_i = 1
                    a(f"        aie.next_bd ^wb{bd_i}")
                    a(f"      ^wb{bd_i}:")
                    a(f"        aie.dma_bd(%arg2 : memref<{w_meta_arg_u16}xi16> offset = {ws_off} len = {w_meta_half_u16} sizes = [1, 1, {nt}, {k_groups}] strides = [0, 0, {k_groups_total}, 1])")
                    bd_i += 1
                    if wm_pad_bytes > 0:
                        a(f"        aie.next_bd ^wb{bd_i}")
                        a(f"      ^wb{bd_i}:")
                        a(f"        aie.dma_bd(%arg0 : memref<{w_packed_total_bytes}xi8> offset = 0 len = {wm_pad_bytes} sizes = [1, 1, 1, {wm_pad_bytes}] strides = [0, 0, 0, 1])")
                    a("        aie.end")
                    a("      } {issue_token = true}")
                    a(f"      aiex.dma_start_task({t_w})")
                    w_tasks.append(t_w)

                    t_wp = f"%t{tid}"; tid += 1
                    a(f"      {t_wp} = aiex.dma_configure_task_for @of_w_{c} {{")
                    a(f"        aie.dma_bd(%arg0 : memref<{w_packed_total_bytes}xi8> offset = {wp_off} len = {w_toks_per_grp * w_tok_bytes} sizes = [{k_groups}, {w_toks_per_grp}, {w_tok_cols}, {k_grp // 2}] strides = [{k_grp // 2}, {w_tok_cols * packed_stride}, {packed_stride}, 1])")
                    a("        aie.end")
                    a("      } {issue_token = true}")
                    a(f"      aiex.dma_start_task({t_wp}) {{repeat_count = {k_groups - 1} : i32}}")
                    w_tasks.append(t_wp)

                y_tasks: list[str] = []
                if is_last_kc:
                    for c in range(n_cols):
                        y_off = ni * n_blk + c * nt
                        y_len_3d = n_rows * mt_sub * nt
                        t_y = f"%t{tid}"; tid += 1
                        a(f"      {t_y} = aiex.dma_configure_task_for @of_y_col_{c} {{")
                        a(f"        aie.dma_bd(%arg6 : memref<{y_total_elems}x{y_out_ty}> offset = {y_off} len = {y_len_3d} sizes = [{m_subs}, {n_rows}, {mt_sub}, {nt}] strides = [{mt_sub * N_total}, {m_per_core * N_total}, {N_total}, 1])")
                        a("        aie.end")
                        a("      } {issue_token = true}")
                        a(f"      aiex.dma_start_task({t_y}) {{repeat_count = {m_subs - 1} : i32}}")
                        y_tasks.append(t_y)

                for tx in x_tasks:
                    a(f"      aiex.dma_await_task({tx})")
                for tx in x_tasks:
                    a(f"      aiex.dma_free_task({tx})")
                for tw in w_tasks:
                    a(f"      aiex.dma_await_task({tw})")
                for tw in w_tasks:
                    a(f"      aiex.dma_free_task({tw})")
                for ty in y_tasks:
                    a(f"      aiex.dma_await_task({ty})")
                for ty in y_tasks:
                    a(f"      aiex.dma_free_task({ty})")

        a("    }")
        a("  }")
        a("}")
        return "\n".join(lines) + "\n"

    # 1) Push X_q[m_per_core, k_sub] ONCE per row into MemTile(r, 1).
    x_tasks: list[str] = []
    for r in range(n_rows):
        m_row_start = r * m_per_core
        x_off = m_row_start * K + k_chunk * k_sub
        t_x = f"%t{tid}"; tid += 1
        a(f"      {t_x} = aiex.dma_configure_task_for @alloc_x_{r} {{")
        if k_chunks == 1:
            a(f"        aie.dma_bd(%arg3 : memref<{x_q_total_bytes}xi8> offset = {x_off} len = {mt_x_bytes} sizes = [1, 1, 1, {mt_x_bytes}] strides = [0, 0, 0, 1])")
        else:
            a(f"        aie.dma_bd(%arg3 : memref<{x_q_total_bytes}xi8> offset = {x_off} len = {mt_x_bytes} sizes = [1, 1, {m_per_core}, {k_sub}] strides = [0, 0, {K}, 1])")
        a("        aie.end")
        a("      } {issue_token = true}")
        a(f"      aiex.dma_start_task({t_x})")
        x_tasks.append(t_x)
    for tx in x_tasks:
        a(f"      aiex.dma_await_task({tx})")
    for tx in x_tasks:
        a(f"      aiex.dma_free_task({tx})")

    # 2) Push X_meta ONCE per dispatch over @of_w_c.
    xm_tasks: list[str] = []
    for c in range(n_cols):
        t_xm = f"%t{tid}"; tid += 1
        a(f"      {t_xm} = aiex.dma_configure_task_for @of_w_{c} {{")
        bd_i = 0
        for rr in range(n_rows):
            xs_off_base = rr * m_per_core * k_groups_total + g_start
            if k_chunks == 1:
                for tk in range(x_sum_toks_per_row):
                    off_b = tk * w_tok_bytes
                    cpy_b = min(w_tok_bytes, x_sum_row_bytes - off_b)
                    if bd_i > 0:
                        a(f"        aie.next_bd ^xmb{bd_i}")
                        a(f"      ^xmb{bd_i}:")
                    a(f"        aie.dma_bd(%arg4 : memref<{x_sum_total_i32}xi32> offset = {xs_off_base + off_b // 4} len = {cpy_b // 4} sizes = [1, 1, 1, {cpy_b // 4}] strides = [0, 0, 0, 1])")
                    bd_i += 1
                    if x_scale_in_last_sum and tk == x_sum_toks_per_row - 1:
                        a(f"        aie.next_bd ^xmb{bd_i}")
                        a(f"      ^xmb{bd_i}:")
                        a(f"        aie.dma_bd(%arg5 : memref<{x_scale_total_u16}xi16> offset = {rr * m_per_core} len = {m_per_core} sizes = [1, 1, 1, {m_per_core}] strides = [0, 0, 0, 1])")
                        bd_i += 1
                        pad_b = w_tok_bytes - cpy_b - x_scale_row_bytes
                        if pad_b > 0:
                            a(f"        aie.next_bd ^xmb{bd_i}")
                            a(f"      ^xmb{bd_i}:")
                            a(f"        aie.dma_bd(%arg0 : memref<{w_packed_total_bytes}xi8> offset = 0 len = {pad_b} sizes = [1, 1, 1, {pad_b}] strides = [0, 0, 0, 1])")
                            bd_i += 1
                    elif cpy_b < w_tok_bytes:
                        pad_b = w_tok_bytes - cpy_b
                        a(f"        aie.next_bd ^xmb{bd_i}")
                        a(f"      ^xmb{bd_i}:")
                        a(f"        aie.dma_bd(%arg0 : memref<{w_packed_total_bytes}xi8> offset = 0 len = {pad_b} sizes = [1, 1, 1, {pad_b}] strides = [0, 0, 0, 1])")
                        bd_i += 1
            else:
                if bd_i > 0:
                    a(f"        aie.next_bd ^xmb{bd_i}")
                    a(f"      ^xmb{bd_i}:")
                a(f"        aie.dma_bd(%arg4 : memref<{x_sum_total_i32}xi32> offset = {xs_off_base} len = {m_per_core * k_groups} sizes = [1, 1, {m_per_core}, {k_groups}] strides = [0, 0, {k_groups_total}, 1])")
                bd_i += 1
                if x_scale_in_last_sum:
                    rem = x_sum_row_bytes % w_tok_bytes
                    a(f"        aie.next_bd ^xmb{bd_i}")
                    a(f"      ^xmb{bd_i}:")
                    a(f"        aie.dma_bd(%arg5 : memref<{x_scale_total_u16}xi16> offset = {rr * m_per_core} len = {m_per_core} sizes = [1, 1, 1, {m_per_core}] strides = [0, 0, 0, 1])")
                    bd_i += 1
                    pad_b = w_tok_bytes - rem - x_scale_row_bytes
                    if pad_b > 0:
                        a(f"        aie.next_bd ^xmb{bd_i}")
                        a(f"      ^xmb{bd_i}:")
                        a(f"        aie.dma_bd(%arg0 : memref<{w_packed_total_bytes}xi8> offset = 0 len = {pad_b} sizes = [1, 1, 1, {pad_b}] strides = [0, 0, 0, 1])")
                        bd_i += 1
                else:
                    rem = x_sum_row_bytes % w_tok_bytes
                    if rem > 0:
                        pad_b = w_tok_bytes - rem
                        a(f"        aie.next_bd ^xmb{bd_i}")
                        a(f"      ^xmb{bd_i}:")
                        a(f"        aie.dma_bd(%arg0 : memref<{w_packed_total_bytes}xi8> offset = 0 len = {pad_b} sizes = [1, 1, 1, {pad_b}] strides = [0, 0, 0, 1])")
                        bd_i += 1
            if not x_scale_in_last_sum:
                a(f"        aie.next_bd ^xmb{bd_i}")
                a(f"      ^xmb{bd_i}:")
                a(f"        aie.dma_bd(%arg5 : memref<{x_scale_total_u16}xi16> offset = {rr * m_per_core} len = {m_per_core} sizes = [1, 1, 1, {m_per_core}] strides = [0, 0, 0, 1])")
                bd_i += 1
                pad_b = w_tok_bytes - x_scale_row_bytes
                if pad_b > 0:
                    a(f"        aie.next_bd ^xmb{bd_i}")
                    a(f"      ^xmb{bd_i}:")
                    a(f"        aie.dma_bd(%arg0 : memref<{w_packed_total_bytes}xi8> offset = 0 len = {pad_b} sizes = [1, 1, 1, {pad_b}] strides = [0, 0, 0, 1])")
                    bd_i += 1
        assert bd_i <= 16, f"x_meta BD overflow: {bd_i} > 16"
        a("        aie.end")
        a("      } {issue_token = true}")
        a(f"      aiex.dma_start_task({t_xm})")
        xm_tasks.append(t_xm)
    for tm in xm_tasks:
        a(f"      aiex.dma_await_task({tm})")
    for tm in xm_tasks:
        a(f"      aiex.dma_free_task({tm})")

    # 3) Sliding-window depth-`batch_n` streaming of W_meta -> (optional Y_partial) -> W_packed & Y!
    # Notice exact order matches core loop: W_meta FIRST, then Y_partial, then W_packed!
    assert m_per_core * N_total * y_elem_bytes <= 4_194_000, "Y exceeds 3D BD 4 MiB stride range"
    inflight_w: list[list[str]] = []
    inflight_y: list[list[str]] = []
    for ni in range(n_iters):
        # Sliding window: retire oldest strip ONLY when window is full!
        if len(inflight_w) == batch_n:
            old_w = inflight_w.pop(0)
            old_y = inflight_y.pop(0)
            for tw in old_w:
                a(f"      aiex.dma_await_task({tw})")
            for tw in old_w:
                a(f"      aiex.dma_free_task({tw})")
            for ty in old_y:
                a(f"      aiex.dma_await_task({ty})")
            for ty in old_y:
                a(f"      aiex.dma_free_task({ty})")

        cur_w: list[str] = []
        cur_y: list[str] = []
        for c in range(n_cols):
            n_row_start = ni * n_blk + c * nt
            ws_off = n_row_start * k_groups_total + g_start
            wp_off = n_row_start * packed_stride + k_chunk * (k_sub // 2)
            total_wp = k_groups * w_toks_per_grp * w_tok_bytes
            t_w = f"%t{tid}"; tid += 1
            a(f"      {t_w} = aiex.dma_configure_task_for @of_w_{c} {{")
            bd_i = 0
            # W_meta (ws, wo, optional pad)
            if k_chunks == 1:
                a(f"        aie.dma_bd(%arg1 : memref<{w_meta_arg_u16}xi16> offset = {ws_off} len = {w_meta_half_u16} sizes = [1, 1, 1, {w_meta_half_u16}] strides = [0, 0, 0, 1])")
                bd_i += 1
                a(f"        aie.next_bd ^wb{bd_i}")
                a(f"      ^wb{bd_i}:")
                a(f"        aie.dma_bd(%arg2 : memref<{w_meta_arg_u16}xi16> offset = {ws_off} len = {w_meta_half_u16} sizes = [1, 1, 1, {w_meta_half_u16}] strides = [0, 0, 0, 1])")
                bd_i += 1
            else:
                a(f"        aie.dma_bd(%arg1 : memref<{w_meta_arg_u16}xi16> offset = {ws_off} len = {w_meta_half_u16} sizes = [1, 1, {nt}, {k_groups}] strides = [0, 0, {k_groups_total}, 1])")
                bd_i += 1
                a(f"        aie.next_bd ^wb{bd_i}")
                a(f"      ^wb{bd_i}:")
                a(f"        aie.dma_bd(%arg2 : memref<{w_meta_arg_u16}xi16> offset = {ws_off} len = {w_meta_half_u16} sizes = [1, 1, {nt}, {k_groups}] strides = [0, 0, {k_groups_total}, 1])")
                bd_i += 1
            if wm_pad_bytes > 0:
                a(f"        aie.next_bd ^wb{bd_i}")
                a(f"      ^wb{bd_i}:")
                a(f"        aie.dma_bd(%arg0 : memref<{w_packed_total_bytes}xi8> offset = 0 len = {wm_pad_bytes} sizes = [1, 1, 1, {wm_pad_bytes}] strides = [0, 0, 0, 1])")
                bd_i += 1
            if load_y_partial:
                y_off = n_row_start
                y_len_p = n_rows * y_fp32_elems
                a(f"        aie.next_bd ^wb{bd_i}")
                a(f"      ^wb{bd_i}:")
                a(f"        aie.dma_bd(%arg7 : memref<{y_total_elems}xf32> offset = {y_off} len = {y_len_p} sizes = [1, {n_rows}, {m_per_core}, {nt}] strides = [0, {m_per_core * N_total}, {N_total}, 1])")
                bd_i += 1
            if w_toks_per_grp == 1:
                a(f"        aie.next_bd ^wb{bd_i}")
                a(f"      ^wb{bd_i}:")
                a(f"        aie.dma_bd(%arg0 : memref<{w_packed_total_bytes}xi8> offset = {wp_off} len = {total_wp} sizes = [1, {k_groups}, {nt}, {k_grp // 2}] strides = [0, {k_grp // 2}, {packed_stride}, 1])")
                a("        aie.end")
                a("      } {issue_token = true}")
                a(f"      aiex.dma_start_task({t_w})")
                cur_w.append(t_w)
            else:
                # Close meta task (repeat_count=0), then launch separate W_packed task with repeat_count=k_groups-1!
                a("        aie.end")
                a("      } {issue_token = true}")
                a(f"      aiex.dma_start_task({t_w})")
                cur_w.append(t_w)
                t_wp = f"%t{tid}"; tid += 1
                a(f"      {t_wp} = aiex.dma_configure_task_for @of_w_{c} {{")
                a(f"        aie.dma_bd(%arg0 : memref<{w_packed_total_bytes}xi8> offset = {wp_off} len = {w_toks_per_grp * w_tok_bytes} sizes = [{k_groups}, {w_toks_per_grp}, {w_tok_cols}, {k_grp // 2}] strides = [{k_grp // 2}, {w_tok_cols * packed_stride}, {packed_stride}, 1])")
                a("        aie.end")
                a("      } {issue_token = true}")
                a(f"      aiex.dma_start_task({t_wp}) {{repeat_count = {k_groups - 1} : i32}}")
                cur_w.append(t_wp)

        for c in range(n_cols):
            y_off = ni * n_blk + c * nt
            y_len_3d = n_rows * mt_sub * nt
            t_y = f"%t{tid}"; tid += 1
            a(f"      {t_y} = aiex.dma_configure_task_for @of_y_col_{c} {{")
            a(f"        aie.dma_bd(%arg6 : memref<{y_total_elems}x{y_out_ty}> offset = {y_off} len = {y_len_3d} sizes = [{m_subs}, {n_rows}, {mt_sub}, {nt}] strides = [{mt_sub * N_total}, {m_per_core * N_total}, {N_total}, 1])")
            a("        aie.end")
            a("      } {issue_token = true}")
            a(f"      aiex.dma_start_task({t_y}) {{repeat_count = {m_subs - 1} : i32}}")
            cur_y.append(t_y)

        inflight_w.append(cur_w)
        inflight_y.append(cur_y)

    # Drain remaining strips in FIFO order.
    while inflight_w:
        old_w = inflight_w.pop(0)
        old_y = inflight_y.pop(0)
        for tw in old_w:
            a(f"      aiex.dma_await_task({tw})")
        for tw in old_w:
            a(f"      aiex.dma_free_task({tw})")
        for ty in old_y:
            a(f"      aiex.dma_await_task({ty})")
        for ty in old_y:
            a(f"      aiex.dma_free_task({ty})")

    a("    }")
    a("  }")
    a("}")
    return "\n".join(lines) + "\n"


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--name", required=True)
    ap.add_argument("--M", type=int, default=256)
    ap.add_argument("--K", type=int, default=6656)
    ap.add_argument("--N", type=int, default=19968)
    ap.add_argument("--n-iters", type=int, default=13)
    ap.add_argument("--packed-stride", type=int, default=0)
    ap.add_argument("--mt-sub", type=int, default=16)
    ap.add_argument("--nt", type=int, default=64)
    ap.add_argument("--k-chunks", type=int, default=1)
    ap.add_argument("--k-chunk", type=int, default=0)
    ap.add_argument("--k-mode", type=int, default=0)
    ap.add_argument("--batch-n", type=int, default=2)
    ap.add_argument("--wt-packed4", action="store_true", default=True)
    ap.add_argument("--out-root", type=Path, default=Path("/home/leo/projects/glimmer-385/build/npu_kernels"))
    args = ap.parse_args()

    out_dir = args.out_root / args.name
    out_dir.mkdir(parents=True, exist_ok=True)
    stride = args.packed_stride if args.packed_stride > 0 else (args.K // 2)
    m_subs = (args.M // 4) // args.mt_sub
    k_sub = args.K // args.k_chunks
    k_groups = k_sub // 256
    here = Path(__file__).resolve().parent
    core_src = here / "fq4_xstat_core.cc"
    obj_name = f"xstat_v4_p4_m{args.mt_sub}x{m_subs}_n{args.nt}_g{k_groups}.o"
    extra_defs = ["-DWT_PACKED4=1"]
    compile_xstat_core(out_dir, core_src, obj_name, args.mt_sub, m_subs, args.nt, k_groups, 256, extra_defs)
    mlir = emit_xstat_mlir(
        args.M, args.K, args.N, stride, args.n_iters, args.mt_sub, args.nt, 256, obj_name,
        k_chunk=args.k_chunk, k_chunks=args.k_chunks, k_mode=args.k_mode,
        wt_packed4=True, batch_n=args.batch_n,
    )
    mlir_path = out_dir / "design.mlir"
    mlir_path.write_text(mlir)
    meta_k_chunks = 1 if (args.k_chunks > 1 and args.k_mode == 0) else args.k_chunks
    meta = {
        "M": args.M,
        "K": args.K,
        "N_total": args.N,
        "packed_stride": stride,
        "mt_sub": args.mt_sub,
        "m_subs": m_subs,
        "nt": args.nt,
        "n_blk": 8 * args.nt * args.n_iters,
        "n_iters": args.n_iters,
        "k_grp": 256,
        "k_groups": args.K // 256,
        "k_sub_groups": k_groups,
        "k_chunks": meta_k_chunks,
        "k_chunks_internal": args.k_chunks,
        "k_chunk": args.k_chunk,
        "k_mode": args.k_mode,
        "n_rows": 4,
        "n_cols": 8,
    }
    (out_dir / "meta.json").write_text(json.dumps(meta, indent=2) + "\n")
    compile_mlir_to_pdi_insts(mlir_path, out_dir, extra_aiecc_flags=["--reclaim-runtime-bds"])
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
