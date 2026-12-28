#!/usr/bin/env python3
"""Compile a 4x8 (32-core) tiled INT8xINT8->INT32 GEMM for npu2 (aie2p) to main.pdi + insts.bin.

Layout contract (exact match for aie::mmul<8, 8, 8> row-major micro-tiles):
  - A is stored as blocks of shape [M/m, K/k, m/8, k/8, 8, 8] (int8)
  - B is stored as blocks of shape [N/n, K/k, k/8, n/8, 8, 8] (int8)
    Wait: for simple contiguous linear DMA per column N-tile across K, B is
    laid out per (n_blk, k_blk): [n_blk, k_blk, k/8, n/8, 8, 8].
  - C is stored as blocks of shape [M/m, N/n, m/8, n/8, 8, 8] (int32)
    Wait: we store per-column C or standard block-major [M/m, N/n, m/8, n/8, 8, 8].

2D Broadcast Topology (all 32 CoreTiles active simultaneously):
  - 4 rows (r = 0..3 -> physical rows 2..5) x 8 cols (c = 0..7)
  - A: 4 streams (one per row r), injected at ShimTiles (r, 0), broadcast horizontally
       to all 8 CoreTiles (c=0..7, row=r+2). (8x A reuse!)
  - B: 8 streams (one per col c), injected at ShimTiles (c, 0), broadcast vertically
       to all 4 CoreTiles (col=c, r=0..3). (4x B reuse!)
  - C: 32 cores write back via MemTile(c, 1) -> ShimTile(c, 0) (4 S2MM -> 1 S2MM per col).
       Actually each core can join into a single MemTile(c, 1) output fifo using
       ObjectFifo.join() or 4 separate C drains? Wait: Shim(c,0) has 2 S2MM channels,
       and using MemTile join lets all 4 rows drain through 1 Shim S2MM channel!
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import aie.iron as iron
from aie.helpers.taplib import TensorAccessPattern
from aie.iron import ObjectFifo, Program, Runtime, TaskGroup, Worker
from aie.iron.controlflow import range_
from aie.iron.device import NPU2, Tile
from aie.iron.kernels.linalg import mm

from npu_build import compile_kernels, compile_mlir_to_pdi_insts


def build_gemm_i8(
    out_dir: Path,
    M: int,
    K: int,
    N: int,
    tile_m: int = 64,
    tile_k: int = 64,
    tile_n: int = 64,
    n_rows: int = 4,
    n_cols: int = 8,
    c_depth: int = 2,
) -> tuple[Path, Path]:
    assert M % (n_rows * tile_m) == 0, f"M={M} not divisible by n_rows*tile_m={n_rows*tile_m}"
    assert N % (n_cols * tile_n) == 0, f"N={N} not divisible by n_cols*tile_n={n_cols*tile_n}"
    assert K % tile_k == 0, f"K={K} not divisible by tile_k={tile_k}"
    assert n_cols == 8 and n_rows == 4, "Currently targets full 4x8 NPU2 array"

    # Outer tiles per core along M and N, and reduction steps along K
    m_tiles_per_row = M // (n_rows * tile_m)
    n_tiles_per_col = N // (n_cols * tile_n)
    k_tiles = K // tile_k
    total_mn_iters = m_tiles_per_row * n_tiles_per_col

    a_tile_elems = tile_m * tile_k
    b_tile_elems = tile_k * tile_n
    c_tile_elems = tile_m * tile_n

    # Tensor flat sizes (matching exact pre-tiled layout)
    a_total = M * K
    b_total = K * N
    c_total = M * N

    dev = NPU2()

    with iron.set_current_device(dev):
        a_tensor_ty = np.ndarray[(a_total,), np.dtype[np.int8]]
        b_tensor_ty = np.ndarray[(b_total,), np.dtype[np.int8]]
        c_tensor_ty = np.ndarray[(c_total,), np.dtype[np.int32]]

        a_tile_ty = np.ndarray[(a_tile_elems,), np.dtype[np.int8]]
        b_tile_ty = np.ndarray[(b_tile_elems,), np.dtype[np.int8]]
        c_tile_ty = np.ndarray[(c_tile_elems,), np.dtype[np.int32]]

        mm_fn = mm(
            dim_m=tile_m,
            dim_k=tile_k,
            dim_n=tile_n,
            input_dtype=np.int8,
            output_dtype=np.int32,
            vectorized=True,
        )
        zero_fn = mm_fn.zero
        print(f"[gemm] mm_fn mac_dims={mm_fn.mac_dims}, tile=({tile_m},{tile_k},{tile_n}), "
              f"grid=({n_rows}x{n_cols}), MKN=({M},{K},{N}), k_tiles={k_tiles}, mn_iters={total_mn_iters}")

        # Each core loops over (m_blk, n_blk) output tiles assigned to it:
        #   zero(C)
        #   for kt in range(k_tiles):
        #       mm(A, B, C)
        def core_body(of_a, of_b, of_c, matmul, zero):
            for _ in range_(total_mn_iters):
                elem_c = of_c.acquire(1)
                zero(elem_c)
                for _ in range_(k_tiles):
                    elem_a = of_a.acquire(1)
                    elem_b = of_b.acquire(1)
                    matmul(elem_a, elem_b, elem_c)
                    of_a.release(1)
                    of_b.release(1)
                of_c.release(1)

        # Build ObjectFifos:
        # A[r]: Shim(r, 0) -> (broadcast) -> Core(c, r+2) for c in 0..7
        #   Actually route A via cols 0..3 -> row r. Using Shim(r, 0) -> Core(c, r+2) directly
        #   creates an 8-way multicast ObjectFifo!
        a_shim_fifos = []
        a_core_cons = [[None] * n_cols for _ in range(n_rows)]
        for r in range(n_rows):
            of_a = ObjectFifo(a_tile_ty, name=f"inA_r{r}", depth=2)
            a_shim_fifos.append(of_a)
            for c in range(n_cols):
                a_core_cons[r][c] = of_a.cons()

        # B[c]: Shim(c, 0) -> (broadcast) -> Core(c, r+2) for r in 0..3
        b_shim_fifos = []
        b_core_cons = [[None] * n_cols for _ in range(n_rows)]
        for c in range(n_cols):
            of_b = ObjectFifo(b_tile_ty, name=f"inB_c{c}", depth=2)
            b_shim_fifos.append(of_b)
            for r in range(n_rows):
                b_core_cons[r][c] = of_b.cons()

        # C[r, c]: each core writes directly to a per-core ObjectFifo joined in MemTile(c, 1)
        # Wait: ObjectFifo join into MemTile with depth=2 for a 4-row stacked tile or
        # simply 4 per-core C fifos forwarded through MemTile? Better: use ObjectFifo join!
        # Let's check: aie.objectfifo.join gathers 4 tiles (4 * c_tile_elems) into 1 MemTile buffer
        # and drains via 1 ShimTile S2MM channel per column!
        c_row_elems = n_rows * c_tile_elems
        c_join_fifos = []
        c_core_prods = [[None] * n_cols for _ in range(n_rows)]
        for c in range(n_cols):
            # MemTile joins 4 row-tiles of [tile_m * tile_n] into [4 * tile_m * tile_n]
            c_col_ty = np.ndarray[(c_row_elems,), np.dtype[np.int32]]
            of_c_mt = ObjectFifo(c_col_ty, name=f"outC_c{c}", depth=2)
            offsets = [r * c_tile_elems for r in range(n_rows)]
            in_links = of_c_mt.prod(tile=Tile(c, 1)).join(
                offsets,
                obj_types=[c_tile_ty] * n_rows,
                names=[f"outC_r{r}_c{c}" for r in range(n_rows)],
                depths=[c_depth] * n_rows,
            )
            for r in range(n_rows):
                c_core_prods[r][c] = in_links[r].prod()
            c_join_fifos.append(of_c_mt)

        workers = []
        for r in range(n_rows):
            for c in range(n_cols):
                workers.append(
                    Worker(
                        core_body,
                        [a_core_cons[r][c], b_core_cons[r][c], c_core_prods[r][c], mm_fn, zero_fn],
                        tile=Tile(c, r + 2),
                        name=f"w_r{r}_c{c}",
                    )
                )

        # Bind shim endpoints:
        # Spread A shim inputs across cols 0, 1, 2, 3 (one per row).
        a_shim_handles = [a_shim_fifos[r].prod(tile=Tile(r, 0)) for r in range(n_rows)]
        b_shim_handles = [b_shim_fifos[c].prod(tile=Tile(c, 0)) for c in range(n_cols)]
        c_shim_handles = [c_join_fifos[c].cons(tile=Tile(c, 0)) for c in range(n_cols)]

        # Layout for simple, exact 1D/2D DMA streaming:
        #   A[r] stores row-group r's tiles: [m_tiles_per_row, k_tiles, tile_m*tile_k]
        #     For each (m_it, n_it), stream k_tiles contiguous tiles of A for row (r, m_it).
        #   B[c] stores col-group c's tiles: [n_tiles_per_col, k_tiles, tile_k*tile_n]
        #     For each (m_it, n_it), stream k_tiles contiguous tiles of B for col (c, n_it).
        #   C[c] stores [m_tiles_per_row, n_tiles_per_col, n_rows, tile_m*tile_n]
        #     (joined output of all 4 rows in column c in exact order!).
        # This keeps every single ShimDMA transfer 100% linear (max burst efficiency, zero BD limits)!
        a_row_grp_stride = m_tiles_per_row * k_tiles * a_tile_elems
        a_m_stride = k_tiles * a_tile_elems
        b_col_grp_stride = n_tiles_per_col * k_tiles * b_tile_elems
        b_n_stride = k_tiles * b_tile_elems
        c_col_grp_stride = total_mn_iters * c_row_elems

        def seq(A, B, C, *handles):
            hA = handles[:n_rows]
            hB = handles[n_rows : n_rows + n_cols]
            hC = handles[n_rows + n_cols :]

            # Pure 1D linear DMA transfers avoid AIE2P's 1023-word (4092 B) non-linear
            # wrap limit and achieve maximum burst efficiency.
            # C drains continuously across all (m_it, n_it) tiles for each column.
            tg_c = TaskGroup()
            for c in range(n_cols):
                tap_c = TensorAccessPattern(
                    tensor_dims=(c_total,),
                    offset=c * c_col_grp_stride,
                    sizes=(1, 1, 1, c_col_grp_stride),
                    strides=(0, 0, 0, 1),
                )
                hC[c].drain(C, tap=tap_c, wait=True, group=tg_c)

            # Emit A (repeated n_tiles_per_col times) and B (once per m_it strip)
            # in matching order. Both fill the same Shim->Core pipelines so A and B
            # for each m_it are issued together before waiting (deadlock-free).
            # Pure 1D linear DMA BDs avoid AIE2P's 4092 B non-linear wrap limit.
            for m_it in range(m_tiles_per_row):
                tg_step = TaskGroup()
                for n_it in range(n_tiles_per_col):
                    for r in range(n_rows):
                        tap_a = TensorAccessPattern(
                            tensor_dims=(a_total,),
                            offset=r * a_row_grp_stride + m_it * a_m_stride,
                            sizes=(1, 1, 1, a_m_stride),
                            strides=(0, 0, 0, 1),
                        )
                        hA[r].fill(A, tap=tap_a, wait=(n_it == n_tiles_per_col - 1), group=tg_step)
                for c in range(n_cols):
                    tap_b = TensorAccessPattern(
                        tensor_dims=(b_total,),
                        offset=c * b_col_grp_stride,
                        sizes=(1, 1, 1, b_col_grp_stride),
                        strides=(0, 0, 0, 1),
                    )
                    hB[c].fill(B, tap=tap_b, wait=True, group=tg_step)
                tg_step.finish()

            tg_c.finish()

        rt = Runtime(
            seq,
            fn_args=[
                a_tensor_ty,
                b_tensor_ty,
                c_tensor_ty,
                *a_shim_handles,
                *b_shim_handles,
                *c_shim_handles,
            ],
        )
        prog = Program(dev, rt, workers=workers)
        mod = prog.resolve_program()

    out_dir.mkdir(parents=True, exist_ok=True)
    mlir_path = out_dir / "design.mlir"
    mlir_path.write_text(str(mod))

    meta = {
        "M": M,
        "K": K,
        "N": N,
        "tile_m": tile_m,
        "tile_k": tile_k,
        "tile_n": tile_n,
        "mmul_r": 8,
        "mmul_s": 8,
        "mmul_t": 8,
        "n_rows": n_rows,
        "n_cols": n_cols,
        "m_tiles_per_row": m_tiles_per_row,
        "n_tiles_per_col": n_tiles_per_col,
        "k_tiles": k_tiles,
        "c_depth": c_depth,
    }
    (out_dir / "meta.json").write_text(json.dumps(meta, indent=2) + "\n")

    compile_kernels([mm_fn, zero_fn], out_dir, "aie2p")
    return compile_mlir_to_pdi_insts(mlir_path, out_dir)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--name", required=True)
    ap.add_argument("--M", type=int, default=512)
    ap.add_argument("--K", type=int, default=512)
    ap.add_argument("--N", type=int, default=1024)
    ap.add_argument("--tile-m", type=int, default=64)
    ap.add_argument("--tile-k", type=int, default=64)
    ap.add_argument("--tile-n", type=int, default=64)
    ap.add_argument("--c-depth", type=int, default=2)
    ap.add_argument("--out-root", type=Path, default=Path("/home/leo/projects/glimmer-385/build/npu_kernels"))
    args = ap.parse_args()

    build_gemm_i8(
        out_dir=args.out_root / args.name,
        M=args.M,
        K=args.K,
        N=args.N,
        tile_m=args.tile_m,
        tile_k=args.tile_k,
        tile_n=args.tile_n,
        c_depth=args.c_depth,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
