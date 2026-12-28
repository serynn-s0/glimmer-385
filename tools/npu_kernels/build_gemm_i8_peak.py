#!/usr/bin/env python3
"""Compile a 32-core (4x8) SRAM-stationary INT8xINT8->INT32 GEMM peak compute benchmark for npu2.

Each of the 32 cores loads ONE (tile_m x tile_k) A tile and ONE (tile_k x tile_n) B tile
into local SRAM, zeroes C, runs matmul_vectorized_8x8x8_i8_i32 `repeat_k` times with ZERO
DMA traffic during the compute loop, then drains the exact accumulated C tile back to DDR.
This isolates the true silicon compute roofline of all 32 AIE2P cores on real hardware.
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


def build_gemm_peak(
    out_dir: Path,
    tile_m: int = 64,
    tile_k: int = 64,
    tile_n: int = 64,
    repeat_k: int = 1024,
) -> tuple[Path, Path]:
    n_rows, n_cols = 4, 8
    a_tile = tile_m * tile_k
    b_tile = tile_k * tile_n
    c_tile = tile_m * tile_n
    c_total = n_rows * n_cols * c_tile

    dev = NPU2()
    with iron.set_current_device(dev):
        a_tensor_ty = np.ndarray[(a_tile,), np.dtype[np.int8]]
        b_tensor_ty = np.ndarray[(b_tile,), np.dtype[np.int8]]
        c_tensor_ty = np.ndarray[(c_total,), np.dtype[np.int32]]

        a_tile_ty = np.ndarray[(a_tile,), np.dtype[np.int8]]
        b_tile_ty = np.ndarray[(b_tile,), np.dtype[np.int8]]
        c_tile_ty = np.ndarray[(c_tile,), np.dtype[np.int32]]

        mm_fn = mm(
            dim_m=tile_m,
            dim_k=tile_k,
            dim_n=tile_n,
            input_dtype=np.int8,
            output_dtype=np.int32,
            vectorized=True,
        )
        zero_fn = mm_fn.zero

        def core_body(of_a, of_b, of_c, matmul, zero):
            elem_a = of_a.acquire(1)
            elem_b = of_b.acquire(1)
            elem_c = of_c.acquire(1)
            zero(elem_c)
            for _ in range_(repeat_k):
                matmul(elem_a, elem_b, elem_c)
            of_a.release(1)
            of_b.release(1)
            of_c.release(1)

        # Broadcast single A tile to all 32 cores (Wait: simpler = 1 A/B fifo per column to avoid
        # 32-way switch congestion; only 4 KB transferred once per dispatch!).
        a_fifos = []
        b_fifos = []
        c_join_fifos = []
        workers = []
        for c in range(n_cols):
            of_a = ObjectFifo(a_tile_ty, name=f"inA_c{c}", depth=1)
            of_b = ObjectFifo(b_tile_ty, name=f"inB_c{c}", depth=1)
            a_fifos.append(of_a)
            b_fifos.append(of_b)

            c_col_ty = np.ndarray[(n_rows * c_tile,), np.dtype[np.int32]]
            of_c_mt = ObjectFifo(c_col_ty, name=f"outC_c{c}", depth=1)
            offsets = [r * c_tile for r in range(n_rows)]
            in_links = of_c_mt.prod(tile=Tile(c, 1)).join(
                offsets,
                obj_types=[c_tile_ty] * n_rows,
                names=[f"outC_r{r}_c{c}" for r in range(n_rows)],
                depths=[1] * n_rows,
            )
            c_join_fifos.append(of_c_mt)
            for r in range(n_rows):
                workers.append(
                    Worker(
                        core_body,
                        [of_a.cons(), of_b.cons(), in_links[r].prod(), mm_fn, zero_fn],
                        tile=Tile(c, r + 2),
                        name=f"w_r{r}_c{c}",
                    )
                )

        h_a = [a_fifos[c].prod(tile=Tile(c, 0)) for c in range(n_cols)]
        h_b = [b_fifos[c].prod(tile=Tile(c, 0)) for c in range(n_cols)]
        h_c = [c_join_fifos[c].cons(tile=Tile(c, 0)) for c in range(n_cols)]

        def seq(A, B, C, *handles):
            ha = handles[:n_cols]
            hb = handles[n_cols : 2 * n_cols]
            hc = handles[2 * n_cols :]
            tg = TaskGroup()
            tap_a = TensorAccessPattern((a_tile,), 0, (1, 1, 1, a_tile), (0, 0, 0, 1))
            tap_b = TensorAccessPattern((b_tile,), 0, (1, 1, 1, b_tile), (0, 0, 0, 1))
            for c in range(n_cols):
                ha[c].fill(A, tap=tap_a, group=tg)
                hb[c].fill(B, tap=tap_b, group=tg)
                tap_c = TensorAccessPattern(
                    (c_total,), c * n_rows * c_tile, (1, 1, 1, n_rows * c_tile), (0, 0, 0, 1)
                )
                hc[c].drain(C, tap=tap_c, wait=True, group=tg)
            tg.finish()

        rt = Runtime(seq, fn_args=[a_tensor_ty, b_tensor_ty, c_tensor_ty, *h_a, *h_b, *h_c])
        prog = Program(dev, rt, workers=workers)
        mod = prog.resolve_program()

    out_dir.mkdir(parents=True, exist_ok=True)
    mlir_path = out_dir / "design.mlir"
    mlir_path.write_text(str(mod))

    meta = {
        "tile_m": tile_m,
        "tile_k": tile_k,
        "tile_n": tile_n,
        "repeat_k": repeat_k,
        "n_rows": n_rows,
        "n_cols": n_cols,
        "mmul_r": 8,
        "mmul_s": 8,
        "mmul_t": 8,
    }
    (out_dir / "meta.json").write_text(json.dumps(meta, indent=2) + "\n")

    compile_kernels([mm_fn, zero_fn], out_dir, "aie2p")
    return compile_mlir_to_pdi_insts(mlir_path, out_dir)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--name", default="gemm_i8_peak_r1024")
    ap.add_argument("--tile-m", type=int, default=64)
    ap.add_argument("--tile-k", type=int, default=64)
    ap.add_argument("--tile-n", type=int, default=64)
    ap.add_argument("--repeat-k", type=int, default=1024)
    ap.add_argument("--out-root", type=Path, default=Path("/home/leo/projects/glimmer-385/build/npu_kernels"))
    args = ap.parse_args()
    build_gemm_peak(args.out_root / args.name, args.tile_m, args.tile_k, args.tile_n, args.repeat_k)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
