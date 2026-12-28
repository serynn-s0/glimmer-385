#!/usr/bin/env python3
"""Compile the register-resident 32-core (4x8) INT8->INT32 silicon peak GEMM for npu2."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import aie.iron as iron
from aie.helpers.taplib import TensorAccessPattern
from aie.iron import ExternalFunction, ObjectFifo, Program, Runtime, TaskGroup, Worker
from aie.iron.device import NPU2, Tile

from npu_build import compile_kernels, compile_mlir_to_pdi_insts


def build_gemm_regpeak(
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

    src = Path(__file__).resolve().parent / "gemm_i8_stationary.cc"
    dev = NPU2()
    with iron.set_current_device(dev):
        a_tensor_ty = np.ndarray[(a_tile,), np.dtype[np.int8]]
        b_tensor_ty = np.ndarray[(b_tile,), np.dtype[np.int8]]
        c_tensor_ty = np.ndarray[(c_total,), np.dtype[np.int32]]

        a_tile_ty = np.ndarray[(a_tile,), np.dtype[np.int8]]
        b_tile_ty = np.ndarray[(b_tile,), np.dtype[np.int8]]
        c_tile_ty = np.ndarray[(c_tile,), np.dtype[np.int32]]

        mm_fn = ExternalFunction(
            name="matmul_i8_i32_stationary",
            source_file=str(src),
            arg_types=[a_tile_ty, b_tile_ty, c_tile_ty],
            compile_flags=[
                f"-DTILE_M={tile_m}",
                f"-DTILE_K={tile_k}",
                f"-DTILE_N={tile_n}",
                f"-DREPEAT_K={repeat_k}",
            ],
        )

        def core_body(of_a, of_b, of_c, matmul):
            elem_a = of_a.acquire(1)
            elem_b = of_b.acquire(1)
            elem_c = of_c.acquire(1)
            matmul(elem_a, elem_b, elem_c)
            of_a.release(1)
            of_b.release(1)
            of_c.release(1)

        a_fifos, b_fifos, c_join_fifos, workers = [], [], [], []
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
                        [of_a.cons(), of_b.cons(), in_links[r].prod(), mm_fn],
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

    compile_kernels([mm_fn], out_dir, "aie2p")
    return compile_mlir_to_pdi_insts(mlir_path, out_dir)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--name", default="gemm_i8_regpeak_r1024")
    ap.add_argument("--tile-m", type=int, default=64)
    ap.add_argument("--tile-k", type=int, default=64)
    ap.add_argument("--tile-n", type=int, default=64)
    ap.add_argument("--repeat-k", type=int, default=1024)
    ap.add_argument("--out-root", type=Path, default=Path("/home/leo/projects/glimmer-385/build/npu_kernels"))
    args = ap.parse_args()
    build_gemm_regpeak(args.out_root / args.name, args.tile_m, args.tile_k, args.tile_n, args.repeat_k)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
