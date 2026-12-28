#!/usr/bin/env python3
"""Compile npu2 (aie2p) passthrough / streaming DMA kernels to main.pdi + insts.bin."""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import aie.iron as iron
from aie.helpers.taplib import TensorAccessPattern
from aie.iron import ObjectFifo, Program, Runtime, TaskGroup, Worker
from aie.iron.controlflow import range_
from aie.iron.device import NPU2, NPU2Col1, NPU2Col4, Tile
from aie.iron.kernels.eltwise import passthrough

from npu_build import compile_kernels, compile_mlir_to_pdi_insts


def build_passthrough(
    out_dir: Path,
    total_bytes: int,
    tile_bytes: int,
    n_cols: int,
) -> tuple[Path, Path]:
    if total_bytes % (n_cols * tile_bytes) != 0:
        raise ValueError(
            f"total_bytes={total_bytes} must be divisible by n_cols*tile_bytes={n_cols * tile_bytes}"
        )
    if tile_bytes % 4 != 0:
        raise ValueError("tile_bytes must be a multiple of 4")

    total_elems = total_bytes // 4
    tile_elems = tile_bytes // 4
    col_elems = total_elems // n_cols
    iters = col_elems // tile_elems

    dev = {1: NPU2Col1(), 4: NPU2Col4(), 8: NPU2()}[n_cols]

    with iron.set_current_device(dev):
        tensor_ty = np.ndarray[(total_elems,), np.dtype[np.int32]]
        tile_ty = np.ndarray[(tile_elems,), np.dtype[np.int32]]
        pt_fn = passthrough(tile_size=tile_elems, dtype=np.int32)

        def core_body(of_in, of_out, fn):
            for _ in range_(iters):
                elem_in = of_in.acquire(1)
                elem_out = of_out.acquire(1)
                fn(elem_in, elem_out, tile_elems)
                of_in.release(1)
                of_out.release(1)

        in_fifos = []
        out_fifos = []
        workers = []
        for c in range(n_cols):
            of_in = ObjectFifo(tile_ty, name=f"in_c{c}", depth=2)
            of_out = ObjectFifo(tile_ty, name=f"out_c{c}", depth=2)
            workers.append(
                Worker(core_body, [of_in.cons(), of_out.prod(), pt_fn], tile=Tile(c, 2), name=f"w_c{c}")
            )
            in_fifos.append(of_in)
            out_fifos.append(of_out)

        in_handles = [f.prod(tile=Tile(c, 0)) for c, f in enumerate(in_fifos)]
        out_handles = [f.cons(tile=Tile(c, 0)) for c, f in enumerate(out_fifos)]

        def seq(A, C, *handles):
            tg = TaskGroup()
            for c in range(n_cols):
                tap = TensorAccessPattern(
                    tensor_dims=(total_elems,),
                    offset=c * col_elems,
                    sizes=(1, 1, 1, col_elems),
                    strides=(0, 0, 0, 1),
                )
                handles[c].fill(A, tap=tap, group=tg)
                handles[n_cols + c].drain(C, tap=tap, wait=True, group=tg)
            tg.finish()

        rt = Runtime(seq, fn_args=[tensor_ty, tensor_ty, *in_handles, *out_handles])
        prog = Program(dev, rt, workers=workers)
        mod = prog.resolve_program()

    out_dir.mkdir(parents=True, exist_ok=True)
    mlir_path = out_dir / "design.mlir"
    mlir_path.write_text(str(mod))
    compile_kernels([pt_fn], out_dir, "aie2p")
    return compile_mlir_to_pdi_insts(mlir_path, out_dir)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--name", required=True)
    ap.add_argument("--total-bytes", type=int, required=True)
    ap.add_argument("--tile-bytes", type=int, default=4096)
    ap.add_argument("--cols", type=int, choices=[1, 4, 8], default=1)
    ap.add_argument("--out-root", type=Path, default=Path("/home/leo/projects/glimmer-385/build/npu_kernels"))
    args = ap.parse_args()

    build_passthrough(
        out_dir=args.out_root / args.name,
        total_bytes=args.total_bytes,
        tile_bytes=args.tile_bytes,
        n_cols=args.cols,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
