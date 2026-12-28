#!/usr/bin/env python3
"""Compile a 16-channel (8 cols x 2 MM2S/S2MM per ShimTile) passthrough DMA benchmark for npu2."""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import aie.iron as iron
from aie.helpers.taplib import TensorAccessPattern
from aie.iron import ObjectFifo, Program, Runtime, TaskGroup, Worker
from aie.iron.controlflow import range_
from aie.iron.device import NPU2, Tile
from aie.iron.kernels.eltwise import passthrough

from npu_build import compile_kernels, compile_mlir_to_pdi_insts


def build_passthrough_16ch(
    out_dir: Path,
    total_bytes: int,
    tile_bytes: int = 8192,
) -> tuple[Path, Path]:
    n_cols = 8
    ch_per_col = 2
    n_ch = n_cols * ch_per_col  # 16 independent Shim->Core->Shim streams
    assert total_bytes % (n_ch * tile_bytes) == 0
    assert tile_bytes % 4 == 0

    total_elems = total_bytes // 4
    tile_elems = tile_bytes // 4
    ch_elems = total_elems // n_ch
    iters = ch_elems // tile_elems

    dev = NPU2()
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
            for r in range(ch_per_col):
                idx = c * ch_per_col + r
                of_in = ObjectFifo(tile_ty, name=f"in_c{c}_r{r}", depth=2)
                of_out = ObjectFifo(tile_ty, name=f"out_c{c}_r{r}", depth=2)
                workers.append(
                    Worker(
                        core_body,
                        [of_in.cons(), of_out.prod(), pt_fn],
                        tile=Tile(c, 2 + r),
                        name=f"w_c{c}_r{r}",
                    )
                )
                in_fifos.append(of_in)
                out_fifos.append(of_out)

        in_handles = [
            in_fifos[c * ch_per_col + r].prod(tile=Tile(c, 0))
            for c in range(n_cols)
            for r in range(ch_per_col)
        ]
        out_handles = [
            out_fifos[c * ch_per_col + r].cons(tile=Tile(c, 0))
            for c in range(n_cols)
            for r in range(ch_per_col)
        ]

        def seq(A, C, *handles):
            tg = TaskGroup()
            for i in range(n_ch):
                tap = TensorAccessPattern(
                    tensor_dims=(total_elems,),
                    offset=i * ch_elems,
                    sizes=(1, 1, 1, ch_elems),
                    strides=(0, 0, 0, 1),
                )
                handles[i].fill(A, tap=tap, group=tg)
                handles[n_ch + i].drain(C, tap=tap, wait=True, group=tg)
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
    ap.add_argument("--name", default="passthrough_16ch_128m")
    ap.add_argument("--total-bytes", type=int, default=128 * 1024 * 1024)
    ap.add_argument("--tile-bytes", type=int, default=8192)
    ap.add_argument("--out-root", type=Path, default=Path("/home/leo/projects/glimmer-385/build/npu_kernels"))
    args = ap.parse_args()
    build_passthrough_16ch(args.out_root / args.name, args.total_bytes, args.tile_bytes)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
