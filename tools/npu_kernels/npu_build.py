"""Shared build utilities for compiling IRON / mlir-aie 1.5.0 npu2 (aie2p) kernels to PDI + insts."""

from __future__ import annotations

import os
import shutil
import subprocess
import sys
from pathlib import Path

from aie.utils.compile.utils import compile_external_kernel


def find_peano_dir() -> Path:
    sp = (
        Path(sys.prefix)
        / "lib"
        / f"python{sys.version_info.major}.{sys.version_info.minor}"
        / "site-packages"
    )
    peano = sp / "llvm-aie"
    if not peano.is_dir():
        raise FileNotFoundError(f"Peano (llvm-aie) not found at {peano}")
    return peano


def find_mlir_aie_bin() -> Path:
    import aie

    return Path(aie.__file__).resolve().parent.parent.parent / "bin"


def compile_kernels(funcs: list, out_dir: Path, target_arch: str = "aie2p") -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    for fn in funcs:
        compiled = compile_external_kernel(fn, str(out_dir), target_arch)
        print(f"[peano] {fn.object_file_name} ({'built' if compiled else 'cached'})")


def compile_mlir_to_pdi_insts(
    mlir_path: Path,
    out_dir: Path,
    extra_aiecc_flags: list[str] | None = None,
) -> tuple[Path, Path]:
    out_dir.mkdir(parents=True, exist_ok=True)
    peano_dir = find_peano_dir()
    aiecc = find_mlir_aie_bin() / "aiecc"
    tmpdir = out_dir / "prj"
    tmpdir.mkdir(parents=True, exist_ok=True)

    cmd = [
        str(aiecc),
        "--get-pdi",
        "--get-npu-insts",
        "--pdi-name=main.pdi",
        "--npu-insts-name=insts.bin",
        f"--peano={peano_dir}",
        f"--tmpdir={tmpdir}",
        "-o",
        str(out_dir),
    ]
    if extra_aiecc_flags:
        cmd.extend(extra_aiecc_flags)
    cmd.append(str(mlir_path))

    print(f"[aiecc] {' '.join(cmd)}")
    subprocess.run(cmd, cwd=out_dir, env=os.environ.copy(), check=True)

    pdi = out_dir / "main.pdi"
    insts = out_dir / "insts.bin"
    if not pdi.is_file():
        matches = list(out_dir.rglob("*.pdi"))
        if not matches:
            raise FileNotFoundError(f"No .pdi emitted under {out_dir}")
        shutil.copy2(matches[0], pdi)
    if not insts.is_file():
        matches = list(out_dir.rglob("insts*.bin"))
        if not matches:
            raise FileNotFoundError(f"No insts.bin emitted under {out_dir}")
        shutil.copy2(matches[0], insts)
    print(f"[ok] {pdi} ({pdi.stat().st_size} B), {insts} ({insts.stat().st_size} B)")
    return pdi, insts
