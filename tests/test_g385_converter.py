"""Pytest suite for tools/converter/convert_to_g385.py and .g385 binary format."""

from __future__ import annotations

import json
from pathlib import Path
import struct
import subprocess
import sys
import zlib

import ml_dtypes
import numpy as np
import pytest
from safetensors import safe_open
from safetensors.numpy import save_file

CONVERTER_DIR = Path(__file__).resolve().parent.parent / "tools" / "converter"
sys.path.insert(0, str(CONVERTER_DIR))

import convert_to_g385 as conv  # noqa: E402


def _make_fq4_tensors(rng: np.random.Generator, n: int, k: int, gs: int, prefix: str) -> dict:
    assert k % gs == 0 and k % 2 == 0
    ng = k // gs
    return {
        f"{prefix}.weight_packed": rng.integers(0, 256, size=(n, k // 2), dtype=np.uint8),
        f"{prefix}.weight_scale": rng.uniform(0.001, 0.05, size=(n, ng)).astype(np.float16),
        f"{prefix}.weight_offset": rng.uniform(-8.0, 8.0, size=(n, ng)).astype(np.float16),
    }


def _make_bf16(rng: np.random.Generator, shape: tuple[int, ...], scale: float = 0.2) -> np.ndarray:
    return (rng.standard_normal(shape).astype(np.float32) * scale).astype(ml_dtypes.bfloat16)


def _read_header_and_table(path: Path):
    raw = path.read_bytes()
    hdr_prefix = struct.unpack_from(conv.HEADER_PREFIX_FMT, raw, 0)
    (magic, version, hdr_size, role, tcount, tbl_off, data_off, total_bytes, hflags, hdr_crc,
     pay_crc, _res) = hdr_prefix
    assert magic == conv.MAGIC
    assert version == conv.VERSION
    assert hdr_size == conv.HEADER_SIZE
    assert tbl_off == conv.HEADER_SIZE
    assert data_off % conv.PAGE_ALIGN == 0
    assert total_bytes == len(raw)

    meta = bytearray(raw[: tbl_off + tcount * conv.DESC_SIZE])
    struct.pack_into("<I", meta, conv.HEADER_CRC32_OFFSET, 0)
    assert (zlib.crc32(meta) & 0xFFFFFFFF) == hdr_crc

    params = struct.unpack_from(conv.MODEL_PARAMS_FMT, raw, 64)
    descs = {}
    for i in range(tcount):
        vals = struct.unpack_from(conv.DESC_FMT, raw, tbl_off + i * conv.DESC_SIZE)
        name = vals[0].split(b"\x00", 1)[0].decode("utf-8")
        descs[name] = {
            "dtype": vals[1],
            "ndims": vals[2],
            "shape": vals[3 : 3 + vals[2]],
            "group_size": vals[7],
            "flags": vals[8],
            "data_offset": vals[9],
            "data_bytes": vals[10],
            "scale_offset": vals[11],
            "scale_bytes": vals[12],
            "offset_offset": vals[13],
            "offset_bytes": vals[14],
            "tensor_crc32": vals[15],
            "packed_row_stride_bytes": vals[16],
        }
    return {
        "role": role,
        "tensor_count": tcount,
        "data_offset": data_off,
        "total_bytes": total_bytes,
        "header_flags": hflags,
        "payload_crc32": pay_crc,
        "params": params,
    }, descs, raw


@pytest.mark.parametrize("gs", [256, 64, 32])
def test_target_llm_synthetic_roundtrip(tmp_path: Path, gs: int):
    rng = np.random.default_rng(42 + gs)
    hidden = 256
    inter = 512
    q_dim = 256
    kv_dim = 128
    vocab = 128
    num_layers = 4

    cfg = {
        "architectures": ["MuseGlimmerForConditionalGeneration"],
        "text_config": {
            "hidden_size": hidden,
            "intermediate_size": inter,
            "num_hidden_layers": num_layers,
            "num_attention_heads": 4,
            "num_key_value_heads": 2,
            "head_dim": 64,
            "vocab_size": vocab,
            "sliding_window": 2048,
            "max_position_embeddings": 1048576,
            "rms_norm_eps": 1e-5,
            "post_norm_eps": 1e-8,
            "qk_scale_factor": 3.87,
            "output_multiplier": 0.19611613513818404,
            "final_logit_softcapping": 20.0,
            "bos_token_id": 200000,
            "eos_token_id": 200001,
            "pad_token_id": 200018,
            "rope_parameters": {"rope_theta": 500000.0},
            "layer_types": [
                "sliding_attention",
                "sliding_attention",
                "sliding_attention",
                "full_attention",
            ],
        },
        "image_token_id": 200092,
        "video_token_id": 200091,
    }
    model_dir = tmp_path / f"target_gs{gs}"
    model_dir.mkdir()
    (model_dir / "config.json").write_text(json.dumps(cfg))

    tensors: dict[str, np.ndarray] = {}
    tensors.update(_make_fq4_tensors(rng, vocab, hidden, gs, "model.language_model.embed_tokens"))
    tensors.update(_make_fq4_tensors(rng, vocab, hidden, gs, "lm_head"))
    tensors["model.language_model.norm.weight"] = _make_bf16(rng, (hidden,))

    for l in range(num_layers):
        p = f"model.language_model.layers.{l}"
        tensors[f"{p}.input_layernorm.weight"] = _make_bf16(rng, (hidden,))
        tensors[f"{p}.post_attention_layernorm.weight"] = _make_bf16(rng, (hidden,))
        tensors[f"{p}.pre_feedforward_layernorm.weight"] = _make_bf16(rng, (hidden,))
        tensors[f"{p}.post_feedforward_layernorm.weight"] = _make_bf16(rng, (hidden,))
        tensors.update(_make_fq4_tensors(rng, q_dim, hidden, gs, f"{p}.self_attn.q_proj"))
        tensors.update(_make_fq4_tensors(rng, kv_dim, hidden, gs, f"{p}.self_attn.k_proj"))
        tensors.update(_make_fq4_tensors(rng, kv_dim, hidden, gs, f"{p}.self_attn.v_proj"))
        tensors.update(_make_fq4_tensors(rng, q_dim, hidden, gs, f"{p}.self_attn.gate_proj"))
        tensors.update(_make_fq4_tensors(rng, hidden, q_dim, gs, f"{p}.self_attn.o_proj"))
        tensors.update(_make_fq4_tensors(rng, inter, hidden, gs, f"{p}.mlp.gate_proj"))
        tensors.update(_make_fq4_tensors(rng, inter, hidden, gs, f"{p}.mlp.up_proj"))
        tensors.update(_make_fq4_tensors(rng, hidden, inter, gs, f"{p}.mlp.down_proj"))

    save_file(tensors, str(model_dir / "model.safetensors"))

    out = tmp_path / f"target_gs{gs}.g385"
    stats = conv.convert_model(model_dir, out, conv.Role.TARGET_LLM, verify=True)
    assert stats["mismatches"] == 0
    assert stats["tensor_count"] == 3 + num_layers * 9

    hdr, descs, raw = _read_header_and_table(out)
    assert hdr["role"] == int(conv.Role.TARGET_LLM)
    # Check output_multiplier preserved in double precision and layer_is_global_mask == 0b1000.
    p = hdr["params"]
    assert p[9] == int(conv.NormMode.RAW_BF16_PLUS_ONE_LAYER_NORMS)
    assert p[12] == pytest.approx(0.19611613513818404, rel=1e-15)
    assert p[16] == pytest.approx(3.87, rel=1e-6)
    assert p[17] == pytest.approx(20.0, rel=1e-6)
    assert p[19] == 0b1000  # layer 3 is full_attention

    # Final norm MUST NOT carry PLUS_ONE flag; all 4 layer norms MUST carry it.
    assert (descs["norm.weight"]["flags"] & conv.TENSOR_FLAG_PLUS_ONE_NORM) == 0
    for l in range(num_layers):
        for nname in (
            "input_layernorm.weight",
            "post_attention_layernorm.weight",
            "pre_feedforward_layernorm.weight",
            "post_feedforward_layernorm.weight",
        ):
            assert (descs[f"layers.{l}.{nname}"]["flags"] & conv.TENSOR_FLAG_PLUS_ONE_NORM) != 0

        # Verify fused qkv_gate_proj slices match original safetensors bit-for-bit.
        d = descs[f"layers.{l}.self_attn.qkv_gate_proj"]
        assert d["shape"] == (q_dim + 2 * kv_dim + q_dim, hidden)
        assert d["group_size"] == gs
        assert d["flags"] == (conv.TENSOR_FLAG_FUSED_QKV_GATE | conv.TENSOR_FLAG_ROTATE_HALF_ORDER)
        assert d["data_offset"] % conv.PAGE_ALIGN == 0
        assert d["scale_offset"] % conv.TENSOR_ALIGN == 0
        assert d["offset_offset"] % conv.TENSOR_ALIGN == 0

        got_wp = np.frombuffer(raw, np.uint8, d["data_bytes"], d["data_offset"]).reshape(
            d["shape"][0], hidden // 2
        )
        got_ws = np.frombuffer(raw, np.float16, d["scale_bytes"] // 2, d["scale_offset"]).reshape(
            d["shape"][0], hidden // gs
        )
        got_wo = np.frombuffer(raw, np.float16, d["offset_bytes"] // 2, d["offset_offset"]).reshape(
            d["shape"][0], hidden // gs
        )
        lp = f"model.language_model.layers.{l}.self_attn"
        exp_wp = np.concatenate([tensors[f"{lp}.{s}.weight_packed"] for s in ("q_proj", "k_proj", "v_proj", "gate_proj")], axis=0)
        exp_ws = np.concatenate([tensors[f"{lp}.{s}.weight_scale"] for s in ("q_proj", "k_proj", "v_proj", "gate_proj")], axis=0)
        exp_wo = np.concatenate([tensors[f"{lp}.{s}.weight_offset"] for s in ("q_proj", "k_proj", "v_proj", "gate_proj")], axis=0)
        assert np.array_equal(got_wp, exp_wp)
        assert np.array_equal(got_ws.view(np.uint16), exp_ws.view(np.uint16))
        assert np.array_equal(got_wo.view(np.uint16), exp_wo.view(np.uint16))

    # End-to-end C++20 loader check on the synthetic TARGET_LLM file for gs=256.
    loader_bin = Path(__file__).resolve().parent.parent / "build" / "src" / "model" / "test_g385_loader"
    if gs == 256 and loader_bin.exists():
        res = subprocess.run([str(loader_bin), "--target", str(out)], capture_output=True, text=True)
        assert res.returncode == 0, res.stdout + res.stderr

        res_mmap = subprocess.run([str(loader_bin), "--mmap", "--target", str(out)], capture_output=True, text=True)
        assert res_mmap.returncode == 0, res_mmap.stdout + res_mmap.stderr

        # No-arg invocation must fail with exit 2 (never silently PASS).
        res_empty = subprocess.run([str(loader_bin)], capture_output=True, text=True)
        assert res_empty.returncode == 2

        # Header CRC-32 corruption detection.
        bad_hdr = tmp_path / "bad_hdr.g385"
        mut = bytearray(raw)
        mut[64] ^= 0x01
        bad_hdr.write_bytes(mut)
        res_bad = subprocess.run([str(loader_bin), "--mmap", "--target", str(bad_hdr)], capture_output=True, text=True)
        assert res_bad.returncode != 0
        assert "header CRC-32 mismatch" in res_bad.stderr

        # Payload CRC-32 corruption detection.
        bad_pay = tmp_path / "bad_pay.g385"
        mut2 = bytearray(raw)
        mut2[hdr["data_offset"]] ^= 0x01
        bad_pay.write_bytes(mut2)
        res_bad2 = subprocess.run([str(loader_bin), "--mmap", "--target", str(bad_pay)], capture_output=True, text=True)
        assert res_bad2.returncode != 0
        assert "payload CRC-32 mismatch" in res_bad2.stderr

        # Independent per-tensor CRC-32 corruption detection (recompute payload_crc32 so only tensor_crc32 fails).
        bad_ten = tmp_path / "bad_ten.g385"
        mut3 = bytearray(raw)
        mut3[hdr["data_offset"]] ^= 0x01
        new_pay_crc = zlib.crc32(mut3[hdr["data_offset"]:]) & 0xFFFFFFFF
        struct.pack_into("<I", mut3, 56, new_pay_crc)
        struct.pack_into("<I", mut3, conv.HEADER_CRC32_OFFSET, 0)
        tbl_end = conv.HEADER_SIZE + hdr["tensor_count"] * conv.DESC_SIZE
        new_hdr_crc = zlib.crc32(mut3[:tbl_end]) & 0xFFFFFFFF
        struct.pack_into("<I", mut3, conv.HEADER_CRC32_OFFSET, new_hdr_crc)
        bad_ten.write_bytes(mut3)
        res_bad3 = subprocess.run([str(loader_bin), "--mmap", "--target", str(bad_ten)], capture_output=True, text=True)
        assert res_bad3.returncode != 0
        assert "tensor CRC-32 mismatch" in res_bad3.stderr

        # Clearing HAS_PAYLOAD_CRC32 must throw when verify_payload_crc=true (never silently skip).
        no_pay_flag = tmp_path / "no_pay_flag.g385"
        mut4 = bytearray(raw)
        struct.pack_into("<I", mut4, 48, 0)  # clear header_flags
        struct.pack_into("<I", mut4, conv.HEADER_CRC32_OFFSET, 0)
        new_hdr_crc4 = zlib.crc32(mut4[:tbl_end]) & 0xFFFFFFFF
        struct.pack_into("<I", mut4, conv.HEADER_CRC32_OFFSET, new_hdr_crc4)
        no_pay_flag.write_bytes(mut4)
        res_bad4 = subprocess.run([str(loader_bin), "--mmap", "--target", str(no_pay_flag)], capture_output=True, text=True)
        assert res_bad4.returncode != 0
        assert "lacks payload CRC-32" in res_bad4.stderr


def test_real_dflash2_g385_bit_exact_if_present():
    g385_path = Path("/home/leo/models/muse-glimmer-1.5/g385/dflash2-muse-glimmer-1.5-30b-int4.g385")
    src_path = Path("/home/leo/models/muse-glimmer-1.5/int4-assistant/model.safetensors")
    if not g385_path.exists() or not src_path.exists():
        pytest.skip("Real DFlash-2 .g385 not present")

    hdr, descs, _ = _read_header_and_table(g385_path)
    assert hdr["role"] == int(conv.Role.DFLASH2_DRAFTER)
    assert hdr["tensor_count"] == 71  # 6 global + 5 * 13 per-layer
    assert hdr["params"][9] == int(conv.NormMode.RAW_BF16_DIRECT)
    assert hdr["params"][10] == 0  # is_causal == false
    # target_layer_ids = [1, 13, 25, 37, 49]
    assert hdr["params"][29] == 5
    assert list(hdr["params"][30:35]) == [1, 13, 25, 37, 49]

    with safe_open(str(src_path), framework="numpy") as f, open(g385_path, "rb") as fp:
        for l in range(5):
            d = descs[f"layers.{l}.self_attn.qkv_proj"]
            assert d["shape"] == (6144, 6656)
            assert d["data_offset"] % conv.PAGE_ALIGN == 0
            assert d["scale_offset"] % conv.TENSOR_ALIGN == 0
            assert d["offset_offset"] % conv.TENSOR_ALIGN == 0
            fp.seek(d["data_offset"])
            got_wp = np.frombuffer(fp.read(d["data_bytes"]), np.uint8).reshape(6144, 3328)
            exp_wp = np.concatenate(
                [f.get_tensor(f"layers.{l}.self_attn.{s}.weight_packed") for s in ("q_proj", "k_proj", "v_proj")],
                axis=0,
            )
            assert np.array_equal(got_wp, exp_wp)
            # No norm in DFlash-2 should have PLUS_ONE flag.
            for nname in ("input_layernorm.weight", "post_attention_layernorm.weight",
                          "self_attn.q_norm.weight", "self_attn.k_norm.weight"):
                assert (descs[f"layers.{l}.{nname}"]["flags"] & conv.TENSOR_FLAG_PLUS_ONE_NORM) == 0

            # Verify pow2-stride +128 B padding on o_proj (K=4096 -> K/2=2048 -> 2176 B).
            od = descs[f"layers.{l}.self_attn.o_proj"]
            assert od["shape"] == (6656, 4096)
            assert od["packed_row_stride_bytes"] == 2176
            assert (od["flags"] & conv.TENSOR_FLAG_ROW_PADDED) != 0
            assert od["data_bytes"] == 6656 * 2176
            fp.seek(od["data_offset"])
            got_o = np.frombuffer(fp.read(od["data_bytes"]), np.uint8).reshape(6656, 2176)
            exp_o = f.get_tensor(f"layers.{l}.self_attn.o_proj.weight_packed")
            assert np.array_equal(got_o[:, :2048], exp_o)
            assert np.all(got_o[:, 2048:] == 0)


def test_pow2_stride_padding_unit(tmp_path: Path):
    """Verify K/2 power-of-2 >= 1024 gets +128 B zero-padded row stride; others stay tight."""
    assert conv.recommended_packed_stride(4096) == 2176  # o_proj: 2048 + 128
    assert conv.recommended_packed_stride(2048) == 1152  # 1024 + 128
    assert conv.recommended_packed_stride(1024) == 512   # < 1024 B: tight
    assert conv.recommended_packed_stride(6656) == 3328  # non-pow2: tight
    assert conv.recommended_packed_stride(19968) == 9984 # non-pow2: tight

    rng = np.random.default_rng(123)
    src = rng.integers(1, 255, size=(16, 1024), dtype=np.uint8)
    padded = conv.pad_packed_rows(src, 1152)
    assert padded.shape == (16, 1152)
    assert np.array_equal(padded[:, :1024], src)
    assert np.all(padded[:, 1024:] == 0)
    del tmp_path


def test_target_llm_row_padded_o_proj_cpp_loader(tmp_path: Path):
    """Exercise C++ loader ROW_PADDED path on synthetic TARGET_LLM with o_proj K=2048 -> 1152 B."""
    rng = np.random.default_rng(777)
    gs = 256
    hidden = 256
    inter = 512
    q_dim = 2048  # K/2 = 1024 B (pow2 >= 1024) -> padded to 1152 B!
    kv_dim = 128
    vocab = 64
    num_layers = 4

    cfg = {
        "architectures": ["MuseGlimmerForConditionalGeneration"],
        "text_config": {
            "hidden_size": hidden,
            "intermediate_size": inter,
            "num_hidden_layers": num_layers,
            "num_attention_heads": 16,
            "num_key_value_heads": 1,
            "head_dim": 128,
            "vocab_size": vocab,
            "sliding_window": 2048,
            "max_position_embeddings": 1048576,
            "rms_norm_eps": 1e-5,
            "post_norm_eps": 1e-8,
            "qk_scale_factor": 3.87,
            "output_multiplier": 0.19611613513818404,
            "final_logit_softcapping": 20.0,
            "bos_token_id": 200000,
            "eos_token_id": 200001,
            "pad_token_id": 200018,
            "rope_parameters": {"rope_theta": 500000.0},
            "layer_types": ["sliding_attention", "sliding_attention", "sliding_attention", "full_attention"],
        },
        "image_token_id": 200092,
        "video_token_id": 200091,
    }
    model_dir = tmp_path / "target_padded"
    model_dir.mkdir()
    (model_dir / "config.json").write_text(json.dumps(cfg))

    tensors: dict[str, np.ndarray] = {}
    tensors.update(_make_fq4_tensors(rng, vocab, hidden, gs, "model.language_model.embed_tokens"))
    tensors.update(_make_fq4_tensors(rng, vocab, hidden, gs, "lm_head"))
    tensors["model.language_model.norm.weight"] = _make_bf16(rng, (hidden,))
    for l in range(num_layers):
        p = f"model.language_model.layers.{l}"
        tensors[f"{p}.input_layernorm.weight"] = _make_bf16(rng, (hidden,))
        tensors[f"{p}.post_attention_layernorm.weight"] = _make_bf16(rng, (hidden,))
        tensors[f"{p}.pre_feedforward_layernorm.weight"] = _make_bf16(rng, (hidden,))
        tensors[f"{p}.post_feedforward_layernorm.weight"] = _make_bf16(rng, (hidden,))
        tensors.update(_make_fq4_tensors(rng, q_dim, hidden, gs, f"{p}.self_attn.q_proj"))
        tensors.update(_make_fq4_tensors(rng, kv_dim, hidden, gs, f"{p}.self_attn.k_proj"))
        tensors.update(_make_fq4_tensors(rng, kv_dim, hidden, gs, f"{p}.self_attn.v_proj"))
        tensors.update(_make_fq4_tensors(rng, q_dim, hidden, gs, f"{p}.self_attn.gate_proj"))
        tensors.update(_make_fq4_tensors(rng, hidden, q_dim, gs, f"{p}.self_attn.o_proj"))
        tensors.update(_make_fq4_tensors(rng, inter, hidden, gs, f"{p}.mlp.gate_proj"))
        tensors.update(_make_fq4_tensors(rng, inter, hidden, gs, f"{p}.mlp.up_proj"))
        tensors.update(_make_fq4_tensors(rng, hidden, inter, gs, f"{p}.mlp.down_proj"))

    save_file(tensors, str(model_dir / "model.safetensors"))
    out = tmp_path / "target_padded.g385"
    stats = conv.convert_model(model_dir, out, conv.Role.TARGET_LLM, verify=True)
    assert stats["mismatches"] == 0

    hdr, descs, _ = _read_header_and_table(out)
    assert hdr["role"] == int(conv.Role.TARGET_LLM)
    for l in range(num_layers):
        od = descs[f"layers.{l}.self_attn.o_proj"]
        assert od["packed_row_stride_bytes"] == 1152
        assert (od["flags"] & conv.TENSOR_FLAG_ROW_PADDED) != 0

    loader_bin = Path(__file__).resolve().parent.parent / "build" / "src" / "model" / "test_g385_loader"
    if loader_bin.exists():
        res = subprocess.run([str(loader_bin), "--mmap", "--target", str(out)], capture_output=True, text=True)
        assert res.returncode == 0, res.stdout + res.stderr


def test_vision_synthetic_roundtrip_and_unconsumed_guard(tmp_path: Path):
    """Verify synthetic INT4_AFFINE_GS32 (weight_min) + INT8_SYM_GS32 vision roundtrip & key guard."""
    rng = np.random.default_rng(99)
    h, inter = 64, 128
    cfg = {
        "out_hidden_size": 128,
        "projector_hidden_size": 96,
        "vision_config": {
            "hidden_size": h,
            "intermediate_size": inter,
            "num_hidden_layers": 1,
            "num_attention_heads": 4,
            "layer_norm_eps": 1e-5,
            "layer_types": ["full_attention"],
            "patch_size": 14,
            "patch_temporal": 2,
            "merge_size": 2,
            "pos_emb_height": 4,
            "pos_emb_width": 4,
            "video_compression_ratio": 4,
            "use_ij_pos_encoding": True,
            "rope_parameters": {"rope_theta": 10000.0},
        },
    }
    model_dir = tmp_path / "vision_syn"
    model_dir.mkdir()
    (model_dir / "config.json").write_text(json.dumps(cfg))

    def mk_affine(n: int, k: int, pfx: str) -> dict:
        return {
            f"{pfx}.weight_packed": rng.integers(0, 256, (n, k // 2), dtype=np.uint8),
            f"{pfx}.weight_scale": rng.uniform(0.01, 0.05, (n, k // 32)).astype(np.float16),
            f"{pfx}.weight_min": rng.uniform(-1.0, 1.0, (n, k // 32)).astype(np.float16),
        }

    def mk_i8(n: int, k: int, pfx: str) -> dict:
        return {
            f"{pfx}.weight": rng.integers(-127, 128, (n, k), dtype=np.int8),
            f"{pfx}.weight_scale": rng.uniform(0.01, 0.05, (n, k // 32)).astype(np.float16),
        }

    t: dict[str, np.ndarray] = {
        "model.vision_tower.ln_pre.weight": _make_bf16(rng, (h,)),
        "model.vision_tower.ln_pre.bias": _make_bf16(rng, (h,)),
        "model.vision_tower.ln_post.weight": _make_bf16(rng, (h,)),
        "model.vision_tower.ln_post.bias": _make_bf16(rng, (h,)),
        "model.vision_tower.patch_embedder.patch_embedding.weight": _make_bf16(rng, (h, 16)),
        "model.vision_tower.patch_embedder.position_embedding_table.weight": _make_bf16(rng, (16, h)),
        "model.vision_adapter.fc1.weight": _make_bf16(rng, (96, 128)),
        "model.vision_adapter.fc2.weight": _make_bf16(rng, (96, 96)),
        "model.vision_projection.weight": _make_bf16(rng, (128, 96)),
        "model.vision_tower.layers.0.norm1.weight": _make_bf16(rng, (h,)),
        "model.vision_tower.layers.0.norm1.bias": _make_bf16(rng, (h,)),
        "model.vision_tower.layers.0.norm2.weight": _make_bf16(rng, (h,)),
        "model.vision_tower.layers.0.norm2.bias": _make_bf16(rng, (h,)),
        "model.vision_tower.layers.0.attn.q_proj.bias": _make_bf16(rng, (h,)),
        "model.vision_tower.layers.0.attn.k_proj.bias": _make_bf16(rng, (h,)),
        "model.vision_tower.layers.0.attn.v_proj.bias": _make_bf16(rng, (h,)),
        "model.vision_tower.layers.0.attn.proj.bias": _make_bf16(rng, (h,)),
        "model.vision_tower.layers.0.mlp.fc1.bias": _make_bf16(rng, (inter,)),
        "model.vision_tower.layers.0.mlp.fc2.bias": _make_bf16(rng, (h,)),
    }
    t.update(mk_affine(h, h, "model.vision_tower.layers.0.attn.q_proj"))
    t.update(mk_affine(h, h, "model.vision_tower.layers.0.attn.k_proj"))
    t.update(mk_i8(h, h, "model.vision_tower.layers.0.attn.v_proj"))
    t.update(mk_affine(h, h, "model.vision_tower.layers.0.attn.proj"))
    t.update(mk_affine(inter, h, "model.vision_tower.layers.0.mlp.fc1"))
    t.update(mk_i8(h, inter, "model.vision_tower.layers.0.mlp.fc2"))

    save_file(t, str(model_dir / "model.safetensors"))
    out = tmp_path / "vision_syn.g385"
    stats = conv.convert_model(model_dir, out, conv.Role.VISION_ENCODER, verify=True)
    assert stats["mismatches"] == 0
    assert stats["tensor_count"] == 25  # 9 global + 16 layer-0

    # Extra unconsumed key must raise ValueError.
    t["model.vision_tower.unexpected_extra"] = _make_bf16(rng, (h,))
    save_file(t, str(model_dir / "model.safetensors"))
    with pytest.raises(ValueError, match="Unconsumed safetensors keys"):
        conv.convert_model(model_dir, tmp_path / "vision_bad.g385", conv.Role.VISION_ENCODER)


def test_real_vision_g385_metadata_if_present():
    g385_path = Path("/home/leo/models/muse-glimmer-1.5/g385/vision-muse-glimmer-1.5-30b-int4.g385")
    if not g385_path.exists():
        pytest.skip("Real Vision .g385 not present")

    hdr, descs, _ = _read_header_and_table(g385_path)
    assert hdr["role"] == int(conv.Role.VISION_ENCODER)
    assert hdr["tensor_count"] == 809  # 9 global + 50 * 16 per-layer
    assert descs["vision_tower.layers.0.attn.q_proj"]["dtype"] == int(conv.DType.INT4_AFFINE_GS32)
    assert descs["vision_tower.layers.0.attn.v_proj"]["dtype"] == int(conv.DType.INT8_SYM_GS32)
    assert descs["vision_tower.layers.0.mlp.fc1"]["dtype"] == int(conv.DType.INT4_AFFINE_GS32)
    assert descs["vision_tower.layers.0.mlp.fc2"]["dtype"] == int(conv.DType.INT8_SYM_GS32)
    for name, d in descs.items():
        assert d["data_offset"] % conv.PAGE_ALIGN == 0, name
        if d["scale_bytes"] > 0:
            assert d["scale_offset"] % conv.TENSOR_ALIGN == 0, name
        if d["offset_bytes"] > 0:
            assert d["offset_offset"] % conv.TENSOR_ALIGN == 0, name
