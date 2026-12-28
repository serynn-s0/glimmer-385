#!/usr/bin/env python3
"""Bit-exact Meta Muse Glimmer 1.5 (30B) + DFlash-2 + Vision -> .g385 converter.

Zero re-quantization: copies packed uint4 codes, fp16 scales, fp16 fractional offsets/mins,
int8 weights, and bf16 tensors bit-for-bit from safetensors into the hardware-native .g385
container (4096 B aligned primary payloads, 64 B aligned scale/offset payloads).

Fused vertical stacking (exact same input activation + eliminates tiny KV launches):
  - Target LLM:  layers.{l}.self_attn.qkv_gate_proj = concat([q, k, v, gate], axis=0)
  - DFlash-2:    layers.{l}.self_attn.qkv_proj      = concat([q, k, v], axis=0)

Norm convention (verified against third_party/llama.cpp/conversion/muse_glimmer.py):
  - TARGET_LLM:     all 4 layer norms store raw BF16 w and carry G385_TENSOR_FLAG_PLUS_ONE_NORM
                    so runtime applies exact bf16(w + 1); model.language_model.norm stores raw w
                    with NO +1 flag.
  - DFLASH2_DRAFTER: all norms (hidden_norm, input_layernorm, post_attention_layernorm, q_norm,
                     k_norm, norm) are raw BF16 applied directly (no +1).
  - VISION_ENCODER:  all LayerNorms are raw BF16 applied directly (no +1).
"""

from __future__ import annotations

import argparse
from dataclasses import dataclass
import enum
import json
from pathlib import Path
import struct
import time
import zlib

import ml_dtypes  # noqa: F401 - registers bfloat16 dtype with numpy
import numpy as np
from safetensors import safe_open

MAGIC = b"G385\x00\x01\x00\x00"
VERSION = 1
HEADER_SIZE = 512
DESC_SIZE = 256
PAGE_ALIGN = 4096
TENSOR_ALIGN = 64
POW2_STRIDE_PAD_BYTES = 128
MAX_NAME_LEN = 128
HEADER_CRC32_OFFSET = 52

HEADER_FLAG_HAS_PAYLOAD_CRC32 = 1 << 0

TENSOR_FLAG_NONE = 0
TENSOR_FLAG_PLUS_ONE_NORM = 1 << 0
TENSOR_FLAG_FUSED_QKV_GATE = 1 << 1
TENSOR_FLAG_FUSED_QKV = 1 << 2
TENSOR_FLAG_ROTATE_HALF_ORDER = 1 << 3
TENSOR_FLAG_ROW_PADDED = 1 << 5


class Role(enum.IntEnum):
    TARGET_LLM = 1
    DFLASH2_DRAFTER = 2
    VISION_ENCODER = 3


class DType(enum.IntEnum):
    FQ4_GS256 = 1
    FQ4_GS64 = 2
    FQ4_GS32 = 3
    INT4_AFFINE_GS32 = 4
    INT8_SYM_GS32 = 5
    BF16 = 6
    FP16 = 7
    FP32 = 8
    UINT8 = 9
    INT8 = 10


class NormMode(enum.IntEnum):
    RAW_BF16_DIRECT = 0
    RAW_BF16_PLUS_ONE_LAYER_NORMS = 1
    PREFOLDED_BF16_PLUS_ONE = 2


# Exact struct layout matching include/glimmer385/g385_format.hpp (verified by assert below).
MODEL_PARAMS_FMT = (
    "<"
    "12I"      # arch dims + norm_weight_mode + is_causal + reserved_arch
    "d6f"      # output_multiplier + 5 floats + reserved_num
    "4Q"       # layer_is_global_mask[4]
    "6I"       # bos, eos[2], pad, image, video
    "I8I6I"    # dflash_num_target_layers, ids[8], block_size, mask, conv_k, conv_g, rank, top_k
    "9I2f52I"  # vision params + reserved_tail[52]
)
HEADER_PREFIX_FMT = "<8sIIIIQQQIIII"
DESC_FMT = "<128sII4QIIQQQQQQII6I"

assert struct.calcsize(MODEL_PARAMS_FMT) == 448, struct.calcsize(MODEL_PARAMS_FMT)
assert struct.calcsize(HEADER_PREFIX_FMT) == 64, struct.calcsize(HEADER_PREFIX_FMT)
assert struct.calcsize(HEADER_PREFIX_FMT) + struct.calcsize(MODEL_PARAMS_FMT) == HEADER_SIZE
assert struct.calcsize(DESC_FMT) == DESC_SIZE


def align_up(value: int, align: int) -> int:
    return (value + align - 1) & ~(align - 1)


def is_pow2(value: int) -> bool:
    return value != 0 and (value & (value - 1)) == 0


def recommended_packed_stride(k: int) -> int:
    """Pad power-of-2 W_packed row strides >= 1024 B by +128 B for gfx1151 MALL/LPDDR5X."""
    active = k // 2
    if active >= 1024 and is_pow2(active):
        return active + POW2_STRIDE_PAD_BYTES
    return active


def pad_packed_rows(wp: np.ndarray, stride_bytes: int) -> np.ndarray:
    """Zero-pad each row of uint8[N, active_bytes] to stride_bytes when stride_bytes > active."""
    wp = np.ascontiguousarray(wp)
    n, active = wp.shape
    if stride_bytes == active:
        return wp
    assert stride_bytes > active
    out = np.zeros((n, stride_bytes), dtype=np.uint8)
    out[:, :active] = wp
    return out


def fq4_dtype_for_gs(gs: int) -> DType:
    if gs == 256:
        return DType.FQ4_GS256
    if gs == 64:
        return DType.FQ4_GS64
    if gs == 32:
        return DType.FQ4_GS32
    raise ValueError(f"Unsupported FQ4 group_size={gs}; expected one of (32, 64, 256)")


def np_raw_view(arr: np.ndarray) -> memoryview:
    """Return zero-copy contiguous little-endian byte memoryview without altering bit patterns."""
    # View as uint8 first because ml_dtypes.bfloat16 ('E') is unsupported by Python's buffer protocol.
    return memoryview(np.ascontiguousarray(arr).view(np.uint8).ravel())


VERIFY_ROW_CHUNK = 4096


@dataclass
class PendingTensor:
    name: str
    dtype: DType
    shape: tuple[int, ...]
    group_size: int
    flags: int
    data_bytes: int
    scale_bytes: int = 0
    offset_bytes: int = 0
    # Layout populated after planning
    data_offset: int = 0
    scale_offset: int = 0
    offset_offset: int = 0
    tensor_crc32: int = 0
    packed_row_stride_bytes: int = 0


def pack_model_params(role: Role, cfg: dict, gs_override: int | None = None) -> bytes:
    del gs_override  # Stored per tensor descriptor.
    layer_is_global = [0, 0, 0, 0]
    eos = [0, 0]
    dflash_ids = [0] * 8

    # Defaults matching struct defaults in g385_format.hpp
    hidden_size = 0
    intermediate_size = 0
    num_layers = 0
    num_q_heads = 0
    num_kv_heads = 0
    head_dim = 0
    vocab_size = 0
    sliding_window = 0
    max_pos = 0
    norm_mode = NormMode.RAW_BF16_DIRECT
    is_causal = 1
    output_multiplier = 1.0
    rope_theta = 0.0
    rms_norm_eps = 1e-5
    post_norm_eps = 1e-8
    qk_scale_factor = 1.0
    softcap = 0.0
    bos_id = 0
    pad_id = 0
    image_id = int(cfg.get("image_token_id", 0))
    video_id = int(cfg.get("video_token_id", 0))
    dflash_num_t = 0
    dflash_block_size = 0
    dflash_mask_id = 0
    conv_k = 0
    conv_g = 0
    sel_rank = 0
    sel_top_k = 0

    vis_patch_size = 0
    vis_patch_temp = 0
    vis_merge = 0
    vis_pos_h = 0
    vis_pos_w = 0
    vis_out_h = 0
    vis_proj_h = 0
    vis_vid_comp = 0
    vis_ij = 0
    vis_rope = 0.0
    vis_eps = 1e-5

    if role == Role.TARGET_LLM:
        tc = cfg.get("text_config", cfg)
        hidden_size = int(tc["hidden_size"])
        intermediate_size = int(tc["intermediate_size"])
        num_layers = int(tc["num_hidden_layers"])
        num_q_heads = int(tc["num_attention_heads"])
        num_kv_heads = int(tc["num_key_value_heads"])
        head_dim = int(tc["head_dim"])
        vocab_size = int(tc["vocab_size"])
        sliding_window = int(tc.get("sliding_window", 0))
        max_pos = int(tc.get("max_position_embeddings", 0))
        norm_mode = NormMode.RAW_BF16_PLUS_ONE_LAYER_NORMS
        is_causal = 1
        output_multiplier = float(tc.get("output_multiplier", 1.0))
        rope_theta = float(tc.get("rope_parameters", {}).get("rope_theta", tc.get("rope_theta", 500000.0)))
        rms_norm_eps = float(tc.get("rms_norm_eps", 1e-5))
        post_norm_eps = float(tc.get("post_norm_eps", 1e-8))
        qk_scale_factor = float(tc.get("qk_scale_factor", 1.0))
        softcap = float(tc.get("final_logit_softcapping", 0.0))
        bos_id = int(tc.get("bos_token_id", 0))
        pad_id = int(tc.get("pad_token_id", 0))
        raw_eos = tc.get("eos_token_id", 0)
        if isinstance(raw_eos, list):
            for idx, val in enumerate(raw_eos[:2]):
                eos[idx] = int(val)
        else:
            eos[0] = int(raw_eos)
        for l_idx, lt in enumerate(tc.get("layer_types", [])):
            if lt == "full_attention":
                layer_is_global[l_idx // 64] |= 1 << (l_idx % 64)
    elif role == Role.DFLASH2_DRAFTER:
        dc = cfg["dflash_config"]
        hidden_size = int(cfg["hidden_size"])
        intermediate_size = int(cfg["intermediate_size"])
        num_layers = int(cfg["num_hidden_layers"])
        num_q_heads = int(cfg["num_attention_heads"])
        num_kv_heads = int(cfg["num_key_value_heads"])
        head_dim = int(cfg["head_dim"])
        vocab_size = int(cfg["vocab_size"])
        sliding_window = int(cfg.get("sliding_window", 0))
        max_pos = int(cfg.get("max_position_embeddings", 0))
        norm_mode = NormMode.RAW_BF16_DIRECT
        is_causal = 1 if cfg.get("is_causal", False) else 0
        output_multiplier = 1.0
        rope_theta = float(cfg.get("rope_parameters", {}).get("rope_theta", 500000.0))
        rms_norm_eps = float(cfg.get("rms_norm_eps", 1e-5))
        post_norm_eps = rms_norm_eps
        qk_scale_factor = 1.0
        softcap = 0.0
        bos_id = int(cfg.get("bos_token_id", 0))
        pad_id = int(cfg.get("pad_token_id", 0))
        raw_eos = cfg.get("eos_token_id", 0)
        if isinstance(raw_eos, list):
            for idx, val in enumerate(raw_eos[:2]):
                eos[idx] = int(val)
        else:
            eos[0] = int(raw_eos)
        tids = [int(x) for x in dc["target_layer_ids"]]
        if len(tids) > 8:
            raise ValueError(f"Too many dflash target_layer_ids ({len(tids)} > 8)")
        dflash_num_t = len(tids)
        for idx, tid in enumerate(tids):
            dflash_ids[idx] = tid
        dflash_block_size = int(dc["block_size"])
        dflash_mask_id = int(dc["mask_token_id"])
        conv_k = int(dc["conv_kernel_size"])
        conv_g = int(dc["conv_group_size"])
        sel_rank = int(dc["selector_rank"])
        sel_top_k = int(dc["selector_top_k"])
    elif role == Role.VISION_ENCODER:
        vc = cfg["vision_config"]
        hidden_size = int(vc["hidden_size"])
        intermediate_size = int(vc["intermediate_size"])
        num_layers = int(vc["num_hidden_layers"])
        num_q_heads = int(vc["num_attention_heads"])
        num_kv_heads = num_q_heads
        head_dim = hidden_size // num_q_heads
        max_pos = int(vc.get("max_position_embeddings", 0))
        norm_mode = NormMode.RAW_BF16_DIRECT
        is_causal = 0
        rope_theta = float(vc.get("rope_parameters", {}).get("rope_theta", 10000.0))
        rms_norm_eps = float(vc.get("layer_norm_eps", 1e-5))
        post_norm_eps = rms_norm_eps
        for l_idx, lt in enumerate(vc.get("layer_types", [])):
            if lt == "full_attention":
                layer_is_global[l_idx // 64] |= 1 << (l_idx % 64)
        vis_patch_size = int(vc["patch_size"])
        vis_patch_temp = int(vc["patch_temporal"])
        vis_merge = int(vc["merge_size"])
        vis_pos_h = int(vc["pos_emb_height"])
        vis_pos_w = int(vc["pos_emb_width"])
        vis_out_h = int(cfg.get("out_hidden_size", 0))
        vis_proj_h = int(cfg.get("projector_hidden_size", 0))
        vis_vid_comp = int(vc.get("video_compression_ratio", 1))
        vis_ij = 1 if vc.get("use_ij_pos_encoding", False) else 0
        vis_rope = rope_theta
        vis_eps = rms_norm_eps
    else:
        raise ValueError(f"Unsupported role: {role}")

    return struct.pack(
        MODEL_PARAMS_FMT,
        hidden_size,
        intermediate_size,
        num_layers,
        num_q_heads,
        num_kv_heads,
        head_dim,
        vocab_size,
        sliding_window,
        max_pos,
        int(norm_mode),
        is_causal,
        0,  # reserved_arch
        output_multiplier,
        rope_theta,
        rms_norm_eps,
        post_norm_eps,
        qk_scale_factor,
        softcap,
        0.0,  # reserved_num
        *layer_is_global,
        bos_id,
        eos[0],
        eos[1],
        pad_id,
        image_id,
        video_id,
        dflash_num_t,
        *dflash_ids,
        dflash_block_size,
        dflash_mask_id,
        conv_k,
        conv_g,
        sel_rank,
        sel_top_k,
        vis_patch_size,
        vis_patch_temp,
        vis_merge,
        vis_pos_h,
        vis_pos_w,
        vis_out_h,
        vis_proj_h,
        vis_vid_comp,
        vis_ij,
        vis_rope,
        vis_eps,
        *([0] * 52),
    )


class ShardReader:
    """Lazy multi-shard safetensors reader keeping open file handles."""

    def __init__(self, model_dir: Path, shard_files: list[str] | None = None):
        self.model_dir = model_dir
        self.weight_map: dict[str, str] = {}
        self._handles: dict[str, object] = {}

        idx_path = model_dir / "model.safetensors.index.json"
        if idx_path.exists():
            idx = json.loads(idx_path.read_text(encoding="utf-8"))
            allowed = set(shard_files) if shard_files is not None else None
            for k, shard in idx["weight_map"].items():
                if allowed is None or shard in allowed:
                    self.weight_map[k] = shard
        else:
            single = model_dir / "model.safetensors"
            if not single.exists():
                raise FileNotFoundError(f"No model.safetensors or index in {model_dir}")
            with safe_open(str(single), framework="numpy") as f:
                for k in f.keys():
                    self.weight_map[k] = "model.safetensors"

    def _get_handle(self, shard_name: str):
        h = self._handles.get(shard_name)
        if h is None:
            shard_path = self.model_dir / shard_name
            if not shard_path.exists():
                raise FileNotFoundError(f"Missing safetensors shard: {shard_path}")
            h = safe_open(str(shard_path), framework="numpy")
            self._handles[shard_name] = h
        return h

    def keys(self) -> set[str]:
        return set(self.weight_map.keys())

    def get_tensor(self, name: str) -> np.ndarray:
        shard = self.weight_map[name]
        return self._get_handle(shard).get_tensor(name)

    def get_shape_dtype(self, name: str) -> tuple[tuple[int, ...], str]:
        shard = self.weight_map[name]
        sl = self._get_handle(shard).get_slice(name)
        return tuple(sl.get_shape()), sl.get_dtype()

    def close(self) -> None:
        self._handles.clear()


def infer_fq4_group_size(reader: ShardReader, prefix: str) -> int:
    wp_shape, wp_dt = reader.get_shape_dtype(f"{prefix}.weight_packed")
    ws_shape, ws_dt = reader.get_shape_dtype(f"{prefix}.weight_scale")
    wo_shape, wo_dt = reader.get_shape_dtype(f"{prefix}.weight_offset")
    if wp_dt != "U8" or ws_dt != "F16" or wo_dt != "F16":
        raise ValueError(f"Unexpected dtypes for FQ4 '{prefix}': {wp_dt}, {ws_dt}, {wo_dt}")
    if ws_shape != wo_shape or len(wp_shape) != 2 or len(ws_shape) != 2:
        raise ValueError(f"Shape mismatch for FQ4 '{prefix}': {wp_shape}, {ws_shape}, {wo_shape}")
    if wp_shape[0] != ws_shape[0]:
        raise ValueError(f"Row count mismatch for FQ4 '{prefix}': {wp_shape[0]} vs {ws_shape[0]}")
    k = wp_shape[1] * 2
    ng = ws_shape[1]
    if k % ng != 0:
        raise ValueError(f"K={k} not divisible by num_groups={ng} for '{prefix}'")
    gs = k // ng
    fq4_dtype_for_gs(gs)
    return gs


def dequant_fq4_bf16(wp: np.ndarray, ws: np.ndarray, wo: np.ndarray, gs: int) -> np.ndarray:
    """Exact Meta fractional_q4 dequantization matching packed_quant_config.json."""
    n, half_k = wp.shape
    k = half_k * 2
    q_even = (wp & 0x0F).astype(np.float32)
    q_odd = (wp >> 4).astype(np.float32)
    q = np.stack([q_even, q_odd], axis=-1).reshape(n, k // gs, gs)
    s = ws.astype(np.float32)[..., None]
    o = wo.astype(np.float32)[..., None]
    return ((q + o) * s).reshape(n, k).astype(ml_dtypes.bfloat16)


def dequant_int4_affine_bf16(wp: np.ndarray, ws: np.ndarray, wm: np.ndarray, gs: int) -> np.ndarray:
    """Exact Meta vision int4_affine dequantization (q * scale + min)."""
    n, half_k = wp.shape
    k = half_k * 2
    q_even = (wp & 0x0F).astype(np.float32)
    q_odd = (wp >> 4).astype(np.float32)
    q = np.stack([q_even, q_odd], axis=-1).reshape(n, k // gs, gs)
    s = ws.astype(np.float32)[..., None]
    m = wm.astype(np.float32)[..., None]
    return (q * s + m).reshape(n, k).astype(ml_dtypes.bfloat16)


def dequant_int8_sym_bf16(w: np.ndarray, ws: np.ndarray, gs: int) -> np.ndarray:
    n, k = w.shape
    s = ws.astype(np.float32)[..., None]
    return (w.astype(np.float32).reshape(n, k // gs, gs) * s).reshape(n, k).astype(ml_dtypes.bfloat16)


def build_target_specs(reader: ShardReader, cfg: dict) -> tuple[list[tuple[PendingTensor, callable]], set[str]]:
    tc = cfg.get("text_config", cfg)
    num_layers = int(tc["num_hidden_layers"])
    items: list[tuple[PendingTensor, callable]] = []
    consumed: set[str] = set()

    def add_fq4(canonical: str, src_prefix: str, flags: int = 0) -> None:
        consumed.update((
            f"{src_prefix}.weight_packed",
            f"{src_prefix}.weight_scale",
            f"{src_prefix}.weight_offset",
        ))
        gs = infer_fq4_group_size(reader, src_prefix)
        wp_shape, _ = reader.get_shape_dtype(f"{src_prefix}.weight_packed")
        ws_shape, _ = reader.get_shape_dtype(f"{src_prefix}.weight_scale")
        n, k = wp_shape[0], wp_shape[1] * 2
        if k % 32 != 0:
            raise ValueError(f"K={k} for '{canonical}' not multiple of 32 (gpu_kernels.hpp req)")
        stride = recommended_packed_stride(k)
        eff_flags = flags | (TENSOR_FLAG_ROW_PADDED if stride > wp_shape[1] else 0)
        pt = PendingTensor(
            name=canonical,
            dtype=fq4_dtype_for_gs(gs),
            shape=(n, k),
            group_size=gs,
            flags=eff_flags,
            data_bytes=n * stride,
            scale_bytes=n * ws_shape[1] * 2,
            offset_bytes=n * ws_shape[1] * 2,
            packed_row_stride_bytes=stride,
        )

        def load(pfx=src_prefix, st=stride):
            return (
                pad_packed_rows(reader.get_tensor(f"{pfx}.weight_packed"), st),
                np.ascontiguousarray(reader.get_tensor(f"{pfx}.weight_scale")),
                np.ascontiguousarray(reader.get_tensor(f"{pfx}.weight_offset")),
            )

        items.append((pt, load))

    def add_fused_fq4(canonical: str, src_prefixes: list[str], flags: int) -> None:
        for p in src_prefixes:
            consumed.update((f"{p}.weight_packed", f"{p}.weight_scale", f"{p}.weight_offset"))
        gss = [infer_fq4_group_size(reader, p) for p in src_prefixes]
        if len(set(gss)) != 1:
            raise ValueError(f"Mismatched group sizes in fused tensor '{canonical}': {gss}")
        gs = gss[0]
        total_n = 0
        k_val = None
        for p in src_prefixes:
            wp_shape, _ = reader.get_shape_dtype(f"{p}.weight_packed")
            total_n += wp_shape[0]
            if k_val is None:
                k_val = wp_shape[1] * 2
            elif k_val != wp_shape[1] * 2:
                raise ValueError(f"K mismatch in fused tensor '{canonical}': {k_val} vs {wp_shape[1] * 2}")
        assert k_val is not None
        if k_val % 32 != 0:
            raise ValueError(f"K={k_val} for '{canonical}' not multiple of 32")
        ng = k_val // gs
        stride = recommended_packed_stride(k_val)
        eff_flags = flags | (TENSOR_FLAG_ROW_PADDED if stride > (k_val // 2) else 0)
        pt = PendingTensor(
            name=canonical,
            dtype=fq4_dtype_for_gs(gs),
            shape=(total_n, k_val),
            group_size=gs,
            flags=eff_flags,
            data_bytes=total_n * stride,
            scale_bytes=total_n * ng * 2,
            offset_bytes=total_n * ng * 2,
            packed_row_stride_bytes=stride,
        )

        def load(pfxs=list(src_prefixes), st=stride):
            wp = np.concatenate([reader.get_tensor(f"{p}.weight_packed") for p in pfxs], axis=0)
            ws = np.concatenate([reader.get_tensor(f"{p}.weight_scale") for p in pfxs], axis=0)
            wo = np.concatenate([reader.get_tensor(f"{p}.weight_offset") for p in pfxs], axis=0)
            return pad_packed_rows(wp, st), np.ascontiguousarray(ws), np.ascontiguousarray(wo)

        items.append((pt, load))

    def add_bf16(canonical: str, src_name: str, flags: int = 0) -> None:
        consumed.add(src_name)
        shape, dt = reader.get_shape_dtype(src_name)
        if dt != "BF16":
            raise ValueError(f"Expected BF16 for '{src_name}', got {dt}")
        numel = 1
        for d in shape:
            numel *= d
        pt = PendingTensor(
            name=canonical,
            dtype=DType.BF16,
            shape=shape,
            group_size=0,
            flags=flags,
            data_bytes=numel * 2,
        )

        def load(name=src_name):
            return (np.ascontiguousarray(reader.get_tensor(name)), None, None)

        items.append((pt, load))

    add_fq4("embed_tokens", "model.language_model.embed_tokens")
    add_fq4("lm_head", "lm_head")
    # Final norm has NO +1 shift per third_party/llama.cpp/conversion/muse_glimmer.py!
    add_bf16("norm.weight", "model.language_model.norm.weight", TENSOR_FLAG_NONE)

    for l in range(num_layers):
        pfx = f"model.language_model.layers.{l}"
        # All 4 sandwich RMSNorms use bf16(w + 1) at runtime.
        add_bf16(f"layers.{l}.input_layernorm.weight", f"{pfx}.input_layernorm.weight",
                 TENSOR_FLAG_PLUS_ONE_NORM)
        add_bf16(f"layers.{l}.post_attention_layernorm.weight",
                 f"{pfx}.post_attention_layernorm.weight", TENSOR_FLAG_PLUS_ONE_NORM)
        add_bf16(f"layers.{l}.pre_feedforward_layernorm.weight",
                 f"{pfx}.pre_feedforward_layernorm.weight", TENSOR_FLAG_PLUS_ONE_NORM)
        add_bf16(f"layers.{l}.post_feedforward_layernorm.weight",
                 f"{pfx}.post_feedforward_layernorm.weight", TENSOR_FLAG_PLUS_ONE_NORM)
        # Fused [q, k, v, gate] stacked vertically along axis 0 (all share input_layernorm x_q!).
        add_fused_fq4(
            f"layers.{l}.self_attn.qkv_gate_proj",
            [
                f"{pfx}.self_attn.q_proj",
                f"{pfx}.self_attn.k_proj",
                f"{pfx}.self_attn.v_proj",
                f"{pfx}.self_attn.gate_proj",
            ],
            TENSOR_FLAG_FUSED_QKV_GATE | TENSOR_FLAG_ROTATE_HALF_ORDER,
        )
        add_fq4(f"layers.{l}.self_attn.o_proj", f"{pfx}.self_attn.o_proj")
        add_fq4(f"layers.{l}.mlp.gate_proj", f"{pfx}.mlp.gate_proj")
        add_fq4(f"layers.{l}.mlp.up_proj", f"{pfx}.mlp.up_proj")
        add_fq4(f"layers.{l}.mlp.down_proj", f"{pfx}.mlp.down_proj")

    return items, consumed


def build_dflash2_specs(reader: ShardReader, cfg: dict) -> tuple[list[tuple[PendingTensor, callable]], set[str]]:
    num_layers = int(cfg["num_hidden_layers"])
    items: list[tuple[PendingTensor, callable]] = []
    consumed: set[str] = set()

    def add_fq4(canonical: str, src_prefix: str, flags: int = 0) -> None:
        consumed.update((
            f"{src_prefix}.weight_packed",
            f"{src_prefix}.weight_scale",
            f"{src_prefix}.weight_offset",
        ))
        gs = infer_fq4_group_size(reader, src_prefix)
        wp_shape, _ = reader.get_shape_dtype(f"{src_prefix}.weight_packed")
        ws_shape, _ = reader.get_shape_dtype(f"{src_prefix}.weight_scale")
        n, k = wp_shape[0], wp_shape[1] * 2
        if k % 32 != 0:
            raise ValueError(f"K={k} for '{canonical}' not multiple of 32")
        stride = recommended_packed_stride(k)
        eff_flags = flags | (TENSOR_FLAG_ROW_PADDED if stride > wp_shape[1] else 0)
        pt = PendingTensor(
            name=canonical,
            dtype=fq4_dtype_for_gs(gs),
            shape=(n, k),
            group_size=gs,
            flags=eff_flags,
            data_bytes=n * stride,
            scale_bytes=n * ws_shape[1] * 2,
            offset_bytes=n * ws_shape[1] * 2,
            packed_row_stride_bytes=stride,
        )

        def load(pfx=src_prefix, st=stride):
            return (
                pad_packed_rows(reader.get_tensor(f"{pfx}.weight_packed"), st),
                np.ascontiguousarray(reader.get_tensor(f"{pfx}.weight_scale")),
                np.ascontiguousarray(reader.get_tensor(f"{pfx}.weight_offset")),
            )

        items.append((pt, load))

    def add_fused_fq4(canonical: str, src_prefixes: list[str], flags: int) -> None:
        for p in src_prefixes:
            consumed.update((f"{p}.weight_packed", f"{p}.weight_scale", f"{p}.weight_offset"))
        gss = [infer_fq4_group_size(reader, p) for p in src_prefixes]
        if len(set(gss)) != 1:
            raise ValueError(f"Mismatched group sizes in fused tensor '{canonical}': {gss}")
        gs = gss[0]
        total_n = 0
        k_val = None
        for p in src_prefixes:
            wp_shape, _ = reader.get_shape_dtype(f"{p}.weight_packed")
            total_n += wp_shape[0]
            if k_val is None:
                k_val = wp_shape[1] * 2
            elif k_val != wp_shape[1] * 2:
                raise ValueError(f"K mismatch in fused tensor '{canonical}'")
        assert k_val is not None
        ng = k_val // gs
        stride = recommended_packed_stride(k_val)
        eff_flags = flags | (TENSOR_FLAG_ROW_PADDED if stride > (k_val // 2) else 0)
        pt = PendingTensor(
            name=canonical,
            dtype=fq4_dtype_for_gs(gs),
            shape=(total_n, k_val),
            group_size=gs,
            flags=eff_flags,
            data_bytes=total_n * stride,
            scale_bytes=total_n * ng * 2,
            offset_bytes=total_n * ng * 2,
            packed_row_stride_bytes=stride,
        )

        def load(pfxs=list(src_prefixes), st=stride):
            wp = np.concatenate([reader.get_tensor(f"{p}.weight_packed") for p in pfxs], axis=0)
            ws = np.concatenate([reader.get_tensor(f"{p}.weight_scale") for p in pfxs], axis=0)
            wo = np.concatenate([reader.get_tensor(f"{p}.weight_offset") for p in pfxs], axis=0)
            return pad_packed_rows(wp, st), np.ascontiguousarray(ws), np.ascontiguousarray(wo)

        items.append((pt, load))

    def add_bf16(canonical: str, src_name: str, flags: int = 0) -> None:
        consumed.add(src_name)
        shape, dt = reader.get_shape_dtype(src_name)
        if dt != "BF16":
            raise ValueError(f"Expected BF16 for '{src_name}', got {dt}")
        numel = 1
        for d in shape:
            numel *= d
        pt = PendingTensor(
            name=canonical,
            dtype=DType.BF16,
            shape=shape,
            group_size=0,
            flags=flags,
            data_bytes=numel * 2,
        )

        def load(name=src_name):
            return (np.ascontiguousarray(reader.get_tensor(name)), None, None)

        items.append((pt, load))

    add_fq4("fc", "fc")
    add_bf16("hidden_norm.weight", "hidden_norm.weight")
    add_bf16("norm.weight", "norm.weight")
    add_bf16("candidate_selector.hidden_projection.weight",
             "candidate_selector.hidden_projection.weight")
    add_bf16("candidate_selector.predecessor_codebook",
             "candidate_selector.predecessor_codebook")
    add_bf16("candidate_selector.successor_codebook",
             "candidate_selector.successor_codebook")

    for l in range(num_layers):
        pfx = f"layers.{l}"
        add_bf16(f"{pfx}.input_layernorm.weight", f"{pfx}.input_layernorm.weight")
        add_bf16(f"{pfx}.post_attention_layernorm.weight", f"{pfx}.post_attention_layernorm.weight")
        add_bf16(f"{pfx}.self_attn.q_norm.weight", f"{pfx}.self_attn.q_norm.weight")
        add_bf16(f"{pfx}.self_attn.k_norm.weight", f"{pfx}.self_attn.k_norm.weight")
        add_bf16(f"{pfx}.attention_conv.base_kernel", f"{pfx}.attention_conv.base_kernel")
        add_bf16(f"{pfx}.attention_conv.kernel_projection.weight",
                 f"{pfx}.attention_conv.kernel_projection.weight")
        add_bf16(f"{pfx}.mlp_conv.base_kernel", f"{pfx}.mlp_conv.base_kernel")
        add_bf16(f"{pfx}.mlp_conv.kernel_projection.weight",
                 f"{pfx}.mlp_conv.kernel_projection.weight")
        add_fused_fq4(
            f"{pfx}.self_attn.qkv_proj",
            [
                f"{pfx}.self_attn.q_proj",
                f"{pfx}.self_attn.k_proj",
                f"{pfx}.self_attn.v_proj",
            ],
            TENSOR_FLAG_FUSED_QKV | TENSOR_FLAG_ROTATE_HALF_ORDER,
        )
        add_fq4(f"{pfx}.self_attn.o_proj", f"{pfx}.self_attn.o_proj")
        add_fq4(f"{pfx}.mlp.gate_proj", f"{pfx}.mlp.gate_proj")
        add_fq4(f"{pfx}.mlp.up_proj", f"{pfx}.mlp.up_proj")
        add_fq4(f"{pfx}.mlp.down_proj", f"{pfx}.mlp.down_proj")

    return items, consumed


def build_vision_specs(reader: ShardReader, cfg: dict) -> tuple[list[tuple[PendingTensor, callable]], set[str]]:
    num_layers = int(cfg["vision_config"]["num_hidden_layers"])
    items: list[tuple[PendingTensor, callable]] = []
    consumed: set[str] = set()

    def add_bf16(canonical: str, src_name: str) -> None:
        consumed.add(src_name)
        shape, dt = reader.get_shape_dtype(src_name)
        if dt != "BF16":
            raise ValueError(f"Expected BF16 for '{src_name}', got {dt}")
        numel = 1
        for d in shape:
            numel *= d
        pt = PendingTensor(
            name=canonical,
            dtype=DType.BF16,
            shape=shape,
            group_size=0,
            flags=TENSOR_FLAG_NONE,
            data_bytes=numel * 2,
        )

        def load(name=src_name):
            return (np.ascontiguousarray(reader.get_tensor(name)), None, None)

        items.append((pt, load))

    def add_int4_affine(canonical: str, src_prefix: str, flags: int = 0) -> None:
        consumed.update((
            f"{src_prefix}.weight_packed",
            f"{src_prefix}.weight_scale",
            f"{src_prefix}.weight_min",
        ))
        wp_shape, wp_dt = reader.get_shape_dtype(f"{src_prefix}.weight_packed")
        ws_shape, ws_dt = reader.get_shape_dtype(f"{src_prefix}.weight_scale")
        wm_shape, wm_dt = reader.get_shape_dtype(f"{src_prefix}.weight_min")
        if (wp_dt != "U8" or ws_dt != "F16" or wm_dt != "F16" or
                len(wp_shape) != 2 or len(ws_shape) != 2 or ws_shape != wm_shape or
                wp_shape[0] != ws_shape[0]):
            raise ValueError(f"Invalid int4_affine metadata for '{src_prefix}': {wp_shape}, {ws_shape}, {wm_shape}")
        n, k = wp_shape[0], wp_shape[1] * 2
        if k != ws_shape[1] * 32:
            raise ValueError(f"Expected exact gs=32 for '{src_prefix}': K={k}, groups={ws_shape[1]}")
        stride = recommended_packed_stride(k)
        eff_flags = flags | (TENSOR_FLAG_ROW_PADDED if stride > wp_shape[1] else 0)
        pt = PendingTensor(
            name=canonical,
            dtype=DType.INT4_AFFINE_GS32,
            shape=(n, k),
            group_size=32,
            flags=eff_flags,
            data_bytes=n * stride,
            scale_bytes=n * ws_shape[1] * 2,
            offset_bytes=n * wm_shape[1] * 2,
            packed_row_stride_bytes=stride,
        )

        def load(pfx=src_prefix, st=stride):
            return (
                pad_packed_rows(reader.get_tensor(f"{pfx}.weight_packed"), st),
                np.ascontiguousarray(reader.get_tensor(f"{pfx}.weight_scale")),
                np.ascontiguousarray(reader.get_tensor(f"{pfx}.weight_min")),
            )

        items.append((pt, load))

    def add_int8_sym(canonical: str, src_prefix: str) -> None:
        consumed.update((f"{src_prefix}.weight", f"{src_prefix}.weight_scale"))
        w_shape, w_dt = reader.get_shape_dtype(f"{src_prefix}.weight")
        ws_shape, ws_dt = reader.get_shape_dtype(f"{src_prefix}.weight_scale")
        if (w_dt != "I8" or ws_dt != "F16" or
                len(w_shape) != 2 or len(ws_shape) != 2 or
                w_shape[0] != ws_shape[0]):
            raise ValueError(f"Invalid int8_sym metadata for '{src_prefix}': {w_shape}, {ws_shape}")
        n, k = w_shape
        if k != ws_shape[1] * 32:
            raise ValueError(f"Expected exact gs=32 for '{src_prefix}': K={k}, groups={ws_shape[1]}")
        pt = PendingTensor(
            name=canonical,
            dtype=DType.INT8_SYM_GS32,
            shape=(n, k),
            group_size=32,
            flags=TENSOR_FLAG_NONE,
            data_bytes=n * k,
            scale_bytes=n * ws_shape[1] * 2,
            offset_bytes=0,
        )

        def load(pfx=src_prefix):
            return (
                np.ascontiguousarray(reader.get_tensor(f"{pfx}.weight")),
                np.ascontiguousarray(reader.get_tensor(f"{pfx}.weight_scale")),
                None,
            )

        items.append((pt, load))

    add_bf16("vision_tower.ln_pre.weight", "model.vision_tower.ln_pre.weight")
    add_bf16("vision_tower.ln_pre.bias", "model.vision_tower.ln_pre.bias")
    add_bf16("vision_tower.ln_post.weight", "model.vision_tower.ln_post.weight")
    add_bf16("vision_tower.ln_post.bias", "model.vision_tower.ln_post.bias")
    add_bf16("vision_tower.patch_embedder.patch_embedding.weight",
             "model.vision_tower.patch_embedder.patch_embedding.weight")
    add_bf16("vision_tower.patch_embedder.position_embedding_table.weight",
             "model.vision_tower.patch_embedder.position_embedding_table.weight")
    add_bf16("vision_adapter.fc1.weight", "model.vision_adapter.fc1.weight")
    add_bf16("vision_adapter.fc2.weight", "model.vision_adapter.fc2.weight")
    add_bf16("vision_projection.weight", "model.vision_projection.weight")

    for l in range(num_layers):
        src = f"model.vision_tower.layers.{l}"
        dst = f"vision_tower.layers.{l}"
        add_bf16(f"{dst}.norm1.weight", f"{src}.norm1.weight")
        add_bf16(f"{dst}.norm1.bias", f"{src}.norm1.bias")
        add_bf16(f"{dst}.norm2.weight", f"{src}.norm2.weight")
        add_bf16(f"{dst}.norm2.bias", f"{src}.norm2.bias")
        add_int4_affine(f"{dst}.attn.q_proj", f"{src}.attn.q_proj", TENSOR_FLAG_ROTATE_HALF_ORDER)
        add_bf16(f"{dst}.attn.q_proj.bias", f"{src}.attn.q_proj.bias")
        add_int4_affine(f"{dst}.attn.k_proj", f"{src}.attn.k_proj", TENSOR_FLAG_ROTATE_HALF_ORDER)
        add_bf16(f"{dst}.attn.k_proj.bias", f"{src}.attn.k_proj.bias")
        add_int8_sym(f"{dst}.attn.v_proj", f"{src}.attn.v_proj")
        add_bf16(f"{dst}.attn.v_proj.bias", f"{src}.attn.v_proj.bias")
        add_int4_affine(f"{dst}.attn.proj", f"{src}.attn.proj")
        add_bf16(f"{dst}.attn.proj.bias", f"{src}.attn.proj.bias")
        add_int4_affine(f"{dst}.mlp.fc1", f"{src}.mlp.fc1")
        add_bf16(f"{dst}.mlp.fc1.bias", f"{src}.mlp.fc1.bias")
        add_int8_sym(f"{dst}.mlp.fc2", f"{src}.mlp.fc2")
        add_bf16(f"{dst}.mlp.fc2.bias", f"{src}.mlp.fc2.bias")

    return items, consumed


def pack_desc(pt: PendingTensor) -> bytes:
    name_b = pt.name.encode("utf-8")
    if len(name_b) >= MAX_NAME_LEN:
        raise ValueError(f"Tensor name exceeds {MAX_NAME_LEN - 1} bytes: {pt.name}")
    name_padded = name_b + b"\x00" * (MAX_NAME_LEN - len(name_b))
    shape4 = list(pt.shape) + [0] * (4 - len(pt.shape))
    return struct.pack(
        DESC_FMT,
        name_padded,
        int(pt.dtype),
        len(pt.shape),
        *shape4,
        pt.group_size,
        pt.flags,
        pt.data_offset,
        pt.data_bytes,
        pt.scale_offset,
        pt.scale_bytes,
        pt.offset_offset,
        pt.offset_bytes,
        pt.tensor_crc32,
        pt.packed_row_stride_bytes,
        *([0] * 6),
    )


def build_header(role: Role, params_bytes: bytes, descs: list[PendingTensor],
                 data_offset: int, total_file_bytes: int,
                 header_flags: int, payload_crc32: int) -> bytes:
    table_bytes = b"".join(pack_desc(d) for d in descs)
    prefix = struct.pack(
        HEADER_PREFIX_FMT,
        MAGIC,
        VERSION,
        HEADER_SIZE,
        int(role),
        len(descs),
        HEADER_SIZE,
        data_offset,
        total_file_bytes,
        header_flags,
        0,  # header_crc32 placeholder
        payload_crc32,
        0,  # reserved
    )
    meta = bytearray(prefix + params_bytes + table_bytes)
    hdr_crc = zlib.crc32(meta) & 0xFFFFFFFF
    struct.pack_into("<I", meta, HEADER_CRC32_OFFSET, hdr_crc)
    return bytes(meta)


def convert_model(model_dir: Path, output_path: Path, role: Role,
                  compute_payload_crc: bool = True,
                  verify: bool = True) -> dict:
    t0 = time.perf_counter()
    cfg = json.loads((model_dir / "config.json").read_text(encoding="utf-8"))

    if role == Role.TARGET_LLM:
        shards = ["model-00001-of-00004.safetensors",
                  "model-00002-of-00004.safetensors",
                  "model-00003-of-00004.safetensors"]
        idx_path = model_dir / "model.safetensors.index.json"
        if idx_path.exists():
            idx_shards = sorted(set(json.loads(idx_path.read_text())["weight_map"].values()))
            # For synthetic single-shard fixtures, fall back to all shards in the index.
            if not all((model_dir / s).exists() for s in shards):
                shards = [s for s in idx_shards if "vision_tower" not in s]
        reader = ShardReader(model_dir, shards if idx_path.exists() else None)
        specs, consumed = build_target_specs(reader, cfg)
    elif role == Role.DFLASH2_DRAFTER:
        reader = ShardReader(model_dir)
        specs, consumed = build_dflash2_specs(reader, cfg)
    elif role == Role.VISION_ENCODER:
        idx_path = model_dir / "model.safetensors.index.json"
        shard4 = ["model-00004-of-00004.safetensors"]
        if idx_path.exists():
            idx_shards = sorted(set(json.loads(idx_path.read_text())["weight_map"].values()))
            if shard4[0] not in idx_shards:
                shard4 = idx_shards
        reader = ShardReader(model_dir, shard4 if idx_path.exists() else None)
        specs, consumed = build_vision_specs(reader, cfg)
    else:
        raise ValueError(f"Unsupported role: {role}")

    unconsumed = sorted(reader.keys() - consumed)
    if unconsumed:
        reader.close()
        raise ValueError(
            f"Unconsumed safetensors keys ({len(unconsumed)}), sample: {unconsumed[:5]}"
        )

    descs = [pt for pt, _ in specs]
    table_end = HEADER_SIZE + len(descs) * DESC_SIZE
    data_start = align_up(table_end, PAGE_ALIGN)

    # Plan exact offsets: every tensor primary payload is 4096 B aligned;
    # scale and offset/min arrays are 64 B aligned immediately following.
    cursor = data_start
    for pt in descs:
        cursor = align_up(cursor, PAGE_ALIGN)
        pt.data_offset = cursor
        cursor += pt.data_bytes
        if pt.scale_bytes > 0:
            cursor = align_up(cursor, TENSOR_ALIGN)
            pt.scale_offset = cursor
            cursor += pt.scale_bytes
        if pt.offset_bytes > 0:
            cursor = align_up(cursor, TENSOR_ALIGN)
            pt.offset_offset = cursor
            cursor += pt.offset_bytes

    total_file_bytes = cursor
    params_bytes = pack_model_params(role, cfg)

    output_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = output_path.with_suffix(output_path.suffix + ".tmp")

    payload_crc = 0
    written_pos = data_start

    def write_zeros(fp, n: int) -> None:
        nonlocal payload_crc, written_pos
        if n <= 0:
            return
        chunk = b"\x00" * min(n, 1024 * 1024)
        rem = n
        while rem > 0:
            sz = min(rem, len(chunk))
            b = chunk[:sz]
            fp.write(b)
            if compute_payload_crc:
                payload_crc = zlib.crc32(b, payload_crc) & 0xFFFFFFFF
            rem -= sz
        written_pos += n

    def write_view(fp, mv: memoryview | bytes) -> None:
        nonlocal payload_crc, written_pos
        fp.write(mv)
        if compute_payload_crc:
            payload_crc = zlib.crc32(mv, payload_crc) & 0xFFFFFFFF
        written_pos += len(mv)

    try:
        with open(tmp_path, "wb") as fp:
            # Reserve space for header + table + page alignment padding.
            fp.seek(data_start)
            for pt, loader in specs:
                data_arr, scale_arr, offset_arr = loader()
                d_mv = np_raw_view(data_arr)
                s_mv = np_raw_view(scale_arr) if scale_arr is not None else None
                o_mv = np_raw_view(offset_arr) if offset_arr is not None else None
                s_len = len(s_mv) if s_mv is not None else 0
                o_len = len(o_mv) if o_mv is not None else 0
                if len(d_mv) != pt.data_bytes or s_len != pt.scale_bytes or o_len != pt.offset_bytes:
                    raise ValueError(f"Byte length mismatch while serializing '{pt.name}'")

                tcrc = zlib.crc32(d_mv) & 0xFFFFFFFF
                if s_mv is not None:
                    tcrc = zlib.crc32(s_mv, tcrc) & 0xFFFFFFFF
                if o_mv is not None:
                    tcrc = zlib.crc32(o_mv, tcrc) & 0xFFFFFFFF
                pt.tensor_crc32 = tcrc

                write_zeros(fp, pt.data_offset - written_pos)
                write_view(fp, d_mv)
                if s_mv is not None:
                    write_zeros(fp, pt.scale_offset - written_pos)
                    write_view(fp, s_mv)
                if o_mv is not None:
                    write_zeros(fp, pt.offset_offset - written_pos)
                    write_view(fp, o_mv)

            assert written_pos == total_file_bytes, (written_pos, total_file_bytes)

            hdr_flags = HEADER_FLAG_HAS_PAYLOAD_CRC32 if compute_payload_crc else 0
            header_meta = build_header(role, params_bytes, descs, data_start, total_file_bytes,
                                       hdr_flags, payload_crc)
            fp.seek(0)
            fp.write(header_meta)
            # Zero padding between table_end and data_start.
            if data_start > len(header_meta):
                fp.write(b"\x00" * (data_start - len(header_meta)))

        tmp_path.replace(output_path)
    except Exception:
        tmp_path.unlink(missing_ok=True)
        reader.close()
        raise

    mismatches = 0
    total_elements_checked = 0
    if verify:
        mismatches, total_elements_checked = verify_g385_against_safetensors(
            output_path, specs, reader
        )
        if mismatches != 0:
            raise RuntimeError(f"Verification FAILED: {mismatches} mismatches!")

    reader.close()
    elapsed = time.perf_counter() - t0
    return {
        "role": role.name,
        "output": str(output_path),
        "tensor_count": len(descs),
        "data_offset": data_start,
        "total_bytes": total_file_bytes,
        "payload_crc32": f"0x{payload_crc:08x}",
        "mismatches": mismatches,
        "elements_checked": total_elements_checked,
        "elapsed_s": elapsed,
    }


def verify_g385_against_safetensors(
    g385_path: Path,
    specs: list[tuple[PendingTensor, callable]],
    reader: ShardReader,
) -> tuple[int, int]:
    """Re-reads .g385 from disk and checks 100% bit-exact parity for every tensor and dequant."""
    del reader  # Loader callbacks already capture reader.
    mismatches = 0
    total_elems = 0
    with open(g385_path, "rb") as fp:
        raw_hdr = fp.read(HEADER_SIZE)
        magic, version, hdr_size, _role, tcount, tbl_off, data_off, total_bytes, hflags, hdr_crc, pay_crc, _res = (
            struct.unpack_from(HEADER_PREFIX_FMT, raw_hdr, 0)
        )
        assert magic == MAGIC and version == VERSION and hdr_size == HEADER_SIZE
        assert tbl_off == HEADER_SIZE and data_off % PAGE_ALIGN == 0
        raw_tbl = fp.read(tcount * DESC_SIZE)
        meta = bytearray(raw_hdr + raw_tbl)
        struct.pack_into("<I", meta, HEADER_CRC32_OFFSET, 0)
        assert (zlib.crc32(meta) & 0xFFFFFFFF) == hdr_crc, "Header CRC mismatch!"
        assert len(specs) == tcount

        if hflags & HEADER_FLAG_HAS_PAYLOAD_CRC32:
            fp.seek(data_off)
            crc = 0
            while True:
                buf = fp.read(16 * 1024 * 1024)
                if not buf:
                    break
                crc = zlib.crc32(buf, crc) & 0xFFFFFFFF
            assert crc == pay_crc, f"Payload CRC mismatch: {crc:#x} vs {pay_crc:#x}"

        assert g385_path.stat().st_size == total_bytes

        for idx, (pt, loader) in enumerate(specs):
            (name_b, dt_i, ndims, s0, s1, s2, s3, gs, flags,
             d_off, d_bytes, sc_off, sc_bytes, of_off, of_bytes, tcrc, packed_stride, *_) = struct.unpack_from(
                DESC_FMT, raw_tbl, idx * DESC_SIZE
            )
            name = name_b.split(b"\x00", 1)[0].decode("utf-8")
            assert name == pt.name
            assert dt_i == int(pt.dtype) and gs == pt.group_size and flags == pt.flags
            assert packed_stride == pt.packed_row_stride_bytes
            assert d_off % PAGE_ALIGN == 0
            if sc_bytes > 0:
                assert sc_off % TENSOR_ALIGN == 0
            if of_bytes > 0:
                assert of_off % TENSOR_ALIGN == 0

            src_d, src_s, src_o = loader()
            calc_crc = 0

            # Row-chunked readback + bit-exact BF16 dequant verification keeps peak RSS <350 MiB
            # even on [202048, 6656] embed_tokens / lm_head tensors.
            if pt.dtype in (DType.FQ4_GS256, DType.FQ4_GS64, DType.FQ4_GS32, DType.INT4_AFFINE_GS32):
                n, k = s0, s1
                active = k // 2
                eff_gs = gs if pt.dtype != DType.INT4_AFFINE_GS32 else 32
                ng = k // eff_gs
                assert packed_stride >= active and packed_stride % 16 == 0
                is_affine = pt.dtype == DType.INT4_AFFINE_GS32

                fp.seek(sc_off)
                got_s_buf = fp.read(sc_bytes)
                fp.seek(of_off)
                got_o_buf = fp.read(of_bytes)
                got_ws = np.frombuffer(got_s_buf, dtype=np.float16).reshape(n, ng)
                got_wo = np.frombuffer(got_o_buf, dtype=np.float16).reshape(n, ng)

                fp.seek(d_off)
                for r0 in range(0, n, VERIFY_ROW_CHUNK):
                    r1 = min(r0 + VERIFY_ROW_CHUNK, n)
                    rc = r1 - r0
                    chunk_buf = fp.read(rc * packed_stride)
                    calc_crc = zlib.crc32(chunk_buf, calc_crc) & 0xFFFFFFFF
                    g_wp_pad = np.frombuffer(chunk_buf, dtype=np.uint8).reshape(rc, packed_stride)
                    s_wp_pad = src_d[r0:r1]
                    if not np.array_equal(g_wp_pad, s_wp_pad):
                        mismatches += int(np.sum(g_wp_pad != s_wp_pad))
                    if packed_stride > active and not np.all(g_wp_pad[:, active:] == 0):
                        mismatches += int(np.sum(g_wp_pad[:, active:] != 0))
                    g_wp = np.ascontiguousarray(g_wp_pad[:, :active])
                    s_wp = np.ascontiguousarray(s_wp_pad[:, :active])
                    if is_affine:
                        dq_got = dequant_int4_affine_bf16(g_wp, got_ws[r0:r1], got_wo[r0:r1], eff_gs)
                        dq_src = dequant_int4_affine_bf16(s_wp, src_s[r0:r1], src_o[r0:r1], eff_gs)
                    else:
                        dq_got = dequant_fq4_bf16(g_wp, got_ws[r0:r1], got_wo[r0:r1], eff_gs)
                        dq_src = dequant_fq4_bf16(s_wp, src_s[r0:r1], src_o[r0:r1], eff_gs)
                    mismatches += int(np.sum(dq_got.view(np.uint16) != dq_src.view(np.uint16)))
                    total_elems += rc * k

                calc_crc = zlib.crc32(got_s_buf, calc_crc) & 0xFFFFFFFF
                calc_crc = zlib.crc32(got_o_buf, calc_crc) & 0xFFFFFFFF
                if not np.array_equal(got_ws.view(np.uint16), np.ascontiguousarray(src_s).view(np.uint16)):
                    mismatches += 1
                if not np.array_equal(got_wo.view(np.uint16), np.ascontiguousarray(src_o).view(np.uint16)):
                    mismatches += 1
            elif pt.dtype == DType.INT8_SYM_GS32:
                n, k = s0, s1
                ng = k // 32
                fp.seek(sc_off)
                got_s_buf = fp.read(sc_bytes)
                got_ws = np.frombuffer(got_s_buf, dtype=np.float16).reshape(n, ng)

                fp.seek(d_off)
                for r0 in range(0, n, VERIFY_ROW_CHUNK):
                    r1 = min(r0 + VERIFY_ROW_CHUNK, n)
                    rc = r1 - r0
                    chunk_buf = fp.read(rc * k)
                    calc_crc = zlib.crc32(chunk_buf, calc_crc) & 0xFFFFFFFF
                    g_w = np.frombuffer(chunk_buf, dtype=np.int8).reshape(rc, k)
                    s_w = src_d[r0:r1]
                    if not np.array_equal(g_w, s_w):
                        mismatches += int(np.sum(g_w != s_w))
                    dq_got = dequant_int8_sym_bf16(g_w, got_ws[r0:r1], 32)
                    dq_src = dequant_int8_sym_bf16(s_w, src_s[r0:r1], 32)
                    mismatches += int(np.sum(dq_got.view(np.uint16) != dq_src.view(np.uint16)))
                    total_elems += rc * k

                calc_crc = zlib.crc32(got_s_buf, calc_crc) & 0xFFFFFFFF
                if not np.array_equal(got_ws.view(np.uint16), np.ascontiguousarray(src_s).view(np.uint16)):
                    mismatches += 1
            else:
                fp.seek(d_off)
                src_mv = np_raw_view(src_d)
                pos = 0
                step = 16 * 1024 * 1024
                while pos < d_bytes:
                    sz = min(step, d_bytes - pos)
                    chunk_buf = fp.read(sz)
                    calc_crc = zlib.crc32(chunk_buf, calc_crc) & 0xFFFFFFFF
                    if memoryview(chunk_buf) != src_mv[pos : pos + sz]:
                        mismatches += 1
                    pos += sz
                total_elems += int(np.prod(pt.shape))

            assert calc_crc == tcrc, f"Tensor CRC mismatch for {name}"

    return mismatches, total_elems


def parse_role(value: str) -> Role:
    m = {
        "target": Role.TARGET_LLM,
        "dflash2": Role.DFLASH2_DRAFTER,
        "vision": Role.VISION_ENCODER,
    }
    if value not in m:
        raise argparse.ArgumentTypeError(f"role must be one of {list(m.keys())}")
    return m[value]


def main() -> None:
    parser = argparse.ArgumentParser(description="Convert Muse Glimmer 1.5 safetensors to .g385")
    parser.add_argument("--input-dir", type=Path, required=True, help="HF model directory")
    parser.add_argument("--output", type=Path, required=True, help="Output .g385 file path")
    parser.add_argument("--role", type=parse_role, required=True, help="target | dflash2 | vision")
    parser.add_argument("--no-payload-crc", action="store_true", help="Skip full-payload CRC-32")
    parser.add_argument("--no-verify", action="store_true", help="Skip readback bit-exact verify")
    args = parser.parse_args()

    stats = convert_model(
        args.input_dir,
        args.output,
        args.role,
        compute_payload_crc=not args.no_payload_crc,
        verify=not args.no_verify,
    )
    print(json.dumps(stats, indent=2))


if __name__ == "__main__":
    main()
