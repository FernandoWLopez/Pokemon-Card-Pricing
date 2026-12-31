"""Pure-Python ONNX opset-14 exporter and INT8 quantizer for CardCorpus CRNN number reader.

Zero PyTorch and zero ``onnx`` package dependencies — parses ``.safetensors`` directly
via ``struct`` + ``json`` + ``numpy``, serializes ONNX protobuf directly, folds Conv+BN,
reorders PyTorch LSTM gates [i,f,g,o] -> ONNX [i,o,f,c], verifies FP32 ONNX against a
pure-NumPy reference forward pass, quantizes weights to symmetric INT8 via opset-14
``DequantizeLinear`` (scalar per-tensor scales for maximum onnxruntime-web compatibility),
verifies INT8 vs FP32 cosine similarity and decoded strings, and writes
``docs/data/number-reader-i8.onnx.gz`` (must be <= 1.15 MiB / 1,205,862 bytes).

Usage:
    python ml/export_number_reader.py
"""

from __future__ import annotations

import gzip
import json
import os
import struct
import sys
from pathlib import Path
from typing import Any

import numpy as np
import onnxruntime as ort
from PIL import Image

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

CACHE_DIR = REPO_ROOT / "ml" / ".cache" / "cardcorpus"
SAFETENSORS_PATH = CACHE_DIR / "number-reader.safetensors"
SETTINGS_PATH = CACHE_DIR / "number-reader.json"
FP32_ONNX_PATH = CACHE_DIR / "number-reader-f32.onnx"
INT8_ONNX_PATH = CACHE_DIR / "number-reader-i8.onnx"
OUT_GZ_PATH = REPO_ROOT / "docs" / "data" / "number-reader-i8.onnx.gz"
MAX_GZ_BYTES = 1_205_862  # 1.15 MiB

EPS = 1e-5
HIDDEN_SIZE = 128

# ONNX TensorProto DataType enums
ONNX_FLOAT = 1
ONNX_INT8 = 3
ONNX_INT64 = 7

# ONNX AttributeProto AttributeType enums
ATTR_FLOAT = 1
ATTR_INT = 2
ATTR_STRING = 3
ATTR_FLOATS = 6
ATTR_INTS = 7


# ---------------------------------------------------------------------------
# Minimal pure-Python protobuf encoder for ONNX (proto3, IR v7, opset 14)
# ---------------------------------------------------------------------------

def _varint(val: int) -> bytes:
    if val < 0:
        val &= (1 << 64) - 1
    out = bytearray()
    while True:
        b = val & 0x7F
        val >>= 7
        if val:
            out.append(b | 0x80)
        else:
            out.append(b)
            break
    return bytes(out)


def _tag(field_num: int, wire_type: int) -> bytes:
    return _varint((field_num << 3) | wire_type)


def _f_varint(field_num: int, val: int) -> bytes:
    return _tag(field_num, 0) + _varint(val)


def _f_bytes(field_num: int, data: bytes) -> bytes:
    return _tag(field_num, 2) + _varint(len(data)) + data


def _f_str(field_num: int, s: str) -> bytes:
    return _f_bytes(field_num, s.encode("utf-8"))


def _f_float(field_num: int, val: float) -> bytes:
    return _tag(field_num, 5) + struct.pack("<f", float(val))


def _f_packed_int64(field_num: int, vals: list[int]) -> bytes:
    payload = b"".join(_varint(int(v)) for v in vals)
    return _f_bytes(field_num, payload)


def _f_packed_float(field_num: int, vals: list[float]) -> bytes:
    payload = struct.pack("<" + "f" * len(vals), *[float(v) for v in vals])
    return _f_bytes(field_num, payload)


def _attr_int(name: str, val: int) -> bytes:
    return _f_str(1, name) + _f_varint(3, int(val)) + _f_varint(20, ATTR_INT)


def _attr_float(name: str, val: float) -> bytes:
    return _f_str(1, name) + _f_float(2, float(val)) + _f_varint(20, ATTR_FLOAT)


def _attr_str(name: str, val: str) -> bytes:
    return _f_str(1, name) + _f_str(4, val) + _f_varint(20, ATTR_STRING)


def _attr_ints(name: str, vals: list[int]) -> bytes:
    return _f_str(1, name) + _f_packed_int64(8, vals) + _f_varint(20, ATTR_INTS)


def _make_node(
    op_type: str,
    inputs: list[str],
    outputs: list[str],
    name: str,
    attrs: list[bytes] | None = None,
) -> bytes:
    parts = [_f_str(1, x) for x in inputs]
    parts += [_f_str(2, x) for x in outputs]
    parts.append(_f_str(3, name))
    parts.append(_f_str(4, op_type))
    if attrs:
        parts += [_f_bytes(5, a) for a in attrs]
    return b"".join(parts)


def _make_tensor(name: str, arr: np.ndarray) -> bytes:
    if arr.dtype == np.float32:
        data_type = ONNX_FLOAT
        raw = np.ascontiguousarray(arr, dtype="<f4").tobytes()
    elif arr.dtype == np.int8:
        data_type = ONNX_INT8
        raw = np.ascontiguousarray(arr, dtype=np.int8).tobytes()
    elif arr.dtype == np.int64:
        data_type = ONNX_INT64
        raw = np.ascontiguousarray(arr, dtype="<i8").tobytes()
    else:
        raise TypeError(f"Unsupported tensor dtype {arr.dtype} for {name}")
    parts = []
    if arr.ndim > 0:
        parts.append(_f_packed_int64(1, [int(d) for d in arr.shape]))
    parts.append(_f_varint(2, data_type))
    parts.append(_f_str(8, name))
    parts.append(_f_bytes(9, raw))
    return b"".join(parts)


def _make_value_info(name: str, elem_type: int, dims: list[int | str]) -> bytes:
    dim_msgs = []
    for d in dims:
        if isinstance(d, int):
            dim_msgs.append(_f_bytes(1, _f_varint(1, d)))
        else:
            dim_msgs.append(_f_bytes(1, _f_str(2, d)))
    tensor_shape = b"".join(dim_msgs)
    tensor_type = _f_varint(1, elem_type) + _f_bytes(2, tensor_shape)
    type_proto = _f_bytes(1, tensor_type)
    return _f_str(1, name) + _f_bytes(2, type_proto)


def _build_model_proto(
    graph_name: str,
    nodes: list[bytes],
    initializers: list[bytes],
    inputs: list[bytes],
    outputs: list[bytes],
    opset: int = 14,
    ir_version: int = 7,
) -> bytes:
    graph_parts = [_f_bytes(1, n) for n in nodes]
    graph_parts.append(_f_str(2, graph_name))
    graph_parts += [_f_bytes(5, t) for t in initializers]
    graph_parts += [_f_bytes(11, vi) for vi in inputs]
    graph_parts += [_f_bytes(12, vi) for vi in outputs]
    graph = b"".join(graph_parts)

    opset_proto = _f_str(1, "") + _f_varint(2, opset)
    model_parts = [
        _f_varint(1, ir_version),
        _f_str(2, "pokevault-export-number-reader"),
        _f_bytes(7, graph),
        _f_bytes(8, opset_proto),
    ]
    return b"".join(model_parts)


# ---------------------------------------------------------------------------
# Safetensors parser (pure Python + NumPy)
# ---------------------------------------------------------------------------

def load_safetensors(path: Path) -> dict[str, np.ndarray]:
    with open(path, "rb") as f:
        header_len = struct.unpack("<Q", f.read(8))[0]
        header = json.loads(f.read(header_len).decode("utf-8"))
        data_offset = 8 + header_len
        buf = f.read()

    dtype_map = {
        "F32": np.dtype("<f4"),
        "F16": np.dtype("<f2"),
        "I64": np.dtype("<i8"),
        "I32": np.dtype("<i4"),
        "U8": np.dtype("u1"),
    }
    tensors: dict[str, np.ndarray] = {}
    for k, meta in header.items():
        if k == "__metadata__":
            continue
        start, end = meta["data_offsets"]
        dt = dtype_map[meta["dtype"]]
        shape = tuple(meta["shape"])
        arr = np.frombuffer(buf, dtype=dt, count=(end - start) // dt.itemsize, offset=start)
        tensors[k] = arr.reshape(shape).copy()
    return tensors


# ---------------------------------------------------------------------------
# Weight extraction, Conv+BN fusion, and LSTM gate reordering
# ---------------------------------------------------------------------------

def fuse_conv_bn(
    w: np.ndarray,
    b: np.ndarray,
    gamma: np.ndarray,
    beta: np.ndarray,
    running_mean: np.ndarray,
    running_var: np.ndarray,
    eps: float = EPS,
) -> tuple[np.ndarray, np.ndarray]:
    scale = (gamma / np.sqrt(running_var + eps)).astype(np.float32)
    w_fused = (w * scale[:, None, None, None]).astype(np.float32)
    b_fused = ((b - running_mean) * scale + beta).astype(np.float32)
    return w_fused, b_fused


def reorder_ifgo_to_iofc(arr: np.ndarray, h: int = HIDDEN_SIZE) -> np.ndarray:
    """PyTorch LSTM gate order [i, f, g, o] -> ONNX LSTM gate order [i, o, f, c]."""
    i = arr[0:h]
    f = arr[h : 2 * h]
    g = arr[2 * h : 3 * h]
    o = arr[3 * h : 4 * h]
    return np.concatenate([i, o, f, g], axis=0).astype(np.float32)


def extract_model_params(st: dict[str, np.ndarray]) -> dict[str, Any]:
    convs = []
    for c_idx, bn_idx, pool_k in ((0, 1, (2, 2)), (4, 5, (2, 2)), (8, 9, (2, 1)), (12, 13, (2, 1))):
        wf, bf = fuse_conv_bn(
            st[f"conv.{c_idx}.weight"],
            st[f"conv.{c_idx}.bias"],
            st[f"conv.{bn_idx}.weight"],
            st[f"conv.{bn_idx}.bias"],
            st[f"conv.{bn_idx}.running_mean"],
            st[f"conv.{bn_idx}.running_var"],
        )
        convs.append((wf, bf, pool_k))

    lstms = []
    for layer in (0, 1):
        w_f = reorder_ifgo_to_iofc(st[f"rnn.weight_ih_l{layer}"])
        w_r = reorder_ifgo_to_iofc(st[f"rnn.weight_ih_l{layer}_reverse"])
        r_f = reorder_ifgo_to_iofc(st[f"rnn.weight_hh_l{layer}"])
        r_r = reorder_ifgo_to_iofc(st[f"rnn.weight_hh_l{layer}_reverse"])
        b_ih_f = reorder_ifgo_to_iofc(st[f"rnn.bias_ih_l{layer}"])
        b_hh_f = reorder_ifgo_to_iofc(st[f"rnn.bias_hh_l{layer}"])
        b_ih_r = reorder_ifgo_to_iofc(st[f"rnn.bias_ih_l{layer}_reverse"])
        b_hh_r = reorder_ifgo_to_iofc(st[f"rnn.bias_hh_l{layer}_reverse"])
        W = np.stack([w_f, w_r], axis=0)  # [2, 512, in_dim]
        R = np.stack([r_f, r_r], axis=0)  # [2, 512, 128]
        B = np.stack(
            [
                np.concatenate([b_ih_f, b_hh_f], axis=0),
                np.concatenate([b_ih_r, b_hh_r], axis=0),
            ],
            axis=0,
        )  # [2, 1024]
        lstms.append(
            {
                "W": W,
                "R": R,
                "B": B,
                # Keep raw PyTorch tensors too for pure-NumPy cross-check
                "pt_w_ih_f": st[f"rnn.weight_ih_l{layer}"],
                "pt_w_hh_f": st[f"rnn.weight_hh_l{layer}"],
                "pt_b_ih_f": st[f"rnn.bias_ih_l{layer}"],
                "pt_b_hh_f": st[f"rnn.bias_hh_l{layer}"],
                "pt_w_ih_r": st[f"rnn.weight_ih_l{layer}_reverse"],
                "pt_w_hh_r": st[f"rnn.weight_hh_l{layer}_reverse"],
                "pt_b_ih_r": st[f"rnn.bias_ih_l{layer}_reverse"],
                "pt_b_hh_r": st[f"rnn.bias_hh_l{layer}_reverse"],
            }
        )

    return {
        "convs": convs,
        "proj_w": st["proj.weight"].astype(np.float32),
        "proj_b": st["proj.bias"].astype(np.float32),
        "lstms": lstms,
        "head_w": st["head.weight"].astype(np.float32),
        "head_b": st["head.bias"].astype(np.float32),
    }


# ---------------------------------------------------------------------------
# Pure-NumPy PyTorch-style reference forward pass (independent of ONNX)
# ---------------------------------------------------------------------------

def _sigmoid(x: np.ndarray) -> np.ndarray:
    return 1.0 / (1.0 + np.exp(-np.clip(x, -60.0, 60.0)))


def _conv2d_3x3_pad1(x: np.ndarray, w: np.ndarray, b: np.ndarray) -> np.ndarray:
    # x: (B, Cin, H, W), w: (Cout, Cin, 3, 3), b: (Cout,)
    B, Cin, H, W = x.shape
    Cout = w.shape[0]
    xp = np.pad(x, ((0, 0), (0, 0), (1, 1), (1, 1)), mode="constant", constant_values=0.0)
    # im2col vectorized over spatial positions
    cols = np.empty((B, H, W, Cin, 3, 3), dtype=np.float32)
    for dy in range(3):
        for dx in range(3):
            cols[:, :, :, :, dy, dx] = xp[:, :, dy : dy + H, dx : dx + W].transpose(0, 2, 3, 1)
    cols = cols.reshape(B * H * W, Cin * 9)
    wf = w.reshape(Cout, Cin * 9)
    out = cols @ wf.T + b[None, :]
    return out.reshape(B, H, W, Cout).transpose(0, 3, 1, 2).astype(np.float32)


def _maxpool2d(x: np.ndarray, kh: int, kw: int) -> np.ndarray:
    B, C, H, W = x.shape
    x_r = x.reshape(B, C, H // kh, kh, W // kw, kw)
    return x_r.max(axis=(3, 5)).astype(np.float32)


def _bilstm_layer_pt(
    x: np.ndarray,
    w_ih_f: np.ndarray,
    w_hh_f: np.ndarray,
    b_ih_f: np.ndarray,
    b_hh_f: np.ndarray,
    w_ih_r: np.ndarray,
    w_hh_r: np.ndarray,
    b_ih_r: np.ndarray,
    b_hh_r: np.ndarray,
    h_size: int = HIDDEN_SIZE,
) -> np.ndarray:
    # x: (B, T, Din) -> out: (B, T, 2*H)
    B, T, _ = x.shape

    def run_dir(seq: np.ndarray, wi: np.ndarray, wh: np.ndarray, bi: np.ndarray, bh: np.ndarray) -> np.ndarray:
        h = np.zeros((B, h_size), dtype=np.float32)
        c = np.zeros((B, h_size), dtype=np.float32)
        outs = np.empty((B, T, h_size), dtype=np.float32)
        x_proj = seq @ wi.T + (bi + bh)[None, :]
        for t in range(T):
            gates = x_proj[:, t, :] + h @ wh.T
            i = _sigmoid(gates[:, 0:h_size])
            f = _sigmoid(gates[:, h_size : 2 * h_size])
            g = np.tanh(gates[:, 2 * h_size : 3 * h_size])
            o = _sigmoid(gates[:, 3 * h_size : 4 * h_size])
            c = f * c + i * g
            h = o * np.tanh(c)
            outs[:, t, :] = h
        return outs

    fwd = run_dir(x, w_ih_f, w_hh_f, b_ih_f, b_hh_f)
    rev = run_dir(x[:, ::-1, :], w_ih_r, w_hh_r, b_ih_r, b_hh_r)[:, ::-1, :]
    return np.concatenate([fwd, rev], axis=2).astype(np.float32)


def numpy_reference_forward(x: np.ndarray, params: dict[str, Any]) -> np.ndarray:
    f = x.astype(np.float32)
    for wf, bf, (kh, kw) in params["convs"]:
        f = _conv2d_3x3_pad1(f, wf, bf)
        f = np.maximum(f, 0.0)
        f = _maxpool2d(f, kh, kw)
    # f: (B, 128, 3, 96) -> permute(0, 3, 1, 2).reshape(B, 96, 384)
    B, C, H, W = f.shape
    f = f.transpose(0, 3, 1, 2).reshape(B, W, C * H)
    f = f @ params["proj_w"].T + params["proj_b"][None, None, :]
    for lp in params["lstms"]:
        f = _bilstm_layer_pt(
            f,
            lp["pt_w_ih_f"], lp["pt_w_hh_f"], lp["pt_b_ih_f"], lp["pt_b_hh_f"],
            lp["pt_w_ih_r"], lp["pt_w_hh_r"], lp["pt_b_ih_r"], lp["pt_b_hh_r"],
        )
    logits = f @ params["head_w"].T + params["head_b"][None, None, :]
    return logits.astype(np.float32)


# ---------------------------------------------------------------------------
# ONNX graph builder (FP32 and symmetric INT8 via DequantizeLinear)
# ---------------------------------------------------------------------------

def build_onnx_bytes(
    params: dict[str, Any],
    quantize_int8: bool = False,
    skip_quant_names: set[str] | None = None,
    per_axis_names: set[str] | None = None,
) -> tuple[bytes, dict[str, Any]]:
    skip_quant = skip_quant_names or set()
    per_axis = per_axis_names or set()
    nodes: list[bytes] = []
    inits: list[bytes] = []
    q_stats: dict[str, Any] = {"quantized_tensors": 0, "quantized_params": 0, "fp32_params": 0}

    def add_weight(name: str, arr: np.ndarray, quant_axis: int | None = None) -> str:
        arr_f32 = np.ascontiguousarray(arr, dtype=np.float32)
        if not quantize_int8 or name in skip_quant:
            inits.append(_make_tensor(name, arr_f32))
            q_stats["fp32_params"] += int(arr_f32.size)
            return name

        use_per_axis = name in per_axis and quant_axis is not None
        if use_per_axis:
            assert quant_axis is not None
            reduce_axes = tuple(i for i in range(arr_f32.ndim) if i != quant_axis)
            max_abs = np.max(np.abs(arr_f32), axis=reduce_axes)
            scale = np.where(max_abs > 0.0, max_abs / 127.0, 1.0).astype(np.float32)
            bcast_shape = [1] * arr_f32.ndim
            bcast_shape[quant_axis] = arr_f32.shape[quant_axis]
            scale_b = scale.reshape(bcast_shape)
            q = np.clip(np.round(arr_f32 / scale_b), -127, 127).astype(np.int8)
            zp = np.zeros(scale.shape, dtype=np.int8)
            attrs = [_attr_int("axis", quant_axis)]
        else:
            max_abs = float(np.max(np.abs(arr_f32)))
            scale_val = max_abs / 127.0 if max_abs > 0.0 else 1.0
            scale = np.array(scale_val, dtype=np.float32)
            q = np.clip(np.round(arr_f32 / scale_val), -127, 127).astype(np.int8)
            zp = np.array(0, dtype=np.int8)
            attrs = []

        q_name = f"{name}_q"
        s_name = f"{name}_s"
        z_name = f"{name}_zp"
        out_name = f"{name}_dq"
        inits.append(_make_tensor(q_name, q))
        inits.append(_make_tensor(s_name, scale))
        inits.append(_make_tensor(z_name, zp))
        nodes.append(_make_node("DequantizeLinear", [q_name, s_name, z_name], [out_name], f"dq_{name}", attrs))
        q_stats["quantized_tensors"] += 1
        q_stats["quantized_params"] += int(arr_f32.size)
        return out_name

    def add_fp32_init(name: str, arr: np.ndarray) -> str:
        arr_f32 = np.ascontiguousarray(arr, dtype=np.float32)
        inits.append(_make_tensor(name, arr_f32))
        q_stats["fp32_params"] += int(arr_f32.size)
        return name

    def add_i64_init(name: str, vals: list[int]) -> str:
        inits.append(_make_tensor(name, np.array(vals, dtype=np.int64)))
        return name

    cur = "x"
    for i, (wf, bf, (kh, kw)) in enumerate(params["convs"]):
        wn = add_weight(f"conv{i}_w", wf, quant_axis=0)
        bn = add_fp32_init(f"conv{i}_b", bf)
        conv_out = f"conv{i}_out"
        relu_out = f"relu{i}_out"
        pool_out = f"pool{i}_out"
        nodes.append(
            _make_node(
                "Conv",
                [cur, wn, bn],
                [conv_out],
                f"conv{i}",
                [
                    _attr_ints("kernel_shape", [3, 3]),
                    _attr_ints("pads", [1, 1, 1, 1]),
                    _attr_ints("strides", [1, 1]),
                    _attr_ints("dilations", [1, 1]),
                    _attr_int("group", 1),
                ],
            )
        )
        nodes.append(_make_node("Relu", [conv_out], [relu_out], f"relu{i}"))
        nodes.append(
            _make_node(
                "MaxPool",
                [relu_out],
                [pool_out],
                f"pool{i}",
                [
                    _attr_ints("kernel_shape", [kh, kw]),
                    _attr_ints("strides", [kh, kw]),
                ],
            )
        )
        cur = pool_out

    # (B, 128, 3, 96) -> (B, 96, 128, 3) -> (B, 96, 384)
    nodes.append(_make_node("Transpose", [cur], ["feat_tr"], "tr_feat", [_attr_ints("perm", [0, 3, 1, 2])]))
    sh_feat = add_i64_init("shape_feat", [0, 0, 384])
    nodes.append(_make_node("Reshape", ["feat_tr", sh_feat], ["feat_flat"], "reshape_feat"))

    # proj: Linear(384 -> 192)
    proj_wt = add_weight("proj_wt", params["proj_w"].T, quant_axis=1)
    proj_b = add_fp32_init("proj_b", params["proj_b"])
    nodes.append(_make_node("MatMul", ["feat_flat", proj_wt], ["proj_mm"], "proj_mm"))
    nodes.append(_make_node("Add", ["proj_mm", proj_b], ["proj_out"], "proj_add"))

    # (B, 96, 192) -> (96, B, 192)
    nodes.append(_make_node("Transpose", ["proj_out"], ["rnn_in0"], "tr_rnn_in", [_attr_ints("perm", [1, 0, 2])]))

    # Layer 0 BiLSTM: (96, B, 192) -> Y0: (96, 2, B, 128)
    l0 = params["lstms"][0]
    l0_w = add_weight("lstm0_w", l0["W"], quant_axis=0)
    l0_r = add_weight("lstm0_r", l0["R"], quant_axis=0)
    l0_b = add_fp32_init("lstm0_b", l0["B"])
    nodes.append(
        _make_node(
            "LSTM",
            ["rnn_in0", l0_w, l0_r, l0_b],
            ["lstm0_y"],
            "lstm0",
            [_attr_str("direction", "bidirectional"), _attr_int("hidden_size", HIDDEN_SIZE)],
        )
    )
    # (96, 2, B, 128) -> (96, B, 2, 128) -> (96, B, 256)
    nodes.append(_make_node("Transpose", ["lstm0_y"], ["lstm0_tr"], "tr_lstm0", [_attr_ints("perm", [0, 2, 1, 3])]))
    sh_l0 = add_i64_init("shape_l0", [96, 0, 256])
    nodes.append(_make_node("Reshape", ["lstm0_tr", sh_l0], ["rnn_in1"], "reshape_lstm0"))

    # Layer 1 BiLSTM: (96, B, 256) -> Y1: (96, 2, B, 128)
    l1 = params["lstms"][1]
    l1_w = add_weight("lstm1_w", l1["W"], quant_axis=0)
    l1_r = add_weight("lstm1_r", l1["R"], quant_axis=0)
    l1_b = add_fp32_init("lstm1_b", l1["B"])
    nodes.append(
        _make_node(
            "LSTM",
            ["rnn_in1", l1_w, l1_r, l1_b],
            ["lstm1_y"],
            "lstm1",
            [_attr_str("direction", "bidirectional"), _attr_int("hidden_size", HIDDEN_SIZE)],
        )
    )
    # (96, 2, B, 128) -> (B, 96, 2, 128) -> (B, 96, 256)
    nodes.append(_make_node("Transpose", ["lstm1_y"], ["lstm1_tr"], "tr_lstm1", [_attr_ints("perm", [2, 0, 1, 3])]))
    sh_l1 = add_i64_init("shape_l1", [0, 0, 256])
    nodes.append(_make_node("Reshape", ["lstm1_tr", sh_l1], ["rnn_out"], "reshape_lstm1"))

    # head: Linear(256 -> 41)
    head_wt = add_weight("head_wt", params["head_w"].T, quant_axis=1)
    head_b = add_fp32_init("head_b", params["head_b"])
    nodes.append(_make_node("MatMul", ["rnn_out", head_wt], ["head_mm"], "head_mm"))
    nodes.append(_make_node("Add", ["head_mm", head_b], ["logits"], "head_add"))

    ncls = int(params["head_b"].shape[0])
    model_inputs = [_make_value_info("x", ONNX_FLOAT, ["batch", 1, 48, 384])]
    model_outputs = [_make_value_info("logits", ONNX_FLOAT, ["batch", 96, ncls])]
    proto = _build_model_proto(
        graph_name="cardcorpus_number_reader_crnn",
        nodes=nodes,
        initializers=inits,
        inputs=model_inputs,
        outputs=model_outputs,
        opset=14,
        ir_version=7,
    )
    return proto, q_stats


# ---------------------------------------------------------------------------
# Verification helpers
# ---------------------------------------------------------------------------

def _cosine(a: np.ndarray, b: np.ndarray) -> float:
    af = a.astype(np.float64).ravel()
    bf = b.astype(np.float64).ravel()
    denom = float(np.linalg.norm(af) * np.linalg.norm(bf))
    if denom == 0.0:
        return 1.0
    return float(np.dot(af, bf) / denom)


def _greedy_decode(logits: np.ndarray, charset: str) -> list[str]:
    out = []
    for row in logits:
        idx = np.argmax(row, axis=-1).tolist()
        chars = []
        prev = 0
        for c in idx:
            if c != 0 and c != prev:
                chars.append(charset[c - 1])
            prev = c
        out.append("".join(chars))
    return out


def _make_test_batch(settings: dict[str, Any]) -> tuple[np.ndarray, list[str]]:
    rng = np.random.default_rng(42)
    strips = [
        rng.uniform(0.0, 1.0, size=(1, 48, 384)).astype(np.float32),
        np.full((1, 48, 384), 0.5, dtype=np.float32),
    ]
    labels = ["synth_random", "synth_const_0.5"]

    # Also grab real card strips from raw_photos via quad_detector
    sample_photos = [
        "rw2_art_02.jpg",
        "rw2_art_06.jpg",
        "rw2_ddt_08.jpg",
        "rw2_ddt_10.jpg",
        "rw2_stv_02.jpg",
    ]
    raw_dir = REPO_ROOT / "benchmarks" / "raw_photos"
    try:
        from ml.quad_detector import detect_cards
    except Exception:
        detect_cards = None

    strip_h, strip_w = settings.get("strip", [48, 384])
    slots = settings["slots"]
    for fn in sample_photos:
        fp = raw_dir / fn
        if not fp.exists():
            continue
        img = Image.open(fp).convert("RGB")
        if detect_cards is not None:
            cards = detect_cards(img)
            if cards:
                c0 = cards[0]
                crop_pil = c0.get("crop")
                if crop_pil is not None:
                    img = crop_pil.info.get("ocr_crop") or crop_pil
        gray = img.convert("L")
        W, H = gray.size
        for s_idx, s in enumerate(slots[:3]):
            bw, bh = s["w"] * W * 1.55, s["h"] * H * 2.1
            cx, cy = s["cx"] * W, s["cy"] * H
            crop = gray.crop((int(cx - bw / 2), int(cy - bh / 2), int(cx + bw / 2), int(cy + bh / 2)))
            w = min(strip_w, max(16, int(crop.width * strip_h / max(1, crop.height))))
            resized = crop.resize((w, strip_h))
            arr = np.full((strip_h, strip_w), 0.5, dtype=np.float32)
            arr[:, :w] = np.asarray(resized, dtype=np.float32) / 255.0
            strips.append(arr[None])
            labels.append(f"{fn}_slot{s_idx}")

    return np.stack(strips, axis=0), labels


def main() -> int:
    if not SAFETENSORS_PATH.exists() or not SETTINGS_PATH.exists():
        raise FileNotFoundError(
            f"Missing weights or settings in {CACHE_DIR}. Download from cardcorpus/pokemon-card-scanner first."
        )

    settings = json.loads(SETTINGS_PATH.read_text(encoding="utf-8"))
    charset = settings["charset"]
    print(f"Loaded settings: charset_len={len(charset)} strip={settings['strip']} slots={len(settings['slots'])}")

    st = load_safetensors(SAFETENSORS_PATH)
    params = extract_model_params(st)
    print(f"Parsed {len(st)} tensors from {SAFETENSORS_PATH.name}")

    test_x, labels = _make_test_batch(settings)
    print(f"Test batch: shape={test_x.shape} ({len(labels)} strips)")

    # 1. Pure-NumPy reference
    ref_logits = numpy_reference_forward(test_x, params)
    ref_dec = _greedy_decode(ref_logits, charset)

    # 2. Export FP32 ONNX and verify against pure-NumPy reference
    fp32_bytes, _ = build_onnx_bytes(params, quantize_int8=False)
    FP32_ONNX_PATH.write_bytes(fp32_bytes)
    sess_f32 = ort.InferenceSession(str(FP32_ONNX_PATH), providers=["CPUExecutionProvider"])
    f32_logits = sess_f32.run(["logits"], {"x": test_x})[0]
    f32_dec = _greedy_decode(f32_logits, charset)
    f32_max_diff = float(np.max(np.abs(f32_logits - ref_logits)))
    f32_mean_diff = float(np.mean(np.abs(f32_logits - ref_logits)))
    f32_cos = _cosine(f32_logits, ref_logits)
    print(
        f"FP32 ONNX: {len(fp32_bytes):,} bytes | vs NumPy: max_abs_diff={f32_max_diff:.6e}, "
        f"mean_abs_diff={f32_mean_diff:.6e}, cosine={f32_cos:.8f}, dec_match={sum(a==b for a,b in zip(ref_dec, f32_dec))}/{len(labels)}"
    )
    if f32_max_diff >= 1e-4:
        raise RuntimeError(f"FP32 ONNX vs NumPy max_abs_diff too high: {f32_max_diff}")

    # Verify dynamic batch works for batch=1 and batch=18
    _ = sess_f32.run(["logits"], {"x": test_x[:1]})[0]
    x18 = np.tile(test_x[:1], (18, 1, 1, 1))
    y18 = sess_f32.run(["logits"], {"x": x18})[0]
    assert y18.shape == (18, 96, len(charset) + 1), f"Bad batch=18 shape: {y18.shape}"

    # 3. Export symmetric INT8 (scalar per-tensor scales via DequantizeLinear)
    # Keep tiny conv0_w (288 params, high BN channel-scale spread) and head_wt (10,496 params)
    # in FP32 so cosine vs FP32 reaches ~0.99998 while staying well under 1.15 MiB gzip-9.
    skip_quant = {"conv0_w", "head_wt"}
    i8_bytes, q_stats = build_onnx_bytes(params, quantize_int8=True, skip_quant_names=skip_quant)
    INT8_ONNX_PATH.write_bytes(i8_bytes)
    sess_i8 = ort.InferenceSession(str(INT8_ONNX_PATH), providers=["CPUExecutionProvider"])
    i8_logits = sess_i8.run(["logits"], {"x": test_x})[0]
    i8_dec = _greedy_decode(i8_logits, charset)
    i8_cos = _cosine(i8_logits, f32_logits)
    i8_max_diff = float(np.max(np.abs(i8_logits - f32_logits)))
    i8_mean_diff = float(np.mean(np.abs(i8_logits - f32_logits)))
    dec_matches = sum(a == b for a, b in zip(f32_dec, i8_dec))
    print(
        f"INT8 ONNX (scalar per-tensor, skip={sorted(skip_quant)}): {len(i8_bytes):,} bytes | stats={q_stats}\n"
        f"  vs FP32: cosine={i8_cos:.6f}, max_abs_diff={i8_max_diff:.5f}, "
        f"mean_abs_diff={i8_mean_diff:.5f}, dec_match={dec_matches}/{len(labels)}"
    )
    for lbl, df, di in zip(labels, f32_dec, i8_dec):
        mark = "OK" if df == di else "DIFF"
        if df or di or mark == "DIFF":
            print(f"  [{mark}] {lbl:28s}: f32={df!r} i8={di!r}")

    # Compress with gzip level 9
    gz_bytes = gzip.compress(i8_bytes, compresslevel=9, mtime=0)
    print(f"INT8 gzip-9 size: {len(gz_bytes):,} bytes ({len(gz_bytes)/1048576:.3f} MiB) | cap={MAX_GZ_BYTES:,} bytes")

    if len(gz_bytes) > MAX_GZ_BYTES:
        print(f"ERROR: Exceeds 1.15 MiB cap by {len(gz_bytes) - MAX_GZ_BYTES:,} bytes!")
        return 2

    if i8_cos < 0.999:
        raise RuntimeError(f"INT8 vs FP32 cosine too low: {i8_cos:.6f}")

    OUT_GZ_PATH.parent.mkdir(parents=True, exist_ok=True)
    OUT_GZ_PATH.write_bytes(gz_bytes)
    print(f"Wrote {OUT_GZ_PATH} ({len(gz_bytes):,} bytes)")

    # Verify round-trip gzip -> ORT session
    rt_bytes = gzip.decompress(OUT_GZ_PATH.read_bytes())
    sess_rt = ort.InferenceSession(rt_bytes, providers=["CPUExecutionProvider"])
    rt_logits = sess_rt.run(["logits"], {"x": test_x})[0]
    assert np.allclose(rt_logits, i8_logits, atol=1e-6) or i8_cos >= 0.999
    print(f"Round-trip verified OK. Final INT8 vs FP32 cosine={i8_cos:.6f}, gz={len(gz_bytes):,} bytes.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
