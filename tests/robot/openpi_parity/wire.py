# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""OpenPI wire encoding for the parity harness.

A standalone client-side codec, deliberately independent of both servers'
implementations: MessagePack with the ``openpi-client`` NumPy markers, plus the
legacy vLLM-native markers that the vLLM-Omni endpoint also accepts on input.
"""

from __future__ import annotations

from typing import Any

import msgspec
import numpy as np


def _enc_openpi(obj: Any) -> Any:
    if isinstance(obj, np.ndarray):
        return {
            b"__ndarray__": True,
            b"data": np.ascontiguousarray(obj).tobytes(),
            b"dtype": obj.dtype.str,
            b"shape": obj.shape,
        }
    if isinstance(obj, np.generic):
        return {b"__npgeneric__": True, b"data": obj.item(), b"dtype": obj.dtype.str}
    raise TypeError(f"Unsupported type: {type(obj)!r}")


def _enc_legacy(obj: Any) -> Any:
    if isinstance(obj, np.ndarray):
        return {
            b"nd": True,
            b"type": obj.dtype.str,
            b"kind": obj.dtype.kind.encode(),
            b"shape": obj.shape,
            b"data": np.ascontiguousarray(obj).tobytes(),
        }
    if isinstance(obj, np.generic):
        return {
            b"nd": False,
            b"type": obj.dtype.str,
            b"kind": obj.dtype.kind.encode(),
            b"data": obj.tobytes(),
        }
    raise TypeError(f"Unsupported type: {type(obj)!r}")


def pack(obj: Any, *, legacy: bool = False) -> bytes:
    return msgspec.msgpack.encode(obj, enc_hook=_enc_legacy if legacy else _enc_openpi)


def _get(obj: dict, key: str, default: Any = None) -> Any:
    return obj.get(key, obj.get(key.encode(), default))


def _text(value: Any) -> str:
    return value.decode() if isinstance(value, bytes) else str(value)


def _dec(obj: Any) -> Any:
    if isinstance(obj, dict):
        if _get(obj, "__ndarray__"):
            arr = np.frombuffer(
                _get(obj, "data"), dtype=np.dtype(_text(_get(obj, "dtype")))
            )
            return arr.reshape(tuple(_get(obj, "shape")))
        if _get(obj, "__npgeneric__"):
            return np.dtype(_text(_get(obj, "dtype"))).type(_get(obj, "data"))
        return {_text(k): _dec(v) for k, v in obj.items()}
    if isinstance(obj, list):
        return [_dec(v) for v in obj]
    return obj


def unpack(data: bytes) -> Any:
    return _dec(msgspec.msgpack.decode(data))
