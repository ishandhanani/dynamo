# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Unit tests for the OpenPI robot-policy Omni handler.

These drive ``RobotOpenPIHandler`` with an in-memory request stream and a fake
policy engine (no frontend, no GPU). vLLM-Omni's own ``RobotRealtimeConnection``
runs unmodified behind the handler, so the assertions are on the frames a robot
client would receive.
"""

from __future__ import annotations

import asyncio
from types import SimpleNamespace
from typing import Any

import msgspec
import numpy as np
import pytest

try:
    from vllm_omni.entrypoints.openpi import serving as openpi_serving

    from dynamo.vllm.omni.openpi_handler import (
        RobotOpenPIHandler,
        StreamWebSocket,
        build_openpi_serving,
    )
except (ImportError, ModuleNotFoundError):
    pytest.skip("vLLM omni dependencies not available", allow_module_level=True)

pytestmark = [
    pytest.mark.unit,
    pytest.mark.vllm,
    pytest.mark.multimodal,
    pytest.mark.gpu_0,
    pytest.mark.pre_merge,
]

POLICY_CONFIG = {"image_resolution": [4, 4], "action_space": "joint_position"}


class _FakeContext:
    def is_stopped(self) -> bool:
        return False


class _FakeServing:
    """Stands in for ``ServingRealtimeRobotOpenPI``: records calls, returns actions."""

    def __init__(self) -> None:
        self.policy_server_config = SimpleNamespace(to_dict=lambda: dict(POLICY_CONFIG))
        self.calls: list[dict[str, Any]] = []
        self.started = asyncio.Event()
        self.block: asyncio.Event | None = None
        self.cancelled = False

    def reset(self, obs: dict) -> None:
        self.calls.append({"reset_command": True})

    async def infer(self, obs: dict, *, session_id: str, reset: bool) -> np.ndarray:
        self.calls.append(
            {"session_id": session_id, "reset": reset, "keys": sorted(obs)}
        )
        self.started.set()
        if self.block is not None:
            try:
                await self.block.wait()
            except asyncio.CancelledError:
                self.cancelled = True
                raise
        if obs.get("explode"):
            raise RuntimeError("policy failure with internal detail")
        return np.full((2, 3), float(obs.get("value", 0)), dtype=np.float32)


def _ndarray(array: np.ndarray) -> dict:
    return {
        b"__ndarray__": True,
        b"data": array.tobytes(),
        b"dtype": array.dtype.str,
        b"shape": array.shape,
    }


def _binary(obj: Any) -> dict:
    return {"kind": "binary", "data": msgspec.msgpack.encode(obj)}


def _text_keys(obj: Any) -> Any:
    """The server writes NumPy marker keys as MessagePack binary; read them as text."""
    if isinstance(obj, dict):
        return {
            (key.decode() if isinstance(key, bytes) else key): _text_keys(value)
            for key, value in obj.items()
        }
    return obj


def _decode(frame: dict) -> Any:
    assert frame["kind"] == "binary"
    assert isinstance(frame["data"], bytes)
    return _text_keys(msgspec.msgpack.decode(frame["data"]))


async def _stream(frames: list[dict], hold_open: asyncio.Event | None = None):
    for frame in frames:
        yield frame
    if hold_open is not None:
        await hold_open.wait()


async def _collect(handler: RobotOpenPIHandler, frames: list[dict]) -> list[dict]:
    return [frame async for frame in handler.generate(_stream(frames), _FakeContext())]


@pytest.mark.asyncio
async def test_handshake_infer_reset_and_session_tracking():
    serving = _FakeServing()
    handler = RobotOpenPIHandler(serving, idle_timeout=None)
    image = np.zeros((4, 4, 3), dtype=np.uint8)
    out = await _collect(
        handler,
        [
            _binary(
                {
                    "endpoint": "infer",
                    "session_id": "a",
                    "value": 1,
                    "image": _ndarray(image),
                }
            ),
            _binary({"session_id": "a", "value": 2}),
            _binary({"session_id": "b", "value": 3}),
            _binary({"endpoint": "reset"}),
            _binary({"value": 4}),
        ],
    )

    # Handshake first, then one reply per message, in order; the stream ending
    # is the client disconnect, which produces no extra frame.
    assert _decode(out[0]) == POLICY_CONFIG
    replies = [_decode(frame) for frame in out[1:]]
    assert len(replies) == 5
    assert replies[3] == {"status": "reset successful"}
    for reply, value in zip(
        [replies[0], replies[1], replies[2], replies[4]], [1, 2, 3, 4]
    ):
        assert reply["__ndarray__"] is True
        assert reply["shape"] == [2, 3] and reply["dtype"] == "<f4"
        np.testing.assert_array_equal(
            np.frombuffer(reply["data"], dtype="<f4"), np.full(6, value, dtype="<f4")
        )

    infers = [call for call in serving.calls if "session_id" in call]
    # First sighting of a session resets; a repeat does not; the reset command
    # forgets sessions and the session id falls back to "default".
    assert [(c["session_id"], c["reset"]) for c in infers] == [
        ("a", True),
        ("a", False),
        ("b", True),
        ("default", True),
    ]
    # NumPy markers were decoded before the policy saw the observation.
    assert "image" in infers[0]["keys"]


@pytest.mark.asyncio
async def test_error_replies_keep_the_connection_open():
    serving = _FakeServing()
    handler = RobotOpenPIHandler(serving, idle_timeout=None)
    out = await _collect(
        handler,
        [
            {"kind": "binary", "data": b"\xc1 not msgpack"},
            _binary([1, 2, 3]),
            {"kind": "text", "data": b'{"endpoint": "reset"}'},
            {"kind": "binary", "data": b""},
            _binary({"explode": True}),
            _binary({"value": 7}),
        ],
    )
    replies = [_decode(frame) for frame in out[1:]]
    assert replies[0] == {"type": "error", "message": "Invalid request payload"}
    assert replies[1] == {"type": "error", "message": "Invalid request payload"}
    # Text and empty frames are ignored, and a policy failure is not leaked.
    assert replies[2] == {"type": "error", "message": "Internal inference error"}
    assert replies[3]["__ndarray__"] is True
    assert len(replies) == 4


@pytest.mark.asyncio
async def test_payload_delivered_as_integers_is_still_bytes_to_the_policy():
    serving = _FakeServing()
    handler = RobotOpenPIHandler(serving, idle_timeout=None)
    payload = msgspec.msgpack.encode({"value": 5})
    out = await _collect(handler, [{"kind": "binary", "data": list(payload)}])
    assert _decode(out[1])["__ndarray__"] is True


@pytest.mark.asyncio
async def test_idle_timeout_closes_the_connection():
    handler = RobotOpenPIHandler(_FakeServing(), idle_timeout=0.05)
    hold_open = asyncio.Event()
    out = [
        frame
        async for frame in handler.generate(_stream([], hold_open), _FakeContext())
    ]
    assert _decode(out[0]) == POLICY_CONFIG
    assert out[1] == {"kind": "close", "data": b"", "code": 1000}
    assert len(out) == 2


@pytest.mark.asyncio
async def test_closing_the_stream_cancels_an_inference_in_flight():
    serving = _FakeServing()
    serving.block = asyncio.Event()
    handler = RobotOpenPIHandler(serving, idle_timeout=None)
    hold_open = asyncio.Event()
    stream = handler.generate(
        _stream([_binary({"value": 1})], hold_open), _FakeContext()
    )
    assert _decode(await stream.__anext__()) == POLICY_CONFIG
    await serving.started.wait()
    # The frontend drops the stream when the robot disconnects.
    await stream.aclose()
    assert serving.cancelled


@pytest.mark.asyncio
async def test_stream_websocket_frames():
    websocket = StreamWebSocket(
        _stream([{"kind": "text", "data": b"hi"}, {"kind": "close"}])
    )
    await websocket.accept()
    assert await websocket.receive() == {"type": "websocket.receive", "text": "hi"}
    assert await websocket.receive() == {"type": "websocket.disconnect"}

    await websocket.send_json({"type": "error", "code": "unsupported"})
    assert websocket.outbound.get_nowait() == {
        "kind": "text",
        "data": b'{"type":"error","code":"unsupported"}',
    }
    await websocket.close(code=1008, reason="policy")
    assert websocket.outbound.get_nowait() == {
        "kind": "close",
        "data": b"",
        "code": 1008,
        "reason": "policy",
    }
    with pytest.raises(RuntimeError):
        await websocket.send_bytes(b"late")


def test_build_openpi_serving_requires_a_policy(monkeypatch):
    monkeypatch.setattr(
        openpi_serving.ServingRealtimeRobotOpenPI,
        "create_policy_server",
        classmethod(lambda cls, engine_client, model_name=None: None),
    )
    with pytest.raises(ValueError, match="policy_server_config"):
        build_openpi_serving(object(), "not-a-policy")
