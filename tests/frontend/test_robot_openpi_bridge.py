# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""
End-to-end WebSocket test for the OpenPI robot-policy bridge.

A launched ``dynamo.frontend`` discovers a mock-policy worker (the real
``RobotOpenPIHandler`` running vLLM-Omni's ``RobotRealtimeConnection`` over a
fake policy) and installs an action PushRouter to it. A WebSocket client
connects to ``/v1/realtime/robot/openpi`` and speaks the OpenPI protocol:
binary MessagePack frames with NumPy markers. No GPU or model download.

Parity of real action outputs against a live ``vllm serve --omni`` is checked
by the harness in ``tests/robot/openpi_parity``; this test covers the bridge
itself (binary relay, payload integrity, idle close, model selection). The
16 MiB message limit is covered by the route's unit tests and the harness.

Discovery uses the file backend (``DYN_FILE_KV``) and the tcp request plane, so
the two processes coordinate without etcd or nats. Mirrors
``test_realtime_omni_bridge.py``.
"""

from __future__ import annotations

import asyncio
import logging
import tempfile
import time

import aiohttp
import numpy as np
import pytest
import requests

from tests.robot.openpi_parity.wire import pack, unpack
from tests.utils.managed_process import DynamoFrontendProcess, ManagedProcess
from tests.utils.port_utils import ServicePorts
from tests.utils.vllm_omni import vllm_omni_skip_reason

if _omni_skip_reason := vllm_omni_skip_reason():
    pytest.skip(_omni_skip_reason, allow_module_level=True)

logger = logging.getLogger(__name__)

# Shared with the worker module (robot_openpi_mock_worker.py imports these).
MODEL_NAME = "openpi-mock-policy"
ENDPOINT_PATH = "test_openpi_ws_e2e.policy.generate"
POLICY_CONFIG = {
    "image_resolution": [540, 640],
    "n_external_cameras": 2,
    "needs_session_id": True,
    "action_space": "joint_position",
}
IDLE_TIMEOUT_S = 2.0
ROUTE = "/v1/realtime/robot/openpi"

pytestmark = [
    pytest.mark.pre_merge,
    pytest.mark.integration,
    pytest.mark.vllm,
    pytest.mark.multimodal,
    pytest.mark.gpu_0,
]


class RobotOpenPIMockWorkerProcess(ManagedProcess):
    """Launch the mock-policy worker; ready once the frontend lists it."""

    def __init__(self, request, *, frontend_port: int) -> None:
        super().__init__(
            command=["python3", "-m", "tests.frontend.robot_openpi_mock_worker"],
            health_check_urls=[
                (f"http://localhost:{frontend_port}/v1/models", self._model_listed)
            ],
            timeout=60,
            display_output=True,
            terminate_all_matching_process_names=False,
            straggler_commands=["-m tests.frontend.robot_openpi_mock_worker"],
            log_dir=f"{request.node.name}_robot_openpi_worker",
        )

    @staticmethod
    def _model_listed(response: requests.Response) -> bool:
        try:
            if response.status_code != 200:
                return False
            data = response.json()
        except (ValueError, KeyError):
            return False
        return any(model.get("id") == MODEL_NAME for model in data.get("data", []))


@pytest.fixture(scope="function")
def openpi_frontend(request, monkeypatch, dynamo_dynamic_ports: ServicePorts):
    """Launch the frontend + mock-policy worker; yield the frontend port."""
    frontend_port = dynamo_dynamic_ports.frontend_port
    with tempfile.TemporaryDirectory(prefix="dyn_openpi_kv_") as file_kv:
        monkeypatch.setenv("DYN_FILE_KV", file_kv)
        # An ambient NATS_SERVER would force a NATS connection the fixture never
        # starts; the event plane is passed explicitly for the same reason.
        monkeypatch.delenv("NATS_SERVER", raising=False)
        with DynamoFrontendProcess(
            request,
            frontend_port=frontend_port,
            extra_args=[
                "--discovery-backend",
                "file",
                "--request-plane",
                "tcp",
                "--event-plane",
                "zmq",
            ],
            terminate_all_matching_process_names=False,
        ):
            with RobotOpenPIMockWorkerProcess(request, frontend_port=frontend_port):
                yield frontend_port


def _observation(seed: int, **extra) -> bytes:
    image = np.random.default_rng(seed).integers(
        0, 256, size=(540, 640, 3), dtype=np.uint8
    )
    return pack({"image": image, **extra})


def _expected_checksum(seed: int) -> float:
    image = np.random.default_rng(seed).integers(
        0, 256, size=(540, 640, 3), dtype=np.uint8
    )
    return float(np.float32(float(image.astype(np.uint64).sum() % 1_000_003)))


async def _recv_binary(ws: aiohttp.ClientWebSocketResponse, timeout_s: float = 10.0):
    msg = await asyncio.wait_for(ws.receive(), timeout=timeout_s)
    assert msg.type is aiohttp.WSMsgType.BINARY, f"unexpected frame {msg.type!r}"
    return unpack(msg.data)


def _connect(session: aiohttp.ClientSession, port: int, query: str = ""):
    return session.ws_connect(
        f"ws://127.0.0.1:{port}{ROUTE}{query}", max_msg_size=0, autoping=True
    )


@pytest.mark.asyncio
async def test_handshake_and_inference_round_trip(openpi_frontend):
    async with aiohttp.ClientSession() as session, _connect(
        session, openpi_frontend
    ) as ws:
        # The policy config arrives first, before the client sends anything.
        assert await _recv_binary(ws) == POLICY_CONFIG

        # ~1 MB of image bytes must reach the policy intact, as bytes.
        await ws.send_bytes(_observation(1, session_id="robot-7"))
        reply = await _recv_binary(ws)
        checksum, size, reset, payload_was_bytes = reply["actions"].tolist()
        assert reply["actions"].dtype == np.float32
        assert checksum == _expected_checksum(1)
        assert size == 540 * 640 * 3
        assert reset == 1.0, "first observation of a session resets the policy"
        assert payload_was_bytes == 1.0
        assert reply["session"].tobytes() == b"robot-7"

        # Same session again: no reset. Explicit reset: next inference resets.
        await ws.send_bytes(_observation(2, session_id="robot-7"))
        assert (await _recv_binary(ws))["actions"][2] == 0.0
        await ws.send_bytes(pack({"endpoint": "reset"}))
        assert await _recv_binary(ws) == {"status": "reset successful"}
        await ws.send_bytes(_observation(2, session_id="robot-7"))
        assert (await _recv_binary(ws))["actions"][2] == 1.0


@pytest.mark.asyncio
async def test_error_replies_keep_the_connection_usable(openpi_frontend):
    async with aiohttp.ClientSession() as session, _connect(
        session, openpi_frontend
    ) as ws:
        await _recv_binary(ws)
        await ws.send_bytes(b"\xc1 not msgpack")
        assert await _recv_binary(ws) == {
            "type": "error",
            "message": "Invalid request payload",
        }
        # Text frames are not observations and get no reply.
        await ws.send_str('{"endpoint": "reset"}')
        await ws.send_bytes(_observation(3, explode=True))
        assert await _recv_binary(ws) == {
            "type": "error",
            "message": "Internal inference error",
        }
        await ws.send_bytes(_observation(3))
        assert (await _recv_binary(ws))["actions"][0] == _expected_checksum(3)


@pytest.mark.asyncio
async def test_idle_connection_is_closed_by_the_worker(openpi_frontend):
    async with aiohttp.ClientSession() as session, _connect(
        session, openpi_frontend
    ) as ws:
        await _recv_binary(ws)
        started = time.monotonic()
        msg = await asyncio.wait_for(ws.receive(), timeout=IDLE_TIMEOUT_S + 10)
        assert msg.type is aiohttp.WSMsgType.CLOSE
        assert msg.data == 1000 and not msg.extra
        assert time.monotonic() - started >= IDLE_TIMEOUT_S - 0.2


@pytest.mark.asyncio
async def test_model_selection(openpi_frontend):
    async with aiohttp.ClientSession() as session:
        async with _connect(session, openpi_frontend, f"?model={MODEL_NAME}") as ws:
            assert await _recv_binary(ws) == POLICY_CONFIG

        # An unknown policy gets the reference server's "not available" reply.
        async with _connect(session, openpi_frontend, "?model=no-such-policy") as ws:
            msg = await asyncio.wait_for(ws.receive(), timeout=5)
            assert msg.type is aiohttp.WSMsgType.TEXT
            assert (
                msg.data
                == '{"type":"error","error":"Robot policy not available","code":"unsupported"}'
            )
            msg = await asyncio.wait_for(ws.receive(), timeout=5)
            assert msg.type is aiohttp.WSMsgType.CLOSE and msg.data == 1000
