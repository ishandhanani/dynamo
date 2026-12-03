# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""OpenPI robot-policy worker backed by vLLM-Omni.

Serves a ``ModelType.Actions`` model on a bidirectional endpoint. The frontend
route ``/v1/realtime/robot/openpi`` relays each WebSocket message of a robot
connection to this worker as a frame ``{"kind": "binary" | "text", "data":
bytes}`` and writes the frames this worker yields back to the socket.

The OpenPI protocol itself is not reimplemented here. Each connection runs
vLLM-Omni's own ``RobotRealtimeConnection`` (handshake, MessagePack and NumPy
markers, payload limit, idle timeout, session and reset tracking, error
replies) over ``StreamWebSocket``, an adapter that gives the Dynamo stream the
few WebSocket methods that class uses. A client therefore sees the same bytes
it would get from ``vllm serve --omni``.
"""

from __future__ import annotations

import asyncio
import json
import logging
from typing import Any, AsyncGenerator, AsyncIterator

from vllm_omni.entrypoints.openpi.connection import RobotRealtimeConnection
from vllm_omni.entrypoints.openpi.serving import ServingRealtimeRobotOpenPI

from dynamo import prometheus_names
from dynamo._core import Context
from dynamo.common.model_taints import register_model_taint_route
from dynamo.llm import ModelInput, ModelType, WorkerType, register_model
from dynamo.runtime import DistributedRuntime
from dynamo.vllm.main import setup_metrics_collection
from dynamo.vllm.omni.base_handler import BaseOmniHandler

from .args import OmniConfig

logger = logging.getLogger(__name__)

_DISCONNECT = {"type": "websocket.disconnect"}


class StreamWebSocket:
    """The subset of Starlette's ``WebSocket`` that ``RobotRealtimeConnection`` uses.

    Reads come from the Dynamo request stream; writes go to ``outbound``, which
    the endpoint generator drains.
    """

    def __init__(self, request_stream: AsyncIterator[Any]) -> None:
        self._requests = request_stream
        self.outbound: asyncio.Queue[dict[str, Any]] = asyncio.Queue()
        self.closed = False

    async def accept(self) -> None:
        """The frontend has already completed the WebSocket upgrade."""

    async def receive(self) -> dict[str, Any]:
        try:
            frame = await self._requests.__anext__()
        except StopAsyncIteration:
            return _DISCONNECT
        if not isinstance(frame, dict):
            return _DISCONNECT
        kind = frame.get("kind")
        data = frame.get("data") or b""
        if not isinstance(data, bytes):
            # A non-binary request-plane codec delivers the payload as integers.
            data = bytes(data)
        if kind == "binary":
            return {"type": "websocket.receive", "bytes": data}
        if kind == "text":
            return {
                "type": "websocket.receive",
                "text": data.decode("utf-8", "replace"),
            }
        return _DISCONNECT

    async def send_bytes(self, data: bytes) -> None:
        self._send({"kind": "binary", "data": bytes(data)})

    async def send_text(self, data: str) -> None:
        self._send({"kind": "text", "data": data.encode()})

    async def send_json(self, data: Any) -> None:
        # Same serialization as Starlette's ``WebSocket.send_json``.
        await self.send_text(
            json.dumps(data, separators=(",", ":"), ensure_ascii=False)
        )

    async def close(self, code: int = 1000, reason: str | None = None) -> None:
        frame: dict[str, Any] = {"kind": "close", "data": b"", "code": code}
        if reason:
            frame["reason"] = reason
        self._send(frame)
        self.closed = True

    def _send(self, frame: dict[str, Any]) -> None:
        if self.closed:
            raise RuntimeError("robot OpenPI connection is closed")
        self.outbound.put_nowait(frame)


class RobotOpenPIHandler:
    """Bridge Dynamo bidirectional streams to vLLM-Omni's OpenPI serving."""

    def __init__(
        self,
        serving: ServingRealtimeRobotOpenPI,
        idle_timeout: float | None = 30.0,
    ) -> None:
        self.serving = serving
        self.idle_timeout = idle_timeout

    async def generate(
        self, request_stream: AsyncIterator[Any], context: Context
    ) -> AsyncGenerator[dict[str, Any], None]:
        """Serve one robot connection: one stream in, one stream out."""
        websocket = StreamWebSocket(request_stream)
        connection = RobotRealtimeConnection(
            websocket, self.serving, idle_timeout=self.idle_timeout  # type: ignore[arg-type]
        )
        serve = asyncio.create_task(connection.handle_connection())
        try:
            while True:
                next_frame = asyncio.ensure_future(websocket.outbound.get())
                done, _ = await asyncio.wait(
                    {next_frame, serve}, return_when=asyncio.FIRST_COMPLETED
                )
                if next_frame in done:
                    yield next_frame.result()
                    continue
                next_frame.cancel()
                # The connection ended; flush what it wrote on the way out.
                while not websocket.outbound.empty():
                    yield websocket.outbound.get_nowait()
                return
        finally:
            # The client went away (or the worker is shutting down): stop the
            # connection, which aborts an inference still in flight.
            if not serve.done():
                serve.cancel()
            try:
                await serve
            except asyncio.CancelledError:
                pass
            except Exception:
                logger.exception("robot OpenPI connection failed")


def build_openpi_serving(
    engine_client: Any, model_name: str
) -> ServingRealtimeRobotOpenPI:
    """vLLM-Omni's OpenPI serving layer for the loaded policy, or a clear startup error."""
    serving = ServingRealtimeRobotOpenPI.create_policy_server(
        engine_client=engine_client, model_name=model_name
    )
    if serving is None:
        raise ValueError(
            "--openpi needs a robot policy: the diffusion stage's model_config must "
            "provide policy_server_config (pass the policy's deploy config with "
            "--stage-configs-path)."
        )
    return serving


async def init_omni_openpi(
    runtime: DistributedRuntime,
    config: OmniConfig,
    shutdown_endpoints: list,
    shutdown_event: asyncio.Event,
) -> None:
    """Initialize and serve the OpenPI robot-policy Omni worker."""
    generate_endpoint = runtime.endpoint(
        f"{config.namespace}.{config.component}.{config.endpoint}"
    )
    shutdown_endpoints[:] = [generate_endpoint]

    # BaseOmniHandler builds the AsyncOmni engine from the same kwargs the unary
    # Omni worker uses; only its engine_client is needed here.
    base = BaseOmniHandler(
        runtime=runtime,
        config=config,
        default_sampling_params={},
        shutdown_event=shutdown_event,
    )
    model_name = config.served_model_name or config.model
    idle_timeout = config.robot_openpi_idle_timeout or None
    try:
        handler = RobotOpenPIHandler(
            build_openpi_serving(base.engine_client, model_name),
            idle_timeout=idle_timeout,
        )
        logger.info(
            "OpenPI robot-policy worker initialized for model: %s", config.model
        )

        setup_metrics_collection(config, generate_endpoint, logger)

        if config.engine_args.data_parallel_rank:
            logger.info(
                "Non-leader DP rank %d; skipping endpoint registration",
                config.engine_args.data_parallel_rank,
            )
            await shutdown_event.wait()
            return

        register_model_taint_route(runtime, generate_endpoint)
        await register_model(
            ModelInput.Text,
            ModelType.Actions,
            generate_endpoint,
            config.model,
            config.served_model_name,
            # The whole policy pipeline sits behind this one endpoint.
            worker_type=WorkerType.Aggregated,
            needs=[],
        )

        logger.info("Starting to serve OpenPI robot-policy endpoint...")
        # No health_check_payload: bidirectional endpoints do not support
        # canary probes yet (see serve_bidirectional_endpoint).
        await generate_endpoint.serve_bidirectional_endpoint(
            handler.generate,
            graceful_shutdown=True,
            metrics_labels=[
                (prometheus_names.labels.MODEL, model_name),
                (prometheus_names.labels.MODEL_NAME, model_name),
            ],
        )
    except Exception as e:
        logger.error("OpenPI robot-policy worker failed: %s", e)
        raise
    finally:
        logger.debug("Cleaning up OpenPI robot-policy worker")
        base.cleanup()
