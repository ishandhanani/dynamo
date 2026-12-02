# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""OpenPI robot-policy worker driven by a mock policy, for the bridge e2e.

Serves the real ``RobotOpenPIHandler`` (and therefore vLLM-Omni's own
``RobotRealtimeConnection``) but backs it with a fake policy that summarizes
the observation it received. This exercises the full bridge — frontend
``/v1/realtime/robot/openpi`` -> PushRouter -> Python engine -> handler —
without a GPU or model download.
"""

from __future__ import annotations

import asyncio
from types import SimpleNamespace
from typing import Any

import numpy as np
import uvloop

from dynamo.llm import ModelInput, ModelType, WorkerType, register_model
from dynamo.runtime import DistributedRuntime
from dynamo.vllm.omni.openpi_handler import RobotOpenPIHandler
from tests.frontend.test_robot_openpi_bridge import (
    ENDPOINT_PATH,
    IDLE_TIMEOUT_S,
    MODEL_NAME,
    POLICY_CONFIG,
)


class _MockPolicyServing:
    """Stands in for ``ServingRealtimeRobotOpenPI`` with a deterministic policy."""

    def __init__(self) -> None:
        self.policy_server_config = SimpleNamespace(to_dict=lambda: dict(POLICY_CONFIG))
        # Whether every frame payload reached Python as ``bytes`` (not a list of
        # integers, which a non-binary request-plane codec would produce).
        self.payloads_were_bytes = True

    def reset(self, obs: dict) -> None:
        pass

    async def infer(self, obs: dict, *, session_id: str, reset: bool) -> dict[str, Any]:
        if obs.get("explode"):
            raise RuntimeError("mock policy failure")
        image = np.asarray(obs["image"])
        return {
            "actions": np.array(
                [
                    float(image.astype(np.uint64).sum() % 1_000_003),
                    float(image.size),
                    float(reset),
                    float(self.payloads_were_bytes),
                ],
                dtype=np.float32,
            ),
            "session": np.frombuffer(session_id.encode(), dtype=np.uint8).copy(),
        }


async def main() -> None:
    """Register and serve the mock policy worker with an explicit ZMQ event plane."""
    # Pass event_plane explicitly: DYN_EVENT_PLANE alone does not stop an ambient
    # NATS_SERVER from forcing a NATS connection that retries for up to 120s.
    runtime = DistributedRuntime(
        asyncio.get_running_loop(), "file", "tcp", event_plane="zmq"
    )
    endpoint = runtime.endpoint(ENDPOINT_PATH)
    serving = _MockPolicyServing()
    handler = RobotOpenPIHandler(serving, idle_timeout=IDLE_TIMEOUT_S)  # type: ignore[arg-type]

    async def generate(request_stream, context):
        async def checked():
            async for frame in request_stream:
                if not isinstance(frame.get("data"), bytes):
                    serving.payloads_were_bytes = False
                yield frame

        async for frame in handler.generate(checked(), context):
            yield frame

    await register_model(
        ModelInput.Text,
        ModelType.Actions,
        endpoint,
        MODEL_NAME,
        model_name=MODEL_NAME,
        worker_type=WorkerType.Aggregated,
    )
    await endpoint.serve_bidirectional_endpoint(generate)


if __name__ == "__main__":
    uvloop.run(main())
