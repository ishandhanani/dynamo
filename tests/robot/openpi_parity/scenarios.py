# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Scripted OpenPI conversations replayed against two servers.

A scenario is a list of connections; each connection is a list of steps:

- ``("bin", bytes)`` / ``("text", str)``: send one frame.
- ``("recv", n, timeout_s)``: wait for ``n`` more server frames.
- ``("sleep", seconds)``
- ``("wait_close", timeout_s)``: wait for the server to close the socket.
- ``("abort",)``: drop the TCP connection without a close handshake.

Connections of one scenario run concurrently when ``concurrent`` is set,
otherwise in order. Every connection implicitly starts by receiving the
handshake frame.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import numpy as np

from .wire import pack

INFER_TIMEOUT = 120.0
IMAGE_KEYS = (
    "observation/wrist_image_left",
    "observation/exterior_image_1_left",
    "observation/exterior_image_2_left",
)


def make_obs(
    seed: int,
    *,
    image_hw: tuple[int, int] = (540, 640),
    prompt: str = "pick up the banana and place it in the bowl",
) -> dict[str, Any]:
    """A deterministic DROID-shaped observation for the Cosmos3 policy."""
    rng = np.random.default_rng(seed)
    obs: dict[str, Any] = {"prompt": prompt}
    for key in IMAGE_KEYS:
        obs[key] = rng.integers(0, 256, size=(*image_hw, 3), dtype=np.uint8)
    obs["observation/joint_position"] = rng.uniform(-1.0, 1.0, size=(7,)).astype(
        np.float32
    )
    obs["observation/gripper_position"] = rng.uniform(0.0, 1.0, size=(1,)).astype(
        np.float32
    )
    return obs


def infer(
    obs_seed: int,
    *,
    seed: int | None = 1234,
    session_id: str | None = None,
    endpoint: str | None = "infer",
    legacy: bool = False,
    extra: dict[str, Any] | None = None,
    image_hw: tuple[int, int] = (540, 640),
) -> tuple:
    msg = make_obs(obs_seed, image_hw=image_hw)
    if endpoint is not None:
        msg["endpoint"] = endpoint
    if session_id is not None:
        msg["session_id"] = session_id
    if seed is not None:
        msg["seed"] = seed
    if extra:
        msg.update(extra)
    return ("bin", pack(msg, legacy=legacy))


RECV = ("recv", 1, INFER_TIMEOUT)
RESET = ("bin", pack({"endpoint": "reset"}))


@dataclass
class Scenario:
    name: str
    connections: list[list[tuple]]
    concurrent: bool = False
    # Query string appended to the candidate/oracle URL (e.g. "?model=x").
    notes: str = ""
    slow: bool = False
    tags: set[str] = field(default_factory=set)


def build_scenarios(image_hw: tuple[int, int] = (540, 640)) -> list[Scenario]:
    def inf(*args: Any, **kwargs: Any) -> tuple:
        return infer(*args, image_hw=image_hw, **kwargs)

    missing_prompt = make_obs(3, image_hw=image_hw)
    del missing_prompt["prompt"]
    complex_obs = make_obs(4, image_hw=image_hw)
    complex_obs["observation/joint_position"] = np.zeros((7,), dtype=np.complex64)

    scenarios = [
        Scenario("01_handshake", [[]]),
        Scenario("02_infer_openpi_markers", [[inf(1), RECV]]),
        Scenario("03_infer_legacy_markers", [[inf(1, legacy=True), RECV]]),
        Scenario("04_infer_no_endpoint_key", [[inf(1, endpoint=None), RECV]]),
        Scenario("05_reset", [[RESET, RECV]]),
        Scenario(
            "06_session_sequence",
            [
                [
                    inf(1, session_id="a"),
                    RECV,
                    inf(2, session_id="a"),
                    RECV,
                    inf(1, session_id="b"),
                    RECV,
                    inf(2, session_id="a"),
                    RECV,
                    RESET,
                    RECV,
                    inf(1, session_id="a"),
                    RECV,
                    inf(2),
                    RECV,
                ]
            ],
        ),
        Scenario(
            "07_same_seed_repeat", [[inf(5, seed=99), RECV, inf(5, seed=99), RECV]]
        ),
        Scenario(
            "08_unseeded_shape_only", [[inf(5, seed=None), RECV]], tags={"unseeded"}
        ),
        Scenario(
            "09_num_samples_rejected",
            [[inf(1, extra={"sampling_params": {"n": 2}}), RECV, inf(1), RECV]],
        ),
        Scenario(
            "10_num_inference_steps",
            [[inf(1, extra={"sampling_params": {"num_inference_steps": 2}}), RECV]],
        ),
        Scenario(
            "11_invalid_payloads",
            [
                [
                    ("bin", b"\xc1\xff\x00garbage"),
                    RECV,
                    ("bin", pack([1, 2, 3])),
                    RECV,
                    ("bin", pack("just a string")),
                    RECV,
                    ("bin", pack(complex_obs)),
                    RECV,
                    inf(1),
                    RECV,
                ]
            ],
        ),
        Scenario(
            "12_pipeline_rejects_obs",
            [
                [
                    ("bin", pack(missing_prompt)),
                    RECV,
                    ("bin", pack({"endpoint": "infer"})),
                    RECV,
                    inf(1),
                    RECV,
                ]
            ],
        ),
        Scenario(
            "13_ignored_frames",
            [
                [
                    ("text", '{"endpoint": "reset"}'),
                    ("text", "hello"),
                    ("sleep", 1.0),
                    inf(1),
                    RECV,
                ]
            ],
        ),
        Scenario(
            "14_unknown_endpoint_is_infer",
            [[inf(1, endpoint="something-else"), RECV]],
        ),
        Scenario(
            "15_abort_mid_infer_then_reconnect",
            [[inf(1), ("sleep", 0.05), ("abort",)], [("sleep", 3.0), inf(2), RECV]],
        ),
        Scenario(
            "16_four_concurrent_sessions",
            [
                [
                    inf(10 + i, session_id=f"robot-{i}", seed=100 + i),
                    RECV,
                    inf(20 + i, session_id=f"robot-{i}", seed=200 + i),
                    RECV,
                ]
                for i in range(4)
            ],
            concurrent=True,
        ),
        Scenario(
            "17_pipelined_requests",
            [
                [
                    inf(1, seed=1),
                    inf(2, seed=2),
                    inf(3, seed=3),
                    ("recv", 3, 3 * INFER_TIMEOUT),
                ]
            ],
        ),
        Scenario(
            "18_oversize_payload",
            [
                [
                    ("bin", b"\x00" * (64 * 1024 * 1024 + 1024)),
                    ("recv", 1, 60.0),
                    inf(1),
                    RECV,
                ]
            ],
            notes="payload over the 64 MiB OpenPI limit",
            slow=True,
        ),
        Scenario(
            "19_idle_close",
            [[inf(1), RECV, ("wait_close", 45.0)]],
            notes="server closes an idle connection (default 30 s)",
            slow=True,
        ),
    ]
    return scenarios
