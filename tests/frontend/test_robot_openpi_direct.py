# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Exercise the frontend CLI against a standalone WebSocket policy on loopback."""

import asyncio

import aiohttp
import numpy as np
import pytest
from aiohttp import web
from aiohttp.test_utils import TestServer

from tests.robot.openpi_parity.wire import pack, unpack
from tests.utils.managed_process import DynamoFrontendProcess

pytestmark = [pytest.mark.pre_merge, pytest.mark.integration, pytest.mark.gpu_0]


@pytest.mark.asyncio
async def test_direct_openpi_sessions(request, monkeypatch):
    observed = []
    accepting = False
    disconnected = asyncio.Event()
    observation = pack({"state": np.array([3, -1], dtype=np.float32)})
    actions = pack({"actions": np.array([[1, 0]], dtype=np.float32)})

    async def policy(req):
        if not accepting:
            raise web.HTTPServiceUnavailable()
        ws = web.WebSocketResponse()
        await ws.prepare(req)
        await ws.send_bytes(pack({"replica": req.path}))
        async for message in ws:
            observed.append((req.path, message.type, message.data))
            if message.type == aiohttp.WSMsgType.TEXT:
                await ws.send_str("policy error")
                await ws.close(code=1011, message=b"inference failed")
                break
            await ws.send_bytes(actions)
        else:
            disconnected.set()
        return ws

    app = web.Application()
    app.router.add_get("/policy", policy)
    app.router.add_get("/policy/", policy)
    monkeypatch.delenv("NATS_SERVER", raising=False)
    async with TestServer(app) as upstream, aiohttp.ClientSession() as client:
        frontend = DynamoFrontendProcess(
            request,
            frontend_port=0,
            extra_args=[
                "--direct",
                "--direct-backend",
                "openpi",
                "--model-name",
                "arm",
                "--engine-url",
                str(upstream.make_url("/policy").with_scheme("ws")),
                "--engine-url",
                str(upstream.make_url("/policy/").with_scheme("ws")),
            ],
        )
        base = f"http://127.0.0.1:{frontend.http_port}"
        frontend.health_check_urls.append(
            (
                f"{base}/v1/models",
                lambda r: any(m["id"] == "arm" for m in r.json()["data"]),
            )
        )
        route = f"{base}/v1/realtime/robot/openpi"
        with frontend:
            async with asyncio.timeout(10):
                async with client.ws_connect(route + "?model=unknown") as unknown:
                    assert (await unknown.receive_json())["code"] == "unsupported"
                async with client.ws_connect(route) as unavailable:
                    close = await unavailable.receive()
                    assert (close.type, close.data) == (aiohttp.WSMsgType.CLOSE, 1011)
                accepting = True
                async with (
                    client.ws_connect(route) as first,
                    client.ws_connect(route + "?model=arm") as second,
                ):
                    a = unpack(await first.receive_bytes())["replica"]
                    b = unpack(await second.receive_bytes())["replica"]
                    assert {a, b} == {"/policy", "/policy/"}
                    await first.send_bytes(observation)
                    assert await first.receive_bytes() == actions
                    await first.close()
                    await disconnected.wait()
                    await second.send_str("fail")
                    assert await second.receive_str() == "policy error"
                    close = await second.receive()
                    assert (close.type, close.data, close.extra) == (
                        aiohttp.WSMsgType.CLOSE,
                        1011,
                        "inference failed",
                    )
                assert observed == [
                    (a, aiohttp.WSMsgType.BINARY, observation),
                    (b, aiohttp.WSMsgType.TEXT, "fail"),
                ]
