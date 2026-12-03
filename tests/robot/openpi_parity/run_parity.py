# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Replay OpenPI scenarios against two servers and diff every server frame.

Usage::

    python -m tests.robot.openpi_parity.run_parity \
        --a ws://127.0.0.1:8091/v1/realtime/robot/openpi \
        --b ws://127.0.0.1:8000/v1/realtime/robot/openpi

``--a`` is the reference (vLLM-Omni); ``--b`` is the candidate (Dynamo). Run
with ``--a`` and ``--b`` pointing at the same reference to measure the
nondeterminism floor the candidate has to meet.
"""

from __future__ import annotations

import argparse
import asyncio
import json
import sys
import time
from collections import Counter
from dataclasses import asdict, dataclass, field
from typing import Any

import numpy as np
import websockets
from websockets.exceptions import ConnectionClosed

from .scenarios import Scenario, build_scenarios
from .wire import unpack

HANDSHAKE_TIMEOUT = 30.0


@dataclass
class Frame:
    kind: str  # "binary" | "text" | "close" | "timeout" | "connect_error"
    data: bytes = b""
    code: int | None = None
    reason: str = ""
    latency_s: float | None = None


@dataclass
class Mismatch:
    scenario: str
    conn: int
    frame_idx: int
    what: str
    detail: dict[str, Any] = field(default_factory=dict)

    def fingerprint(self) -> str:
        keys = ("kind_a", "kind_b", "path", "code_a", "code_b", "field")
        parts = [self.what] + [
            f"{k}={self.detail[k]}" for k in keys if k in self.detail
        ]
        return " ".join(parts)


async def _recv_frame(ws: Any, timeout: float, sent_at: float | None) -> Frame:
    try:
        msg = await asyncio.wait_for(ws.recv(), timeout)
    except asyncio.TimeoutError:
        return Frame("timeout")
    except ConnectionClosed as exc:
        rcvd = exc.rcvd
        return Frame(
            "close",
            code=rcvd.code if rcvd else None,
            reason=rcvd.reason if rcvd else "",
        )
    latency = None if sent_at is None else time.perf_counter() - sent_at
    if isinstance(msg, str):
        return Frame("text", msg.encode(), latency_s=latency)
    return Frame("binary", bytes(msg), latency_s=latency)


async def run_connection(url: str, steps: list[tuple]) -> list[Frame]:
    frames: list[Frame] = []
    try:
        ws = await websockets.connect(
            url, max_size=None, open_timeout=30, ping_interval=None
        )
    except Exception as exc:  # noqa: BLE001 - recorded as a frame so it can be diffed
        return [Frame("connect_error", reason=type(exc).__name__)]
    sent_at: float | None = None
    try:
        frames.append(await _recv_frame(ws, HANDSHAKE_TIMEOUT, None))
        for step in steps:
            op = step[0]
            if op == "bin" or op == "text":
                try:
                    await ws.send(step[1])
                except ConnectionClosed as exc:
                    rcvd = exc.rcvd
                    frames.append(
                        Frame(
                            "close",
                            code=rcvd.code if rcvd else None,
                            reason=rcvd.reason if rcvd else "",
                        )
                    )
                    return frames
                sent_at = time.perf_counter()
            elif op == "recv":
                for _ in range(step[1]):
                    frame = await _recv_frame(ws, step[2], sent_at)
                    frames.append(frame)
                    if frame.kind in ("close", "timeout"):
                        return frames
            elif op == "sleep":
                await asyncio.sleep(step[1])
            elif op == "wait_close":
                started = time.perf_counter()
                frame = await _recv_frame(ws, step[1], None)
                if frame.kind == "close":
                    frame.latency_s = time.perf_counter() - started
                frames.append(frame)
                return frames
            elif op == "abort":
                ws.transport.abort()
                return frames
            else:
                raise ValueError(f"unknown step {op!r}")
    finally:
        try:
            await asyncio.wait_for(ws.close(), 5)
        except Exception:  # noqa: BLE001
            pass
    return frames


async def run_scenario(url: str, scenario: Scenario) -> list[list[Frame]]:
    if scenario.concurrent:
        return list(
            await asyncio.gather(
                *(run_connection(url, steps) for steps in scenario.connections)
            )
        )
    return [await run_connection(url, steps) for steps in scenario.connections]


def _walk(a: Any, b: Any, path: str, out: list[dict[str, Any]]) -> None:
    if isinstance(a, dict) and isinstance(b, dict):
        if set(a) != set(b):
            out.append(
                {
                    "path": path or "/",
                    "field": "keys",
                    "a": sorted(map(str, a)),
                    "b": sorted(map(str, b)),
                }
            )
            return
        for key in a:
            _walk(a[key], b[key], f"{path}/{key}", out)
    elif isinstance(a, np.ndarray) and isinstance(b, np.ndarray):
        if a.dtype != b.dtype or a.shape != b.shape:
            out.append(
                {
                    "path": path or "/",
                    "field": "dtype/shape",
                    "a": f"{a.dtype}{a.shape}",
                    "b": f"{b.dtype}{b.shape}",
                }
            )
        elif not np.array_equal(a, b, equal_nan=True):
            err = np.abs(a.astype(np.float64) - b.astype(np.float64))
            out.append(
                {
                    "path": path or "/",
                    "field": "values",
                    "max_abs_err": float(err.max()),
                    "n_diff": int((err > 0).sum()),
                    "size": int(a.size),
                }
            )
    elif (
        isinstance(a, (list, tuple))
        and isinstance(b, (list, tuple))
        and len(a) == len(b)
    ):
        for i, (x, y) in enumerate(zip(a, b)):
            _walk(x, y, f"{path}[{i}]", out)
    elif type(a) is not type(b) or a != b:
        out.append(
            {
                "path": path or "/",
                "field": "value",
                "a": repr(a)[:120],
                "b": repr(b)[:120],
            }
        )


def _first_diff(a: bytes, b: bytes) -> int:
    n = min(len(a), len(b))
    for i in range(n):
        if a[i] != b[i]:
            return i
    return n


def describe(frame: Frame) -> str:
    if frame.kind == "binary":
        try:
            decoded = unpack(frame.data)
        except Exception:  # noqa: BLE001
            return f"binary[{len(frame.data)}] <undecodable>"
        if isinstance(decoded, np.ndarray):
            return f"binary[{len(frame.data)}] ndarray {decoded.dtype}{decoded.shape}"
        if isinstance(decoded, dict):
            parts = []
            for key, value in decoded.items():
                if isinstance(value, np.ndarray):
                    parts.append(f"{key}:{value.dtype}{value.shape}")
                else:
                    parts.append(f"{key}={value!r}"[:80])
            return f"binary[{len(frame.data)}] {{{', '.join(parts)}}}"
        return f"binary[{len(frame.data)}] {decoded!r}"[:160]
    if frame.kind == "text":
        return f"text {frame.data.decode(errors='replace')[:160]}"
    if frame.kind == "close":
        return f"close code={frame.code} reason={frame.reason!r}"
    return frame.kind + (f" {frame.reason}" if frame.reason else "")


def diff_scenario(
    scenario: Scenario, a: list[list[Frame]], b: list[list[Frame]], *, shape_only: bool
) -> list[Mismatch]:
    out: list[Mismatch] = []
    for conn, (fa, fb) in enumerate(zip(a, b)):
        if len(fa) != len(fb):
            out.append(
                Mismatch(
                    scenario.name,
                    conn,
                    min(len(fa), len(fb)),
                    "frame_count",
                    {"a": [describe(f) for f in fa], "b": [describe(f) for f in fb]},
                )
            )
        for idx, (x, y) in enumerate(zip(fa, fb)):
            if x.kind != y.kind:
                out.append(
                    Mismatch(
                        scenario.name,
                        conn,
                        idx,
                        "frame_kind",
                        {
                            "kind_a": x.kind,
                            "kind_b": y.kind,
                            "a": describe(x),
                            "b": describe(y),
                        },
                    )
                )
                continue
            if x.kind == "close":
                if x.code != y.code or x.reason != y.reason:
                    out.append(
                        Mismatch(
                            scenario.name,
                            conn,
                            idx,
                            "close",
                            {
                                "code_a": x.code,
                                "code_b": y.code,
                                "reason_a": x.reason,
                                "reason_b": y.reason,
                            },
                        )
                    )
                continue
            if x.data == y.data:
                continue
            if x.kind == "text":
                out.append(
                    Mismatch(
                        scenario.name,
                        conn,
                        idx,
                        "text",
                        {
                            "a": x.data.decode(errors="replace")[:300],
                            "b": y.data.decode(errors="replace")[:300],
                        },
                    )
                )
                continue
            try:
                da, db = unpack(x.data), unpack(y.data)
            except Exception as exc:  # noqa: BLE001
                out.append(
                    Mismatch(
                        scenario.name, conn, idx, "undecodable", {"error": repr(exc)}
                    )
                )
                continue
            diffs: list[dict[str, Any]] = []
            _walk(da, db, "", diffs)
            if shape_only:
                diffs = [d for d in diffs if d["field"] != "values"]
                if not diffs:
                    continue
            if not diffs:
                # Same decoded content, different bytes: an encoding difference.
                out.append(
                    Mismatch(
                        scenario.name,
                        conn,
                        idx,
                        "encoding",
                        {
                            "len_a": len(x.data),
                            "len_b": len(y.data),
                            "first_diff_byte": _first_diff(x.data, y.data),
                        },
                    )
                )
            for d in diffs:
                out.append(
                    Mismatch(
                        scenario.name,
                        conn,
                        idx,
                        "payload",
                        {
                            **d,
                            "len_a": len(x.data),
                            "len_b": len(y.data),
                            "first_diff_byte": _first_diff(x.data, y.data),
                        },
                    )
                )
    return out


async def amain(args: argparse.Namespace) -> int:
    handshake = await run_connection(args.a, [])
    image_hw = (540, 640)
    if handshake and handshake[0].kind == "binary":
        cfg = unpack(handshake[0].data)
        if isinstance(cfg, dict) and "image_resolution" in cfg:
            image_hw = tuple(int(v) for v in cfg["image_resolution"])  # type: ignore[assignment]
        print(f"reference handshake: {cfg}")
    scenarios = build_scenarios(image_hw)
    if args.only:
        scenarios = [
            s for s in scenarios if any(s.name.startswith(p) for p in args.only)
        ]
    if args.skip_slow:
        scenarios = [s for s in scenarios if not s.slow]

    all_mismatches: list[Mismatch] = []
    report: list[dict[str, Any]] = []
    for scenario in scenarios:
        started = time.perf_counter()
        if args.parallel_servers:
            fa, fb = await asyncio.gather(
                run_scenario(args.a, scenario), run_scenario(args.b, scenario)
            )
        else:
            fa = await run_scenario(args.a, scenario)
            fb = await run_scenario(args.b, scenario)
        mismatches = diff_scenario(
            scenario, fa, fb, shape_only="unseeded" in scenario.tags
        )
        all_mismatches.extend(mismatches)
        status = "OK  " if not mismatches else "DIFF"
        print(
            f"{status} {scenario.name:38s} {time.perf_counter() - started:6.1f}s  {len(mismatches)} mismatch(es)"
        )
        if args.verbose or mismatches:
            for conn, (xa, xb) in enumerate(zip(fa, fb)):
                for idx in range(max(len(xa), len(xb))):
                    da = describe(xa[idx]) if idx < len(xa) else "-"
                    db = describe(xb[idx]) if idx < len(xb) else "-"
                    mark = " " if da == db else "!"
                    print(f"   {mark} c{conn} f{idx}  A: {da}")
                    if da != db:
                        print(f"   {mark} c{conn} f{idx}  B: {db}")
        report.append(
            {
                "scenario": scenario.name,
                "mismatches": [asdict(m) for m in mismatches],
                "latency_a": [[f.latency_s for f in conn] for conn in fa],
                "latency_b": [[f.latency_s for f in conn] for conn in fb],
                "frames_a": [[describe(f) for f in conn] for conn in fa],
                "frames_b": [[describe(f) for f in conn] for conn in fb],
            }
        )

    groups = Counter(m.fingerprint() for m in all_mismatches)
    print(
        f"\n{len(scenarios)} scenarios, {len(all_mismatches)} mismatches, {len(groups)} fingerprint group(s)"
    )
    for fingerprint, count in groups.most_common():
        example = next(m for m in all_mismatches if m.fingerprint() == fingerprint)
        print(f"  [{count}x] {fingerprint}")
        print(
            f"        e.g. {example.scenario} c{example.conn} f{example.frame_idx}: {json.dumps(example.detail)[:400]}"
        )
    if args.report:
        with open(args.report, "w") as fh:
            json.dump({"a": args.a, "b": args.b, "scenarios": report}, fh, indent=1)
    return 1 if all_mismatches else 0


def main() -> None:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument(
        "--a", required=True, help="reference WebSocket URL (vLLM-Omni)"
    )
    parser.add_argument("--b", required=True, help="candidate WebSocket URL (Dynamo)")
    parser.add_argument("--only", nargs="*", help="scenario name prefixes to run")
    parser.add_argument("--skip-slow", action="store_true")
    parser.add_argument(
        "--parallel-servers", action="store_true", help="drive A and B at the same time"
    )
    parser.add_argument("--report", help="write a JSON report here")
    parser.add_argument("-v", "--verbose", action="store_true")
    sys.exit(asyncio.run(amain(parser.parse_args())))


if __name__ == "__main__":
    main()
