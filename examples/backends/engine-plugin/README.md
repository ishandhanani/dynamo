<!--
SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
SPDX-License-Identifier: Apache-2.0
-->

# Engine Plugin Example

Use this example as the template for connecting your own inference engine to Dynamo. Your engine keeps its own API. You write one crate that translates between Dynamo and that API, register it once, and get two ways to serve it:

- **Direct mode (default):** the frontend dials your engine itself. Nothing runs beside the engine.
- **Sidecar mode (optional):** a small binary runs beside your engine and hosts the same plugin in a Dynamo worker, which adds discovery, graceful drain, the worker admission gate, event-plane KV events and engine controls.

```text
toy-engine/   your engine: its own gRPC API (proto/toy/v1/toy.proto), no Dynamo dependency
plugin/       the integration: ToyAdapter (LLMEngine) + register(), depends on dynamo-backend-common
sidecar/      optional: main() = register into a registry, then dynamo_sidecar_common::run_plugins
```

## What Your Engine Needs

- A network API. This example uses gRPC; Dynamo does not prescribe one.
- Token ids in, token ids out. The frontend tokenizes, applies the chat template, detokenizes, and parses tool calls and reasoning.
- A model path the frontend can load the tokenizer from. The engine reports it, and the frontend's `--model-path` replaces it when the path does not exist on the frontend's host.
- KV events are optional. Without them, run a KV router with `--no-router-kv-events` so it predicts each engine's cache from its own routing decisions.

## The Plugin

`plugin/src/lib.rs` is the whole integration:

1. `register` names the engine type (`toy`) and the hosts it supports: direct and sidecar. It takes no parameters (`expect_none`).
2. The factory connects to the engine at `target.url`, asks what it serves (`Info`), and returns the adapter with `target.worker.model_name` set to the reported model. It bounds its own startup, since a host retries it and never cancels it.
3. `ToyAdapter` implements `LLMEngine`. `start` reports the model, block size and context length; `generate` calls `Generate` and streams tokens, ending with a finish reason and checking for cancellation between chunks; `cleanup` releases the client.

## Serve It Directly

Link the plugin into the frontend's engine catalog: point the Python bindings' `dynamo-engine-catalog` dependency at a crate whose `register` calls `dynamo_example_toy_engine_plugin::register`, and rebuild the wheel. Then:

```bash
cargo run -p dynamo-example-toy-engine -- 30001 /path/to/model
python -m dynamo.frontend --direct --direct-backend toy \
  --engine-url http://127.0.0.1:30001
```

## Serve It Through Its Sidecar

```bash
cargo run -p dynamo-example-toy-engine -- 30001 /path/to/model
cargo run -p dynamo-example-toy-engine-sidecar -- --engine-url http://127.0.0.1:30001
python -m dynamo.frontend
```

The sidecar takes `--engine-url` and the common worker flags (`--namespace`, `--component`, `--discovery-backend`, ...), and registers a worker the frontend discovers.

## Test

```bash
cargo test -p dynamo-example-toy-engine-plugin -p dynamo-example-toy-engine-sidecar
cargo test -p dynamo-example-toy-engine-sidecar -p dynamo-sidecar-testkit --test engine_plugin
```

The testkit suite serves the toy engine both ways: through a direct frontend, and through the sidecar binary as a child process.
