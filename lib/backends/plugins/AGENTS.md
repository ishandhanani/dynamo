<!--
SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
SPDX-License-Identifier: Apache-2.0
-->

# Engine plugins: Agent Guide

An engine plugin connects Dynamo to an inference engine that runs in its own process. It follows the router plugin layout (`lib/router/plugins/`): one API module, a crate of shipped plugins, and an empty catalog slot that a custom image replaces.

| Path | Crate | Contents |
|------|-------|----------|
| `../common/src/plugins.rs` | `dynamo-backend-common` | The plugin API: `EnginePluginRegistry`, `EngineProvider`, `EngineFactory`, `EngineTarget`, `EngineHost`, `EngineParameters`. `plugins::host` holds what only a host names. |
| `builtin/` | `dynamo-engine-plugins` | `register` and `default_registry`: lists the engine types Dynamo ships. Each engine owns its `register` in its own crate (`dynamo_sglang::plugin`). |
| `catalog/` | `dynamo-engine-catalog` | The catalog slot. Its `register` is empty; a custom image replaces this crate to add engine types. |

```text
plugin crate: register(&mut EnginePluginRegistry)
  "name" -> EngineProvider(&EngineParameters) -> EngineFactory(EngineTarget) -> (EngineKind, WorkerConfig)
                                                     |                                   |
                                      --direct frontend (default)          dynamo-plugin-sidecar --engine name
                                      serve_direct_engines                 Worker: KV events, metrics, admission,
                                                                           drain, /engine/* routes
```

## Writing an engine plugin

1. Create a library crate that depends on `dynamo-backend-common` only, and import `dynamo_backend_common::plugins::*`. Do not import `plugins::host`.
2. Implement one engine trait: `LLMEngine` (token in, token out), `RawEngine` (JSON in, JSON out), or the experimental `ActionEngine` (bidirectional frames, direct mode only). The trait contracts are in [`../common/AGENTS.md`](../common/AGENTS.md); run the conformance kit (`testing` feature) against an `LLMEngine`.
3. Add `pub fn register(registry: &mut EnginePluginRegistry) -> Result<(), EnginePluginRegistryError>`. Its provider parses `EngineParameters` (`expect_none()`, or `deserialize` into a struct with `#[serde(deny_unknown_fields)]`) and returns an `EngineFactory`. `lib/backends/sglang/src/plugin.rs` is the reference.
4. The factory builds one engine per `EngineTarget`: parse `target.url`, connect, and return the `EngineKind` with `target.worker` updated from what the engine reports. Branch on `target.host` only for what depends on the process the engine is hosted in, such as an address a peer dials.
5. Link it: add its `register` to `builtin/src/lib.rs` for an engine Dynamo ships, or to a replacement catalog crate for a private image.

The same plugin serves both hosts. `--direct --direct-backend <name> --engine-url <url>` on the frontend is the default. `dynamo-plugin-sidecar --engine <name> --engine-url <url>` (or `dynamo-sidecar plugin ...`) hosts it in a worker for the services a worker adds.

## Rules

- **Names are unique.** A name that is already registered fails (`Duplicate`). The shipped engines register before the catalog, so a catalog cannot replace one.
- **The factory bounds its own startup.** Hosts call it on every probe and never cancel it. Return a typed `DynamoError` (`error::cannot_connect`, `error::invalid_argument`); a direct host retries every error with backoff.
- **No `clap` in a plugin crate.** Settings come through `EngineParameters`; an engine's dedicated sidecar crate under `lib/sidecar/<engine>` keeps its own command line.

## Test

```bash
cargo test -p dynamo-engine-plugins --lib
cargo test -p dynamo-backend-common --lib plugins
cargo test -p dynamo-plugin-sidecar --lib
cargo test -p dynamo-llm --test direct_engines    # the direct host, built through the registry
```
