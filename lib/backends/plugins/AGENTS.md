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

One crate per engine, with an optional sidecar binary per engine:

```text
lib/backends/<engine>   engine crate: the engine, and plugin::register
        |                                   |
        | listed in builtin/ (or a catalog) | its sidecar's main registers it, then run_plugins (optional)
        v                                   v
frontend --direct --direct-backend <name>   lib/sidecar/<engine>: dynamo-<engine>-sidecar
serve_direct_engines (the default)          Worker: event-plane KV events and metrics,
                                            discovery, admission gate, drain, /engine/* routes
```

## Writing an engine plugin

1. Create a library crate that depends on `dynamo-backend-common` only, and import `dynamo_backend_common::plugins::*`. Do not import `plugins::host`.
2. Implement one engine trait: `LLMEngine` (token in, token out), `RawEngine` (JSON in, JSON out), or the experimental `ActionEngine` (bidirectional frames, direct mode only). The trait contracts are in [`../common/AGENTS.md`](../common/AGENTS.md); run the conformance kit (`testing` feature) against an `LLMEngine`.
3. Add `pub fn register(registry: &mut EnginePluginRegistry) -> Result<(), EnginePluginRegistryError>`, which calls `registry.register(name, hosts, provider)`. `hosts` lists the hosts the engine supports (`EngineHost::Direct`, `EngineHost::Sidecar`); a host refuses an engine type that does not list it. The provider parses `EngineParameters` (`expect_none()`, or `deserialize` into a struct with `#[serde(deny_unknown_fields)]`) and returns an `EngineFactory`. `lib/backends/sglang/src/plugin.rs` is the reference.
4. The factory builds one engine per `EngineTarget`: parse `target.url`, connect, and return the `EngineKind` with `target.worker` updated from what the engine reports. Branch on `target.host` only for what depends on the process the engine is hosted in, such as an address a peer dials.
5. Link it for direct mode: add its `register` to `builtin/src/lib.rs` for an engine Dynamo ships, or to a replacement catalog crate for a private image. The frontend then serves `--direct --direct-backend <name> --engine-url <url>`.
6. Optionally, give it a sidecar binary for the services a worker adds: a crate under `lib/sidecar/<engine>` whose `main` fills a registry with the same `register` and hands it to `dynamo_sidecar_common::run_plugins`, as the standalone EPP's `main` hands its router plugins to `dynamo_ext_proc::run`. `run_plugins` takes `--engine-url` and the common worker flags, and builds the engine as an `EngineHost::Sidecar` target; `--engine` is needed only when the registry holds more than one type.

   ```rust
   fn main() -> anyhow::Result<()> {
       let mut registry = EnginePluginRegistry::default();
       dynamo_myengine::plugin::register(&mut registry)?;
       dynamo_sidecar_common::run_plugins(registry)
   }
   ```

   An engine that needs its own flags writes its own `Args` and calls `dynamo_sidecar_common::run`, as `lib/sidecar/sglang` does.

[`examples/backends/engine-plugin`](../../../examples/backends/engine-plugin/README.md) is the worked template: a toy gRPC engine, its plugin, its sidecar, and a testkit suite that serves it both ways.

The frontend installs the shipped engine types and the image's catalog when the Python extension is imported (`plugins::host::install_engine_plugins`), beside its router plugins, and resolves `--direct-backend` from that registry. Hosts pass no engine parameters yet: `EngineParameters` is in the provider signature so a host can add them without breaking plugins.

## Rules

- **List `EngineHost::Direct` only once direct mode is built and tested for the engine.** Registering an engine type for a host is the claim that it works there: `--direct-backend` serves every engine type that lists `Direct`.
- **A sidecar with its own flags builds through the plugin with `run_target`.** It maps its typed flags to the engine type's parameters with `EngineParameters::from_serialize` and passes the engine's URL and its worker configuration.
- **Names are unique.** A name that is already registered fails (`Duplicate`). The shipped engines register before the catalog, so a catalog cannot replace one.
- **The factory bounds its own startup.** Hosts call it on every probe and never cancel it. Return a typed `DynamoError` (`error::cannot_connect`, `error::invalid_argument`); a direct host retries every error with backoff.
- **No `clap` in a plugin crate.** Settings come through `EngineParameters`; an engine's dedicated sidecar crate under `lib/sidecar/<engine>` keeps its own command line.

## Test

```bash
cargo test -p dynamo-engine-plugins --lib
cargo test -p dynamo-backend-common --lib plugins
cargo test -p dynamo-sidecar-common --lib plugin   # run_plugins
cargo test -p dynamo-example-toy-engine-sidecar -p dynamo-sidecar-testkit --test engine_plugin
cargo test -p dynamo-llm --test direct_engines    # the direct host, built through the registry
```
