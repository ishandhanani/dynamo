<!--
SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
SPDX-License-Identifier: Apache-2.0
-->

# Engine Plugin Example

This is the template an agent copies to connect a new inference engine to Dynamo. Rules for the plugin API are in [`lib/backends/plugins/AGENTS.md`](../../../lib/backends/plugins/AGENTS.md).

- Copy `plugin/` for the integration and `sidecar/` only if the engine needs a worker beside it. `toy-engine/` stands in for the user's engine; replace it with the engine's own API contract (its proto or client crate).
- The plugin crate depends on `dynamo-backend-common` and the engine's contract only. No `clap`, no `dynamo-sidecar-common`.
- Set `worker.model_name` from what the engine reports, or the worker publishes a card with no tokenizer.
- Keep the testkit suite (`lib/sidecar/testkit/tests/engine_plugin.rs`) passing for both hosts, and update `README.md` when the workflow changes.
