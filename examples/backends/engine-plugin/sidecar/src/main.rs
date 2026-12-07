// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! The toy engine's sidecar: the plugin's one registration, hosted in a Dynamo worker.
//!
//! `dynamo-example-toy-engine-sidecar --engine-url http://127.0.0.1:30001 [worker flags]`

use dynamo_backend_common::plugins::EnginePluginRegistry;

fn main() -> anyhow::Result<()> {
    let mut registry = EnginePluginRegistry::default();
    dynamo_example_toy_engine_plugin::register(&mut registry)?;
    dynamo_sidecar_common::run_plugins(registry)
}
