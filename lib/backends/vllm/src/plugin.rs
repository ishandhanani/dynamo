// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! vLLM as an engine plugin: the `vllm` engine type, for a frontend that dials vLLM directly.
//! The vLLM sidecar keeps its own command line and builds the engine itself.

use std::sync::Arc;

use dynamo_backend_common::plugins::*;
use futures::FutureExt;

use crate::{GrpcEndpoint, VllmEngine, VllmEngineOptions};

/// The engine type vLLM registers as.
pub const ENGINE_TYPE: &str = "vllm";

/// Register the `vllm` engine type. It takes no parameters.
pub fn register(registry: &mut EnginePluginRegistry) -> Result<(), EnginePluginRegistryError> {
    registry.register(
        ENGINE_TYPE,
        Arc::new(|parameters: &EngineParameters| {
            parameters.expect_none()?;
            Ok(engine_factory())
        }),
    )
}

/// Build each target with [`VllmEngine::connect`], from what vLLM reports: its model and
/// parsers. vLLM does not report its disaggregation role, so the target's worker settings
/// keep theirs, which is aggregated unless the host set another.
pub fn engine_factory() -> EngineFactory {
    Arc::new(|target: EngineTarget| {
        async move {
            let mut options =
                VllmEngineOptions::new(GrpcEndpoint::parse(&target.url, "--engine-url")?);
            options.worker = target.worker;
            let (engine, config) = VllmEngine::connect(options).await?;
            Ok((EngineKind::Llm(Arc::new(engine)), config))
        }
        .boxed()
    })
}
