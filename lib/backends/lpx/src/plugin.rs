// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! LPX as an engine plugin: the `lpx` engine type, for a frontend that dials an LPX engine
//! directly. The LPX sidecar keeps its own command line and builds the engine itself.

use std::sync::Arc;

use dynamo_backend_common::error::invalid_argument;
use dynamo_backend_common::plugins::*;
use futures::FutureExt;

use crate::{GrpcEndpoint, LpxEngine, LpxEngineOptions};

/// The engine type LPX registers as.
pub const ENGINE_TYPE: &str = "lpx";

/// Register the `lpx` engine type. It takes no parameters.
pub fn register(registry: &mut EnginePluginRegistry) -> Result<(), EnginePluginRegistryError> {
    registry.register(
        ENGINE_TYPE,
        Arc::new(|parameters: &EngineParameters| {
            parameters.expect_none()?;
            Ok(engine_factory())
        }),
    )
}

/// Build each target with [`LpxEngine::connect`]. The engine's own model paths are inside its
/// container, so the tokenizer comes from the target's `worker.model_name`: the frontend's
/// `--model-path` in direct mode.
pub fn engine_factory() -> EngineFactory {
    Arc::new(|target: EngineTarget| {
        async move {
            if target.worker.model_name.is_empty() {
                return Err(invalid_argument(
                    "the lpx engine type needs --model-path: the Hugging Face ID or local path \
                     of the model's tokenizer",
                ));
            }
            let endpoint = GrpcEndpoint::parse(&target.url, "--engine-url")?;
            let mut options = LpxEngineOptions::new(endpoint, target.worker.model_name.clone());
            options.worker = target.worker;
            let (engine, config) = LpxEngine::connect(options).await?;
            Ok((EngineKind::Llm(Arc::new(engine)), config))
        }
        .boxed()
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use dynamo_backend_common::WorkerConfig;

    #[tokio::test]
    async fn a_target_without_a_model_path_is_rejected_before_connecting() {
        let target = EngineTarget::new(
            "http://127.0.0.1:1",
            EngineHost::Direct,
            WorkerConfig::default(),
        );
        let Err(error) = engine_factory()(target).await else {
            panic!("an lpx target needs a model path");
        };
        assert!(error.to_string().contains("--model-path"), "{error}");
    }
}
