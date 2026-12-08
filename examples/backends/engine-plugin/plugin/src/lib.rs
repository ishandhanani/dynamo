// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! The toy engine as a Dynamo engine plugin.
//!
//! This crate is the whole integration: [`ToyAdapter`] translates between Dynamo and the
//! engine's own gRPC API, and [`register`] names it `toy`. The same registration serves both
//! hosts:
//!
//! - direct mode: a frontend that links this crate's `register` serves
//!   `--direct --direct-backend toy --engine-url http://host:port`;
//! - sidecar mode: `dynamo-example-toy-engine-sidecar --engine-url http://host:port`, a binary
//!   whose `main` hands the same registration to `dynamo_sidecar_common::run_plugins`.
//!
//! The engine publishes no KV events, so `kv_event_sources` keeps its default (none). With a
//! KV router, run the frontend with `--no-router-kv-events`: the router then predicts each
//! engine's cache from its own routing decisions.

use std::sync::Arc;
use std::time::Duration;

use async_trait::async_trait;
use dynamo_backend_common::error::{
    cannot_connect, connection_timeout, invalid_argument, stream_incomplete,
};
use dynamo_backend_common::plugins::*;
use dynamo_backend_common::transport::{status_to_dynamo, stream_status_to_dynamo};
use dynamo_backend_common::{
    EngineConfig, GenerateContext, LLMEngineOutput, LLMEngineOutputExt, LlmRegistration,
    PreprocessedRequest, chunk,
};
use dynamo_example_toy_engine::proto::toy_engine_client::ToyEngineClient;
use dynamo_example_toy_engine::proto::{GenerateRequest, InfoRequest, InfoResponse};
use futures::FutureExt;
use futures::stream::BoxStream;
use tonic::transport::{Channel, Endpoint};

/// The engine type this plugin registers as.
pub const ENGINE_TYPE: &str = "toy";

/// How long building the engine may take: connecting, and asking what it serves. A host calls
/// the factory on every attempt to bring the engine up and never cancels it, so the factory
/// bounds itself.
const STARTUP_TIMEOUT: Duration = Duration::from_secs(10);

/// Register the `toy` engine type. It takes no parameters.
pub fn register(registry: &mut EnginePluginRegistry) -> Result<(), EnginePluginRegistryError> {
    registry.register(
        ENGINE_TYPE,
        &[EngineHost::Direct, EngineHost::Sidecar],
        Arc::new(|parameters: &EngineParameters| {
            parameters.expect_none()?;
            Ok(engine_factory())
        }),
    )
}

/// Connect to the engine at the target's URL and ask it what it serves. The model it reports
/// becomes the worker's model, which is where the frontend loads the tokenizer from. Nothing
/// here depends on the host, so the target's `host` is not read.
fn engine_factory() -> EngineFactory {
    Arc::new(|target: EngineTarget| {
        async move {
            let endpoint = Endpoint::from_shared(target.url.clone())
                .map_err(|error| invalid_argument(format!("engine url {}: {error}", target.url)))?;
            let (client, info) = tokio::time::timeout(STARTUP_TIMEOUT, async {
                let channel = endpoint.connect().await.map_err(|error| {
                    cannot_connect(format!("toy engine {}: {error}", target.url))
                })?;
                let mut client = ToyEngineClient::new(channel);
                let info = client
                    .info(InfoRequest {})
                    .await
                    .map_err(|status| status_to_dynamo("Info", status))?
                    .into_inner();
                Ok::<_, DynamoError>((client, info))
            })
            .await
            .map_err(|_| {
                connection_timeout(format!("toy engine {} did not answer", target.url))
            })??;
            let mut worker = target.worker;
            if worker.model_name.is_empty() {
                worker.model_name = info.model.clone();
            }
            let engine: Arc<dyn LLMEngine> = Arc::new(ToyAdapter { client, info });
            Ok((EngineKind::Llm(engine), worker))
        }
        .boxed()
    })
}

/// Translates Dynamo's token requests to the toy engine's `Generate` RPC.
pub struct ToyAdapter {
    client: ToyEngineClient<Channel>,
    info: InfoResponse,
}

#[async_trait]
impl LLMEngine for ToyAdapter {
    async fn start(&self, _worker_id: u64) -> Result<EngineConfig, DynamoError> {
        Ok(EngineConfig {
            model: self.info.model.clone(),
            llm: Some(LlmRegistration {
                context_length: Some(self.info.context_length),
                kv_cache_block_size: Some(self.info.kv_block_size),
                ..LlmRegistration::default()
            }),
            ..EngineConfig::default()
        })
    }

    async fn generate(
        &self,
        request: PreprocessedRequest,
        ctx: GenerateContext,
    ) -> Result<BoxStream<'static, Result<LLMEngineOutput, DynamoError>>, DynamoError> {
        let native = GenerateRequest {
            request_id: ctx.id().to_string(),
            token_ids: request.token_ids.to_vec(),
            max_tokens: request.stop_conditions.max_tokens.unwrap_or(16),
        };
        let mut responses = self
            .client
            .clone()
            .generate(native)
            .await
            .map_err(|status| status_to_dynamo("Generate", status))?
            .into_inner();
        Ok(Box::pin(async_stream::stream! {
            loop {
                if ctx.is_stopped() {
                    yield Ok(LLMEngineOutput::cancelled());
                    return;
                }
                match responses.message().await {
                    // A response without a finish reason carries tokens; the one with a finish
                    // reason is the last, and ends the stream.
                    Ok(Some(response)) => match response.finish_reason.as_str() {
                        "" => {
                            for token in response.token_ids {
                                yield Ok(chunk::token(token));
                            }
                        }
                        reason => {
                            let last = match reason {
                                "length" => LLMEngineOutput::length(),
                                _ => LLMEngineOutput::stop(),
                            };
                            yield Ok(last.with_tokens(response.token_ids));
                            return;
                        }
                    },
                    Ok(None) => {
                        yield Err(stream_incomplete("toy engine ended the stream without a finish reason"));
                        return;
                    }
                    Err(status) => {
                        yield Err(stream_status_to_dynamo("Generate", status));
                        return;
                    }
                }
            }
        }))
    }

    async fn cleanup(&self) -> Result<(), DynamoError> {
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use dynamo_backend_common::plugins::host::EnginePluginRegistryHostExt;

    #[test]
    fn the_engine_type_takes_no_parameters() {
        let mut registry = EnginePluginRegistry::default();
        register(&mut registry).unwrap();
        assert!(
            registry
                .resolve(EngineHost::Direct, ENGINE_TYPE, &EngineParameters::empty())
                .is_ok()
        );
        let parameters = EngineParameters::from_json(r#"{"timeout": 3}"#).unwrap();
        assert!(
            registry
                .resolve(EngineHost::Direct, ENGINE_TYPE, &parameters)
                .is_err()
        );
    }
}
