// SPDX-FileCopyrightText: Copyright (c) 2024-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

use dynamo_kv_router::plugins::host::RouterPlugins;
use dynamo_kv_router::plugins::request_classifier::RequestClassifierFactory;
use std::path::Path;
use std::sync::Arc;

use async_trait::async_trait;

use crate::{
    discovery::ModelUpdate,
    entrypoint::EngineConfig,
    frontend_input::{
        FrontendInput, InProcessModelName, InputHost, InputRequirements, ModelSource,
        run_frontend_input,
    },
    http::service::{
        FrontendRouteExtension,
        service_v2::{self, HttpService},
    },
};
use dynamo_model_card::{
    endpoint_type::EndpointType, local_model::LocalModel, model_type::ModelType,
};
use dynamo_runtime::DistributedRuntime;

/// Dynamo's complete discovery-backed HTTP frontend.
///
/// The default frontend resolves worker selection from its configuration.
/// Statically linked plugins install together through [`Self::plugins`].
#[derive(Default)]
pub struct HttpFrontend {
    frontend_route_extensions: Vec<FrontendRouteExtension>,
    plugins: RouterPlugins,
}

impl HttpFrontend {
    /// Install a resolved plugin bundle for all routers created by this frontend.
    ///
    /// This replaces all previously configured plugins. Call this before
    /// [`Self::request_classifier_factory`] to retain the override made by that setter.
    pub fn plugins(mut self, plugins: RouterPlugins) -> Self {
        self.plugins = plugins;
        self
    }

    /// Add system route extensions to the frontend.
    pub fn frontend_route_extensions(
        mut self,
        frontend_route_extensions: Vec<FrontendRouteExtension>,
    ) -> Self {
        self.frontend_route_extensions = frontend_route_extensions;
        self
    }

    /// Install one catalog-created request classifier per routed decode or aggregated model.
    pub fn request_classifier_factory(mut self, factory: RequestClassifierFactory) -> Self {
        self.plugins = self.plugins.with_request_classifier(factory);
        self
    }

    /// Run the frontend until it exits.
    pub async fn run(
        self,
        distributed_runtime: DistributedRuntime,
        engine_config: EngineConfig,
    ) -> anyhow::Result<()> {
        run_frontend_input(
            HttpInput {
                frontend_route_extensions: self.frontend_route_extensions,
            },
            distributed_runtime,
            engine_config,
            self.plugins,
        )
        .await
    }
}

/// The OpenAI compatible HTTP server as a frontend input.
struct HttpInput {
    frontend_route_extensions: Vec<FrontendRouteExtension>,
}

#[async_trait]
impl FrontendInput for HttpInput {
    fn name(&self) -> &'static str {
        "http"
    }

    fn requirements(&self, model: &LocalModel) -> anyhow::Result<InputRequirements> {
        Ok(InputRequirements {
            generate_engine_capabilities: service_v2::generate_engine_capabilities(false)?,
            systemone_enabled: model.frontend_api_config().systemone_enabled(),
            model_updates: true,
            // This server puts the system routes on its own listener.
            system_routes: None,
            in_process_model_name: InProcessModelName::Display,
        })
    }

    async fn run(self: Box<Self>, mut host: InputHost) -> anyhow::Result<()> {
        let http_service = build_http_service(&host, self.frontend_route_extensions)?;
        match host.take_model_updates() {
            ModelSource::Discovered(model_updates) => {
                // Enable and disable routes, and update model metrics, as models come and go.
                let mut model_updates =
                    model_updates.expect("the HTTP input asks for model updates");
                let service = Arc::new(http_service.clone());
                let metrics = host.request_metrics();
                let migration_limit = host.config().migration_limit();
                let _endpoint_enabler_task = tokio::spawn(async move {
                    while let Some(model_update) = model_updates.recv().await {
                        if let Err(error) =
                            update_http_endpoints(service.clone(), model_update.clone())
                        {
                            tracing::error!(%error, "failed to update HTTP endpoints");
                        }
                        update_model_metrics(model_update, metrics.clone(), migration_limit);
                    }
                });
            }
            ModelSource::InProcess => enable_in_process_model_endpoints(&http_service)?,
        }
        tracing::debug!(
            "Supported routes: {:?}",
            http_service
                .route_docs()
                .iter()
                .map(|rd| rd.to_string())
                .collect::<Vec<String>>()
        );

        http_service.run(host.shutdown_token()).await
    }
}

/// Build and run an HTTP service
pub async fn run(
    distributed_runtime: DistributedRuntime,
    engine_config: EngineConfig,
) -> anyhow::Result<()> {
    HttpFrontend::default()
        .run(distributed_runtime, engine_config)
        .await
}

/// Build and run an HTTP service with additional system route extensions.
pub async fn run_with_frontend_route_extensions(
    distributed_runtime: DistributedRuntime,
    engine_config: EngineConfig,
    frontend_route_extensions: Vec<FrontendRouteExtension>,
) -> anyhow::Result<()> {
    HttpFrontend::default()
        .frontend_route_extensions(frontend_route_extensions)
        .run(distributed_runtime, engine_config)
        .await
}

fn build_http_service(
    host: &InputHost,
    frontend_route_extensions: Vec<FrontendRouteExtension>,
) -> anyhow::Result<HttpService> {
    let local_model = host.config();
    let mut http_service_builder = match (
        local_model.tls_cert_path(),
        local_model.tls_key_path(),
        local_model.tls_client_ca_cert_path(),
    ) {
        (Some(tls_cert_path), Some(tls_key_path), tls_client_ca_cert_path) => {
            if !tls_cert_path.exists() {
                anyhow::bail!("TLS certificate not found: {}", tls_cert_path.display());
            }
            if !tls_key_path.exists() {
                anyhow::bail!("TLS key not found: {}", tls_key_path.display());
            }
            if let Some(client_ca_cert_path) = tls_client_ca_cert_path
                && !client_ca_cert_path.exists()
            {
                anyhow::bail!(
                    "TLS client CA certificate not found: {}",
                    client_ca_cert_path.display()
                );
            }
            service_v2::HttpService::builder()
                .enable_tls(true)
                .tls_cert_path(Some(tls_cert_path.to_path_buf()))
                .tls_key_path(Some(tls_key_path.to_path_buf()))
                .tls_client_ca_cert_path(tls_client_ca_cert_path.map(Path::to_path_buf))
                .port(local_model.http_port())
        }
        (None, None, None) => service_v2::HttpService::builder().port(local_model.http_port()),
        (None, None, Some(_)) => {
            anyhow::bail!("--tls-client-ca-cert-path requires --tls-cert-path and --tls-key-path");
        }
        (_, _, _) => {
            // CLI should prevent us ever getting here
            anyhow::bail!(
                "Both --tls-cert-path and --tls-key-path must be provided together to enable TLS"
            );
        }
    };
    if let Some(http_host) = local_model.http_host() {
        http_service_builder = http_service_builder.host(http_host);
    }
    http_service_builder =
        http_service_builder.with_request_template(local_model.request_template());
    // The host owns the model catalog, the request metrics and the system routes;
    // this server serves from them.
    http_service_builder = http_service_builder
        .core(Some(host.core()))
        .migration_limit(local_model.migration_limit())
        .batch_gateway_url(local_model.batch_gateway_url().map(str::to_owned))
        .frontend_api_config(local_model.frontend_api_config().clone());
    // The RL worker discovery routes and the frontend load publisher take the
    // runtime; they are not behind the input interface yet.
    http_service_builder = http_service_builder
        .runtime(Some(host.runtime().clone()))
        .namespace(local_model.namespace().map(str::to_owned));
    for extension in frontend_route_extensions {
        http_service_builder = http_service_builder.add_frontend_route_extension_arc(extension);
    }
    http_service_builder.build()
}

fn enable_in_process_model_endpoints(http_service: &HttpService) -> anyhow::Result<()> {
    for endpoint_type in EndpointType::all() {
        if !matches!(endpoint_type, EndpointType::Batch | EndpointType::SystemOne) {
            http_service.enable_model_endpoint(endpoint_type, true)?;
        }
    }
    Ok(())
}

/// Updates HTTP service endpoints based on available model types
fn update_http_endpoints(service: Arc<HttpService>, model_type: ModelUpdate) -> anyhow::Result<()> {
    tracing::debug!(
        "Updating HTTP service endpoints for model type: {:?}",
        model_type
    );
    match model_type {
        ModelUpdate::Added(card) => {
            // Handle all supported endpoint types, not just the first one
            for endpoint_type in card
                .model_type
                .as_endpoint_types_with_anthropic(service.anthropic_api_enabled())
            {
                service.enable_model_endpoint(endpoint_type, true)?;
            }
        }
        ModelUpdate::Removed(card) => {
            // Endpoint flags are process-wide and a LoRA adapter card carries its base
            // model's `model_type`, so only retract units the live catalog has vacated.
            let manager = service.model_manager();
            let vacated = card
                .model_type
                .units()
                .into_iter()
                .filter(|unit| !manager.has_models_of_type(*unit))
                .fold(ModelType::empty(), |vacated, unit| vacated | unit);
            for endpoint_type in
                vacated.as_endpoint_types_with_anthropic(service.anthropic_api_enabled())
            {
                service.enable_model_endpoint(endpoint_type, false)?;
            }
        }
    }
    Ok(())
}

/// Updates metrics for model type changes
fn update_model_metrics(
    model_type: ModelUpdate,
    metrics: Arc<dynamo_metrics::request::Metrics>,
    migration_limit: u32,
) {
    match model_type {
        ModelUpdate::Added(card) => {
            tracing::debug!("Updating metrics for added model: {}", card.display_name);
            crate::http::service::metrics::update_metrics_from_mdc(
                &metrics,
                &card,
                migration_limit,
            );
        }
        ModelUpdate::Removed(card) => {
            tracing::debug!(model_name = card.display_name, "Model removed");
            // Note: Metrics are typically not removed to preserve historical data
            // This matches the behavior in the polling task
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::engines::{StreamingEngineAdapter, make_echo_engine};
    use dynamo_frontend_protocols::types::openai::chat_completions::OpenAIChatCompletionsStreamingEngine;
    use dynamo_kv_router::config::KvRouterConfig;
    use dynamo_model_card::model_card::{LoraInfo, ModelDeploymentCard};
    use dynamo_model_card::router_config::RouterConfig;

    #[tokio::test]
    async fn configured_classifier_requires_installed_plugin() {
        use dynamo_model_card::local_model::LocalModelBuilder;
        use dynamo_runtime::{Runtime, distributed::DistributedConfig, pipeline::RouterMode};

        let policy_file = tempfile::NamedTempFile::new().unwrap();
        std::fs::write(policy_file.path(), "request_classifier:\n  type: test\n").unwrap();
        let model = LocalModelBuilder::default()
            .router_config(Some(RouterConfig::new(
                RouterMode::KV,
                KvRouterConfig {
                    router_policy_config: Some(policy_file.path().display().to_string()),
                    ..Default::default()
                },
            )))
            .build()
            .await
            .unwrap();
        let runtime = Runtime::from_current().unwrap();
        let drt = DistributedRuntime::new(runtime.clone(), DistributedConfig::process_local())
            .await
            .unwrap();
        let error = tokio::time::timeout(
            std::time::Duration::from_secs(5),
            HttpFrontend::default().run(
                drt.clone(),
                EngineConfig::Dynamic {
                    model: Box::new(model.clone()),
                    chat_engine_factory: None,
                    prefill_load_estimator: None,
                },
            ),
        )
        .await
        .expect("must reject missing classifier before serving")
        .unwrap_err();
        assert!(error.to_string().contains("configured but not installed"));
        let error = tokio::time::timeout(
            std::time::Duration::from_secs(5),
            super::super::grpc::run(
                drt,
                EngineConfig::Dynamic {
                    model: Box::new(model),
                    chat_engine_factory: None,
                    prefill_load_estimator: None,
                },
            ),
        )
        .await
        .expect("gRPC must also reject the missing classifier before serving")
        .unwrap_err();
        assert!(error.to_string().contains("configured but not installed"));
        runtime.shutdown();
    }

    // `run` takes a `request_trace::ActiveInput` registration, which is
    // process-wide, so this shares a serialization group with the request-trace
    // lifecycle test rather than racing it for the last release.
    #[tokio::test]
    #[serial_test::serial(request_trace_lifecycle)]
    async fn http_bind_failure_shuts_down_dynamic_and_in_process_runtimes() {
        use dynamo_model_card::local_model::LocalModelBuilder;
        use dynamo_runtime::{Runtime, distributed::DistributedConfig};
        use std::time::Duration;

        for dynamic in [true, false] {
            let occupied = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
            let model = Box::new(
                LocalModelBuilder::default()
                    .model_name(Some("bind-failure".to_string()))
                    .http_host(Some("127.0.0.1".to_string()))
                    .http_port(occupied.local_addr().unwrap().port())
                    .build()
                    .await
                    .unwrap(),
            );
            let engine_config = if dynamic {
                EngineConfig::Dynamic {
                    model,
                    chat_engine_factory: None,
                    prefill_load_estimator: None,
                }
            } else {
                EngineConfig::InProcessText {
                    engine: make_echo_engine(),
                    model,
                }
            };
            let drt = DistributedRuntime::new(
                Runtime::from_current().unwrap(),
                DistributedConfig::process_local(),
            )
            .await
            .unwrap();
            let shutdown = drt.primary_token();

            let error = tokio::time::timeout(Duration::from_secs(5), run(drt, engine_config))
                .await
                .expect("HTTP run must return after an occupied-port bind failure")
                .expect_err("the occupied HTTP port must prevent server startup");
            assert!(
                error.to_string().contains("already in use"),
                "expected an HTTP bind error (dynamic={dynamic}), got {error:#}"
            );
            tokio::time::timeout(Duration::from_secs(5), shutdown.cancelled())
                .await
                .expect("HTTP bind failure must initiate runtime shutdown");
        }
    }

    fn chat_engine() -> OpenAIChatCompletionsStreamingEngine {
        Arc::new(StreamingEngineAdapter::new(make_echo_engine()))
    }

    fn chat_card(name: &str) -> ModelDeploymentCard {
        let mut card = ModelDeploymentCard::with_name_only(name);
        card.model_type = ModelType::Chat;
        card
    }

    /// A LoRA adapter card is a clone of its base model's card, so it carries
    /// `ModelType::Chat` for a chat model. Because endpoint flags are process-wide,
    /// treating that removal as "disable chat" answers `404` on
    /// `/v1/chat/completions` for the base model and every sibling adapter that is
    /// still registered. The retraction must instead follow the live catalog.
    #[test]
    fn unloading_one_adapter_keeps_chat_enabled_for_the_base_model() {
        let service = Arc::new(HttpService::builder().build().unwrap());
        let manager = service.model_manager();
        manager
            .add_chat_completions_model("base-model", "ck-base", chat_engine())
            .unwrap();
        manager
            .add_chat_completions_model("base-model-adapter", "ck-adapter", chat_engine())
            .unwrap();

        let base_card = chat_card("base-model");
        let mut adapter_card = chat_card("base-model-adapter");
        adapter_card.lora = Some(LoraInfo {
            name: "base-model-adapter".to_string(),
            max_gpu_lora_count: None,
        });

        update_http_endpoints(service.clone(), ModelUpdate::Added(base_card.clone())).unwrap();
        update_http_endpoints(service.clone(), ModelUpdate::Added(adapter_card.clone())).unwrap();
        assert!(service.model_endpoint_enabled(EndpointType::Chat));
        assert!(service.model_endpoint_enabled(EndpointType::Responses));

        // The watcher drops the model from the manager before it emits the removal,
        // so the frontend observes the post-removal catalog.
        manager.remove_model("base-model-adapter");
        update_http_endpoints(service.clone(), ModelUpdate::Removed(adapter_card)).unwrap();
        assert!(
            service.model_endpoint_enabled(EndpointType::Chat),
            "unloading one adapter must leave /v1/chat/completions serving the base model"
        );
        assert!(
            service.model_endpoint_enabled(EndpointType::Responses),
            "unloading one adapter must leave /v1/responses serving the base model"
        );

        manager.remove_model("base-model");
        update_http_endpoints(service.clone(), ModelUpdate::Removed(base_card)).unwrap();
        assert!(
            !service.model_endpoint_enabled(EndpointType::Chat),
            "removing the last chat model must disable /v1/chat/completions"
        );
        assert!(
            !service.model_endpoint_enabled(EndpointType::Responses),
            "removing the last chat model must disable /v1/responses"
        );
    }
}
