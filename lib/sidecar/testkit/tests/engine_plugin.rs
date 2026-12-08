// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! One engine plugin, served both ways from its one registration: by a frontend that dials the
//! engine directly, and by the plugin's own sidecar binary, which registers a worker the
//! frontend discovers. The engine is the example's toy engine, with its own gRPC API and no KV
//! events.

use std::process::{Child, Command};
use std::time::Duration;

use dynamo_backend_common::direct::{DirectEngineOptions, DirectEngineSpec, serve_direct_engines};
use dynamo_backend_common::plugins::host::{self, EnginePluginRegistryHostExt};
use dynamo_backend_common::plugins::{EngineHost, EngineParameters, EnginePluginRegistry};
use dynamo_example_toy_engine::{ToyEngine, ToyEngineConfig};
use dynamo_sidecar_testkit::bounded;
use tokio::net::TcpListener;

#[path = "support/process.rs"]
#[allow(dead_code)]
mod process;
#[allow(dead_code)]
mod support;

use process::{Environment, Frontend};
use support::sidecar_command;

/// A toy engine serving `model`, and the URL it listens at.
async fn toy_engine(model: &str) -> (String, ToyEngine) {
    let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
    let url = format!("http://{}", listener.local_addr().unwrap());
    let engine = ToyEngine::new(ToyEngineConfig {
        model: model.to_string(),
        context_length: 4096,
        kv_block_size: 16,
    });
    tokio::spawn(engine.clone().serve(listener));
    (url, engine)
}

fn registry() -> EnginePluginRegistry {
    let mut registry = EnginePluginRegistry::default();
    dynamo_example_toy_engine_plugin::register(&mut registry).unwrap();
    registry
}

/// A completion through `frontend` reaches `engine` and ends on the engine's finish reason. A
/// request the frontend cannot route yet fails, and the next one is sent.
async fn completes_through(frontend: &Frontend, env: &Environment, engine: &ToyEngine) {
    let body: serde_json::Value = bounded("a completion through the plugin", async {
        loop {
            let response = frontend.complete(&env.model, "hello").send().await.unwrap();
            if response.status().is_success() {
                break response.json().await.unwrap();
            }
            tokio::time::sleep(Duration::from_millis(50)).await;
        }
    })
    .await;
    assert_eq!(body["choices"][0]["finish_reason"], "length", "{body}");
    assert!(engine.generated() > 0);
}

#[tokio::test(flavor = "multi_thread")]
async fn a_direct_frontend_serves_the_plugin() {
    let env = Environment::process_local().await;
    let (url, engine) = toy_engine(&env.model).await;
    let factory = host::direct_engine_factory(
        registry()
            .resolve(EngineHost::Direct, "toy", &EngineParameters::empty())
            .unwrap(),
        DirectEngineOptions {
            namespace: env.namespace.clone(),
            ..Default::default()
        },
    );
    bounded(
        "direct engine startup",
        serve_direct_engines(&env.runtime, vec![DirectEngineSpec { url }], factory),
    )
    .await
    .unwrap();
    let frontend = Frontend::start(&env).await;
    completes_through(&frontend, &env, &engine).await;
    frontend.shutdown().await;
}

/// The sidecar process, killed when the test ends however it ends.
struct Sidecar(Child);

impl Drop for Sidecar {
    fn drop(&mut self) {
        let _ = self.0.kill();
        let _ = self.0.wait();
    }
}

#[tokio::test(flavor = "multi_thread")]
async fn the_plugin_sidecar_serves_the_engine() {
    let env = Environment::new().await;
    let (url, engine) = toy_engine(&env.model).await;
    let mut command: Command = sidecar_command(
        "dynamo-example-toy-engine-sidecar",
        "DYNAMO_EXAMPLE_TOY_ENGINE_SIDECAR",
    );
    for (key, _) in std::env::vars_os() {
        if key.to_string_lossy().starts_with("DYN_") {
            command.env_remove(key);
        }
    }
    let _sidecar = Sidecar(
        command
            .args([
                "--engine-url",
                &url,
                "--namespace",
                &env.namespace,
                "--component",
                "backend",
                "--discovery-backend",
                "file",
                "--request-plane",
                "tcp",
                "--response-plane",
                "tcp",
                "--event-plane",
                "zmq",
            ])
            .env("DYN_FILE_KV", env.discovery_dir())
            .env("DYN_SYSTEM_HOST", "127.0.0.1")
            .env("DYN_SYSTEM_PORT", "0")
            .env("DYN_HEALTH_CHECK_ENABLED", "false")
            .env("HF_HUB_OFFLINE", "1")
            .spawn()
            .unwrap(),
    );
    let frontend = Frontend::start(&env).await;
    completes_through(&frontend, &env, &engine).await;
    frontend.shutdown().await;
}
