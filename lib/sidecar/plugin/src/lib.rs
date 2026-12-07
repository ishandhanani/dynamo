// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Dynamo plugin sidecar.
//!
//! Hosts any engine plugin linked into this build in a Dynamo worker beside its engine, so the
//! engine gets what a worker adds to direct mode: KV events for the router's indexer, worker
//! metrics, the admission gate, graceful drain and the `/engine/*` routes. The same plugin a
//! `--direct` frontend dials an engine with is built here as an
//! [`EngineHost::Sidecar`] target, with the worker flags as its base configuration.

use clap::Parser;
use dynamo_backend_common::CommonArgs;
use dynamo_backend_common::error::invalid_argument;
use dynamo_backend_common::plugins::host::EnginePluginRegistryHostExt;
use dynamo_backend_common::plugins::{
    EngineHost, EngineParameters, EnginePluginRegistry, EngineTarget,
};
use dynamo_sidecar_common::SidecarStartupError;

/// Command line of the plugin sidecar.
#[derive(Parser, Clone, Debug)]
#[command(name = "dynamo-plugin-sidecar")]
pub struct Args {
    /// Engine type: one of the engine plugins linked into this build.
    #[arg(long, env = "DYN_ENGINE")]
    pub engine: String,

    /// Address of the engine's native API, as the engine type parses it.
    #[arg(long, env = "DYN_ENGINE_URL")]
    pub engine_url: String,

    /// The engine type's parameters, as a JSON object.
    #[arg(long, env = "DYN_ENGINE_PARAMS")]
    pub engine_params: Option<String>,

    #[command(flatten)]
    pub common: CommonArgs,
}

/// The engine plugins linked into this build: the ones Dynamo ships, then the image's catalog.
pub fn linked_engine_plugins() -> Result<EnginePluginRegistry, SidecarStartupError> {
    let mut registry = dynamo_engine_plugins::default_registry();
    dynamo_engine_catalog::register(&mut registry)
        .map_err(|error| invalid_argument(error.to_string()))?;
    Ok(registry)
}

/// Parse the command line, resolve the engine type, and host what it builds in a worker.
/// Startup errors keep their type so the binary can keep clap's exit codes.
pub fn run(argv: Vec<String>) -> anyhow::Result<()> {
    let args = Args::try_parse_from(argv).map_err(SidecarStartupError::from)?;
    run_with(linked_engine_plugins()?, args)
}

/// [`run`] with the registry given, for an image that builds its own.
pub fn run_with(registry: EnginePluginRegistry, args: Args) -> anyhow::Result<()> {
    let parameters = match &args.engine_params {
        Some(json) => EngineParameters::from_json(json)
            .map_err(|error| invalid_argument(format!("--engine-params: {error}")))
            .map_err(SidecarStartupError::from)?,
        None => EngineParameters::empty(),
    };
    let factory = registry
        .resolve(&args.engine, &parameters)
        .map_err(|error| invalid_argument(format!("--engine: {error}")))
        .map_err(SidecarStartupError::from)?;
    let worker = args.common.worker_config();
    let runtime = worker.runtime.clone();
    let target = EngineTarget::new(args.engine_url, EngineHost::Sidecar, worker);
    dynamo_sidecar_common::run_engine((runtime, factory(target)))
}

#[cfg(test)]
mod tests {
    use super::*;

    fn startup_error(argv: &[&str]) -> String {
        let argv = argv.iter().map(|arg| arg.to_string()).collect();
        run(argv).unwrap_err().to_string()
    }

    #[test]
    fn an_unknown_engine_type_fails_before_the_runtime_starts() {
        let error = startup_error(&[
            "sidecar",
            "--engine",
            "nope",
            "--engine-url",
            "http://127.0.0.1:1",
        ]);
        assert!(
            error.contains(r#"unknown engine type "nope"; available: sglang"#),
            "{error}"
        );
    }

    #[test]
    fn parameters_an_engine_type_rejects_fail_before_the_runtime_starts() {
        let error = startup_error(&[
            "sidecar",
            "--engine",
            "sglang",
            "--engine-url",
            "http://127.0.0.1:1",
            "--engine-params",
            r#"{"x": 1}"#,
        ]);
        assert!(error.contains("takes no parameters"), "{error}");
    }
}
