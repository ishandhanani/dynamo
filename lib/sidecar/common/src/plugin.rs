// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! The sidecar binary of an engine plugin.
//!
//! An engine crate registers its engine types with `register`, which a direct-mode frontend
//! uses as it is. The engine's optional sidecar binary fills a registry with the same `register`
//! and hands it to [`run_plugins`], which is the rest of the binary: it parses the command line,
//! builds the engine as an [`EngineHost::Sidecar`] target with the common worker flags as its
//! base configuration, and hosts it in a `Worker` until shutdown. This is the sidecar's
//! counterpart of the standalone EPP's `run(Some(registry))` for router plugins.
//!
//! ```ignore
//! fn main() -> anyhow::Result<()> {
//!     let mut registry = EnginePluginRegistry::default();
//!     dynamo_myengine::register(&mut registry)?;
//!     dynamo_sidecar_common::run_plugins(registry)
//! }
//! ```
//!
//! An engine that needs its own flags writes its own `Args` and calls [`crate::run`] instead, as
//! the SGLang sidecar does.

use clap::Parser;
use dynamo_backend_common::error::invalid_argument;
use dynamo_backend_common::plugins::host::EnginePluginRegistryHostExt;
use dynamo_backend_common::plugins::{
    EngineHost, EngineParameters, EnginePluginRegistry, EnginePluginRegistryError, EngineTarget,
};
use dynamo_backend_common::{CommonArgs, WorkerConfig};

use crate::SidecarStartupError;

/// Command line of an engine plugin's sidecar.
#[derive(Parser, Clone, Debug)]
pub struct PluginSidecarArgs {
    /// Engine type to run. Needed only when the binary links more than one.
    #[arg(long, env = "DYN_ENGINE")]
    pub engine: Option<String>,

    /// Address of the engine's native API, as the engine type parses it.
    #[arg(long, env = "DYN_ENGINE_URL")]
    pub engine_url: String,

    #[command(flatten)]
    pub common: CommonArgs,
}

/// Run the sidecar for the engine types in `registry`, from the process's command line: parse
/// it, resolve the engine type, and host what it builds in a worker until shutdown. Command-line
/// errors fail before the runtime starts; a command-line error exits with clap's
/// code, so this is meant to be the end of `main`.
pub fn run_plugins(registry: EnginePluginRegistry) -> anyhow::Result<()> {
    run_plugins_from(registry, std::env::args().collect()).inspect_err(|error| {
        if let Some(SidecarStartupError::Cli(cli)) = error.downcast_ref() {
            cli.exit();
        }
    })
}

/// [`run_plugins`] over `argv`, returning a command-line error instead of exiting.
fn run_plugins_from(registry: EnginePluginRegistry, argv: Vec<String>) -> anyhow::Result<()> {
    let args = PluginSidecarArgs::try_parse_from(argv).map_err(SidecarStartupError::from)?;
    let engine_type = engine_type(&registry, args.engine.as_deref())?;
    run_target(
        &registry,
        &engine_type,
        &EngineParameters::empty(),
        args.engine_url,
        args.common.worker_config(),
    )
}

/// Host the engine type `engine_type` in a worker until shutdown, for a sidecar that parses its
/// own command line: `parameters` are its typed flags as the engine type's parameters
/// ([`EngineParameters::from_serialize`]), `url` is the engine's address, and `worker` is the
/// base worker configuration. The engine is built as an [`EngineHost::Sidecar`] target; an
/// unknown engine type, one that does not support the sidecar host, and rejected parameters fail
/// before the runtime starts.
pub fn run_target(
    registry: &EnginePluginRegistry,
    engine_type: &str,
    parameters: &EngineParameters,
    url: String,
    worker: WorkerConfig,
) -> anyhow::Result<()> {
    let factory = registry
        .resolve(EngineHost::Sidecar, engine_type, parameters)
        .map_err(startup_error)?;
    let runtime = worker.runtime.clone();
    let target = EngineTarget::new(url, EngineHost::Sidecar, worker);
    crate::run_engine((runtime, factory(target)))
}

/// The engine type `--engine` names, or the only one linked.
fn engine_type(
    registry: &EnginePluginRegistry,
    requested: Option<&str>,
) -> Result<String, SidecarStartupError> {
    if let Some(name) = requested {
        return Ok(name.to_string());
    }
    let types: Vec<&str> = registry.engine_types().collect();
    match types.as_slice() {
        [only] => Ok(only.to_string()),
        [] => Err(invalid_argument("no engine type is registered").into()),
        _ => Err(invalid_argument(format!(
            "--engine is required; available: {}",
            types.join(", ")
        ))
        .into()),
    }
}

fn startup_error(error: EnginePluginRegistryError) -> SidecarStartupError {
    invalid_argument(error.to_string()).into()
}

#[cfg(test)]
mod tests {
    use std::sync::Arc;

    use dynamo_backend_common::plugins::{EngineFactory, EngineProvider};
    use futures::FutureExt;

    use super::*;

    /// An engine type that takes no parameters and must not be built: these runs stop first.
    fn provider() -> EngineProvider {
        Arc::new(|parameters: &EngineParameters| {
            parameters.expect_none()?;
            let factory: EngineFactory =
                Arc::new(|_target| async { panic!("startup must fail before the build") }.boxed());
            Ok(factory)
        })
    }

    fn startup_error(names: &'static [&'static str], argv: &[&str]) -> String {
        let mut registry = EnginePluginRegistry::default();
        for name in names {
            registry
                .register(*name, &[EngineHost::Sidecar], provider())
                .unwrap();
        }
        let argv = std::iter::once("sidecar")
            .chain(argv.iter().copied())
            .map(str::to_owned)
            .collect();
        let error = run_plugins_from(registry, argv).unwrap_err();
        assert!(error.downcast_ref::<SidecarStartupError>().is_some());
        error.to_string()
    }

    #[test]
    fn a_binary_with_several_engine_types_needs_engine() {
        let error = startup_error(&["a", "b"], &["--engine-url", "http://127.0.0.1:1"]);
        assert!(
            error.contains("--engine is required; available: a, b"),
            "{error}"
        );
    }

    #[test]
    fn an_unknown_engine_type_fails_before_the_runtime_starts() {
        let error = startup_error(
            &["a"],
            &["--engine", "nope", "--engine-url", "http://127.0.0.1:1"],
        );
        assert!(
            error.contains(r#"unknown engine type "nope"; available: a"#),
            "{error}"
        );
    }

    #[test]
    fn a_direct_only_engine_type_fails_before_the_runtime_starts() {
        let mut registry = EnginePluginRegistry::default();
        registry
            .register("direct-only", &[EngineHost::Direct], provider())
            .unwrap();
        let argv = ["sidecar", "--engine-url", "http://127.0.0.1:1"]
            .map(str::to_owned)
            .to_vec();
        let error = run_plugins_from(registry, argv).unwrap_err().to_string();
        assert!(error.contains("not supported in sidecar mode"), "{error}");
    }

    #[test]
    fn engine_type_defaults_to_the_only_one_linked() {
        let mut registry = EnginePluginRegistry::default();
        registry
            .register("a", &[EngineHost::Sidecar], provider())
            .unwrap();
        assert_eq!(engine_type(&registry, None).unwrap(), "a");
        assert_eq!(engine_type(&registry, Some("b")).unwrap(), "b");
    }
}
