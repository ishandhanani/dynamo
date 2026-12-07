// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! The sidecar binary of an engine plugin.
//!
//! An engine crate registers its engine types with `register`. Its optional sidecar binary hands
//! that function to [`plugin_main`], which builds the engine as an
//! [`EngineHost::Sidecar`] target with the common worker flags as its base configuration and
//! hosts it in a `Worker`:
//!
//! ```ignore
//! fn main() -> anyhow::Result<()> {
//!     dynamo_sidecar_common::plugin_main(dynamo_myengine::plugin::register)
//! }
//! ```
//!
//! An engine that needs its own flags writes its own `Args` and calls [`crate::run`] instead, as
//! the SGLang sidecar does.

use clap::Parser;
use dynamo_backend_common::CommonArgs;
use dynamo_backend_common::error::invalid_argument;
use dynamo_backend_common::plugins::host::EnginePluginRegistryHostExt;
use dynamo_backend_common::plugins::{
    EngineHost, EngineParameters, EnginePluginRegistry, EnginePluginRegistryError, EngineTarget,
};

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

    /// The engine type's parameters, as a JSON object.
    #[arg(long, env = "DYN_ENGINE_PARAMS")]
    pub engine_params: Option<String>,

    #[command(flatten)]
    pub common: CommonArgs,
}

/// The `main` of an engine plugin's sidecar: [`run_plugin`] over the process arguments, exiting
/// with clap's code on a command-line error.
pub fn plugin_main(
    register: impl FnOnce(&mut EnginePluginRegistry) -> Result<(), EnginePluginRegistryError>,
) -> anyhow::Result<()> {
    run_plugin(register, std::env::args().collect()).inspect_err(|error| {
        if let Some(SidecarStartupError::Cli(cli)) = error.downcast_ref() {
            cli.exit();
        }
    })
}

/// Register the engine types `register` adds, resolve the one to run, and host it in a worker.
/// Command-line, registration and parameter errors fail before the runtime starts.
pub fn run_plugin(
    register: impl FnOnce(&mut EnginePluginRegistry) -> Result<(), EnginePluginRegistryError>,
    argv: Vec<String>,
) -> anyhow::Result<()> {
    let args = PluginSidecarArgs::try_parse_from(argv).map_err(SidecarStartupError::from)?;
    let mut registry = EnginePluginRegistry::default();
    register(&mut registry).map_err(startup_error)?;
    let engine_type = engine_type(&registry, args.engine.as_deref())?;
    let parameters = match &args.engine_params {
        Some(json) => EngineParameters::from_json(json)
            .map_err(|error| SidecarStartupError::from(invalid_argument(error.to_string())))?,
        None => EngineParameters::empty(),
    };
    let factory = registry
        .resolve(&engine_type, &parameters)
        .map_err(startup_error)?;
    let worker = args.common.worker_config();
    let runtime = worker.runtime.clone();
    let target = EngineTarget::new(args.engine_url, EngineHost::Sidecar, worker);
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
        let register = |registry: &mut EnginePluginRegistry| {
            for name in names {
                registry.register(*name, provider())?;
            }
            Ok(())
        };
        let argv = std::iter::once("sidecar")
            .chain(argv.iter().copied())
            .map(str::to_owned)
            .collect();
        let error = run_plugin(register, argv).unwrap_err();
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
    fn parameters_the_engine_type_rejects_fail_before_the_runtime_starts() {
        let error = startup_error(
            &["a"],
            &[
                "--engine-url",
                "http://127.0.0.1:1",
                "--engine-params",
                r#"{"x": 1}"#,
            ],
        );
        assert!(error.contains("takes no parameters"), "{error}");
    }

    #[test]
    fn engine_type_defaults_to_the_only_one_linked() {
        let mut registry = EnginePluginRegistry::default();
        registry.register("a", provider()).unwrap();
        assert_eq!(engine_type(&registry, None).unwrap(), "a");
        assert_eq!(engine_type(&registry, Some("b")).unwrap(), "b");
    }
}
