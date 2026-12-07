// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! The engine plugin API: the contract and registration for statically linked engine plugins.
//!
//! An engine plugin connects Dynamo to an inference engine that runs in its own process. Its
//! author implements one engine trait ([`LLMEngine`], [`RawEngine`], or the experimental
//! [`ActionEngine`](crate::experimental::actions::ActionEngine)) and registers a named
//! provider with [`EnginePluginRegistry`]. The provider builds an [`EngineFactory`], and every
//! host builds its engines through that one factory:
//!
//! ```text
//!   plugin crate: register(&mut EnginePluginRegistry)
//!                          |
//!               "name" -> EngineProvider(&EngineParameters) -> EngineFactory
//!                                                                  |
//!                                         EngineFactory(EngineTarget) -> (EngineKind, WorkerConfig)
//!                                           |                                   |
//!                       EngineHost::Direct  |                                   |  EngineHost::Sidecar
//!          frontend dials the engine itself (default)        a worker process beside the engine
//!          serve_direct_engines: discovery, routing,         Worker: KV events and indexer, metrics,
//!          in-process dispatch                               admission gate, drain, engine routes
//! ```
//!
//! A plugin crate depends on `dynamo-backend-common` alone and imports this module:
//!
//! ```
//! use dynamo_backend_common::plugins::*;
//! ```
//!
//! # Stability
//!
//! This module can change in a minor release, and each change is listed in that release's
//! deprecation notes. An engine kind under [`crate::experimental`] has no compatibility promise.
//!
//! # What belongs here
//!
//! - The types a plugin names to register and build its engine. Every item is listed by name.
//! - No type that only a host names: those are in [`host`], and plugin crates do not import it.

pub mod host;

use std::collections::BTreeMap;
use std::sync::Arc;

use futures::future::BoxFuture;
use serde::de::DeserializeOwned;
use thiserror::Error;

// What a plugin's factory builds and returns.
pub use crate::engine::{LLMEngine, RawEngine};
pub use crate::error::{BackendError, DynamoError, ErrorType};
pub use crate::worker::{EngineKind, WorkerConfig};

/// How the engine a plugin builds is hosted. A plugin usually builds the same engine for both;
/// the host tells it which so it can adjust what depends on the process it runs in, such as the
/// address a peer reaches the engine's host at.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[non_exhaustive]
pub enum EngineHost {
    /// The frontend dials the engine and hosts it in-process, with no process beside the engine.
    Direct,
    /// A worker process beside the engine hosts it and serves the request plane.
    Sidecar,
}

/// One engine a host asks a plugin to build.
#[derive(Clone, Debug)]
#[non_exhaustive]
pub struct EngineTarget {
    /// The address the operator gave for the engine's native API. The plugin parses it.
    pub url: String,
    /// The host that will run what the plugin builds.
    pub host: EngineHost,
    /// The host's worker settings. The plugin returns them with what the engine reports
    /// filled in: its model, its role and anything else the engine owns.
    pub worker: WorkerConfig,
}

impl EngineTarget {
    pub fn new(url: impl Into<String>, host: EngineHost, worker: WorkerConfig) -> Self {
        Self {
            url: url.into(),
            host,
            worker,
        }
    }
}

/// What a factory returns: the engine and the worker configuration to host it with.
pub type EngineBuild = Result<(EngineKind, WorkerConfig), DynamoError>;

/// Builds the engine that talks to one target, usually by asking the engine what it is.
///
/// A host calls it on every attempt to bring the engine up, so it must not cache a failed
/// connection, and it must bound its own startup: no host cancels or times it out.
pub type EngineFactory = Arc<dyn Fn(EngineTarget) -> BoxFuture<'static, EngineBuild> + Send + Sync>;

/// Parses one engine type's parameters and creates its factory. Called once per host, at startup.
pub type EngineProvider =
    Arc<dyn Fn(&EngineParameters) -> Result<EngineFactory, EngineProviderError> + Send + Sync>;

/// The operator's settings for one engine type, passed to its provider.
#[derive(Debug, Clone, PartialEq)]
pub struct EngineParameters(serde_json::Value);

impl Default for EngineParameters {
    fn default() -> Self {
        Self::empty()
    }
}

impl EngineParameters {
    /// No parameters: an empty mapping, which a struct whose fields all have defaults accepts.
    pub fn empty() -> Self {
        Self(serde_json::Value::Object(serde_json::Map::new()))
    }

    /// Parameters from a JSON object.
    pub fn from_json(json: &str) -> Result<Self, EngineProviderError> {
        let value: serde_json::Value = serde_json::from_str(json)
            .map_err(|error| EngineProviderError::new(format!("parameters: {error}")))?;
        if !value.is_object() {
            return Err(EngineProviderError::new("parameters must be a JSON object"));
        }
        Ok(Self(value))
    }

    /// Deserialize into a plugin-owned type. Give it `#[serde(deny_unknown_fields)]` so a
    /// mistyped key fails at startup.
    pub fn deserialize<T: DeserializeOwned>(&self) -> Result<T, EngineProviderError> {
        serde_json::from_value(self.0.clone())
            .map_err(|error| EngineProviderError::new(error.to_string()))
    }

    /// Reject any parameter, for an engine type that takes none.
    pub fn expect_none(&self) -> Result<(), EngineProviderError> {
        match &self.0 {
            serde_json::Value::Object(map) if map.is_empty() => Ok(()),
            _ => Err(EngineProviderError::new(
                "this engine type takes no parameters",
            )),
        }
    }
}

/// A plugin-owned validation failure while creating an engine factory.
#[derive(Debug, Error)]
#[error("{message}")]
pub struct EngineProviderError {
    message: String,
}

impl EngineProviderError {
    /// Construct an error suitable for user-facing startup diagnostics.
    pub fn new(message: impl Into<String>) -> Self {
        Self {
            message: message.into(),
        }
    }
}

/// An error from engine registration or startup resolution.
#[derive(Debug, Error)]
#[non_exhaustive]
pub enum EnginePluginRegistryError {
    #[error("engine type must not be empty")]
    EmptyName,
    #[error("engine type {name:?} is already registered")]
    Duplicate { name: String },
    #[error("unknown engine type {name:?}; available: {available}")]
    UnknownType { name: String, available: String },
    #[error("invalid parameters for engine type {engine_type:?}: {source}")]
    Provider {
        engine_type: String,
        #[source]
        source: EngineProviderError,
    },
}

/// A startup-only registry of the engine plugins linked into an image.
#[derive(Clone, Default)]
pub struct EnginePluginRegistry {
    providers: BTreeMap<String, EngineProvider>,
}

impl EnginePluginRegistry {
    /// Register an engine type. A name that is already registered fails rather than replacing it.
    pub fn register(
        &mut self,
        name: impl Into<String>,
        provider: EngineProvider,
    ) -> Result<(), EnginePluginRegistryError> {
        let name = name.into();
        if name.is_empty() {
            return Err(EnginePluginRegistryError::EmptyName);
        }
        if self.providers.contains_key(&name) {
            return Err(EnginePluginRegistryError::Duplicate { name });
        }
        self.providers.insert(name, provider);
        Ok(())
    }

    /// The registered engine types, in name order.
    pub fn engine_types(&self) -> impl Iterator<Item = &str> {
        self.providers.keys().map(String::as_str)
    }

    fn provider(&self, name: &str) -> Option<&EngineProvider> {
        self.providers.get(name)
    }
}

#[cfg(test)]
mod tests {
    use futures::FutureExt;

    use super::host::EnginePluginRegistryHostExt;
    use super::*;

    fn provider() -> EngineProvider {
        Arc::new(|parameters: &EngineParameters| {
            parameters.expect_none()?;
            let factory: EngineFactory = Arc::new(|_target| {
                async { Err(crate::error::invalid_argument("not built in this test")) }.boxed()
            });
            Ok(factory)
        })
    }

    #[test]
    fn registration_rejects_an_empty_or_repeated_name() {
        let mut registry = EnginePluginRegistry::default();
        assert!(matches!(
            registry.register("", provider()),
            Err(EnginePluginRegistryError::EmptyName)
        ));
        registry.register("echo", provider()).unwrap();
        assert!(matches!(
            registry.register("echo", provider()),
            Err(EnginePluginRegistryError::Duplicate { name }) if name == "echo"
        ));
    }

    #[test]
    fn an_unknown_engine_type_lists_the_registered_ones() {
        let mut registry = EnginePluginRegistry::default();
        registry.register("b", provider()).unwrap();
        registry.register("a", provider()).unwrap();
        let Err(error) = registry.resolve("c", &EngineParameters::empty()) else {
            panic!("an unregistered engine type must not resolve");
        };
        assert_eq!(
            error.to_string(),
            r#"unknown engine type "c"; available: a, b"#
        );
    }

    #[test]
    fn a_provider_rejects_parameters_at_resolution() {
        let mut registry = EnginePluginRegistry::default();
        registry.register("echo", provider()).unwrap();
        assert!(registry.resolve("echo", &EngineParameters::empty()).is_ok());
        let parameters = EngineParameters::from_json(r#"{"x": 1}"#).unwrap();
        let Err(error) = registry.resolve("echo", &parameters) else {
            panic!("an engine type that takes no parameters must reject one");
        };
        assert!(matches!(
            error,
            EnginePluginRegistryError::Provider { ref engine_type, .. } if engine_type == "echo"
        ));
    }

    #[test]
    fn parameters_must_be_an_object() {
        assert!(EngineParameters::from_json("[1]").is_err());
        assert!(EngineParameters::from_json("not json").is_err());
    }
}
