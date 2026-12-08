// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Engine plugins Dynamo ships.
//!
//! Hosts link this crate through [`default_registry`], then add the image's catalog
//! (`dynamo-engine-catalog`, or the crate a custom image replaces it with). Each engine lives in
//! its own crate under `lib/backends/` and owns its `register`; this crate only lists them.

use dynamo_backend_common::plugins::{EnginePluginRegistry, EnginePluginRegistryError};

/// Register the engine types Dynamo ships. A later catalog that reuses one of these names fails
/// registration rather than replacing it.
pub fn register(registry: &mut EnginePluginRegistry) -> Result<(), EnginePluginRegistryError> {
    dynamo_lpx::plugin::register(registry)?;
    dynamo_sglang::plugin::register(registry)?;
    dynamo_vllm::plugin::register(registry)?;
    Ok(())
}

/// A registry with the engine types Dynamo ships.
pub fn default_registry() -> EnginePluginRegistry {
    let mut registry = EnginePluginRegistry::default();
    register(&mut registry).expect("the shipped engine types have distinct names");
    registry
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_shipped_engine_types_register() {
        let types: Vec<_> = default_registry()
            .engine_types()
            .map(str::to_owned)
            .collect();
        assert_eq!(types, ["lpx", "sglang", "vllm"]);
    }
}
