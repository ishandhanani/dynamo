// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! `dynamo-metric-load`: configurable hosted picker for non-KV `PushRouter` endpoints.
//!
//! Selects by a named worker metric from `experimental::worker_metrics` (for example,
//! `"estimated_finish_ms"`), `ACTIVE_REQUESTS`, or a linear combination
//! `metric + active_requests * active_weight`. Workers reporting a reading for `metric` are
//! preferred over workers with missing data; when no worker reports `metric`, selection degrades
//! to `ACTIVE_REQUESTS` (when `active_weight > 0`) or uniform random ties.

use std::sync::Arc;

use dynamo_kv_router::plugins::experimental::worker_metrics::{WORKER_METRICS, WorkerMetricsByRow};
use dynamo_kv_router::plugins::worker_selection::*;
use serde::Deserialize;

use crate::router_modes::{ThreadRandom, least_loaded_by, no_candidates};

/// Policy type name for YAML (`worker_selection.aggregated: dynamo-metric-load`).
pub(crate) const POLICY_TYPE: &str = "dynamo-metric-load";

#[derive(Debug, Clone, Deserialize)]
#[serde(deny_unknown_fields)]
struct MetricLoadParameters {
    /// Key in the worker-metrics store (for example, `"estimated_finish_ms"`).
    /// Omit to select purely by `ACTIVE_REQUESTS`.
    #[serde(default)]
    metric: Option<String>,
    /// Weight applied to `ACTIVE_REQUESTS` when combined with `metric`
    /// (`score = metric + active_requests * active_weight`).
    /// Set to `0` (default) to route purely by `metric`.
    #[serde(default)]
    active_weight: u64,
}

struct MetricLoadPicker {
    metric: Option<String>,
    active_weight: u64,
}

impl WorkerPicker for MetricLoadPicker {
    fn required_worker_inputs(&self) -> WorkerInputs {
        match (&self.metric, self.active_weight) {
            (None, _) => WorkerInputs::ACTIVE_REQUESTS,
            (Some(_), 0) => WORKER_METRICS,
            (Some(_), _) => WorkerInputs::ACTIVE_REQUESTS | WORKER_METRICS,
        }
    }

    fn pick(
        &self,
        _request: &WorkerSelectionRequest<'_>,
        input: WorkerInputView<'_>,
    ) -> Result<usize, WorkerSelectionPolicyError> {
        let chosen = match &self.metric {
            None => least_loaded_by(
                input.len(),
                |row| input.active_requests(row).unwrap_or(0),
                &mut ThreadRandom,
            ),
            Some(key) => {
                let weight = self.active_weight;
                least_loaded_by(
                    input.len(),
                    |row| {
                        let active_term = if weight > 0 {
                            input
                                .active_requests(row)
                                .unwrap_or(0)
                                .saturating_mul(weight)
                        } else {
                            0
                        };
                        match input.worker_metric(row, key) {
                            Some(value) => (false, value.saturating_add(active_term)),
                            None => (true, active_term),
                        }
                    },
                    &mut ThreadRandom,
                )
            }
        };
        chosen.ok_or_else(no_candidates)
    }
}

/// Register the `dynamo-metric-load` hosted worker-selection policy.
pub fn register(registry: &mut RouterPluginRegistry) -> Result<(), RouterPluginRegistryError> {
    registry.register_worker_selection(
        POLICY_TYPE,
        Arc::new(|parameters: &WorkerSelectionPolicyParameters| {
            let params: MetricLoadParameters = parameters.deserialize()?;
            if let Some(metric) = &params.metric
                && metric.trim().is_empty()
            {
                return Err(WorkerSelectionPolicyProviderError::new(
                    "parameter 'metric' must not be empty",
                ));
            }
            Ok(Arc::new(
                move |context: WorkerSelectionPolicyContext<'_>| {
                    WorkerSelectionPolicy::new(
                        context.worker_type().as_str(),
                        Vec::new(),
                        Box::new(MetricLoadPicker {
                            metric: params.metric.clone(),
                            active_weight: params.active_weight,
                        }),
                    )
                },
            ))
        }),
    )?;
    Ok(())
}
