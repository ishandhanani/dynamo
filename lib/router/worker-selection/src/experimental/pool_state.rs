// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Experimental pool-state and custom worker-metric access backed by `dynamo-router-data-layer`.
//!
//! - Declare [`RouterInputs::POOL_STATE`](super::selection::RouterInputs::POOL_STATE) to read
//!   the whole partition snapshot via `request.router().pool_state()` and use row helpers.
//! - Declare [`WORKER_METRICS`] alone for narrower access to per-worker
//!   custom metrics from the host's lent [`PoolSnapshot`] without expanding `CandidateData`.
//! - Background control loops call [`PoolStateContext::pool_state`] on
//!   [`WorkerSelectionPolicyContext`] at factory creation to obtain a read-only
//!   [`PoolStateHandle`] streaming whole-pool snapshots (`latest()` / `changed().await`).

pub use dynamo_router_data_layer::{
    MetricColumn, MetricId, MetricSample, PoolSnapshot, PoolStateClosed, PoolStateHandle,
    WorkerLoadTotals, WorkerStateView,
};

use super::selection::EligibleWorker;
use crate::{WorkerCandidate, WorkerInputView, WorkerInputs, WorkerSelectionPolicyContext};

/// Request worker-level custom and engine metrics from the host's lent [`PoolSnapshot`].
pub const WORKER_METRICS: WorkerInputs = WorkerInputs::WORKER_METRICS;

mod sealed {
    pub trait Sealed {}
}

/// Reads custom metrics for an eligible rank or a candidate.
pub trait WorkerMetrics: sealed::Sealed {
    fn worker_metric(self, id: MetricId) -> Option<MetricSample>;
    fn worker_metric_by_name(self, name: &str) -> Option<MetricSample>;
}

impl sealed::Sealed for EligibleWorker<'_> {}

impl WorkerMetrics for EligibleWorker<'_> {
    fn worker_metric(self, id: MetricId) -> Option<MetricSample> {
        self.metric_snapshot()?.metric_value(self.worker(), id)
    }

    fn worker_metric_by_name(self, name: &str) -> Option<MetricSample> {
        self.metric_snapshot()?
            .metric_value_by_name(self.worker(), name)
    }
}

impl sealed::Sealed for WorkerCandidate<'_> {}

impl WorkerMetrics for WorkerCandidate<'_> {
    #[inline]
    fn worker_metric(self, id: MetricId) -> Option<MetricSample> {
        self.worker_metric_sample(id)
    }

    #[inline]
    fn worker_metric_by_name(self, name: &str) -> Option<MetricSample> {
        self.worker_metric_sample_by_name(name)
    }
}

/// Reads custom metrics by candidate row in a picker.
pub trait WorkerMetricsByRow: sealed::Sealed {
    fn worker_metric(self, row: usize, id: MetricId) -> Option<MetricSample>;
    fn worker_metric_by_name(self, row: usize, name: &str) -> Option<MetricSample>;
}

impl sealed::Sealed for WorkerInputView<'_> {}

impl WorkerMetricsByRow for WorkerInputView<'_> {
    #[inline]
    fn worker_metric(self, row: usize, id: MetricId) -> Option<MetricSample> {
        self.worker_metric_sample(row, id)
    }

    #[inline]
    fn worker_metric_by_name(self, row: usize, name: &str) -> Option<MetricSample> {
        self.worker_metric_sample_by_name(row, name)
    }
}

/// Accesses the partition's read-only [`PoolStateHandle`] from [`WorkerSelectionPolicyContext`].
pub trait PoolStateContext: sealed::Sealed {
    fn pool_state(&self) -> Option<PoolStateHandle>;
}

impl sealed::Sealed for WorkerSelectionPolicyContext<'_> {}

impl PoolStateContext for WorkerSelectionPolicyContext<'_> {
    #[inline]
    fn pool_state(&self) -> Option<PoolStateHandle> {
        self.pool_state_handle().cloned()
    }
}
