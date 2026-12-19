// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Router bookkeeping through [`DataLayer::read`] and persistent pool snapshots.
//! A [`read::ReadView`] borrows native host data for a single decision. Live reads
//! and prompt-specific queries stay local to that decision and are never replicated.
//!
//! Produces immutable [`PoolSnapshot`] values published both through an `ArcSwap`
//! for lock-free request-path reads (`PoolStateHandle::latest`) and through a
//! `tokio::sync::watch` stream for background consumers (`PoolStateHandle::changed`).
//! Multi-replica synchronization attaches directly to [`dynamo_state_sync_core::ReplicaBus`].

#[cfg(feature = "grpc")]
pub mod grpc_ingest;
pub mod ingest;
mod layer;
pub mod read;
mod snapshot;
mod sync;

#[cfg(test)]
mod tests;

#[cfg(feature = "grpc")]
pub use grpc_ingest::{GrpcMetricSource, MetricBatch, MetricEntry, WorkerMetricsClient};
pub use ingest::{ChannelMetricSource, MetricIngestManager, WorkerMetricBatch, WorkerMetricSource};
pub use layer::{DataLayer, DataLayerWriter, PoolStateClosed, PoolStateHandle, now_epoch_ms};
pub use snapshot::{
    MetricColumn, MetricId, MetricSample, PoolSnapshot, WorkerLoadTotals, WorkerStateView,
};
pub use sync::{DataLayerDelta, DataLayerReplicaHandle};
