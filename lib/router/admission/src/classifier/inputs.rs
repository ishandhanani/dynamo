// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

use std::sync::Arc;
use std::sync::atomic::{AtomicU32, Ordering};

use dynamo_router_protocol::columns::WorkerInfo;
use dynamo_state_sync_core::ReplicaBus;

/// Cached discovery inputs for one router. Workers appear and disappear as the
/// host processes registration updates; this does not probe worker health.
#[derive(Clone)]
pub struct RequestClassifierContext {
    block_size: Arc<AtomicU32>,
    workers: Arc<dyn Fn() -> Vec<WorkerInfo> + Send + Sync>,
    replica_bus: Option<Arc<dyn ReplicaBus>>,
}

impl RequestClassifierContext {
    /// The callback must return cached state without blocking I/O.
    pub fn new(
        block_size: u32,
        workers: impl Fn() -> Vec<WorkerInfo> + Send + Sync + 'static,
    ) -> Self {
        Self::with_shared_block_size(Arc::new(AtomicU32::new(block_size)), workers)
    }

    /// The host's constructor: see `host::request_classifier_context`.
    pub(crate) fn with_shared_block_size(
        block_size: Arc<AtomicU32>,
        workers: impl Fn() -> Vec<WorkerInfo> + Send + Sync + 'static,
    ) -> Self {
        Self {
            block_size,
            workers: Arc::new(workers),
            replica_bus: None,
        }
    }

    /// Attach a synchronous replica-sync bus when multi-router replication is enabled.
    pub fn with_replica_bus(mut self, bus: Arc<dyn ReplicaBus>) -> Self {
        self.replica_bus = Some(bus);
        self
    }

    /// The KV block size of the workers this context reports. A host that keeps one
    /// classifier while its worker pool is rebuilt changes it, so read it where it is used,
    /// not once when the classifier is built.
    pub fn block_size(&self) -> u32 {
        self.block_size.load(Ordering::Acquire)
    }

    pub fn workers(&self) -> Vec<WorkerInfo> {
        (self.workers)()
    }

    pub fn replica_bus(&self) -> Option<&Arc<dyn ReplicaBus>> {
        self.replica_bus.as_ref()
    }
}

impl std::fmt::Debug for RequestClassifierContext {
    fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        formatter
            .debug_struct("RequestClassifierContext")
            .field("block_size", &self.block_size())
            .field("has_replica_bus", &self.replica_bus.is_some())
            .finish_non_exhaustive()
    }
}
