// SPDX-FileCopyrightText: Copyright (c) 2024-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

use std::sync::Arc;
use std::time::Duration;

use anyhow::{Context, Result};
use async_trait::async_trait;
use dynamo_kv_indexer::host::{
    KvStateAgentIdentity, KvStateAgentStatus, WorkerKvQueryKind, WorkerKvQueryRequest,
    WorkerKvQueryResponse, WorkerSessionAffinityEntry,
};
use dynamo_router_protocol::worker::{DpRank, WorkerId};
use dynamo_runtime::{
    component::{Component, Instance},
    discovery::DiscoveryQuery,
    pipeline::{AddressedPushRouter, AddressedRequest, AsyncEngine, ManyOut, SingleIn},
    protocols::maybe_error::MaybeError,
    traits::DistributedRuntimeProvider,
};
use futures::StreamExt;

use crate::indexer::reply::WorkerKvQueryReply;

#[async_trait]
pub trait WorkerQueryTransport: Send + Sync {
    async fn query_worker(
        &self,
        worker_id: WorkerId,
        dp_rank: DpRank,
        target: Instance,
        start_event_id: Option<u64>,
        end_event_id: Option<u64>,
    ) -> Result<WorkerKvQueryResponse>;
}

pub(crate) struct RuntimeWorkerQueryTransport {
    addressed: Arc<AddressedPushRouter>,
}

impl RuntimeWorkerQueryTransport {
    pub(crate) async fn new(component: &Component) -> Result<Self> {
        Ok(Self {
            addressed: AddressedPushRouter::from_runtime_provider(component).await?,
        })
    }

    pub(crate) async fn query_status(
        &self,
        worker_id: WorkerId,
        dp_rank: DpRank,
        target: Instance,
        expected: KvStateAgentIdentity,
        expected_attachment_generation: Option<u64>,
        timeout: Duration,
    ) -> Result<KvStateAgentStatus> {
        let request = WorkerKvQueryRequest {
            worker_id,
            dp_rank,
            start_event_id: None,
            end_event_id: None,
            supports_tree_dump_failed: true,
            kind: WorkerKvQueryKind::Status {
                expected,
                expected_attachment_generation,
            },
        };
        let response = tokio::time::timeout(timeout, self.query(target, request))
            .await
            .context("KV state-agent status handshake timed out")??;
        match response {
            WorkerKvQueryResponse::Status(status) => Ok(status),
            WorkerKvQueryResponse::Error(message) => {
                anyhow::bail!("KV state-agent status query rejected: {message}")
            }
            _ => anyhow::bail!("unexpected non-status response to a KV state-agent status query"),
        }
    }

    pub(crate) async fn query_state_agent_recovery(
        &self,
        worker_id: WorkerId,
        dp_rank: DpRank,
        target: Instance,
        expected: KvStateAgentIdentity,
        expected_attachment_generation: Option<u64>,
        timeout: Duration,
    ) -> Result<WorkerKvQueryResponse> {
        let request = WorkerKvQueryRequest {
            worker_id,
            dp_rank,
            start_event_id: None,
            end_event_id: None,
            supports_tree_dump_failed: true,
            kind: WorkerKvQueryKind::StateAgentRecovery {
                expected,
                expected_attachment_generation,
            },
        };
        tokio::time::timeout(timeout, self.query(target, request))
            .await
            .context("KV state-agent recovery timed out")?
    }

    async fn query(
        &self,
        instance: Instance,
        request: WorkerKvQueryRequest,
    ) -> Result<WorkerKvQueryResponse> {
        let instance_id = instance.instance_id;
        let endpoint_name = instance.endpoint.clone();
        let addressed_request =
            SingleIn::new(request).map(|req| AddressedRequest::for_instance(req, instance));
        let mut stream: ManyOut<WorkerKvQueryReply> = self
            .addressed
            .generate(addressed_request)
            .await
            .with_context(|| {
                format!(
                    "Failed to send worker KV query via endpoint {endpoint_name} instance {instance_id}"
                )
            })?;
        let reply = stream
            .next()
            .await
            .context("Worker KV query returned an empty response stream")?;
        if let Some(err) = reply.err() {
            return Err(err).context("Worker KV query response error");
        }
        Ok(reply.into())
    }
}

#[async_trait]
impl WorkerQueryTransport for RuntimeWorkerQueryTransport {
    async fn query_worker(
        &self,
        worker_id: WorkerId,
        dp_rank: DpRank,
        target: Instance,
        start_event_id: Option<u64>,
        end_event_id: Option<u64>,
    ) -> Result<WorkerKvQueryResponse> {
        let request = WorkerKvQueryRequest {
            worker_id,
            dp_rank,
            start_event_id,
            end_event_id,
            supports_tree_dump_failed: true,
            kind: WorkerKvQueryKind::Recovery,
        };
        self.query(target, request).await.with_context(|| {
            format!("worker KV recovery query failed for worker {worker_id} rank {dp_rank}")
        })
    }
}

/// Name prefix of the endpoint a worker serves its local KV indexer queries on, one per KV
/// event source. The worker builds the name with [`worker_kv_query_endpoint_name`], and
/// [`recover_worker_session_affinity`] finds the endpoints by this prefix.
pub const WORKER_KV_QUERY_ENDPOINT_PREFIX: &str = "worker_kv_query_source_";

/// The name of the worker KV query endpoint of the event source `publisher_id`.
pub fn worker_kv_query_endpoint_name(publisher_id: u64) -> String {
    format!("{WORKER_KV_QUERY_ENDPOINT_PREFIX}{publisher_id:x}")
}

/// Query every discovered `worker_kv_query_source_*` endpoint on `component` for its
/// recorded session-affinity snapshot, leaving out sessions idle for `max_idle` or longer.
/// Older N-2 workers that do not understand
/// `WorkerKvQueryKind::SessionSnapshot` are skipped gracefully.
pub async fn recover_worker_session_affinity(
    component: &Component,
    max_idle: Duration,
    timeout: Duration,
) -> Result<Vec<(WorkerId, WorkerSessionAffinityEntry)>> {
    let transport = RuntimeWorkerQueryTransport::new(component).await?;
    let instances = component
        .drt()
        .discovery()
        .list(DiscoveryQuery::ComponentEndpoints {
            namespace: component.namespace().name(),
            component: component.name().to_string(),
        })
        .await?;

    let mut recovered = Vec::new();
    for spec in instances {
        let dynamo_runtime::discovery::DiscoveryInstance::Endpoint(instance) = spec else {
            continue;
        };
        if !instance
            .endpoint
            .starts_with(WORKER_KV_QUERY_ENDPOINT_PREFIX)
        {
            continue;
        }
        let instance_id = instance.instance_id;
        let request = WorkerKvQueryRequest {
            worker_id: instance_id,
            dp_rank: 0,
            start_event_id: None,
            end_event_id: None,
            supports_tree_dump_failed: true,
            kind: WorkerKvQueryKind::SessionSnapshot {
                max_idle_ms: Some(max_idle.as_millis() as u64),
            },
        };
        match tokio::time::timeout(timeout, transport.query(instance, request)).await {
            Ok(Ok(WorkerKvQueryResponse::SessionSnapshot {
                worker_id,
                sessions,
            })) => {
                for entry in sessions {
                    recovered.push((worker_id, entry));
                }
            }
            Ok(Ok(_)) => {}
            Ok(Err(error)) => {
                tracing::debug!(
                    %error,
                    instance_id,
                    "skipping worker session-affinity recovery (unsupported or unavailable)"
                );
            }
            Err(_) => {
                tracing::debug!(
                    instance_id,
                    "timed out querying worker session-affinity snapshot"
                );
            }
        }
    }
    Ok(recovered)
}
