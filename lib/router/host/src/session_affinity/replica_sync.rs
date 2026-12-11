// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

use std::{collections::HashSet, time::Duration};

use anyhow::{Context, Result};
use dynamo_kv_indexer::host::WorkerSessionAffinityEntry;
use dynamo_router_protocol::worker::WorkerId;
use dynamo_runtime::component::{Client, Instance};
use dynamo_session_affinity::host::{
    AffinityTarget, AffinityVersion, ReplicaApplyOutcome, SessionAffinity,
    SessionAffinityReplicaHandle, WeakSessionAffinity,
};
use dynamo_state_sync::indexer::recover_worker_session_affinity;
use dynamo_state_sync::replica_bus::EventPlaneSubjectBus;
use futures::StreamExt;
use tokio::{sync::watch, task::JoinHandle};

pub(super) const SESSION_AFFINITY_SUBJECT: &str = "session_affinity_events";
const DIRECT_ZMQ_RCVHWM: i32 = 1_024;

/// How long one worker may take to answer the session snapshot query at boot. A worker
/// answers in milliseconds; one older than the query never answers, so this is what each
/// such worker costs, all of them at once.
const WORKER_SESSION_QUERY_TIMEOUT: Duration = Duration::from_secs(2);

/// Bound on the whole recovery: one round of unanswered queries plus a second for the
/// workers queued behind them. A [`WorkerRecovery::BeforeServing`] start waits this long
/// at most.
const WORKER_SESSION_RECOVERY_DEADLINE: Duration = Duration::from_secs(3);

/// How long the answer of a worker the client has not discovered yet is kept for.
const LATE_WORKER_GRACE: Duration = Duration::from_secs(5);

/// Recovered bindings applied between yields to the executor.
const RECOVERY_APPLY_CHUNK: usize = 4_096;

/// When a starting session-affinity table takes over the bindings its workers recorded.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum WorkerRecovery {
    /// Before the table is handed out, for a table built before its host serves. A request
    /// for a live session that arrived first would bind it to whatever worker selection
    /// picked, with a newer version, and move the session on every peer.
    BeforeServing,
    /// In the background, for a table built while its hop is already refusing requests:
    /// the prefill hop fails closed until its binding is built, and waiting would lengthen
    /// that by up to the recovery deadline each time the prefill target changes.
    WhileServing,
}

pub(super) struct ReplicaSyncRuntime {
    bus: EventPlaneSubjectBus,
    handle: SessionAffinityReplicaHandle,
    /// The recovery still running after `start` returned: all of it for
    /// [`WorkerRecovery::WhileServing`], otherwise the snapshots of workers the client had
    /// not discovered when they answered.
    recovery: Option<JoinHandle<()>>,
}

impl ReplicaSyncRuntime {
    pub(super) async fn start(
        client: Client,
        table: &SessionAffinity,
        recovery: WorkerRecovery,
    ) -> Result<Self> {
        let bus = EventPlaneSubjectBus::start_default(
            client.endpoint.clone(),
            SESSION_AFFINITY_SUBJECT,
            DIRECT_ZMQ_RCVHWM,
        )
        .await
        .context("start session affinity replica bus")?;

        let discovered_instances = client.instance_source.as_ref().clone();
        let Some(handle) = table
            .attach_replica_bus(&bus, SESSION_AFFINITY_SUBJECT, move |worker_id| {
                discovered_instances
                    .borrow()
                    .iter()
                    .any(|instance| instance.id() == worker_id)
            })
            .context("attach session affinity table to replica bus")?
        else {
            bus.shutdown_now();
            anyhow::bail!("session affinity table already has a replica sink installed");
        };

        // Built before the recovery below, so a `start` that is dropped while it waits
        // still shuts the bus down.
        let mut runtime = Self {
            bus,
            handle,
            recovery: None,
        };
        // The recovery starts after the bus is attached, so a binding a peer publishes
        // meanwhile is applied.
        let mut discovered = DiscoveredWorkers::new(client.instance_source.as_ref().clone());
        match recovery {
            WorkerRecovery::BeforeServing => {
                let undiscovered =
                    recover_bindings_from_workers(&client, table, &mut discovered).await;
                if !undiscovered.is_empty() {
                    runtime.recovery = Some(tokio::spawn(apply_when_discovered(
                        table.downgrade(),
                        discovered,
                        undiscovered,
                    )));
                }
            }
            WorkerRecovery::WhileServing => {
                let table = table.clone();
                runtime.recovery = Some(tokio::spawn(async move {
                    let undiscovered =
                        recover_bindings_from_workers(&client, &table, &mut discovered).await;
                    // The wait for late workers must not keep the table alive.
                    let weak = table.downgrade();
                    drop(table);
                    apply_when_discovered(weak, discovered, undiscovered).await;
                }));
            }
        }
        Ok(runtime)
    }
}

/// One worker's answer to the session snapshot query.
type WorkerSessions = (WorkerId, Vec<WorkerSessionAffinityEntry>);

/// The workers in the client's instance watch, which are the ones it routes to. The id set
/// is rebuilt when the watch changes, not scanned for every worker asked about: at boot
/// the watch fills one discovery event at a time while the workers' answers arrive.
struct DiscoveredWorkers {
    instances: watch::Receiver<Vec<Instance>>,
    ids: HashSet<WorkerId>,
}

impl DiscoveredWorkers {
    fn new(instances: watch::Receiver<Vec<Instance>>) -> Self {
        let mut discovered = Self {
            instances,
            ids: HashSet::new(),
        };
        discovered.refresh();
        discovered
    }

    fn refresh(&mut self) {
        self.ids = self
            .instances
            .borrow_and_update()
            .iter()
            .map(Instance::id)
            .collect();
    }

    fn contains(&mut self, worker_id: WorkerId) -> bool {
        // An error means the watch is closed, and its last value stands.
        if self.instances.has_changed().unwrap_or(false) {
            self.refresh();
        }
        self.ids.contains(&worker_id)
    }

    /// Wait for the watch to change and take the new value. `false` once it is closed.
    async fn changed(&mut self) -> bool {
        if self.instances.changed().await.is_err() {
            return false;
        }
        self.refresh();
        true
    }
}

/// Fill `table` with the session bindings the workers recorded, as each worker answers.
/// Best effort: a worker that does not answer in time is left out, and the whole recovery
/// stops at [`WORKER_SESSION_RECOVERY_DEADLINE`]. Returns the answers of workers the client
/// has not discovered, since a binding to a worker it does not route to is of no use.
async fn recover_bindings_from_workers(
    client: &Client,
    table: &SessionAffinity,
    discovered: &mut DiscoveredWorkers,
) -> Vec<WorkerSessions> {
    let mut applied = 0usize;
    let mut undiscovered = Vec::new();
    let recovery = async {
        let replies = recover_worker_session_affinity(
            client.endpoint.component(),
            table.ttl(),
            WORKER_SESSION_QUERY_TIMEOUT,
        )
        .await?;
        let mut replies = std::pin::pin!(replies);
        while let Some((worker_id, sessions)) = replies.next().await {
            // Nothing to apply now or later: an empty answer from an undiscovered worker
            // must not keep the late-apply task waiting for it.
            if sessions.is_empty() {
                continue;
            }
            if discovered.contains(worker_id) {
                applied += apply_worker_sessions(table, worker_id, sessions).await;
            } else {
                // Its bindings may never be applied, but its versions still order this
                // table's next one.
                if let Some(newest) = sessions.iter().map(|entry| entry.sequence).max() {
                    table.observe_replica_sequence(newest);
                }
                undiscovered.push((worker_id, sessions));
            }
        }
        anyhow::Ok(())
    };
    match tokio::time::timeout(WORKER_SESSION_RECOVERY_DEADLINE, recovery).await {
        Ok(Ok(())) => {}
        Ok(Err(error)) => {
            tracing::warn!(%error, "session-affinity recovery from workers failed");
        }
        Err(_) => {
            tracing::warn!(
                deadline_secs = WORKER_SESSION_RECOVERY_DEADLINE.as_secs(),
                "session-affinity recovery from workers stopped at its deadline; \
                 workers that had not answered are left out"
            );
        }
    }
    if applied > 0 {
        tracing::info!(
            recovered_sessions = applied,
            "recovered session-affinity bindings from workers"
        );
    }
    undiscovered
}

/// The snapshot query lists discovery itself, so at boot a worker can answer before the
/// client's instance watch, which fills one discovery event at a time, holds it. Apply such
/// an answer when its worker shows up, and give up after [`LATE_WORKER_GRACE`]: a worker
/// this client never routes to, such as one of another worker set on the same component,
/// never does.
async fn apply_when_discovered(
    table: WeakSessionAffinity,
    mut discovered: DiscoveredWorkers,
    mut undiscovered: Vec<WorkerSessions>,
) {
    let apply = async {
        loop {
            let (found, rest): (Vec<_>, Vec<_>) = undiscovered
                .into_iter()
                .partition(|(worker_id, _)| discovered.contains(*worker_id));
            undiscovered = rest;
            if !found.is_empty() {
                let Some(table) = table.upgrade() else {
                    return;
                };
                let mut applied = 0;
                for (worker_id, sessions) in found {
                    applied += apply_worker_sessions(&table, worker_id, sessions).await;
                }
                if applied > 0 {
                    tracing::info!(
                        recovered_sessions = applied,
                        "recovered session-affinity bindings from late-discovered workers"
                    );
                }
            }
            if undiscovered.is_empty() || !discovered.changed().await {
                return;
            }
        }
    };
    let _ = tokio::time::timeout(LATE_WORKER_GRACE, apply).await;
}

/// Apply one worker's snapshot and return how many bindings it changed. A snapshot can hold
/// a full worker table, so the executor gets the thread back between chunks.
async fn apply_worker_sessions(
    table: &SessionAffinity,
    worker_id: WorkerId,
    sessions: Vec<WorkerSessionAffinityEntry>,
) -> usize {
    let mut applied = 0;
    for (index, entry) in sessions.into_iter().enumerate() {
        if index != 0 && index % RECOVERY_APPLY_CHUNK == 0 {
            tokio::task::yield_now().await;
        }
        let outcome = table.apply_recovered_binding(
            entry.session_id,
            AffinityTarget::new(worker_id, entry.dp_rank),
            AffinityVersion {
                sequence: entry.sequence,
                writer_id: entry.writer_id,
            },
            entry.idle_ms,
        );
        applied += usize::from(matches!(
            outcome,
            ReplicaApplyOutcome::Inserted
                | ReplicaApplyOutcome::ReplacedExpired
                | ReplicaApplyOutcome::ReplacedNewer
                | ReplicaApplyOutcome::Refreshed
        ));
    }
    applied
}

impl Drop for ReplicaSyncRuntime {
    fn drop(&mut self) {
        if let Some(recovery) = &self.recovery {
            recovery.abort();
        }
        self.handle.shutdown_now();
        self.bus.shutdown_now();
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::session_affinity::{AffinityCoordinator, AffinityTarget as CoordinatorTarget};
    use dynamo_frontend_protocols::nvext::SessionAffinityId;
    use dynamo_kv_indexer::host::{
        LocalKvIndexer, WorkerKvQueryKind, WorkerKvQueryRequest, WorkerKvQueryResponse,
    };
    use dynamo_runtime::pipeline::{
        AsyncEngine, AsyncEngineContextProvider, ManyOut, ResponseStream, SingleIn, async_trait,
        network::Ingress,
    };
    use dynamo_runtime::{
        DistributedRuntime, Runtime,
        component::TransportType,
        discovery::{DiscoveryQuery, DiscoverySpec, EventChannelQuery},
        distributed::DistributedConfig,
    };
    use dynamo_session_affinity::host::{AffinityTarget, Hold};
    use dynamo_state_sync::indexer::WorkerKvQueryReply;
    use std::sync::Arc;
    use std::time::Duration;

    #[tokio::test]
    async fn replica_runtime_drop_unregisters_before_replacement() {
        let runtime = Runtime::from_current().unwrap();
        let drt = DistributedRuntime::new(runtime, DistributedConfig::process_local())
            .await
            .unwrap();
        let namespace_name = format!("session-affinity-replica-{}", uuid::Uuid::new_v4());
        let component_name = "workers";
        let component = drt
            .namespace(namespace_name.clone())
            .unwrap()
            .component(component_name)
            .unwrap();
        let endpoint = component.endpoint("generate");
        let query = DiscoveryQuery::EventChannels(EventChannelQuery::endpoint_topic(
            endpoint.id(),
            SESSION_AFFINITY_SUBJECT,
        ));
        let client = endpoint.client().await.unwrap();

        let original = AffinityCoordinator::new(
            Duration::from_secs(10),
            crate::session_affinity::SessionAffinityMode::Hard,
        )
        .unwrap();
        let shared = original.clone();
        let (first, second) = tokio::join!(
            original.enable_replica_sync(client.clone(), WorkerRecovery::BeforeServing),
            shared.enable_replica_sync(client.clone(), WorkerRecovery::BeforeServing),
        );
        first.unwrap();
        second.unwrap();
        wait_for_registration_count(&drt, &query, 1).await;

        drop(original);
        shared
            .enable_replica_sync(client.clone(), WorkerRecovery::BeforeServing)
            .await
            .unwrap();
        wait_for_registration_count(&drt, &query, 1).await;
        drop(shared);
        wait_for_registration_count(&drt, &query, 0).await;

        let replacement = AffinityCoordinator::new(
            Duration::from_secs(10),
            crate::session_affinity::SessionAffinityMode::Hard,
        )
        .unwrap();
        replacement
            .enable_replica_sync(client, WorkerRecovery::BeforeServing)
            .await
            .unwrap();
        wait_for_registration_count(&drt, &query, 1).await;

        drop(replacement);
        wait_for_registration_count(&drt, &query, 0).await;
    }

    #[tokio::test]
    async fn two_coordinators_replicate_bindings_over_event_plane_replica_bus() {
        let runtime = Runtime::from_current().unwrap();
        let drt = DistributedRuntime::new(runtime, DistributedConfig::process_local())
            .await
            .unwrap();
        let namespace_name = format!("session-affinity-e2e-{}", uuid::Uuid::new_v4());
        let component = drt
            .namespace(namespace_name)
            .unwrap()
            .component("workers")
            .unwrap();
        let endpoint = component.endpoint("generate");
        let client = endpoint.client().await.unwrap();

        let worker_id = drt.discovery().instance_id();
        let _registered = drt
            .discovery()
            .register(DiscoverySpec::Endpoint {
                namespace: endpoint.component().namespace().name(),
                component: endpoint.component().name().to_string(),
                endpoint: endpoint.name().to_string(),
                transport: TransportType::Tcp("tcp://127.0.0.1:1".to_string()),
                device_type: None,
                request_plane_codec: None,
            })
            .await
            .unwrap();
        tokio::time::timeout(Duration::from_secs(5), async {
            while !client
                .instance_source
                .borrow()
                .iter()
                .any(|instance| instance.id() == worker_id)
            {
                tokio::time::sleep(Duration::from_millis(10)).await;
            }
        })
        .await
        .expect("worker instance should appear in client discovery");

        let coord_a = AffinityCoordinator::new(
            Duration::from_secs(30),
            crate::session_affinity::SessionAffinityMode::Hard,
        )
        .unwrap();
        let coord_b = AffinityCoordinator::new(
            Duration::from_secs(30),
            crate::session_affinity::SessionAffinityMode::Hard,
        )
        .unwrap();
        for coordinator in [&coord_a, &coord_b] {
            coordinator
                .enable_replica_sync(client.clone(), WorkerRecovery::BeforeServing)
                .await
                .unwrap();
        }

        let query = DiscoveryQuery::EventChannels(EventChannelQuery::endpoint_topic(
            endpoint.id(),
            SESSION_AFFINITY_SUBJECT,
        ));
        wait_for_registration_count(&drt, &query, 2).await;

        let session = SessionAffinityId::new("e2e-session");
        let target = CoordinatorTarget::new(worker_id, Some(0));
        let hold = coord_a.acquire(&session, None).await.unwrap();
        let lease = match hold {
            Hold::Initialize(init) => init
                .commit(AffinityTarget::new(worker_id, Some(0)))
                .unwrap(),
            Hold::Bound { lease, .. } => lease,
        };
        tokio::time::timeout(Duration::from_secs(5), async {
            loop {
                if coord_b.query_target(&session, None).unwrap() == Some(target) {
                    return;
                }
                let _ = coord_a.acquire(&session, None).await.unwrap();
                tokio::time::sleep(Duration::from_millis(25)).await;
            }
        })
        .await
        .expect("coord_b should receive session binding over EventPlaneSubjectBus");

        // Exercise the discovery-based worker filter on the live EventPlane path:
        // commit an unregistered worker followed by a second registered-worker session.
        let unknown_session = SessionAffinityId::new("e2e-unregistered-worker");
        let hold_unknown = coord_a.acquire(&unknown_session, None).await.unwrap();
        let lease_unknown = match hold_unknown {
            Hold::Initialize(init) => init
                .commit(AffinityTarget::new(worker_id ^ 1, Some(0)))
                .unwrap(),
            Hold::Bound { lease, .. } => lease,
        };

        let session_two = SessionAffinityId::new("e2e-session-2");
        let hold_two = coord_a.acquire(&session_two, None).await.unwrap();
        let lease_two = match hold_two {
            Hold::Initialize(init) => init
                .commit(AffinityTarget::new(worker_id, Some(0)))
                .unwrap(),
            Hold::Bound { lease, .. } => lease,
        };
        tokio::time::timeout(Duration::from_secs(5), async {
            loop {
                if coord_b.query_target(&session_two, None).unwrap() == Some(target) {
                    return;
                }
                tokio::time::sleep(Duration::from_millis(10)).await;
            }
        })
        .await
        .expect("coord_b should receive second registered-worker session");
        assert_eq!(coord_b.query_target(&unknown_session, None).unwrap(), None);

        drop(lease_two);
        drop(lease_unknown);
        drop(lease);
        drop(coord_a);
        drop(coord_b);
        wait_for_registration_count(&drt, &query, 0).await;
    }

    /// What a worker's query endpoint does with a session snapshot query: answer from the
    /// sessions its local indexer recorded.
    struct RecordingWorker {
        worker_id: u64,
        indexer: Arc<LocalKvIndexer>,
        /// When set, the worker answers only once the test adds a permit.
        gate: Option<Arc<tokio::sync::Semaphore>>,
    }

    #[async_trait]
    impl AsyncEngine<SingleIn<WorkerKvQueryRequest>, ManyOut<WorkerKvQueryReply>, anyhow::Error>
        for RecordingWorker
    {
        async fn generate(
            &self,
            request: SingleIn<WorkerKvQueryRequest>,
        ) -> anyhow::Result<ManyOut<WorkerKvQueryReply>> {
            let (request, context) = request.into_parts();
            let WorkerKvQueryKind::SessionSnapshot { max_idle_ms } = request.kind else {
                anyhow::bail!("only session snapshot queries are expected");
            };
            if let Some(gate) = &self.gate {
                gate.acquire().await?.forget();
            }
            let reply = WorkerKvQueryReply(WorkerKvQueryResponse::SessionSnapshot {
                worker_id: self.worker_id,
                sessions: self
                    .indexer
                    .session_affinity_snapshot(max_idle_ms.map(Duration::from_millis)),
            });
            Ok(ResponseStream::new(
                Box::pin(futures::stream::iter([reply])),
                context.context(),
            ))
        }
    }

    /// A worker older than the session snapshot query: it cannot decode the request, so it
    /// never opens a response stream.
    struct SilentWorker;

    #[async_trait]
    impl AsyncEngine<SingleIn<WorkerKvQueryRequest>, ManyOut<WorkerKvQueryReply>, anyhow::Error>
        for SilentWorker
    {
        async fn generate(
            &self,
            _request: SingleIn<WorkerKvQueryRequest>,
        ) -> anyhow::Result<ManyOut<WorkerKvQueryReply>> {
            std::future::pending().await
        }
    }

    /// A worker that answers only when `barrier` lets it through. With one such worker per
    /// waiter, that is when all of them are being asked at the same time.
    struct BarrierWorker {
        worker_id: u64,
        barrier: Arc<tokio::sync::Barrier>,
    }

    #[async_trait]
    impl AsyncEngine<SingleIn<WorkerKvQueryRequest>, ManyOut<WorkerKvQueryReply>, anyhow::Error>
        for BarrierWorker
    {
        async fn generate(
            &self,
            request: SingleIn<WorkerKvQueryRequest>,
        ) -> anyhow::Result<ManyOut<WorkerKvQueryReply>> {
            let (_, context) = request.into_parts();
            self.barrier.wait().await;
            let reply = WorkerKvQueryReply(WorkerKvQueryResponse::SessionSnapshot {
                worker_id: self.worker_id,
                sessions: Vec::new(),
            });
            Ok(ResponseStream::new(
                Box::pin(futures::stream::iter([reply])),
                context.context(),
            ))
        }
    }

    /// The workers are asked at the same time, not one after another: three of them answer
    /// only once all three have been asked. A worker that never answers is left out when
    /// its query times out, without holding the others back, and only worker KV query
    /// endpoints are asked: the component's other endpoints serve requests, not snapshots.
    #[tokio::test]
    async fn snapshot_queries_run_concurrently_past_a_worker_that_never_answers() {
        let runtime = Runtime::from_current().unwrap();
        let drt = DistributedRuntime::new(runtime, DistributedConfig::process_local())
            .await
            .unwrap();
        let component = drt
            .namespace(format!("session-affinity-silent-{}", uuid::Uuid::new_v4()))
            .unwrap()
            .component("workers")
            .unwrap();

        let mut endpoints = Vec::new();
        let barrier = Arc::new(tokio::sync::Barrier::new(3));
        for worker_id in 1..=3 {
            endpoints.push(
                component
                    .endpoint(dynamo_state_sync::indexer::worker_kv_query_endpoint_name(
                        worker_id,
                    ))
                    .endpoint_builder()
                    .handler(
                        Ingress::for_engine(Arc::new(BarrierWorker {
                            worker_id,
                            barrier: barrier.clone(),
                        }))
                        .unwrap(),
                    )
                    .start_with_registration()
                    .await
                    .unwrap(),
            );
        }
        endpoints.push(
            component
                .endpoint(dynamo_state_sync::indexer::worker_kv_query_endpoint_name(4))
                .endpoint_builder()
                .handler(Ingress::for_engine(Arc::new(SilentWorker)).unwrap())
                .start_with_registration()
                .await
                .unwrap(),
        );
        // An endpoint that is not a worker KV query endpoint is not queried. This one would
        // answer with a session of its own, which must not come back.
        let other_endpoint = Arc::new(LocalKvIndexer::new(
            tokio_util::sync::CancellationToken::new(),
            16,
            Arc::new(dynamo_kv_indexer::host::KvIndexerMetrics::new_unregistered()),
            4,
        ));
        let _other_in_flight = other_endpoint.begin_session_request("not-queried", Some(0), 9, 1);
        endpoints.push(
            component
                .endpoint("generate")
                .endpoint_builder()
                .handler(
                    Ingress::for_engine(Arc::new(RecordingWorker {
                        worker_id: 99,
                        indexer: other_endpoint,
                        gate: None,
                    }))
                    .unwrap(),
                )
                .start_with_registration()
                .await
                .unwrap(),
        );

        let replies = recover_worker_session_affinity(
            &component,
            Duration::from_secs(60),
            Duration::from_secs(1),
        )
        .await
        .unwrap();
        let mut answered: Vec<_> = replies.map(|(worker_id, _)| worker_id).collect().await;
        answered.sort_unstable();
        assert_eq!(answered, [1, 2, 3]);
    }

    /// One worker with a served snapshot endpoint, and a session `live` the first router
    /// bound to it: the worker recorded the stamp that router dispatched, and the request is
    /// still in flight.
    struct RecordedSession {
        drt: DistributedRuntime,
        endpoint: dynamo_runtime::component::Endpoint,
        client: Client,
        worker_id: u64,
        stamped: AffinityVersion,
        _in_flight: dynamo_kv_indexer::host::WorkerSessionRequest,
        _query_endpoint: dynamo_runtime::component::StartedEndpoint,
    }

    const RECOVERY_TTL: Duration = Duration::from_secs(1);

    impl RecordedSession {
        async fn new() -> Self {
            Self::with_gate(None).await
        }

        /// As [`Self::new`], with a worker that answers only once `gate` has a permit.
        async fn with_gate(gate: Option<Arc<tokio::sync::Semaphore>>) -> Self {
            let runtime = Runtime::from_current().unwrap();
            let drt = DistributedRuntime::new(runtime, DistributedConfig::process_local())
                .await
                .unwrap();
            let component = drt
                .namespace(format!(
                    "session-affinity-recovery-{}",
                    uuid::Uuid::new_v4()
                ))
                .unwrap()
                .component("workers")
                .unwrap();
            let endpoint = component.endpoint("generate");
            let client = endpoint.client().await.unwrap();
            let worker_id = drt.discovery().instance_id();
            let indexer = Arc::new(LocalKvIndexer::new(
                tokio_util::sync::CancellationToken::new(),
                16,
                Arc::new(dynamo_kv_indexer::host::KvIndexerMetrics::new_unregistered()),
                4,
            ));

            let first = AffinityCoordinator::new(
                RECOVERY_TTL,
                crate::session_affinity::SessionAffinityMode::Hard,
            )
            .unwrap();
            let mut hold = first
                .acquire(&SessionAffinityId::new("live"), None)
                .await
                .unwrap();
            let (session_id, stamped) = hold
                .stamp_version(AffinityTarget::new(worker_id, Some(0)))
                .unwrap();
            let in_flight = indexer.begin_session_request(
                session_id,
                Some(0),
                stamped.sequence,
                stamped.writer_id,
            );
            drop(
                first
                    .commit(hold, CoordinatorTarget::new(worker_id, Some(0)))
                    .unwrap(),
            );

            let query_endpoint = component
                .endpoint(dynamo_state_sync::indexer::worker_kv_query_endpoint_name(1))
                .endpoint_builder()
                .handler(
                    Ingress::for_engine(Arc::new(RecordingWorker {
                        worker_id,
                        indexer: indexer.clone(),
                        gate,
                    }))
                    .unwrap(),
                )
                .start_with_registration()
                .await
                .unwrap();
            Self {
                drt,
                endpoint,
                client,
                worker_id,
                stamped,
                _in_flight: in_flight,
                _query_endpoint: query_endpoint,
            }
        }

        fn target(&self) -> CoordinatorTarget {
            CoordinatorTarget::new(self.worker_id, Some(0))
        }

        /// Register the worker's `generate` instance, which is what the client discovers.
        async fn register_worker(&self) {
            self.drt
                .discovery()
                .register(DiscoverySpec::Endpoint {
                    namespace: self.endpoint.component().namespace().name(),
                    component: self.endpoint.component().name().to_string(),
                    endpoint: self.endpoint.name().to_string(),
                    transport: TransportType::Tcp("tcp://127.0.0.1:1".to_string()),
                    device_type: None,
                    request_plane_codec: None,
                })
                .await
                .unwrap();
        }

        /// Register the worker and wait until the client has discovered it.
        async fn register_discovered_worker(&self) {
            self.register_worker().await;
            tokio::time::timeout(Duration::from_secs(5), async {
                let mut instances = self.client.instance_source.as_ref().clone();
                while instances.borrow_and_update().is_empty() {
                    instances.changed().await.unwrap();
                }
            })
            .await
            .expect("worker instance should appear in client discovery");
        }

        async fn boot(&self, recovery: WorkerRecovery) -> AffinityCoordinator {
            let booted = AffinityCoordinator::new(
                RECOVERY_TTL,
                crate::session_affinity::SessionAffinityMode::Hard,
            )
            .unwrap();
            booted
                .enable_replica_sync(self.client.clone(), recovery)
                .await
                .unwrap();
            booted
        }

        /// Wait for `booted` to hold the `live` session's binding.
        async fn wait_for_recovered_binding(&self, booted: &AffinityCoordinator) {
            let live = SessionAffinityId::new("live");
            tokio::time::timeout(Duration::from_secs(5), async {
                while booted.query_target(&live, None).unwrap() != Some(self.target()) {
                    tokio::time::sleep(Duration::from_millis(10)).await;
                }
            })
            .await
            .expect("the worker's recorded binding should be applied");
        }
    }

    /// A router that boots after a session was bound recovers the binding from the worker
    /// that served it, with the target and the version the first router stamped, before
    /// `enable_replica_sync` returns.
    #[tokio::test]
    async fn booting_coordinator_recovers_bindings_recorded_by_workers() {
        let recorded = RecordedSession::new().await;
        recorded.register_discovered_worker().await;

        let booted = recorded.boot(WorkerRecovery::BeforeServing).await;
        // No waiting here: the recovery ran inside `enable_replica_sync`.
        let live = SessionAffinityId::new("live");
        assert_eq!(
            booted.query_target(&live, None).unwrap(),
            Some(recorded.target())
        );
        // The recovered binding carries the stamped version: the next request reuses it.
        let mut hold = booted.acquire(&live, None).await.unwrap();
        assert_eq!(
            hold.stamp_version(AffinityTarget::new(recorded.worker_id, Some(0)))
                .map(|(_, version)| version),
            Some(recorded.stamped)
        );
    }

    /// At boot a worker can answer the snapshot query before the client has discovered it.
    /// Its bindings are applied when it shows up, not dropped.
    #[tokio::test]
    async fn bindings_of_a_worker_discovered_after_it_answered_are_applied() {
        let recorded = RecordedSession::new().await;
        let booted = recorded.boot(WorkerRecovery::BeforeServing).await;
        let live = SessionAffinityId::new("live");
        assert_eq!(booted.query_target(&live, None).unwrap(), None);

        recorded.register_worker().await;
        recorded.wait_for_recovered_binding(&booted).await;
    }

    /// A worker the client has not discovered may still show up, so its answer is kept for
    /// a while. An answer with no sessions is not: there is nothing to apply later, and
    /// nothing should wait out the grace period for it.
    #[tokio::test]
    async fn empty_answer_of_an_undiscovered_worker_is_not_kept() {
        let runtime = Runtime::from_current().unwrap();
        let drt = DistributedRuntime::new(runtime, DistributedConfig::process_local())
            .await
            .unwrap();
        let component = drt
            .namespace(format!("session-affinity-empty-{}", uuid::Uuid::new_v4()))
            .unwrap()
            .component("workers")
            .unwrap();
        let client = component.endpoint("generate").client().await.unwrap();
        let _query_endpoint = component
            .endpoint(dynamo_state_sync::indexer::worker_kv_query_endpoint_name(1))
            .endpoint_builder()
            .handler(
                Ingress::for_engine(Arc::new(RecordingWorker {
                    worker_id: 7,
                    indexer: Arc::new(LocalKvIndexer::new(
                        tokio_util::sync::CancellationToken::new(),
                        16,
                        Arc::new(dynamo_kv_indexer::host::KvIndexerMetrics::new_unregistered()),
                        4,
                    )),
                    gate: None,
                }))
                .unwrap(),
            )
            .start_with_registration()
            .await
            .unwrap();

        let table = SessionAffinity::with_config(
            dynamo_session_affinity::host::SessionAffinityConfig::new(RECOVERY_TTL),
        )
        .unwrap();
        let runtime = ReplicaSyncRuntime::start(client, &table, WorkerRecovery::BeforeServing)
            .await
            .unwrap();
        assert!(runtime.recovery.is_none());
    }

    /// The prefill hop builds its table while it refuses requests, so that table does not
    /// wait for the workers: `enable_replica_sync` returns while a worker has yet to
    /// answer, and the binding is applied when it does.
    #[tokio::test]
    async fn while_serving_recovery_does_not_hold_up_the_table() {
        let gate = Arc::new(tokio::sync::Semaphore::new(0));
        let recorded = RecordedSession::with_gate(Some(gate.clone())).await;
        recorded.register_discovered_worker().await;

        let booted = recorded.boot(WorkerRecovery::WhileServing).await;
        let live = SessionAffinityId::new("live");
        assert_eq!(booted.query_target(&live, None).unwrap(), None);

        // Only now may the worker answer. Had the start waited for it, the query would
        // have timed out before this, and the binding would never arrive.
        gate.add_permits(1);
        recorded.wait_for_recovered_binding(&booted).await;
    }

    async fn wait_for_registration_count(
        drt: &DistributedRuntime,
        query: &DiscoveryQuery,
        expected: usize,
    ) {
        tokio::time::timeout(Duration::from_secs(5), async {
            loop {
                let registrations = drt.discovery().list(query.clone()).await.unwrap();
                if registrations.len() == expected {
                    return;
                }
                tokio::time::sleep(Duration::from_millis(10)).await;
            }
        })
        .await
        .unwrap_or_else(|_| panic!("expected {expected} replica sync registrations"));
    }
}
