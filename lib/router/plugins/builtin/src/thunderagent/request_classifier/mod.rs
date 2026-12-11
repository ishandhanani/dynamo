// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! ThunderAgent on the router's dispatch gate.
//!
//! The classifier records each session request and returns at once; the gate decides, head by
//! head, whether a queued turn may go and where; lifecycle events settle the ledger. The router
//! queue keeps the waiting turns, in per-session lanes it keys by session id, so a held session blocks only itself.

mod capacity;
mod scheduler;

pub use capacity::{WorkerCapacityProvider, WorkerCapacitySnapshot};

use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, OnceLock};
use std::time::Duration;

use tokio::time::Instant;

use async_trait::async_trait;
use dynamo_kv_router::plugins::experimental::dispatch_gate::{
    DispatchDecision, DispatchGate, DispatchHead, DispatchRecheck,
};
use dynamo_kv_router::plugins::experimental::state_sync::{
    ReplicaBus, StateSyncEvent, StateSyncHandle,
};
use dynamo_kv_router::plugins::request_classifier::*;
use parking_lot::Mutex;
use thiserror::Error;

use self::scheduler::{ProgramWireEvent, RequestRegistration, State};
use super::{ConfigError, ThunderAgentConfig};

const THUNDERAGENT_PROGRAMS_SUBJECT: &str = "plugin.thunderagent.programs.v1";

/// The most program records one frame carries. One ledger event usually changes one program;
/// a pause pass over a full rank changes hundreds, and a frame has to stay well under a
/// brokered transport's message limit.
const MAX_RECORDS_PER_FRAME: usize = 256;

/// How long one capacity snapshot serves gate checks before it is rebuilt from the host's
/// worker view. Checks run once per queue head per dispatch pass; rebuilding per check would
/// allocate per head.
const CAPACITY_SNAPSHOT_TTL: Duration = Duration::from_millis(100);

fn capacity_provider(context: RequestClassifierContext) -> Arc<dyn WorkerCapacityProvider> {
    let block_size = u64::from(context.block_size());
    Arc::new(move || {
        let workers = context.workers();
        let live_workers = workers.iter().map(|worker| worker.worker());
        let capacities = workers.iter().filter_map(|worker| {
            let total_kv_blocks = worker.total_kv_blocks()?;
            let capacity = total_kv_blocks.saturating_mul(block_size);
            Some((
                worker.worker(),
                usize::try_from(capacity).unwrap_or(usize::MAX),
            ))
        });
        Arc::new(WorkerCapacitySnapshot::new(capacities).with_live_workers(live_workers))
    })
}

fn classifier_provider(
    parameters: &RequestClassifierParameters,
) -> Result<RequestClassifierFactory, RequestClassifierProviderError> {
    let config: ThunderAgentConfig = parameters.deserialize()?;
    config
        .validate()
        .map_err(|error| RequestClassifierProviderError::new(error.to_string()))?;

    Ok(Arc::new(move |context| {
        let replica_bus = context.replica_bus().cloned();
        let capacity_provider = capacity_provider(context);
        Box::new(
            ThunderAgentClassifier::new_with_replica_bus(
                config.clone(),
                capacity_provider,
                replica_bus,
            )
            .expect("ThunderAgent configuration was validated during catalog resolution"),
        )
    }))
}

pub(crate) fn register(
    registry: &mut RouterPluginRegistry,
) -> Result<(), RequestClassifierRegistryError> {
    registry.register_request_classifier(
        super::THUNDERAGENT_CLASSIFIER_TYPE,
        Arc::new(classifier_provider),
    )
}

#[derive(Debug, Error)]
pub(crate) enum ThunderAgentError {
    #[error("session-aware classification requires a request ID")]
    MissingRequestId,

    #[error("request {0:?} is already active in the ThunderAgent classifier")]
    DuplicateRequestId(String),

    #[error("ThunderAgent is already tracking its configured limit of {limit} requests")]
    RequestLimitExceeded { limit: usize },
}

struct Inner {
    state: Mutex<State>,
    capacity_provider: Arc<dyn WorkerCapacityProvider>,
    capacity_cache: Mutex<Option<(Instant, Arc<WorkerCapacitySnapshot>)>>,
    recheck: OnceLock<DispatchRecheck>,
    /// A frame is the program records of one ledger event.
    sync: OnceLock<StateSyncHandle<Vec<ProgramWireEvent>>>,
    /// Gaps seen in the peers' frame sequences.
    sync_gaps: AtomicU64,
}

impl Inner {
    /// Sends the programs one ledger event changed to the peers as one frame, so a peer
    /// decodes, locks its ledger, and wakes its queue once for the event, not once per
    /// program.
    fn flush_sync(&self, events: Vec<ProgramWireEvent>) {
        let Some(sync) = self.sync.get() else {
            return;
        };
        for frame in events.chunks(MAX_RECORDS_PER_FRAME) {
            if let Err(error) = sync.try_emit_ref(&frame) {
                tracing::trace!(
                    target: "thunderagent",
                    %error,
                    "dropped best-effort ThunderAgent sync update"
                );
            }
        }
    }

    fn apply_remote_event(&self, event: StateSyncEvent<Vec<ProgramWireEvent>>) {
        let changed = match event {
            StateSyncEvent::Delta { item: records, .. } => {
                let now = Instant::now();
                let mut state = self.state.lock();
                // Every record is applied, so this is not `any`, which stops at the first wake.
                let mut wake = false;
                for record in records {
                    wake |= state.apply_remote_event(record, now);
                }
                wake
            }
            StateSyncEvent::SequenceGap { source_id, missing } => {
                // Reported on the transport's reader task, once per gap: under sustained loss
                // that is every frame, so it is logged at powers of two like the drops.
                let gaps = self.sync_gaps.fetch_add(1, Ordering::Relaxed) + 1;
                if gaps.is_power_of_two() {
                    tracing::warn!(
                        target: "thunderagent",
                        source_id,
                        missing,
                        gaps,
                        "ThunderAgent state-sync source skipped envelopes"
                    );
                }
                false
            }
        };
        if changed {
            self.notify();
        }
    }

    /// The capacity snapshot for a caller that has already read the clock: `now` is that
    /// reading, so one call path reads it once, and never under the ledger lock.
    fn capacities(&self, now: Instant) -> Arc<WorkerCapacitySnapshot> {
        let mut cache = self.capacity_cache.lock();
        if let Some((taken_at, snapshot)) = cache.as_ref()
            && now.duration_since(*taken_at) < CAPACITY_SNAPSHOT_TTL
        {
            return Arc::clone(snapshot);
        }
        let snapshot = self.capacity_provider.snapshot();
        *cache = Some((now, Arc::clone(&snapshot)));
        snapshot
    }

    /// Wakes the router queue so held heads are asked again.
    fn notify(&self) {
        if let Some(recheck) = self.recheck.get() {
            recheck.notify();
        }
    }

    fn on_event(&self, event: ClassifyEvent) {
        let request_id = match &event {
            ClassifyEvent::Sent { request_id, .. }
            | ClassifyEvent::Completed { request_id, .. }
            | ClassifyEvent::Aborted { request_id, .. } => request_id,
            _ => return,
        };
        let debug_enabled = tracing::enabled!(target: "thunderagent", tracing::Level::DEBUG);
        // The snapshot is taken before the ledger lock, so a cache miss, O(workers), does
        // not hold up the actor's `check`.
        let now = Instant::now();
        let capacities = self.capacities(now);
        let (changed, telemetry, sync_events) = {
            let mut state = self.state.lock();
            if !state.requests.contains_key(request_id) {
                return;
            }
            let changed = state.on_event(event, &capacities, now);
            let sync_events = state.drain_sync_events(now);
            let telemetry = (changed && debug_enabled).then(|| state.telemetry());
            (changed, telemetry, sync_events)
        };
        self.flush_sync(sync_events);
        if !changed {
            return;
        }
        self.notify();
        if let Some(telemetry) = telemetry {
            tracing::debug!(
                target: "thunderagent",
                programs = telemetry.programs,
                active_programs = telemetry.active_programs,
                paused_programs = telemetry.paused_programs,
                marked_for_pause = telemetry.marked_for_pause,
                in_flight = telemetry.in_flight,
                tracked_requests = telemetry.tracked_requests,
                "ThunderAgent ledger changed"
            );
        }
    }
}

/// Program-aware admission on Dynamo's request-classifier and dispatch-gate seams.
pub struct ThunderAgentClassifier {
    inner: Arc<Inner>,
}

impl ThunderAgentClassifier {
    #[cfg(test)]
    pub fn new(
        config: ThunderAgentConfig,
        capacity_provider: Arc<dyn WorkerCapacityProvider>,
    ) -> Result<Self, ConfigError> {
        Self::new_with_replica_bus(config, capacity_provider, None)
    }

    pub fn new_with_replica_bus(
        config: ThunderAgentConfig,
        capacity_provider: Arc<dyn WorkerCapacityProvider>,
        replica_bus: Option<Arc<dyn ReplicaBus>>,
    ) -> Result<Self, ConfigError> {
        config.validate()?;
        let replica_id = replica_bus.as_ref().map(|bus| bus.replica_id());
        let resume_timeout_seconds = config.resume_timeout_seconds;
        let max_tracked_requests = config.max_tracked_requests;
        let inner = Arc::new(Inner {
            state: Mutex::new(State::new_with_sync(config, replica_id)),
            capacity_provider,
            capacity_cache: Mutex::new(None),
            recheck: OnceLock::new(),
            sync: OnceLock::new(),
            sync_gaps: AtomicU64::new(0),
        });
        if let Some(bus) = replica_bus {
            let weak = Arc::downgrade(&inner);
            match StateSyncHandle::open(bus.as_ref(), THUNDERAGENT_PROGRAMS_SUBJECT, move |event| {
                if let Some(inner) = weak.upgrade() {
                    inner.apply_remote_event(event);
                }
            }) {
                Ok(handle) => {
                    let _ = inner.sync.set(handle);
                }
                Err(error) => {
                    tracing::warn!(
                        target: "thunderagent",
                        %error,
                        "failed to open ThunderAgent state-sync handle; continuing local-only"
                    );
                    inner.state.lock().stop_sync();
                }
            }
        }
        tracing::info!(
            target: "thunderagent",
            resume_timeout_seconds,
            max_tracked_requests,
            replica_sync = inner.sync.get().is_some(),
            "ThunderAgent admission enabled"
        );
        Ok(Self { inner })
    }
}

#[async_trait]
impl RequestClassifier for ThunderAgentClassifier {
    fn classify(
        &mut self,
        mut request: ClassifyRequest,
        _workers: WorkerCandidates<'_>,
    ) -> Result<ClassifyRequest, Box<RequestClassifierError>> {
        let info = request.info();
        let Some(session) = info.session_context() else {
            return Ok(request);
        };
        let Some(request_id) = info.request_id().map(str::to_owned) else {
            return Err(
                Box::new(ThunderAgentError::MissingRequestId) as Box<RequestClassifierError>
            );
        };
        let session_id = session.session_id().to_owned();
        let registration = RequestRegistration::new(
            request_id,
            session_id.clone(),
            info.isl_tokens(),
            request.progress().clone(),
            session.session_final() == Some(true),
        )
        .with_pinned_worker(info.pinned_worker());
        self.inner
            .state
            .lock()
            .register(registration, Instant::now())
            .map_err(|error| Box::new(error) as Box<RequestClassifierError>)?;
        // A session's turns wait in their own lane, so a turn the gate holds, or a session
        // bound to a full worker, blocks only that session.
        request.set_lane_key(&session_id);
        Ok(request)
    }

    async fn on_event(&mut self, event: ClassifyEvent) {
        self.inner.on_event(event);
    }

    fn dispatch_gate(&self) -> Option<Arc<dyn DispatchGate>> {
        Some(Arc::new(ThunderAgentGate {
            inner: Arc::clone(&self.inner),
        }))
    }
}

struct ThunderAgentGate {
    inner: Arc<Inner>,
}

impl DispatchGate for ThunderAgentGate {
    fn check(&self, head: &DispatchHead<'_>) -> DispatchDecision {
        // `classify` registers only requests with a session, so nothing here knows a
        // sessionless head: it goes without the snapshot or the ledger lock.
        let info = head.info();
        let (Some(request_id), Some(_)) = (info.request_id(), info.session_context()) else {
            return DispatchDecision::Go { target: None };
        };
        let now = Instant::now();
        let capacities = self.inner.capacities(now);
        // A check settles retention deadlines that have passed, and a short one is announced:
        // it is sent now, not with the next turn, which a held head may wait a long time for.
        let (decision, sync_events) = {
            let mut state = self.inner.state.lock();
            let decision = state.check(request_id, &capacities, now);
            (decision, state.drain_sync_events(now))
        };
        self.inner.flush_sync(sync_events);
        decision
    }

    fn dispatched(&self, head: &DispatchHead<'_>, target: Option<WorkerWithDpRank>) {
        let info = head.info();
        let (Some(request_id), Some(_)) = (info.request_id(), info.session_context()) else {
            return;
        };
        let now = Instant::now();
        let capacities = self.inner.capacities(now);
        let (changed, sync_events) = {
            let mut state = self.inner.state.lock();
            let changed = state.dispatched(request_id, target, &capacities, now);
            let sync_events = state.drain_sync_events(now);
            (changed, sync_events)
        };
        self.inner.flush_sync(sync_events);
        if changed {
            self.inner.notify();
        }
    }

    fn attach(&self, recheck: DispatchRecheck) {
        let _ = self.inner.recheck.set(recheck);
    }
}

#[cfg(test)]
mod tests {
    use std::sync::atomic::AtomicUsize;

    use dynamo_kv_router::plugins::experimental::dispatch_gate::{
        DispatchDecision, DispatchGate, DispatchHead, DispatchRecheck,
    };
    use dynamo_kv_router::plugins::request_classifier::*;
    use dynamo_kv_router::plugins::testing::{
        classify, classify_request, request_progress, request_progress_pair,
    };
    use dynamo_state_sync_core::{
        InboundHandler, InboundItem, ReplicaBusError, ReplicaChannel, ReplicaEnvelope,
        ReplicaPublisher,
    };

    use super::scheduler::ProgramLifecycle;
    use super::*;

    fn config() -> ThunderAgentConfig {
        ThunderAgentConfig {
            buffer_per_program: 100,
            ..Default::default()
        }
    }

    fn capacities(values: &[(u64, usize)]) -> Arc<WorkerCapacitySnapshot> {
        let workers: Vec<_> = values
            .iter()
            .map(|&(id, _)| WorkerWithDpRank::new(id, 0))
            .collect();
        Arc::new(
            WorkerCapacitySnapshot::new(
                values
                    .iter()
                    .map(|&(id, capacity)| (WorkerWithDpRank::new(id, 0), capacity)),
            )
            .with_live_workers(workers),
        )
    }

    fn classifier(values: &[(u64, usize)]) -> ThunderAgentClassifier {
        let snapshot = capacities(values);
        ThunderAgentClassifier::new(config(), Arc::new(move || Arc::clone(&snapshot))).unwrap()
    }

    /// One end of two buses joined back to back. A frame this end publishes is handed
    /// straight to the other end's inline handler on the publishing thread, the way the
    /// event-plane bus hands frames over on its reader task.
    struct LoopbackBus {
        replica_id: u64,
        inbound: Arc<Mutex<Option<InboundHandler>>>,
        peer_inbound: Arc<Mutex<Option<InboundHandler>>>,
        frames: Arc<AtomicUsize>,
    }

    impl LoopbackBus {
        fn pair() -> (Arc<Self>, Arc<Self>) {
            let (first, second) = (Arc::default(), Arc::default());
            let end = |replica_id, inbound: &Arc<_>, peer_inbound: &Arc<_>| {
                Arc::new(Self {
                    replica_id,
                    inbound: Arc::clone(inbound),
                    peer_inbound: Arc::clone(peer_inbound),
                    frames: Arc::default(),
                })
            };
            (end(1, &first, &second), end(2, &second, &first))
        }

        /// How many frames this end has published.
        fn frames(&self) -> usize {
            self.frames.load(Ordering::Relaxed)
        }
    }

    impl ReplicaBus for LoopbackBus {
        fn replica_id(&self) -> u64 {
            self.replica_id
        }

        fn open_channel(&self, topic: &str) -> Result<ReplicaChannel, ReplicaBusError> {
            Err(ReplicaBusError::UnsupportedTopic(topic.to_owned()))
        }

        fn open_inline(
            &self,
            _topic: &str,
            on_item: InboundHandler,
        ) -> Result<Option<ReplicaPublisher>, ReplicaBusError> {
            *self.inbound.lock() = Some(on_item);
            let peer_inbound = Arc::clone(&self.peer_inbound);
            let frames = Arc::clone(&self.frames);
            let source_id = self.replica_id;
            Ok(Some(ReplicaPublisher::new(source_id, move |payload| {
                frames.fetch_add(1, Ordering::Relaxed);
                let handler = peer_inbound.lock().clone();
                if let Some(handler) = handler {
                    handler(InboundItem::Message(ReplicaEnvelope { source_id, payload }));
                }
                Ok(())
            })))
        }
    }

    /// A bus that cannot open a topic.
    struct ClosedBus;

    impl ReplicaBus for ClosedBus {
        fn replica_id(&self) -> u64 {
            3
        }

        fn open_channel(&self, _topic: &str) -> Result<ReplicaChannel, ReplicaBusError> {
            Err(ReplicaBusError::Closed)
        }
    }

    fn synced_classifier(
        config: ThunderAgentConfig,
        values: &[(u64, usize)],
        bus: Arc<LoopbackBus>,
    ) -> ThunderAgentClassifier {
        let snapshot = capacities(values);
        ThunderAgentClassifier::new_with_replica_bus(
            config,
            Arc::new(move || Arc::clone(&snapshot)),
            Some(bus),
        )
        .unwrap()
    }

    /// Classifies a turn and takes it through the gate; returns the worker it was sent to.
    async fn dispatch_turn(
        classifier: &mut ThunderAgentClassifier,
        request_id: &str,
        session: &SessionContext,
        tokens: usize,
    ) -> WorkerWithDpRank {
        let request = classify_request(tokens, Some(request_id), Some(session.clone()), None);
        assert!(classify(classifier, request).is_ok());
        let gate = classifier.dispatch_gate().unwrap();
        let head = head(request_id, session, tokens);
        let worker = match gate.check(&head) {
            DispatchDecision::Go { target } => target.expect("target worker"),
            other => panic!("expected Go, got {other:?}"),
        };
        gate.dispatched(&head, Some(worker));
        classifier
            .on_event(ClassifyEvent::Sent {
                request_id: request_id.to_owned(),
                worker,
            })
            .await;
        worker
    }

    async fn complete_turn(
        classifier: &mut ThunderAgentClassifier,
        request_id: &str,
        worker: WorkerWithDpRank,
        context_tokens: usize,
    ) {
        classifier
            .on_event(ClassifyEvent::Completed {
                request_id: request_id.to_owned(),
                worker,
                context_tokens: Some(context_tokens),
            })
            .await;
    }

    fn session_request(request_id: &str, session_id: &str, tokens: usize) -> ClassifyRequest {
        classify_request(
            tokens,
            Some(request_id),
            Some(SessionContext::new(session_id.into(), None, None, None)),
            None,
        )
    }

    fn head<'a>(
        request_id: &'a str,
        session: &'a SessionContext,
        tokens: usize,
    ) -> DispatchHead<'a> {
        DispatchHead::new(
            Some(request_id),
            Some(session),
            tokens,
            None,
            "default",
            Instant::now(),
        )
    }

    fn attach_counter(gate: &dyn DispatchGate) -> Arc<AtomicUsize> {
        let wakes = Arc::new(AtomicUsize::new(0));
        let counter = Arc::clone(&wakes);
        gate.attach(DispatchRecheck::new(Arc::new(move || {
            counter.fetch_add(1, Ordering::Relaxed);
        })));
        wakes
    }

    #[test]
    fn derives_capacity_and_liveness_from_the_host_context() {
        let context = RequestClassifierContext::new(16, move || {
            vec![
                WorkerInfo::new(
                    WorkerWithDpRank::new(1, 0),
                    WorkerCapacity::new(None, Some(10)),
                ),
                WorkerInfo::new(WorkerWithDpRank::new(2, 0), WorkerCapacity::default()),
            ]
        });
        let snapshot = capacity_provider(context).snapshot();
        assert_eq!(snapshot.capacity(WorkerWithDpRank::new(1, 0)), Some(160));
        assert!(snapshot.is_live(WorkerWithDpRank::new(2, 0)));
        assert!(!snapshot.is_live(WorkerWithDpRank::new(3, 0)));
    }

    #[tokio::test]
    async fn classify_returns_at_once_and_the_gate_decides() {
        // Room for one 200-token turn plus its buffer, not two.
        let mut classifier = classifier(&[(1, 500)]);
        let gate = classifier
            .dispatch_gate()
            .expect("ThunderAgent exposes a gate");
        let wakes = attach_counter(gate.as_ref());

        // A request without a session passes through untouched.
        let plain = classify_request(10, Some("plain"), None, None);
        assert!(classify(&mut classifier, plain).is_ok());

        let session_a = SessionContext::new("a".into(), None, None, None);
        let session_b = SessionContext::new("b".into(), None, None, None);
        assert!(classify(&mut classifier, session_request("a1", "a", 200)).is_ok());
        assert!(classify(&mut classifier, session_request("b1", "b", 200)).is_ok());

        // a fits; b must wait for room, with a forced-dispatch time.
        assert_eq!(
            gate.check(&head("a1", &session_a, 200)),
            DispatchDecision::Go {
                target: Some(WorkerWithDpRank::new(1, 0))
            }
        );
        gate.dispatched(
            &head("a1", &session_a, 200),
            Some(WorkerWithDpRank::new(1, 0)),
        );
        assert!(matches!(
            gate.check(&head("b1", &session_b, 200)),
            DispatchDecision::Hold { until: Some(_) }
        ));
        // Heads the ledger does not know go through.
        assert_eq!(
            gate.check(&DispatchHead::new(
                Some("unknown"),
                None,
                1,
                None,
                "default",
                Instant::now()
            )),
            DispatchDecision::Go { target: None }
        );

        // a's turn ends at 50 context tokens: the ledger changes and the queue is woken for b.
        let before = wakes.load(Ordering::Relaxed);
        classifier
            .on_event(ClassifyEvent::Sent {
                request_id: "a1".into(),
                worker: WorkerWithDpRank::new(1, 0),
            })
            .await;
        classifier
            .on_event(ClassifyEvent::Completed {
                request_id: "a1".into(),
                worker: WorkerWithDpRank::new(1, 0),
                context_tokens: Some(50),
            })
            .await;
        assert!(wakes.load(Ordering::Relaxed) > before);
        assert_eq!(
            gate.check(&head("b1", &session_b, 200)),
            DispatchDecision::Go {
                target: Some(WorkerWithDpRank::new(1, 0))
            }
        );
    }

    #[tokio::test]
    async fn classification_requires_a_request_id_for_session_traffic() {
        let mut classifier = classifier(&[(1, 400)]);
        let request = classify_request(
            10,
            None,
            Some(SessionContext::new("a".into(), None, None, None)),
            None,
        );
        let error = classify(&mut classifier, request).unwrap_err();
        assert!(error.to_string().contains("request ID"));
    }

    #[tokio::test]
    async fn a_pinned_request_is_admitted_onto_its_pin() {
        // Both ranks have room for the turn, so without a pin the gate sends it to rank 1.
        let mut classifier = classifier(&[(1, 500), (2, 500)]);
        let gate = classifier
            .dispatch_gate()
            .expect("ThunderAgent exposes a gate");
        let session = SessionContext::new("a".into(), None, None, None);
        let pin = WorkerWithDpRank::new(2, 0);

        let request = classify_request(200, Some("a1"), Some(session.clone()), Some(pin));
        assert!(classify(&mut classifier, request).is_ok());
        assert_eq!(
            gate.check(&head("a1", &session, 200)),
            DispatchDecision::Go { target: Some(pin) }
        );

        assert!(classify(&mut classifier, session_request("b1", "b", 200)).is_ok());
        let unpinned = SessionContext::new("b".into(), None, None, None);
        assert_eq!(
            gate.check(&head("b1", &unpinned, 200)),
            DispatchDecision::Go {
                target: Some(WorkerWithDpRank::new(1, 0))
            }
        );
    }

    #[tokio::test]
    async fn a_ledger_whose_sync_handle_did_not_open_marks_nothing_for_peers() {
        let snapshot = capacities(&[(1, 1_000)]);
        let router = ThunderAgentClassifier::new_with_replica_bus(
            config(),
            Arc::new(move || Arc::clone(&snapshot)),
            Some(Arc::new(ClosedBus)),
        )
        .unwrap();
        assert!(router.inner.sync.get().is_none());

        // With no handle to send through, a changed program is not queued for the peers.
        let now = Instant::now();
        let mut state = router.inner.state.lock();
        let turn =
            RequestRegistration::new("a1".into(), "a".into(), 200, request_progress(200), false);
        state.register(turn, now).unwrap();
        state.dispatched("a1", None, &capacities(&[(1, 1_000)]), now);
        assert!(state.programs.contains_key("a"));
        assert!(state.drain_sync_events(now).is_empty());
    }

    #[tokio::test(start_paused = true)]
    async fn a_short_retention_expiry_found_by_a_check_reaches_the_peer_at_once() {
        let (bus_a, bus_b) = LoopbackBus::pair();
        let config = ThunderAgentConfig {
            session_retention_seconds: 30.0,
            non_tool_retention_seconds: Some(5.0),
            ..config()
        };
        let mut router_a = synced_classifier(config.clone(), &[(1, 1_000)], bus_a);
        let router_b = synced_classifier(config, &[(1, 1_000)], bus_b);
        let gate_a = router_a.dispatch_gate().unwrap();
        let session_a = SessionContext::new("a".into(), None, None, None);
        let session_b = SessionContext::new("b".into(), None, None, None);
        let worker = WorkerWithDpRank::new(1, 0);

        // a's turn runs on router A and ends with a confirmed stop. The turn is registered
        // with the ledger directly, to keep the handle that confirms the stop.
        let (progress, reply) = request_progress_pair(200);
        let turn = RequestRegistration::new("a1".into(), "a".into(), 200, progress, false);
        router_a
            .inner
            .state
            .lock()
            .register(turn, Instant::now())
            .unwrap();
        gate_a.dispatched(&head("a1", &session_a, 200), Some(worker));
        complete_turn(&mut router_a, "a1", worker, 200).await;
        reply.record_single_choice_stop();
        assert!(router_b.inner.state.lock().programs.contains_key("a"));

        // At the short deadline, all that happens on router A is a gate check of a waiting
        // head. That check ends the program, and router B hears of it without another turn.
        assert!(classify(&mut router_a, session_request("b1", "b", 100)).is_ok());
        tokio::time::advance(Duration::from_secs(5)).await;
        gate_a.check(&head("b1", &session_b, 100));
        assert!(!router_a.inner.state.lock().programs.contains_key("a"));
        assert!(!router_b.inner.state.lock().programs.contains_key("a"));
    }

    #[tokio::test]
    async fn one_ledger_event_reaches_the_peer_as_one_frame() {
        let (bus_a, bus_b) = LoopbackBus::pair();
        let config = ThunderAgentConfig {
            pause_threshold: 0.9,
            pause_target: 0.6,
            ..config()
        };
        let mut router_a = synced_classifier(config.clone(), &[(1, 1_000)], Arc::clone(&bus_a));
        let router_b = synced_classifier(config, &[(1, 1_000)], bus_b);
        let session_a = SessionContext::new("a".into(), None, None, None);
        let session_b = SessionContext::new("b".into(), None, None, None);

        // a goes idle at 400 tokens, then b's turn starts.
        let worker = dispatch_turn(&mut router_a, "a1", &session_a, 400).await;
        complete_turn(&mut router_a, "a1", worker, 400).await;
        let worker = dispatch_turn(&mut router_a, "b1", &session_b, 300).await;

        // b ends at 500 tokens, which takes the rank past its pause threshold and pauses a:
        // two programs change in one ledger event, and the peer gets both in one frame.
        let before = bus_a.frames();
        complete_turn(&mut router_a, "b1", worker, 500).await;
        assert_eq!(bus_a.frames() - before, 1);
        let state_b = router_b.inner.state.lock();
        assert_eq!(state_b.programs["a"].lifecycle, ProgramLifecycle::Paused);
        assert_eq!(state_b.programs["b"].lifecycle, ProgramLifecycle::Active);
    }

    #[tokio::test]
    async fn a_session_keeps_its_worker_and_history_across_routers() {
        use dynamo_kv_router::plugins::testing::InMemoryReplicaCluster;

        let cluster = InMemoryReplicaCluster::new();
        let make_router = |replica_id: u64| {
            let bus = cluster.add_replica_with_id(replica_id);
            let ctx = RequestClassifierContext::new(16, move || {
                vec![
                    WorkerInfo::new(
                        WorkerWithDpRank::new(1, 0),
                        WorkerCapacity::new(None, Some(100)),
                    ),
                    WorkerInfo::new(
                        WorkerWithDpRank::new(2, 0),
                        WorkerCapacity::new(None, Some(100)),
                    ),
                ]
            })
            .with_replica_bus(bus);
            let provider = capacity_provider(ctx.clone());
            ThunderAgentClassifier::new_with_replica_bus(
                config(),
                provider,
                ctx.replica_bus().cloned(),
            )
            .unwrap()
        };

        let mut router_a = make_router(1);
        let mut router_b = make_router(2);
        let gate_a = router_a.dispatch_gate().unwrap();
        let gate_b = router_b.dispatch_gate().unwrap();
        let session = SessionContext::new("sess-42".into(), None, None, None);

        // Turn 1 on router A -> pinned to worker 1 and replicated inline to router B.
        assert!(classify(&mut router_a, session_request("req-1", "sess-42", 120)).is_ok());
        let h1 = head("req-1", &session, 120);
        let target_a = match gate_a.check(&h1) {
            DispatchDecision::Go { target } => target.expect("target worker"),
            other => panic!("expected Go, got {other:?}"),
        };
        gate_a.dispatched(&h1, Some(target_a));
        router_a
            .on_event(ClassifyEvent::Sent {
                request_id: "req-1".to_owned(),
                worker: target_a,
            })
            .await;
        router_a
            .on_event(ClassifyEvent::Completed {
                request_id: "req-1".to_owned(),
                worker: target_a,
                context_tokens: Some(150),
            })
            .await;

        let wait_until = |mut pred: Box<dyn FnMut() -> bool>| async move {
            tokio::time::timeout(Duration::from_secs(2), async {
                while !pred() {
                    tokio::time::sleep(Duration::from_millis(5)).await;
                }
            })
            .await
            .expect("timed out waiting for replicated ThunderAgent state");
        };

        let inner_b = Arc::clone(&router_b.inner);
        wait_until(Box::new(move || {
            inner_b
                .state
                .lock()
                .programs
                .get("sess-42")
                .and_then(|p| p.assigned_worker)
                == Some(target_a)
        }))
        .await;

        // Turn 2 on router B preserves worker affinity and bumps step_count to 2.
        assert!(classify(&mut router_b, session_request("req-2", "sess-42", 180)).is_ok());
        let h2 = head("req-2", &session, 180);
        assert_eq!(
            gate_b.check(&h2),
            DispatchDecision::Go {
                target: Some(target_a)
            }
        );
        gate_b.dispatched(&h2, Some(target_a));
        router_b
            .on_event(ClassifyEvent::Sent {
                request_id: "req-2".to_owned(),
                worker: target_a,
            })
            .await;
        router_b
            .on_event(ClassifyEvent::Completed {
                request_id: "req-2".to_owned(),
                worker: target_a,
                context_tokens: Some(220),
            })
            .await;

        let inner_a = Arc::clone(&router_a.inner);
        wait_until(Box::new(move || {
            inner_a
                .state
                .lock()
                .programs
                .get("sess-42")
                .is_some_and(|p| p.step_count == 2)
        }))
        .await;

        // Final turn completes on router B -> tombstone removes sess-42 on router A.
        let final_session = SessionContext::new("sess-42".into(), None, Some(true), None);
        let final_req = classify_request(240, Some("req-3"), Some(final_session.clone()), None);
        assert!(classify(&mut router_b, final_req).is_ok());
        let h3 = head("req-3", &final_session, 240);
        assert_eq!(
            gate_b.check(&h3),
            DispatchDecision::Go {
                target: Some(target_a)
            }
        );
        gate_b.dispatched(&h3, Some(target_a));
        router_b
            .on_event(ClassifyEvent::Sent {
                request_id: "req-3".to_owned(),
                worker: target_a,
            })
            .await;
        router_b
            .on_event(ClassifyEvent::Completed {
                request_id: "req-3".to_owned(),
                worker: target_a,
                context_tokens: Some(260),
            })
            .await;

        let inner_a = Arc::clone(&router_a.inner);
        wait_until(Box::new(move || {
            !inner_a.state.lock().programs.contains_key("sess-42")
        }))
        .await;
    }
}
