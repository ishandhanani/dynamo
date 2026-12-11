// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! The ThunderAgent ledger under the dispatch gate, at program counts the defaults allow.
//!
//! `check` runs once per blocked session lane on every gate wake, and `dispatched` plus the
//! turn's terminal event run once per admitted turn, all on the scheduler actor. Each group holds
//! `programs` acting programs that fill every worker exactly, so a new session's head is held.
//!
//! - `check_held`: one gate check of a held head while no retention deadline has passed.
//! - `recheck_1000_held`: what one gate wake costs the actor: a check per held lane.
//! - `check_held_retention_passed`: the same check once every program's retention deadline has
//!   passed. Built on a paused clock so every program expires at once: the first check settles
//!   them all, the rest size room from the settled charges.
//! - `turn`: `dispatched` for a continuing turn, then its `Completed` event.
//! - `turn_with_paused`: the same turn while programs are paused and every rank has a sliver of
//!   room under the resume ceiling that fits none of them, so resume has nothing to do.
//!
//! The cases above build the classifier without a replica bus, so the ledger does not
//! replicate. These attach one, as a router with replica sync on does:
//!
//! - `turn_synced`, `turn_with_paused_synced`: the same turns on a ledger that replicates. Each
//!   turn also marks its program, drains it, and encodes and publishes two frames.
//! - `peer_turn`: what a peer router pays for that turn: it decodes and applies the two
//!   frames to its own copy of the program.
//! - `peer_turn_then_recheck_1000_held`: the same, followed by the gate wake over 1,000 held
//!   lanes, which is cheap only while the applied records leave the cached room valid.
//! - `peer_turn_30000_tombstones` (10,000 programs): `peer_turn` on a peer that also holds the
//!   tombstones of 30,000 ended sessions.
//!
//! Groups run at 4 workers, and a 1,024-program group at 64, since a check for a new or
//! paused program sizes room across ranks.

use std::sync::Arc;
use std::time::Duration;
use tokio::time::Instant;

use criterion::{BatchSize, Criterion, Throughput, criterion_group, criterion_main};
use dynamo_kv_router::config::KvRouterConfig;
use dynamo_kv_router::plugins::experimental::dispatch_gate::{
    DispatchDecision, DispatchGate, DispatchHead,
};
use dynamo_kv_router::plugins::experimental::state_sync::ReplicaBus;
use dynamo_kv_router::plugins::host::RouterPluginRegistryHostExt;
use dynamo_kv_router::plugins::request_classifier::*;
use dynamo_kv_router::plugins::testing::classify_request;
use dynamo_state_sync_core::{
    Bytes, InboundHandler, InboundItem, ReplicaBusError, ReplicaChannel, ReplicaEnvelope,
    ReplicaPublisher,
};
use parking_lot::Mutex;

const BLOCK_SIZE: u32 = 64;
const ISL: usize = 1_000;
const HELD: usize = 1_000;
const RETENTION: Duration = Duration::from_secs(3_600);

fn worker(index: u64) -> WorkerWithDpRank {
    WorkerWithDpRank::new(index, 0)
}

fn session(index: usize) -> SessionContext {
    SessionContext::new(format!("session-{index}"), None, Some(false), None)
}

/// `session(index)` on its last turn.
fn ending_session(index: usize) -> SessionContext {
    SessionContext::new(format!("session-{index}"), None, Some(true), None)
}

/// A replica bus that keeps the frames a classifier publishes, so the bench can hand them to
/// a peer's inline handler the way the event-plane bus does on its reader task.
struct BenchBus {
    replica_id: u64,
    inbound: Mutex<Option<InboundHandler>>,
    published: Arc<Mutex<Vec<Bytes>>>,
}

impl BenchBus {
    fn new(replica_id: u64) -> Arc<Self> {
        Arc::new(Self {
            replica_id,
            inbound: Mutex::new(None),
            published: Arc::default(),
        })
    }

    /// The frames published since the last call.
    fn take(&self) -> Vec<Bytes> {
        std::mem::take(&mut *self.published.lock())
    }

    /// Hands `frames` from a peer to this bus's classifier.
    fn deliver(&self, frames: Vec<Bytes>) {
        let handler = self
            .inbound
            .lock()
            .clone()
            .expect("a classifier is attached");
        for payload in frames {
            handler(InboundItem::Message(ReplicaEnvelope {
                source_id: 0,
                payload,
            }));
        }
    }
}

impl ReplicaBus for BenchBus {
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
        let published = Arc::clone(&self.published);
        Ok(Some(ReplicaPublisher::new(
            self.replica_id,
            move |payload| {
                published.lock().push(payload);
                Ok(())
            },
        )))
    }
}

/// How the ranks are filled relative to the pause threshold.
#[derive(Clone, Copy)]
enum Fill {
    /// Ranks exactly full at a pause threshold of 1.0: nothing pauses, a new session holds.
    Exact,
    /// Ranks over the default threshold, so setup pauses programs down to a target that leaves
    /// room under the resume ceiling smaller than one program.
    OverThreshold,
}

fn classifier(
    programs: usize,
    workers: u64,
    fill: Fill,
    bus: Option<Arc<BenchBus>>,
) -> Box<dyn RequestClassifier> {
    let policy = tempfile::NamedTempFile::new().unwrap();
    let thresholds = match fill {
        Fill::Exact => {
            "    pause_threshold: 1.0\n    pause_target: 1.0\n    resume_hysteresis: 0.0\n"
        }
        // Ceiling 0.85, target 0.848: 0.2% of a rank is free under the ceiling.
        Fill::OverThreshold => {
            "    pause_threshold: 0.95\n    pause_target: 0.848\n    resume_hysteresis: 0.10\n"
        }
    };
    std::fs::write(
        policy.path(),
        format!(
            r#"
request_classifier:
  type: thunderagent
  parameters:
    buffer_per_program: 0
    resume_timeout_seconds: 600
    session_retention_seconds: {}
    max_tracked_requests: 1000000
{}worker_selection:
  aggregated: thunderagent
  instances:
    - name: thunderagent
      type: thunderagent
"#,
            RETENTION.as_secs(),
            thresholds
        ),
    )
    .unwrap();
    let mut registry = dynamo_router_policies::default_registry();
    dynamo_router_policies::register(&mut registry).unwrap();
    let plugins = registry
        .resolve_plugins(&KvRouterConfig {
            router_policy_config: Some(policy.path().display().to_string()),
            ..Default::default()
        })
        .unwrap();
    // Every worker holds exactly its share of the programs: at an exact fill a new program has
    // no room; over the threshold the programs exceed the rank by a ninth.
    let per_worker_tokens = programs.div_ceil(workers as usize) * ISL;
    let per_worker_tokens = match fill {
        Fill::Exact => per_worker_tokens,
        Fill::OverThreshold => per_worker_tokens * 9 / 10,
    };
    let kv_blocks = (per_worker_tokens as u64).div_ceil(u64::from(BLOCK_SIZE));
    let context = RequestClassifierContext::new(BLOCK_SIZE, move || {
        (0..workers)
            .map(|index| {
                WorkerInfo::new(
                    worker(index),
                    WorkerCapacity::new(Some(10_000), Some(kv_blocks)),
                )
            })
            .collect()
    });
    let context = match bus {
        Some(bus) => context.with_replica_bus(bus),
        None => context,
    };
    plugins.request_classifier().unwrap()(context)
}

fn classify(classifier: &mut dyn RequestClassifier, request_id: &str, session: &SessionContext) {
    let request = classify_request(ISL, Some(request_id), Some(session.clone()), None);
    dynamo_kv_router::plugins::testing::classify(classifier, request)
        .expect("classification succeeds");
}

fn head<'a>(request_id: &'a str, session: &'a SessionContext) -> DispatchHead<'a> {
    DispatchHead::new(
        Some(request_id),
        Some(session),
        ISL,
        None,
        "default",
        Instant::now(),
    )
}

/// Registers a turn for `session_index` and commits it through the gate.
fn dispatch_turn(
    classifier: &mut dyn RequestClassifier,
    gate: &dyn DispatchGate,
    request_id: &str,
    session_index: usize,
    workers: u64,
) {
    let session = session(session_index);
    classify(classifier, request_id, &session);
    gate.dispatched(
        &head(request_id, &session),
        Some(worker(session_index as u64 % workers)),
    );
}

async fn complete(
    classifier: &mut dyn RequestClassifier,
    request_id: &str,
    session_index: usize,
    workers: u64,
) {
    let worker = worker(session_index as u64 % workers);
    classifier
        .on_event(ClassifyEvent::Sent {
            request_id: request_id.to_owned(),
            worker,
        })
        .await;
    classifier
        .on_event(ClassifyEvent::Completed {
            request_id: request_id.to_owned(),
            worker,
            context_tokens: Some(ISL),
        })
        .await;
}

/// New sessions whose first turn waits at the gate for room that never comes.
fn hold_new_sessions(classifier: &mut dyn RequestClassifier, programs: usize) {
    for index in 0..HELD {
        classify(
            classifier,
            &format!("held-{index}"),
            &session(programs + index),
        );
    }
}

fn check_held(gate: &dyn DispatchGate, programs: usize, index: usize) {
    let id = format!("held-{index}");
    let session = session(programs + index);
    criterion::black_box(gate.check(&head(&id, &session)));
}

struct Ledger {
    classifier: Box<dyn RequestClassifier>,
    gate: Arc<dyn DispatchGate>,
    runtime: tokio::runtime::Runtime,
    workers: u64,
    next_request: usize,
    /// The replica bus of a ledger that replicates.
    bus: Option<Arc<BenchBus>>,
}

impl Ledger {
    fn new(programs: usize, workers: u64, fill: Fill) -> Self {
        let mut ledger = Self::empty(programs, workers, fill, None);
        ledger.fill(programs, fill);
        ledger
    }

    /// The same ledger with a replica bus attached, as with router replica sync on.
    fn synced(programs: usize, workers: u64, fill: Fill) -> Self {
        let mut ledger = Self::empty(programs, workers, fill, Some(BenchBus::new(1)));
        ledger.fill(programs, fill);
        ledger
    }

    /// A ledger sized for `programs` that holds none yet.
    fn empty(programs: usize, workers: u64, fill: Fill, bus: Option<Arc<BenchBus>>) -> Self {
        let runtime = tokio::runtime::Builder::new_current_thread()
            .enable_all()
            .build()
            .unwrap();
        // Attaching to a replica bus looks up the runtime.
        let classifier = {
            let _entered = runtime.enter();
            classifier(programs, workers, fill, bus.clone())
        };
        let gate = classifier
            .dispatch_gate()
            .expect("ThunderAgent returns a gate");
        Self {
            classifier,
            gate,
            runtime,
            workers,
            next_request: 0,
            bus,
        }
    }

    /// Runs one turn of each program, then queues the sessions that wait for room.
    fn fill(&mut self, programs: usize, fill: Fill) {
        for index in 0..programs {
            self.turn(index);
        }
        self.hold_new_sessions(programs, fill);
    }

    fn hold_new_sessions(&mut self, programs: usize, fill: Fill) {
        hold_new_sessions(self.classifier.as_mut(), programs);
        if matches!(fill, Fill::Exact) {
            // The state the module doc describes: every rank is exactly full, so a new
            // session's first turn is held, not admitted.
            let id = "held-0";
            let session = session(programs);
            assert!(
                matches!(
                    self.gate.check(&head(id, &session)),
                    DispatchDecision::Hold { .. }
                ),
                "an exactly full pool must hold a new session"
            );
        }
    }

    /// The frames this ledger published since the last call.
    fn take_frames(&self) -> Vec<Bytes> {
        self.bus.as_ref().expect("a synced ledger").take()
    }

    /// Applies a peer's frames to this ledger.
    fn apply_frames(&self, frames: Vec<Bytes>) {
        self.bus.as_ref().expect("a synced ledger").deliver(frames);
    }

    /// The last turn of `session_index`, which ends its program.
    fn last_turn(&mut self, session_index: usize) {
        let id = format!("turn-{}", self.next_request);
        self.next_request += 1;
        let session = ending_session(session_index);
        classify(self.classifier.as_mut(), &id, &session);
        self.gate.dispatched(
            &head(&id, &session),
            Some(worker(session_index as u64 % self.workers)),
        );
        self.runtime.block_on(complete(
            self.classifier.as_mut(),
            &id,
            session_index,
            self.workers,
        ));
    }

    /// One continuing turn of `session_index`: dispatched, then completed.
    fn turn(&mut self, session_index: usize) {
        let id = format!("turn-{}", self.next_request);
        self.next_request += 1;
        dispatch_turn(
            self.classifier.as_mut(),
            self.gate.as_ref(),
            &id,
            session_index,
            self.workers,
        );
        self.runtime.block_on(complete(
            self.classifier.as_mut(),
            &id,
            session_index,
            self.workers,
        ));
    }
}

/// Two routers that replicate: `local` runs the turns and `peer` applies what it publishes.
struct Pair {
    local: Ledger,
    peer: Ledger,
}

impl Pair {
    /// Both hold `programs` programs, and `peer` the tombstones of `ended` more sessions.
    fn new(programs: usize, workers: u64, ended: usize) -> Self {
        let mut local = Ledger::synced(programs, workers, Fill::Exact);
        let mut peer = Ledger::empty(programs, workers, Fill::Exact, Some(BenchBus::new(2)));
        peer.apply_frames(local.take_frames());
        peer.hold_new_sessions(programs, Fill::Exact);
        // A session that runs one turn and then its last leaves a tombstone on both.
        let first = programs + HELD;
        for index in first..first + ended {
            local.turn(index);
            local.last_turn(index);
            peer.apply_frames(local.take_frames());
        }
        Self { local, peer }
    }
}

/// A ledger whose every program's retention has passed, on a paused clock: all programs acted
/// at the same instant, then the clock jumped past the retention window.
struct ExpiredLedger {
    gate: Arc<dyn DispatchGate>,
    runtime: tokio::runtime::Runtime,
    // Owns the programs the gate reads.
    _classifier: Box<dyn RequestClassifier>,
}

impl ExpiredLedger {
    fn new(programs: usize, workers: u64) -> Self {
        let runtime = tokio::runtime::Builder::new_current_thread()
            .enable_all()
            .start_paused(true)
            .build()
            .unwrap();
        let (classifier, gate) = runtime.block_on(async {
            let mut classifier = classifier(programs, workers, Fill::Exact, None);
            let gate = classifier
                .dispatch_gate()
                .expect("ThunderAgent returns a gate");
            for index in 0..programs {
                let id = format!("turn-{index}");
                dispatch_turn(classifier.as_mut(), gate.as_ref(), &id, index, workers);
                complete(classifier.as_mut(), &id, index, workers).await;
            }
            hold_new_sessions(classifier.as_mut(), programs);
            tokio::time::advance(RETENTION + Duration::from_secs(1)).await;
            (classifier, gate)
        });
        Self {
            gate,
            runtime,
            _classifier: classifier,
        }
    }

    /// The check reads the paused clock, so it runs inside the runtime.
    fn check_held(&self, programs: usize, index: usize) {
        self.runtime
            .block_on(async { check_held(self.gate.as_ref(), programs, index) });
    }
}

fn bench(c: &mut Criterion) {
    for (programs, workers) in [(256usize, 4u64), (1_000, 4), (10_000, 4), (1_024, 64)] {
        let mut group = c.benchmark_group(format!(
            "thunderagent_ledger/{programs}_programs_{workers}_workers"
        ));
        group
            .warm_up_time(Duration::from_millis(300))
            .measurement_time(Duration::from_secs(2))
            .sample_size(20);

        let ledger = Ledger::new(programs, workers, Fill::Exact);
        group.bench_function("check_held", |b| {
            b.iter(|| check_held(ledger.gate.as_ref(), programs, 0))
        });
        group.throughput(Throughput::Elements(HELD as u64));
        group.bench_function("recheck_1000_held", |b| {
            b.iter(|| {
                for index in 0..HELD {
                    check_held(ledger.gate.as_ref(), programs, index);
                }
            })
        });
        group.throughput(Throughput::Elements(1));

        let expired = ExpiredLedger::new(programs, workers);
        group.bench_function("check_held_retention_passed", |b| {
            b.iter(|| expired.check_held(programs, 0))
        });

        let mut live = Ledger::new(programs, workers, Fill::Exact);
        let mut cursor = 0usize;
        group.bench_function("turn", |b| {
            b.iter_batched(
                || {
                    cursor = (cursor + 1) % programs;
                    cursor
                },
                |index| live.turn(index),
                BatchSize::PerIteration,
            )
        });

        let mut paused = Ledger::new(programs, workers, Fill::OverThreshold);
        let mut cursor = 0usize;
        group.bench_function("turn_with_paused", |b| {
            b.iter_batched(
                || {
                    cursor = (cursor + 1) % programs;
                    cursor
                },
                |index| paused.turn(index),
                BatchSize::PerIteration,
            )
        });

        for (name, fill) in [
            ("turn_synced", Fill::Exact),
            ("turn_with_paused_synced", Fill::OverThreshold),
        ] {
            let mut synced = Ledger::synced(programs, workers, fill);
            let bus = synced.bus.clone().expect("a synced ledger");
            let mut cursor = 0usize;
            group.bench_function(name, |b| {
                b.iter_batched(
                    || {
                        // The bus keeps what the turn publishes; drop the last turn's frames.
                        bus.take();
                        cursor = (cursor + 1) % programs;
                        cursor
                    },
                    |index| synced.turn(index),
                    BatchSize::PerIteration,
                )
            });
        }

        let Pair { mut local, peer } = Pair::new(programs, workers, 0);
        let mut cursor = 0usize;
        let mut turn_frames = || {
            cursor = (cursor + 1) % programs;
            local.turn(cursor);
            local.take_frames()
        };
        group.bench_function("peer_turn", |b| {
            b.iter_batched(
                &mut turn_frames,
                |frames| peer.apply_frames(frames),
                BatchSize::PerIteration,
            )
        });
        group.throughput(Throughput::Elements(HELD as u64));
        group.bench_function("peer_turn_then_recheck_1000_held", |b| {
            b.iter_batched(
                &mut turn_frames,
                |frames| {
                    peer.apply_frames(frames);
                    for index in 0..HELD {
                        check_held(peer.gate.as_ref(), programs, index);
                    }
                },
                BatchSize::PerIteration,
            )
        });
        group.throughput(Throughput::Elements(1));

        if programs == 10_000 {
            let Pair { mut local, peer } = Pair::new(programs, workers, 30_000);
            let mut cursor = 0usize;
            group.bench_function("peer_turn_30000_tombstones", |b| {
                b.iter_batched(
                    || {
                        cursor = (cursor + 1) % programs;
                        local.turn(cursor);
                        local.take_frames()
                    },
                    |frames| peer.apply_frames(frames),
                    BatchSize::PerIteration,
                )
            });
        }
        group.finish();
    }
}

criterion_group!(benches, bench);
criterion_main!(benches);
