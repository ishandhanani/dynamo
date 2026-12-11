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
//! replicate. These attach one, as a router with replica sync on does. A replicating ledger
//! queues a record for each program change, and a batcher task sends the records of one batch
//! window as one frame, or a frame as soon as it has 256. These cases time full frames, as
//! under load: 128 turns queue the 256 records of one frame. At a low rate a frame carries a
//! turn's one or two records instead.
//!
//! - `128_turns_synced`, `128_turns_with_paused_synced`: 128 of the same turns on a ledger
//!   that replicates, and the batcher's work for them. Each turn also marks its program,
//!   drains it, and queues two records; the batcher then encodes the frame and hands it to
//!   the bus.
//! - `peer_128_turns`: what a peer router pays for those turns: it decodes the frame and
//!   applies its 256 records to its own copies of the programs.
//! - `peer_128_turns_then_recheck_1000_held`: the same, followed by the gate wake over 1,000
//!   held lanes, which is cheap only while the applied records leave the cached room valid.
//! - `peer_128_turns_30000_tombstones` (10,000 programs): `peer_128_turns` on a peer that
//!   also holds the tombstones of 30,000 ended sessions.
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
use dynamo_kv_router::plugins::host::RouterPluginRegistryHostExt;
use dynamo_kv_router::plugins::request_classifier::*;
use dynamo_kv_router::plugins::testing::{InlineReplicaBus, ReplicaFrames, classify_request};

const BLOCK_SIZE: u32 = 64;
const ISL: usize = 1_000;
const HELD: usize = 1_000;
const RETENTION: Duration = Duration::from_secs(3_600);
/// The turns whose records fill one frame: a turn is two records, a frame holds 256.
const FRAME_TURNS: usize = 128;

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
    bus: Option<Arc<InlineReplicaBus>>,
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
    /// The replica bus of a ledger that replicates: it keeps the frames the ledger
    /// publishes, for the bench to hand to a peer.
    bus: Option<Arc<InlineReplicaBus>>,
}

impl Ledger {
    fn new(programs: usize, workers: u64, fill: Fill) -> Self {
        let mut ledger = Self::empty(programs, workers, fill, None);
        ledger.fill(programs, fill);
        ledger
    }

    /// The same ledger with a replica bus attached, as with router replica sync on.
    fn synced(programs: usize, workers: u64, fill: Fill) -> Self {
        let mut ledger = Self::empty(programs, workers, fill, Some(InlineReplicaBus::new(1)));
        ledger.fill(programs, fill);
        ledger
    }

    /// A ledger sized for `programs` that holds none yet.
    fn empty(
        programs: usize,
        workers: u64,
        fill: Fill,
        bus: Option<Arc<InlineReplicaBus>>,
    ) -> Self {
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
    fn take_frames(&self) -> ReplicaFrames {
        self.bus.as_ref().expect("a synced ledger").take_frames()
    }

    /// Runs the batcher once: it sends every full frame the queued records make. The
    /// batcher is a task on this ledger's runtime, so it runs only when the bench lets it.
    fn send_full_frames(&self) {
        self.runtime.block_on(tokio::task::yield_now());
    }

    /// Runs the batcher until it has sent everything queued, the last partial frame
    /// included, which waits for its batch window; returns what it sent, in order.
    fn drain_frames(&self) -> Vec<ReplicaFrames> {
        let mut drained = Vec::new();
        let mut quiet_rounds = 0;
        // One quiet round is not proof: the batcher's window can end in the same timer pass
        // as the round's sleep, which leaves its last frame unsent when the sleep returns.
        while quiet_rounds < 2 {
            self.runtime.block_on(async {
                tokio::time::sleep(Duration::from_millis(2)).await;
                // The batcher that the timers just woke runs before the frames are taken.
                tokio::task::yield_now().await;
            });
            let frames = self.take_frames();
            if frames.is_empty() {
                quiet_rounds += 1;
            } else {
                quiet_rounds = 0;
                drained.push(frames);
            }
        }
        drained
    }

    /// Runs `FRAME_TURNS` turns, starting after `cursor`, over the first `programs` programs.
    fn frame_of_turns(&mut self, cursor: &mut usize, programs: usize) {
        for _ in 0..FRAME_TURNS {
            *cursor = (*cursor + 1) % programs;
            self.turn(*cursor);
        }
    }

    /// Applies a peer's frames to this ledger.
    fn apply_frames(&self, frames: ReplicaFrames) {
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

/// How many records `frames` carry: each frame is a msgpack array of records.
fn record_count(frames: &ReplicaFrames) -> usize {
    frames
        .iter()
        .map(|frame| match frame[0] {
            short @ 0x90..=0x9f => usize::from(short & 0x0f),
            0xdc => usize::from(u16::from_be_bytes([frame[1], frame[2]])),
            other => panic!("a frame of up to 256 records is a short array, not {other:#x}"),
        })
        .sum()
}

/// `frames` once checked to be the one full frame that `FRAME_TURNS` turns queue. Anything
/// less would have the peer cases time fewer records than they report.
fn full_frame(frames: ReplicaFrames) -> ReplicaFrames {
    assert_eq!(frames.len(), 1, "the batcher sends a full frame at once");
    assert_eq!(record_count(&frames), 2 * FRAME_TURNS);
    frames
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
        let mut peer = Ledger::empty(
            programs,
            workers,
            Fill::Exact,
            Some(InlineReplicaBus::new(2)),
        );
        let mut records = 0;
        for frames in local.drain_frames() {
            records += record_count(&frames);
            peer.apply_frames(frames);
        }
        // A turn is two records, its dispatch and its completion. A drain that stopped
        // early would leave the peer short of programs and the cases below timing less.
        assert_eq!(
            records,
            2 * programs,
            "every queued record reaches the peer"
        );
        peer.hold_new_sessions(programs, Fill::Exact);
        // A session that runs one turn and then its last leaves a tombstone on both.
        let first = programs + HELD;
        for index in first..first + ended {
            local.turn(index);
            local.last_turn(index);
        }
        for frames in local.drain_frames() {
            peer.apply_frames(frames);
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

        group.throughput(Throughput::Elements(FRAME_TURNS as u64));
        for (name, fill) in [
            ("128_turns_synced", Fill::Exact),
            ("128_turns_with_paused_synced", Fill::OverThreshold),
        ] {
            let mut synced = Ledger::synced(programs, workers, fill);
            // The frames of the turns that filled the ledger are not part of the case.
            synced.drain_frames();
            let mut cursor = 0usize;
            group.bench_function(name, |b| {
                b.iter(|| {
                    synced.frame_of_turns(&mut cursor, programs);
                    synced.send_full_frames();
                    synced.take_frames()
                })
            });
        }

        let Pair { mut local, peer } = Pair::new(programs, workers, 0);
        let mut cursor = 0usize;
        // The frame a peer receives for `FRAME_TURNS` turns on `local`.
        let mut frame = || {
            local.frame_of_turns(&mut cursor, programs);
            local.send_full_frames();
            full_frame(local.take_frames())
        };
        group.bench_function("peer_128_turns", |b| {
            b.iter_batched(
                &mut frame,
                |frames| peer.apply_frames(frames),
                BatchSize::PerIteration,
            )
        });
        group.throughput(Throughput::Elements(HELD as u64));
        group.bench_function("peer_128_turns_then_recheck_1000_held", |b| {
            b.iter_batched(
                &mut frame,
                |frames| {
                    peer.apply_frames(frames);
                    for index in 0..HELD {
                        check_held(peer.gate.as_ref(), programs, index);
                    }
                },
                BatchSize::PerIteration,
            )
        });

        if programs == 10_000 {
            let Pair { mut local, peer } = Pair::new(programs, workers, 30_000);
            let mut cursor = 0usize;
            group.throughput(Throughput::Elements(FRAME_TURNS as u64));
            group.bench_function("peer_128_turns_30000_tombstones", |b| {
                b.iter_batched(
                    || {
                        local.frame_of_turns(&mut cursor, programs);
                        local.send_full_frames();
                        full_frame(local.take_frames())
                    },
                    |frames| peer.apply_frames(frames),
                    BatchSize::PerIteration,
                )
            });
        }
        group.throughput(Throughput::Elements(1));
        group.finish();
    }
}

criterion_group!(benches, bench);
criterion_main!(benches);
