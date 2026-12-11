// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! What a plugin's frame costs past its publisher, on two [`EventPlaneTopicBus`] ends over
//! direct ZMQ in one process. A frame is the size of one ThunderAgent program record.
//!
//! - `publish_to_delivery/1_frame`: one router publishes a frame while both ends are idle,
//!   and its peer's inline handler receives it. This is what a turn's frame costs: a turn
//!   publishes one frame at dispatch and one at completion, each on its own. The frame pays
//!   the whole chain of wakes: the topic task, ZMQ's I/O thread, the peer's reader, and its
//!   fan-in delivery.
//! - `publish_to_delivery/256_frames`: the same for 256 frames queued before the topic task
//!   wakes, as the frames of many turns are under load. The wakes are paid once for all of
//!   them, so the time per frame is what the envelope, the socket, and the delivery cost
//!   each frame. This is not a pause pass: the programs one ledger event changes travel as
//!   one frame of up to 256 records, which no case here times.
//!
//! Each case runs twice. `topic_bus` reports wall time, which includes the waits for a
//! parked thread to wake. `topic_bus_cpu` reports the process's CPU time over all its
//! threads, which is what the frame costs the host.
//!
//! `topic_bus_cpu` also has steady loads, in CPU time only: 2,000 and 5,000 records a
//! second, published from a thread that sleeps between frames and whose own CPU time is left
//! out. A turn is two records, so these are 1,000 and 2,500 turns a second on one router.
//!
//! - `paced_<rate>_records_per_s/1_record_frames`: every record is its own frame, as a
//!   plugin that sends each change at once does.
//! - `paced_<rate>_records_per_s/<gap>ms_batches`: the same records in one frame each 1, 2,
//!   5, or 10 milliseconds, built by the bench: the frames a batcher sends at that cadence.
//!   At 2,000 records a second that is 2, 4, 10, or 20 records to a frame.
//! - `paced_<rate>_records_per_s/1ms_batched_handle`: the same records queued one at a time
//!   on a `BatchedStateSyncHandle` with a 1 ms window, as a plugin queues them, and decoded
//!   by one on the peer. Its batcher sends a frame about every 2 ms at these rates, not
//!   every 1 ms: its window is a timer set when a frame's first record arrives, and the
//!   runtime fires a timer on a millisecond tick, 1 to 2 ms later. So compare it with
//!   `2ms_batches`. The difference is the handles: the batcher's wake for each record, the
//!   encode and decode, and the hop to the topic's task. Those wakes also keep the
//!   runtime's worker from going idle between frames, so the difference can go either way.
//!
//! A paced run lasts at least a quarter second, and one whose frames the bench builds sends
//! at least 250 of them, so the cases differ in length: compare their throughput, which is
//! records per CPU second, across the cases of one rate. What a frame costs depends on how
//! long the ends were idle before it, so the CPU does not simply follow the frame count.
//!
//! Both ends share one runtime thread. A router pays the publishing half once per frame it
//! sends, and the delivery half once per frame each of its peers sends; the bench does not
//! split the two.

use std::sync::Arc;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::time::{Duration, Instant};

use criterion::measurement::{Measurement, ValueFormatter, WallTime};
use criterion::{
    BenchmarkId, Criterion, SamplingMode, Throughput, criterion_group, criterion_main,
};
use dynamo_runtime::{DistributedRuntime, Runtime, distributed::DistributedConfig};
use dynamo_state_sync::replica_bus::{DEFAULT_RCVHWM, EventPlaneTopicBus};
use dynamo_state_sync_core::{
    BatchPolicy, BatchedStateSyncEvent, BatchedStateSyncHandle, Bytes, InboundHandler, InboundItem,
    ReplicaBus, ReplicaPublisher, encode_msgpack_into,
};
use tokio::sync::Notify;
use tokio_util::sync::CancellationToken;

const TOPIC: &str = "plugin.bench.v1";
const BATCHED_TOPIC: &str = "plugin.bench.batched.v1";
/// One ThunderAgent program record, encoded.
const FRAME_BYTES: usize = 110;
/// The frames queued at once in the loaded case: well under the ZMQ high-water marks, so no
/// frame is dropped.
const BURST: usize = 256;
/// The steady loads, in records a second.
const PACED_RATES: [u32; 2] = [2_000, 5_000];
/// The least a paced run of bus-built frames sends, and the least any paced run lasts:
/// enough that a run reads well above zero even on a CPU clock that ticks every 10 ms.
const PACED_FRAMES: usize = 250;
const PACED_FOR: Duration = Duration::from_millis(250);
/// The least CPU time a paced sample reads before it is trusted.
const MIN_CPU_READING: Duration = Duration::from_millis(50);
/// The gaps between the frames the bench builds, in milliseconds, that the steady loads
/// compare against sending each record at once.
const FRAME_GAPS_MS: [u32; 4] = [1, 2, 5, 10];

/// The CPU time this process has used, over all of its threads.
struct ProcessCpuTime;

impl ProcessCpuTime {
    fn now() -> Duration {
        cpu_clock(libc::CLOCK_PROCESS_CPUTIME_ID)
    }
}

/// The CPU time the calling thread has used.
fn thread_cpu_time() -> Duration {
    cpu_clock(libc::CLOCK_THREAD_CPUTIME_ID)
}

fn cpu_clock(clock: libc::clockid_t) -> Duration {
    let mut time = libc::timespec {
        tv_sec: 0,
        tv_nsec: 0,
    };
    // SAFETY: `time` is a valid timespec for the call to fill in.
    let status = unsafe { libc::clock_gettime(clock, &mut time) };
    assert_eq!(status, 0, "the CPU clock is readable");
    Duration::new(time.tv_sec as u64, time.tv_nsec as u32)
}

impl Measurement for ProcessCpuTime {
    type Intermediate = Duration;
    type Value = Duration;

    fn start(&self) -> Duration {
        Self::now()
    }

    fn end(&self, start: Duration) -> Duration {
        Self::now().saturating_sub(start)
    }

    fn add(&self, first: &Duration, second: &Duration) -> Duration {
        *first + *second
    }

    fn zero(&self) -> Duration {
        Duration::ZERO
    }

    fn to_f64(&self, value: &Duration) -> f64 {
        value.as_nanos() as f64
    }

    fn formatter(&self) -> &dyn ValueFormatter {
        // CPU time is a duration in nanoseconds, like wall time.
        WallTime.formatter()
    }
}

/// Counts the frames a bus delivers and wakes the bench when the count reaches a target.
#[derive(Default)]
struct Delivered {
    count: AtomicUsize,
    target: AtomicUsize,
    reached: Notify,
}

impl Delivered {
    fn handler(self: &Arc<Self>) -> InboundHandler {
        let delivered = Arc::clone(self);
        Arc::new(move |item| {
            if matches!(item, InboundItem::Message(_))
                && delivered.count.fetch_add(1, Ordering::Relaxed) + 1
                    == delivered.target.load(Ordering::Relaxed)
            {
                delivered.reached.notify_one();
            }
        })
    }

    /// Runs `publish`, then waits until `more` frames beyond those already counted arrive.
    async fn wait_for(&self, more: usize, publish: impl FnOnce()) {
        self.target
            .store(self.count.load(Ordering::Relaxed) + more, Ordering::Relaxed);
        publish();
        tokio::time::timeout(Duration::from_secs(10), self.reached.notified())
            .await
            .expect("every published frame should be delivered");
    }
}

/// Two buses on one topic, joined: what `publisher` sends, `delivered` counts.
struct Ends {
    publisher: ReplicaPublisher,
    delivered: Arc<Delivered>,
    // The peer's publisher, the buses, and their runtime's handle live as long as the ends.
    _peer_publisher: ReplicaPublisher,
    _buses: (EventPlaneTopicBus, EventPlaneTopicBus),
    _drt: DistributedRuntime,
}

impl Ends {
    /// Opens both ends on the current runtime and waits until frames get through.
    async fn connect(namespace: &str) -> Self {
        let frame = Bytes::from(vec![0u8; FRAME_BYTES]);
        let delivered = Arc::new(Delivered::default());
        let drt = DistributedRuntime::new(
            Runtime::from_current().unwrap(),
            DistributedConfig::process_local(),
        )
        .await
        .unwrap();
        let endpoint = drt
            .namespace(namespace)
            .unwrap()
            .component("routers")
            .unwrap()
            .endpoint("generate");
        let bus = || {
            EventPlaneTopicBus::new(endpoint.clone(), DEFAULT_RCVHWM, CancellationToken::new())
                .unwrap()
        };
        let (local, peer) = (bus(), bus());
        let publisher = local
            .open_inline(TOPIC, Arc::new(|_| {}))
            .unwrap()
            .expect("the topic bus opens inline");
        let peer_publisher = peer
            .open_inline(TOPIC, delivered.handler())
            .unwrap()
            .expect("the topic bus opens inline");

        // Frames are dropped until the peer has found and joined the publisher: publish
        // until one arrives, then let the stragglers land before anything is timed.
        tokio::time::timeout(Duration::from_secs(10), async {
            while delivered.count.load(Ordering::Relaxed) == 0 {
                let _ = publisher.try_publish(frame.clone());
                tokio::time::sleep(Duration::from_millis(10)).await;
            }
        })
        .await
        .expect("the peer should join the publisher");
        tokio::time::sleep(Duration::from_millis(200)).await;
        Self {
            publisher,
            delivered,
            _peer_publisher: peer_publisher,
            _buses: (local, peer),
            _drt: drt,
        }
    }
}

impl Ends {
    /// Publishes `frames` frames `gap` apart from the calling thread, which sleeps between
    /// them, then waits until the peer has all of them.
    fn send_paced(&self, frame: &Bytes, frames: usize, gap: Duration) {
        let target = self.delivered.count.load(Ordering::Relaxed) + frames;
        let started = Instant::now();
        for sent in 0..frames {
            self.publisher
                .try_publish(frame.clone())
                .expect("the outbound queue has room at this rate");
            // Sleep to the next frame's time, so a late wake is made up.
            let next = started + gap * (sent as u32 + 1);
            std::thread::sleep(next.saturating_duration_since(Instant::now()));
        }
        let deadline = Instant::now() + Duration::from_secs(10);
        while self.delivered.count.load(Ordering::Relaxed) < target {
            assert!(
                Instant::now() < deadline,
                "every published frame should be delivered"
            );
            std::thread::sleep(Duration::from_micros(200));
        }
    }
}

/// A plugin's batched handle on each of two joined buses: records queued on `handle` are
/// counted by `delivered` when the peer's handle has decoded them.
struct BatchedEnds {
    handle: BatchedStateSyncHandle<String, Vec<String>>,
    delivered: Arc<AtomicUsize>,
    _peer: BatchedStateSyncHandle<String, Vec<String>>,
}

impl BatchedEnds {
    /// A record that encodes to the bytes of one ThunderAgent record in a frame.
    fn record() -> String {
        "r".repeat(FRAME_BYTES - 3)
    }

    /// Opens a batched handle on each end's bus and waits until records get through.
    async fn connect(ends: &Ends) -> Self {
        let policy = BatchPolicy::new(BURST, Duration::from_millis(1), 4_096);
        let encode = |records: &[String], frame: &mut Vec<u8>| encode_msgpack_into(frame, &records);
        let (local, peer) = &ends._buses;
        let handle =
            BatchedStateSyncHandle::open(local, BATCHED_TOPIC, policy, true, encode, |_| {})
                .unwrap();
        let delivered = Arc::new(AtomicUsize::new(0));
        let counted = Arc::clone(&delivered);
        let peer = BatchedStateSyncHandle::open(
            peer,
            BATCHED_TOPIC,
            policy,
            false,
            encode,
            move |event: BatchedStateSyncEvent<Vec<String>>| {
                if let BatchedStateSyncEvent::Batch { batch, .. } = event {
                    counted.fetch_add(batch.len(), Ordering::Relaxed);
                }
            },
        )
        .unwrap();

        tokio::time::timeout(Duration::from_secs(10), async {
            while delivered.load(Ordering::Relaxed) == 0 {
                let _ = handle.try_enqueue(Self::record());
                tokio::time::sleep(Duration::from_millis(10)).await;
            }
        })
        .await
        .expect("the peer should join the publisher");
        tokio::time::sleep(Duration::from_millis(200)).await;
        Self {
            handle,
            delivered,
            _peer: peer,
        }
    }

    /// Queues `records` records `gap` apart from the calling thread, which sleeps between
    /// them, then waits until the peer has decoded all of them.
    fn send_paced(&self, record: &str, records: usize, gap: Duration) {
        let target = self.delivered.load(Ordering::Relaxed) + records;
        let started = Instant::now();
        for sent in 0..records {
            self.handle
                .try_enqueue(record.to_owned())
                .expect("the handle's queue has room at this rate");
            let next = started + gap * (sent as u32 + 1);
            std::thread::sleep(next.saturating_duration_since(Instant::now()));
        }
        let deadline = Instant::now() + Duration::from_secs(10);
        while self.delivered.load(Ordering::Relaxed) < target {
            assert!(
                Instant::now() < deadline,
                "every queued record should be delivered"
            );
            std::thread::sleep(Duration::from_micros(200));
        }
    }
}

/// The CPU time of every thread but the calling one over `runs` runs of `load`. A coarse
/// CPU clock can read zero over a short or cheap load, so the runs are repeated until the
/// reading is several ticks, and the reading is averaged over the repeats.
fn transport_cpu(runs: u64, mut load: impl FnMut()) -> Duration {
    let (process, pacing) = (ProcessCpuTime::now(), thread_cpu_time());
    let mut repeats = 0;
    loop {
        for _ in 0..runs {
            load();
        }
        repeats += 1;
        let pacing = thread_cpu_time().saturating_sub(pacing);
        let transport = ProcessCpuTime::now()
            .saturating_sub(process)
            .saturating_sub(pacing);
        if transport >= MIN_CPU_READING {
            return transport / repeats;
        }
    }
}

fn bench<M: Measurement>(c: &mut Criterion<M>, group: &str) {
    let runtime = tokio::runtime::Builder::new_current_thread()
        .enable_all()
        .build()
        .unwrap();
    let frame = Bytes::from(vec![0u8; FRAME_BYTES]);
    let ends = runtime.block_on(Ends::connect("topic-bus-bench"));
    let (publisher, delivered) = (&ends.publisher, &ends.delivered);

    let mut group = c.benchmark_group(group);
    // Every sample runs the same, large, number of iterations. A process CPU clock can tick
    // as coarsely as 10 ms, and the short first samples of the default mode read zero on it.
    group
        .sampling_mode(SamplingMode::Flat)
        .warm_up_time(Duration::from_millis(500))
        .measurement_time(Duration::from_secs(3))
        .sample_size(30);
    for (frames, label) in [(1, "1_frame"), (BURST, "256_frames")] {
        group.throughput(Throughput::Elements(frames as u64));
        group.bench_function(BenchmarkId::new("publish_to_delivery", label), |b| {
            b.iter(|| {
                runtime.block_on(delivered.wait_for(frames, || {
                    for _ in 0..frames {
                        publisher
                            .try_publish(frame.clone())
                            .expect("the outbound queue has room for every frame");
                    }
                }))
            })
        });
    }
    group.finish();
}

/// Steady loads, in CPU time, at each of `PACED_RATES`: every record as its own frame, the
/// records of each of `FRAME_GAPS_MS` in one frame the bench builds, and every record
/// queued on a batched handle. The bench thread publishes and sleeps between sends, and its
/// own CPU time is left out: what is reported is the runtime worker thread both ends run
/// on, and ZMQ's I/O threads.
fn paced(c: &mut Criterion<ProcessCpuTime>) {
    let runtime = tokio::runtime::Builder::new_multi_thread()
        .worker_threads(1)
        .enable_all()
        .build()
        .unwrap();
    let ends = runtime.block_on(Ends::connect("topic-bus-bench-paced"));
    let batched = runtime.block_on(BatchedEnds::connect(&ends));
    let record = BatchedEnds::record();

    let mut group = c.benchmark_group("topic_bus_cpu");
    group
        .sampling_mode(SamplingMode::Flat)
        .warm_up_time(Duration::from_millis(500))
        .measurement_time(Duration::from_millis(500))
        .sample_size(10);
    for rate in PACED_RATES {
        let unbatched = ("1_record_frames".to_owned(), 1);
        let batches = FRAME_GAPS_MS.map(|gap_ms| {
            let per_frame = (rate * gap_ms / 1_000) as usize;
            (format!("{gap_ms}ms_batches"), per_frame)
        });
        for (label, records_per_frame) in std::iter::once(unbatched).chain(batches) {
            // A frame of several records is their array: a byte of header, then the records.
            let frame = Bytes::from(vec![0u8; 1 + records_per_frame * (FRAME_BYTES - 1)]);
            let gap = Duration::from_secs(1) * records_per_frame as u32 / rate;
            let frames = PACED_FRAMES.max((PACED_FOR.as_secs_f64() / gap.as_secs_f64()) as usize);
            group.throughput(Throughput::Elements((frames * records_per_frame) as u64));
            group.bench_function(
                BenchmarkId::new(format!("paced_{rate}_records_per_s"), label),
                |b| {
                    b.iter_custom(|runs| {
                        transport_cpu(runs, || ends.send_paced(&frame, frames, gap))
                    })
                },
            );
        }

        // The same records through a plugin's batched handle, for `PACED_FOR`.
        let gap = Duration::from_secs(1) / rate;
        let records = (PACED_FOR.as_secs_f64() / gap.as_secs_f64()) as usize;
        group.throughput(Throughput::Elements(records as u64));
        group.bench_function(
            BenchmarkId::new(format!("paced_{rate}_records_per_s"), "1ms_batched_handle"),
            |b| {
                b.iter_custom(|runs| {
                    transport_cpu(runs, || batched.send_paced(&record, records, gap))
                })
            },
        );
    }
    group.finish();
}

/// Runs `run` with the event plane on direct ZMQ, as the router replica mesh runs by
/// default: the buses pick the transport from the environment.
fn on_direct_zmq(run: impl FnOnce()) {
    temp_env::with_vars(
        [
            ("DYN_EVENT_PLANE", Some("zmq")),
            ("DYN_ZMQ_BROKER_ENABLED", None::<&str>),
            ("DYN_ZMQ_BROKER_URL", None::<&str>),
        ],
        run,
    );
}

fn wall_time(c: &mut Criterion) {
    on_direct_zmq(|| bench(c, "topic_bus"));
}

fn cpu_time(c: &mut Criterion<ProcessCpuTime>) {
    on_direct_zmq(|| {
        bench(c, "topic_bus_cpu");
        paced(c);
    });
}

criterion_group!(wall, wall_time);
criterion_group! {
    name = cpu;
    config = Criterion::default().with_measurement(ProcessCpuTime);
    targets = cpu_time
}
criterion_main!(wall, cpu);
