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
//! Both ends share one runtime thread. A router pays the publishing half once per frame it
//! sends, and the delivery half once per frame each of its peers sends; the bench does not
//! split the two.

use std::sync::Arc;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::time::Duration;

use criterion::measurement::{Measurement, ValueFormatter, WallTime};
use criterion::{
    BenchmarkId, Criterion, SamplingMode, Throughput, criterion_group, criterion_main,
};
use dynamo_runtime::{DistributedRuntime, Runtime, distributed::DistributedConfig};
use dynamo_state_sync::replica_bus::{DEFAULT_RCVHWM, EventPlaneTopicBus};
use dynamo_state_sync_core::{Bytes, InboundHandler, InboundItem, ReplicaBus};
use tokio::sync::Notify;
use tokio_util::sync::CancellationToken;

const TOPIC: &str = "plugin.bench.v1";
/// One ThunderAgent program record, encoded.
const FRAME_BYTES: usize = 110;
/// The frames queued at once in the loaded case: well under the ZMQ high-water marks, so no
/// frame is dropped.
const BURST: usize = 256;

/// The CPU time this process has used, over all of its threads.
struct ProcessCpuTime;

impl ProcessCpuTime {
    fn now() -> Duration {
        let mut time = libc::timespec {
            tv_sec: 0,
            tv_nsec: 0,
        };
        // SAFETY: `time` is a valid timespec for the call to fill in.
        let status = unsafe { libc::clock_gettime(libc::CLOCK_PROCESS_CPUTIME_ID, &mut time) };
        assert_eq!(status, 0, "the process CPU clock is readable");
        Duration::new(time.tv_sec as u64, time.tv_nsec as u32)
    }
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

fn bench<M: Measurement>(c: &mut Criterion<M>, group: &str) {
    let runtime = tokio::runtime::Builder::new_current_thread()
        .enable_all()
        .build()
        .unwrap();
    let frame = Bytes::from(vec![0u8; FRAME_BYTES]);
    let delivered = Arc::new(Delivered::default());

    // The two ends, and the runtime they run on, live for the whole group.
    let (publisher, _peer_publisher, _buses, _drt) = runtime.block_on(async {
        let drt = DistributedRuntime::new(
            Runtime::from_current().unwrap(),
            DistributedConfig::process_local(),
        )
        .await
        .unwrap();
        let endpoint = drt
            .namespace("topic-bus-bench")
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
        (publisher, peer_publisher, (local, peer), drt)
    });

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
    on_direct_zmq(|| bench(c, "topic_bus_cpu"));
}

criterion_group!(wall, wall_time);
criterion_group! {
    name = cpu;
    config = Criterion::default().with_measurement(ProcessCpuTime);
    targets = cpu_time
}
criterion_main!(wall, cpu);
