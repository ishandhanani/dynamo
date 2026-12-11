// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Event-plane [`ReplicaBus`] adapter backed by Dynamo's `EventPublisher` and
//! `start_direct_zmq_fan_in` / `EventSubscriber`.

use std::collections::{HashSet, VecDeque};
use std::future::Future;
use std::pin::Pin;
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::time::Duration;

use anyhow::{Context, Result, ensure};
use arc_swap::ArcSwapOption;
use dynamo_runtime::{
    component::Endpoint,
    discovery::EventTransportKind,
    traits::DistributedRuntimeProvider,
    transports::event_plane::{
        EventPublisher, EventSubscriber, ValidatedEnvelope, uses_direct_zmq,
    },
};
use dynamo_state_sync_core::{
    AsyncReplicaPublisher, Bytes, DEFAULT_CHANNEL_CAPACITY, InboundHandler, InboundItem,
    ReplicaBus, ReplicaBusError, ReplicaChannel, ReplicaEnvelope, ReplicaMessageError,
    ReplicaPublishError, ReplicaPublisher, ReplicaSubscriber,
};
use parking_lot::Mutex;
use tokio::sync::{Semaphore, mpsc, mpsc::error::TrySendError};
use tokio::task::JoinHandle;
use tokio_util::sync::CancellationToken;

use crate::direct_zmq_fan_in::{
    ContinuityMode, FanInEvent, FanInObservation, start_direct_zmq_fan_in,
};

pub type FanInObserverFn = Arc<dyn Fn(FanInObservation) + Send + Sync>;

/// The receive high-water mark a replica bus sets on its direct-ZMQ subscriptions unless a
/// caller has a reason to pick another.
pub const DEFAULT_RCVHWM: i32 = 1_024;

pub struct EventPlaneBusConfig {
    pub rcvhwm: i32,
    pub outbound_capacity: usize,
    pub inbound_capacity: usize,
    pub publishes_outbound: bool,
    pub direct_zmq_enabled: bool,
    pub cancel: Option<CancellationToken>,
    pub fan_in_observer: Option<FanInObserverFn>,
}

impl Default for EventPlaneBusConfig {
    fn default() -> Self {
        Self {
            rcvhwm: DEFAULT_RCVHWM,
            outbound_capacity: DEFAULT_CHANNEL_CAPACITY,
            inbound_capacity: DEFAULT_CHANNEL_CAPACITY,
            publishes_outbound: true,
            direct_zmq_enabled: true,
            cancel: None,
            fan_in_observer: None,
        }
    }
}

enum PreOpenState {
    Pending(VecDeque<InboundItem>),
    Attaching(VecDeque<InboundItem>),
    Attached,
    Closed,
}

struct InlineDispatch {
    closed: AtomicBool,
    attached: ArcSwapOption<InboundHandler>,
    state: Mutex<PreOpenState>,
    max_pre_open: usize,
    dropped_inbound: Arc<AtomicU64>,
    subject: Arc<str>,
}

impl InlineDispatch {
    fn new(subject: Arc<str>, max_pre_open: usize) -> Self {
        Self {
            closed: AtomicBool::new(false),
            attached: ArcSwapOption::empty(),
            state: Mutex::new(PreOpenState::Pending(VecDeque::new())),
            max_pre_open,
            dropped_inbound: Arc::new(AtomicU64::new(0)),
            subject,
        }
    }

    fn dispatch(&self, item: InboundItem) {
        if self.closed.load(Ordering::Acquire) {
            return;
        }
        if let Some(handler) = self.attached.load().as_deref() {
            handler(item);
            return;
        }
        let mut guard = self.state.lock();
        if self.closed.load(Ordering::Acquire) {
            return;
        }
        if let Some(handler) = self.attached.load().as_deref() {
            let handler = Arc::clone(handler);
            drop(guard);
            handler(item);
            return;
        }
        match &mut *guard {
            PreOpenState::Pending(buf) | PreOpenState::Attaching(buf) => {
                if buf.len() < self.max_pre_open {
                    buf.push_back(item);
                } else {
                    record_inbound_drop(&self.dropped_inbound, &self.subject, "pre_open");
                }
            }
            PreOpenState::Attached | PreOpenState::Closed => {}
        }
    }

    fn attach(&self, topic: &str, handler: InboundHandler) -> Result<(), ReplicaBusError> {
        let mut drained = {
            let mut guard = self.state.lock();
            if self.closed.load(Ordering::Acquire) {
                return Err(ReplicaBusError::Closed);
            }
            match &mut *guard {
                PreOpenState::Closed => return Err(ReplicaBusError::Closed),
                PreOpenState::Attaching(_) | PreOpenState::Attached => {
                    return Err(ReplicaBusError::DuplicateTopic(topic.to_string()));
                }
                PreOpenState::Pending(buf) => {
                    if buf.is_empty() {
                        self.attached.store(Some(Arc::new(handler)));
                        *guard = PreOpenState::Attached;
                        return Ok(());
                    }
                    let items = std::mem::take(buf);
                    *guard = PreOpenState::Attaching(VecDeque::new());
                    items
                }
            }
        };

        loop {
            for item in drained {
                if self.closed.load(Ordering::Acquire) {
                    return Err(ReplicaBusError::Closed);
                }
                handler(item);
            }
            let mut guard = self.state.lock();
            if self.closed.load(Ordering::Acquire) {
                return Err(ReplicaBusError::Closed);
            }
            match &mut *guard {
                PreOpenState::Closed => return Err(ReplicaBusError::Closed),
                PreOpenState::Attaching(buf) => {
                    if buf.is_empty() {
                        self.attached.store(Some(Arc::new(handler)));
                        *guard = PreOpenState::Attached;
                        return Ok(());
                    }
                    drained = std::mem::take(buf);
                }
                PreOpenState::Pending(_) | PreOpenState::Attached => {
                    unreachable!("attaching state is owned exclusively by this call")
                }
            }
        }
    }

    fn close(&self) {
        let mut guard = self.state.lock();
        self.closed.store(true, Ordering::Release);
        *guard = PreOpenState::Closed;
        drop(guard);
        self.attached.store(None);
    }

    fn dropped_counter(&self) -> Arc<AtomicU64> {
        Arc::clone(&self.dropped_inbound)
    }

    fn dropped_count(&self) -> u64 {
        self.dropped_inbound.load(Ordering::Relaxed)
    }
}

struct BusTasks {
    cancel: CancellationToken,
    closed: AtomicBool,
    inbound: Arc<InlineDispatch>,
    publisher_slot: Arc<ArcSwapOption<EventPublisher>>,
    publisher_task: Mutex<Option<JoinHandle<()>>>,
    subscriber_task: Mutex<Option<JoinHandle<()>>>,
}

impl BusTasks {
    fn is_closed(&self) -> bool {
        self.closed.load(Ordering::Acquire)
    }

    fn shutdown_now(&self) {
        self.closed.store(true, Ordering::Release);
        self.inbound.close();
        self.cancel.cancel();
        // Synchronously drop EventPublisher so discovery unregisters immediately,
        // even if an async batcher or publisher task is still unwinding.
        self.publisher_slot.store(None);
        if let Some(task) = self.publisher_task.lock().take() {
            task.abort();
        }
        drop(self.subscriber_task.lock().take());
    }
}

impl Drop for BusTasks {
    fn drop(&mut self) {
        self.shutdown_now();
    }
}

struct AsyncEventPlanePublisher {
    tasks: Arc<BusTasks>,
    subject: Arc<str>,
}

impl AsyncReplicaPublisher for AsyncEventPlanePublisher {
    fn publish_bytes<'a>(
        &'a self,
        payload: &'a [u8],
    ) -> Pin<Box<dyn Future<Output = Result<(), ReplicaPublishError>> + Send + 'a>> {
        Box::pin(async move {
            if self.tasks.is_closed() {
                return Err(ReplicaPublishError::Closed);
            }
            let Some(publisher) = self.tasks.publisher_slot.load_full() else {
                return Err(ReplicaPublishError::Closed);
            };
            publisher.publish_bytes_ref(payload).await.map_err(|error| {
                tracing::trace!(
                    %error,
                    subject = self.subject.as_ref(),
                    "failed to publish best-effort replica batch"
                );
                ReplicaPublishError::Transport(error.to_string())
            })
        })
    }

    fn cancellation_token(&self) -> CancellationToken {
        self.tasks.cancel.clone()
    }

    fn release_publisher(&self) {
        self.tasks.publisher_slot.store(None);
    }

    fn close(&self) {
        self.tasks.shutdown_now();
    }
}

impl Drop for AsyncEventPlanePublisher {
    fn drop(&mut self) {
        self.tasks.shutdown_now();
    }
}

fn validate_capacity(name: &str, capacity: usize) -> Result<usize> {
    let clamped = capacity.max(1);
    ensure!(
        clamped <= Semaphore::MAX_PERMITS,
        "{name} ({capacity}) exceeds Tokio mpsc max capacity ({})",
        Semaphore::MAX_PERMITS
    );
    Ok(clamped)
}

fn record_inbound_drop(counter: &AtomicU64, subject: &str, kind: &'static str) {
    let total = counter.fetch_add(1, Ordering::Relaxed) + 1;
    if total.is_power_of_two() {
        tracing::warn!(
            subject,
            kind,
            dropped_total = total,
            "inbound replica channel full; dropping best-effort event"
        );
    }
}

/// Single-subject [`ReplicaBus`] over Dynamo's event plane.
///
/// Outbound publication is bounded and best-effort/lossy under backpressure,
/// reserving queue capacity before encoding so full or closed queues do no
/// serialization work. Inbound delivery via [`ReplicaBus::open_inline`] and
/// [`ReplicaBus::open_inline_async`] runs directly on the transport reader task
/// with no intermediate `mpsc` hop.
pub struct EventPlaneSubjectBus {
    replica_id: u64,
    subject: Arc<str>,
    runtime: tokio::runtime::Handle,
    outbound_capacity: usize,
    inbound_capacity: usize,
    inbound: Arc<InlineDispatch>,
    tasks: Arc<BusTasks>,
}

impl EventPlaneSubjectBus {
    pub async fn start(
        endpoint: Endpoint,
        subject: impl Into<Arc<str>>,
        rcvhwm: i32,
        outbound_capacity: usize,
        inbound_capacity: usize,
    ) -> Result<Self> {
        Self::start_with_config(
            endpoint,
            subject,
            EventPlaneBusConfig {
                rcvhwm,
                outbound_capacity,
                inbound_capacity,
                ..EventPlaneBusConfig::default()
            },
        )
        .await
    }

    pub async fn start_with_config(
        endpoint: Endpoint,
        subject: impl Into<Arc<str>>,
        config: EventPlaneBusConfig,
    ) -> Result<Self> {
        let subject: Arc<str> = subject.into();
        ensure!(
            config.rcvhwm > 0,
            "rcvhwm must be positive, got {}",
            config.rcvhwm
        );
        let outbound_capacity = validate_capacity("outbound_capacity", config.outbound_capacity)?;
        let inbound_capacity = validate_capacity("inbound_capacity", config.inbound_capacity)?;

        let transport_kind = endpoint.drt().default_event_transport_kind();
        let (publisher_slot, publisher_id) = if config.publishes_outbound {
            let publisher = EventPublisher::for_endpoint_with_transport(
                &endpoint,
                subject.as_ref(),
                transport_kind,
            )
            .await
            .with_context(|| format!("create event publisher for subject `{subject}`"))?;
            let id = publisher.publisher_id();
            (
                Arc::new(ArcSwapOption::from(Some(Arc::new(publisher)))),
                Some(id),
            )
        } else {
            (Arc::new(ArcSwapOption::empty()), None)
        };

        let inbound = Arc::new(InlineDispatch::new(Arc::clone(&subject), inbound_capacity));
        let cancel = config
            .cancel
            .map(|c| c.child_token())
            .unwrap_or_else(|| endpoint.drt().primary_token().child_token());

        let subscriber_task = if config.direct_zmq_enabled
            && should_use_direct_sync(transport_kind, uses_direct_zmq(transport_kind))
        {
            let handler_inbound = Arc::clone(&inbound);
            let handler = move |envelope: ValidatedEnvelope| {
                handler_inbound.dispatch(InboundItem::Message(ReplicaEnvelope {
                    source_id: envelope.publisher_id,
                    payload: envelope.payload,
                }));
                Ok(())
            };
            let gap_inbound = Arc::clone(&inbound);
            let fan_in_observer = config.fan_in_observer;
            let observer_subject = Arc::clone(&subject);
            let observer = move |observation: FanInObservation| {
                if let Some(obs) = &fan_in_observer {
                    obs(observation);
                }
                match observation.event {
                    FanInEvent::SequenceGap { missing } => {
                        gap_inbound.dispatch(InboundItem::SequenceGap {
                            source_id: observation.publisher_id,
                            missing,
                        });
                    }
                    FanInEvent::OutOfOrder if fan_in_observer.is_none() => tracing::warn!(
                        publisher_id = observation.publisher_id,
                        generation = observation.generation,
                        subject = observer_subject.as_ref(),
                        "direct-ZMQ replica source received a non-increasing sequence"
                    ),
                    _ => {}
                }
            };
            start_direct_zmq_fan_in(
                endpoint,
                Arc::clone(&subject),
                config.rcvhwm,
                publisher_id,
                ContinuityMode::TrackFromZero,
                cancel.clone(),
                handler,
                observer,
            )
            .await
            .with_context(|| format!("start direct-ZMQ subscriber for subject `{subject}`"))?
        } else {
            let mut subscriber = EventSubscriber::for_endpoint_with_transport(
                &endpoint,
                subject.as_ref(),
                transport_kind,
            )
            .await
            .with_context(|| format!("create event subscriber for subject `{subject}`"))?;
            let subscriber_cancel = cancel.clone();
            let sub_inbound = Arc::clone(&inbound);
            let sub_subject = Arc::clone(&subject);
            tokio::spawn(async move {
                loop {
                    let event = tokio::select! {
                        _ = subscriber_cancel.cancelled() => return,
                        event = subscriber.next() => event,
                    };
                    let Some(event) = event else {
                        return;
                    };
                    match event {
                        Ok(envelope) => {
                            if publisher_id == Some(envelope.publisher_id) {
                                continue;
                            }
                            sub_inbound.dispatch(InboundItem::Message(ReplicaEnvelope {
                                source_id: envelope.publisher_id,
                                payload: envelope.payload,
                            }));
                        }
                        Err(error) => {
                            tracing::trace!(
                                %error,
                                subject = sub_subject.as_ref(),
                                "ignoring malformed replica event frame"
                            );
                        }
                    }
                }
            })
        };

        let tasks = Arc::new(BusTasks {
            cancel,
            closed: AtomicBool::new(false),
            inbound: Arc::clone(&inbound),
            publisher_slot,
            publisher_task: Mutex::new(None),
            subscriber_task: Mutex::new(Some(subscriber_task)),
        });

        Ok(Self {
            replica_id: publisher_id.unwrap_or_else(|| rand::random::<u64>() | 1),
            subject,
            runtime: tokio::runtime::Handle::current(),
            outbound_capacity,
            inbound_capacity,
            inbound,
            tasks,
        })
    }

    pub async fn start_default(
        endpoint: Endpoint,
        subject: impl Into<Arc<str>>,
        rcvhwm: i32,
    ) -> Result<Self> {
        Self::start(
            endpoint,
            subject,
            rcvhwm,
            DEFAULT_CHANNEL_CAPACITY,
            DEFAULT_CHANNEL_CAPACITY,
        )
        .await
    }

    pub fn dropped_inbound_count(&self) -> u64 {
        self.inbound.dropped_count()
    }

    /// Synchronously drops `EventPublisher` so discovery unregisters immediately,
    /// aborts the sync publisher task if running, and cancels the subscriber task
    /// so direct-ZMQ fan-in runs its shutdown cleanup tail.
    pub fn shutdown_now(&self) {
        self.tasks.shutdown_now();
    }

    fn spawn_sync_publisher(
        &self,
        rt: &tokio::runtime::Handle,
    ) -> Result<ReplicaPublisher, ReplicaBusError> {
        let mut task_slot = self.tasks.publisher_task.lock();
        if self.tasks.is_closed() {
            return Err(ReplicaBusError::Closed);
        }
        if self.tasks.publisher_slot.load().is_none() {
            return Ok(ReplicaPublisher::new(self.replica_id, |_| {
                Err(ReplicaPublishError::Closed)
            }));
        }

        let (outbound_tx, outbound_rx) = mpsc::channel::<Bytes>(self.outbound_capacity);
        let publisher_task = rt.spawn(forward_outbound(
            self.tasks.cancel.clone(),
            Arc::clone(&self.tasks.publisher_slot),
            Arc::clone(&self.subject),
            outbound_rx,
        ));
        *task_slot = Some(publisher_task);
        drop(task_slot);

        let publish_tasks = Arc::clone(&self.tasks);
        Ok(reserving_publisher(
            self.replica_id,
            outbound_tx,
            move || publish_tasks.is_closed(),
        ))
    }
}

impl ReplicaBus for EventPlaneSubjectBus {
    fn replica_id(&self) -> u64 {
        self.replica_id
    }

    fn open_inline(
        &self,
        topic: &str,
        on_item: InboundHandler,
    ) -> Result<Option<ReplicaPublisher>, ReplicaBusError> {
        if topic != self.subject.as_ref() {
            return Err(ReplicaBusError::UnsupportedTopic(topic.to_string()));
        }
        self.inbound.attach(topic, on_item)?;
        let publisher = match self.spawn_sync_publisher(&self.runtime) {
            Ok(publisher) => publisher,
            Err(err) => {
                self.tasks.shutdown_now();
                return Err(err);
            }
        };

        let close_tasks = Arc::clone(&self.tasks);
        let publisher = publisher.with_close(move || {
            close_tasks.shutdown_now();
        });
        Ok(Some(publisher))
    }

    fn open_inline_async(
        &self,
        topic: &str,
        on_item: InboundHandler,
    ) -> Result<Option<Arc<dyn AsyncReplicaPublisher>>, ReplicaBusError> {
        if topic != self.subject.as_ref() {
            return Err(ReplicaBusError::UnsupportedTopic(topic.to_string()));
        }
        self.inbound.attach(topic, on_item)?;
        if self.tasks.is_closed() {
            self.tasks.shutdown_now();
            return Err(ReplicaBusError::Closed);
        }

        Ok(Some(Arc::new(AsyncEventPlanePublisher {
            tasks: Arc::clone(&self.tasks),
            subject: Arc::clone(&self.subject),
        })))
    }

    fn open_channel(&self, topic: &str) -> Result<ReplicaChannel, ReplicaBusError> {
        if topic != self.subject.as_ref() {
            return Err(ReplicaBusError::UnsupportedTopic(topic.to_string()));
        }
        let (tx, rx) = mpsc::channel(self.inbound_capacity);
        let handler = pull_channel_handler(
            tx,
            self.inbound.dropped_counter(),
            Arc::clone(&self.subject),
        );
        self.inbound.attach(topic, handler)?;
        let publisher = match self.spawn_sync_publisher(&self.runtime) {
            Ok(publisher) => publisher,
            Err(err) => {
                self.tasks.shutdown_now();
                return Err(err);
            }
        };

        let close_tasks = Arc::clone(&self.tasks);
        Ok(
            ReplicaChannel::new(publisher, ReplicaSubscriber::new(rx)).with_close(move || {
                close_tasks.shutdown_now();
            }),
        )
    }
}

/// Publishes the queued frames until the bus is cancelled, the queue closes, or the publisher
/// is released, then releases the publisher. The publish is awaited in place: no boxed future
/// per frame.
async fn forward_outbound(
    cancel: CancellationToken,
    publisher_slot: Arc<ArcSwapOption<EventPublisher>>,
    subject: Arc<str>,
    mut outbound_rx: mpsc::Receiver<Bytes>,
) {
    // One future for the whole loop: built per frame, it would add a waiter to the token and
    // remove it again each time the task parks for the next frame.
    let cancelled = cancel.cancelled();
    tokio::pin!(cancelled);
    loop {
        let payload = tokio::select! {
            _ = &mut cancelled => break,
            payload = outbound_rx.recv() => match payload {
                Some(payload) => payload,
                None => break,
            },
        };
        let Some(publisher) = publisher_slot.load_full() else {
            break;
        };
        if let Err(error) = publisher.publish_bytes_ref(payload.as_ref()).await {
            tracing::trace!(
                %error,
                subject = subject.as_ref(),
                "failed to publish best-effort replica event"
            );
        }
    }
    publisher_slot.store(None);
}

/// A publisher that reserves its slot in `outbound_tx` before it encodes, so a full or closed
/// queue costs no serialization.
fn reserving_publisher(
    replica_id: u64,
    outbound_tx: mpsc::Sender<Bytes>,
    is_closed: impl Fn() -> bool + Send + Sync + 'static,
) -> ReplicaPublisher {
    ReplicaPublisher::new_with_reserve(replica_id, move |encode| {
        if is_closed() {
            return Err(ReplicaMessageError::Publish(ReplicaPublishError::Closed));
        }
        let permit = outbound_tx.try_reserve().map_err(|err| match err {
            TrySendError::Full(()) => ReplicaMessageError::Publish(ReplicaPublishError::Full),
            TrySendError::Closed(()) => ReplicaMessageError::Publish(ReplicaPublishError::Closed),
        })?;
        let payload = encode()?;
        permit.send(payload);
        Ok(())
    })
}

/// An inbound handler that feeds a pull channel and counts what a full one drops.
fn pull_channel_handler(
    tx: mpsc::Sender<InboundItem>,
    dropped: Arc<AtomicU64>,
    subject: Arc<str>,
) -> InboundHandler {
    Arc::new(move |item| match tx.try_send(item) {
        Ok(()) | Err(TrySendError::Closed(_)) => {}
        Err(TrySendError::Full(_)) => record_inbound_drop(&dropped, &subject, "pull_channel"),
    })
}

fn validate_topic_name(topic: &str) -> Result<(), ReplicaBusError> {
    if topic.is_empty()
        || topic.starts_with('.')
        || topic.ends_with('.')
        || topic.contains("..")
        || !topic
            .bytes()
            .all(|b| b.is_ascii_alphanumeric() || matches!(b, b'.' | b'_' | b'-'))
    {
        return Err(ReplicaBusError::UnsupportedTopic(topic.to_string()));
    }
    Ok(())
}

/// The wait before a topic's transport is started again after a failed start, doubled after
/// each failure up to the maximum.
const TOPIC_START_RETRY_MIN: Duration = Duration::from_millis(100);
const TOPIC_START_RETRY_MAX: Duration = Duration::from_secs(5);
/// A topic that keeps failing to start warns on its first failure and then on every
/// this-many: about once a minute at the longest wait.
const TOPIC_START_WARN_EVERY: u32 = 12;

struct TopicBusState {
    /// The open topics. A name belongs to the publisher its open returned, and only that
    /// publisher's close removes it.
    topics: Mutex<HashSet<String>>,
    /// Transport starts a test still wants to fail.
    #[cfg(test)]
    injected_start_failures: AtomicU64,
}

#[cfg(test)]
impl TopicBusState {
    /// Fails `started` while a test has start failures left to inject.
    fn fail_if_injected(
        &self,
        started: Result<EventPlaneSubjectBus>,
    ) -> Result<EventPlaneSubjectBus> {
        let inject = self
            .injected_start_failures
            .fetch_update(Ordering::Relaxed, Ordering::Relaxed, |left| {
                left.checked_sub(1)
            })
            .is_ok();
        if inject {
            anyhow::bail!("transport start failure injected by a test");
        }
        started
    }
}

/// Multi-topic [`ReplicaBus`] over Dynamo's event plane for router plugins.
///
/// Opens zero network sockets at construction; each topic opened via
/// [`ReplicaBus::open_inline`] or [`ReplicaBus::open_channel`] lazily starts a
/// dedicated [`EventPlaneSubjectBus`] on that topic so independent plugins stay
/// isolated without hardcoding plugin topic names in the router host.
///
/// An open returns before the topic's transport has started. The transport starts in the
/// background and a failed start is retried, with backoff, until the topic is closed; frames
/// published meanwhile wait in the topic's bounded queue.
///
/// [`ReplicaBus::replica_id`] is this bus's incarnation id, minted at construction, before
/// any topic has a transport. It is not the `source_id` peers see on this bus's frames: each
/// topic has its own publisher, created when the topic starts, and a frame carries that
/// publisher's id. Use it as a tie-breaker or a label, never to match a frame's source.
pub struct EventPlaneTopicBus {
    replica_id: u64,
    endpoint: Endpoint,
    rcvhwm: i32,
    outbound_capacity: usize,
    inbound_capacity: usize,
    runtime: tokio::runtime::Handle,
    cancel: CancellationToken,
    state: Arc<TopicBusState>,
}

impl EventPlaneTopicBus {
    /// The bus stops when `cancel` is cancelled. It cancels only its own child of that token,
    /// so shutting the bus down, or dropping it, leaves the caller's token alone.
    pub fn new(endpoint: Endpoint, rcvhwm: i32, cancel: CancellationToken) -> Result<Self> {
        ensure!(rcvhwm > 0, "rcvhwm must be positive, got {rcvhwm}");
        let runtime = tokio::runtime::Handle::try_current()
            .context("EventPlaneTopicBus requires an active Tokio runtime")?;
        Ok(Self {
            replica_id: rand::random::<u64>() | 1,
            endpoint,
            rcvhwm,
            outbound_capacity: DEFAULT_CHANNEL_CAPACITY,
            inbound_capacity: DEFAULT_CHANNEL_CAPACITY,
            runtime,
            cancel: cancel.child_token(),
            state: Arc::new(TopicBusState {
                topics: Mutex::new(HashSet::new()),
                #[cfg(test)]
                injected_start_failures: AtomicU64::new(0),
            }),
        })
    }

    pub fn shutdown_now(&self) {
        // Every topic's token is a child of this one.
        self.cancel.cancel();
        self.state.topics.lock().clear();
    }

    /// Opens `topic` and returns its publisher with the action that closes the topic. The
    /// caller decides what the action is tied to: the publisher, or both halves of a channel.
    fn open_topic(
        &self,
        topic: &str,
        on_item: InboundHandler,
    ) -> Result<(ReplicaPublisher, impl FnOnce() + Send + 'static), ReplicaBusError> {
        validate_topic_name(topic)?;
        let topic_cancel = {
            let mut topics = self.state.topics.lock();
            if self.cancel.is_cancelled() {
                return Err(ReplicaBusError::Closed);
            }
            if topics.contains(topic) {
                return Err(ReplicaBusError::DuplicateTopic(topic.to_string()));
            }
            topics.insert(topic.to_string());
            self.cancel.child_token()
        };

        let (outbound_tx, outbound_rx) = mpsc::channel::<Bytes>(self.outbound_capacity);
        let endpoint = self.endpoint.clone();
        let rcvhwm = self.rcvhwm;
        let outbound_capacity = self.outbound_capacity;
        let inbound_capacity = self.inbound_capacity;
        let topic_arc: Arc<str> = Arc::from(topic);
        let task_cancel = topic_cancel.clone();
        #[cfg(test)]
        let task_state = Arc::clone(&self.state);
        self.runtime.spawn(async move {
            let mut retry_delay = TOPIC_START_RETRY_MIN;
            let mut failures = 0u32;
            let bus = loop {
                let started = EventPlaneSubjectBus::start_with_config(
                    endpoint.clone(),
                    Arc::clone(&topic_arc),
                    EventPlaneBusConfig {
                        rcvhwm,
                        outbound_capacity,
                        inbound_capacity,
                        cancel: Some(task_cancel.clone()),
                        ..EventPlaneBusConfig::default()
                    },
                )
                .await;
                #[cfg(test)]
                let started = task_state.fail_if_injected(started);
                let error = match started {
                    Ok(bus) => {
                        // The opener logged that it is attached before the first attempt, so
                        // say when a topic that was failing does start.
                        if failures > 0 {
                            tracing::info!(
                                topic = topic_arc.as_ref(),
                                failures,
                                "plugin event-plane topic bus started after failed attempts"
                            );
                        }
                        break bus;
                    }
                    Err(error) => error,
                };
                // The opener was already told the topic is open, so the start is tried again
                // until the topic closes. The topic stays the opener's meanwhile.
                failures = failures.saturating_add(1);
                if failures == 1 || failures.is_multiple_of(TOPIC_START_WARN_EVERY) {
                    tracing::warn!(
                        %error,
                        topic = topic_arc.as_ref(),
                        failures,
                        "failed to start plugin event-plane topic bus; retrying"
                    );
                }
                // Frames published meanwhile wait in the opener's bounded queue and go out once
                // the transport is up: nothing else would resend them.
                tokio::select! {
                    _ = task_cancel.cancelled() => return,
                    _ = tokio::time::sleep(retry_delay) => {}
                }
                retry_delay = (retry_delay * 2).min(TOPIC_START_RETRY_MAX);
            };
            if let Err(error) = bus.inbound.attach(topic_arc.as_ref(), on_item) {
                tracing::warn!(
                    %error,
                    topic = topic_arc.as_ref(),
                    "failed to attach inline handler on plugin event-plane topic bus"
                );
                bus.shutdown_now();
                return;
            }
            // Frames go from the opener's queue to the transport in this one task, on the
            // subject bus's own publisher: no second queue and no trait object in between.
            forward_outbound(
                bus.tasks.cancel.clone(),
                Arc::clone(&bus.tasks.publisher_slot),
                Arc::clone(&topic_arc),
                outbound_rx,
            )
            .await;
            // The publisher is gone, but a subscriber half may still be listening: only the
            // outbound side was given up, and the topic stops when it is closed.
            task_cancel.cancelled().await;
            bus.shutdown_now();
        });

        let send_cancel = topic_cancel.clone();
        let close_state = Arc::clone(&self.state);
        let close_topic = topic.to_string();
        let publisher = reserving_publisher(self.replica_id, outbound_tx, move || {
            send_cancel.is_cancelled()
        });
        let close = move || {
            topic_cancel.cancel();
            close_state.topics.lock().remove(&close_topic);
        };
        Ok((publisher, close))
    }
}

#[cfg(test)]
impl EventPlaneTopicBus {
    /// Makes the next `count` transport starts on this bus fail.
    fn fail_next_starts(&self, count: u64) {
        self.state
            .injected_start_failures
            .store(count, Ordering::Relaxed);
    }

    /// How many injected start failures have not happened yet.
    fn start_failures_left(&self) -> u64 {
        self.state.injected_start_failures.load(Ordering::Relaxed)
    }
}

impl Drop for EventPlaneTopicBus {
    fn drop(&mut self) {
        self.shutdown_now();
    }
}

impl ReplicaBus for EventPlaneTopicBus {
    fn replica_id(&self) -> u64 {
        self.replica_id
    }

    fn open_inline(
        &self,
        topic: &str,
        on_item: InboundHandler,
    ) -> Result<Option<ReplicaPublisher>, ReplicaBusError> {
        let (publisher, close) = self.open_topic(topic, on_item)?;
        Ok(Some(publisher.with_close(close)))
    }

    fn open_channel(&self, topic: &str) -> Result<ReplicaChannel, ReplicaBusError> {
        let (tx, rx) = mpsc::channel(self.inbound_capacity);
        let handler = pull_channel_handler(tx, Arc::default(), Arc::from(topic));
        let (publisher, close) = self.open_topic(topic, handler)?;
        // The topic closes when the last half of the channel goes, so a caller may keep the
        // subscriber alone.
        Ok(ReplicaChannel::new(publisher, ReplicaSubscriber::new(rx)).with_close(close))
    }
}

fn should_use_direct_sync(transport_kind: EventTransportKind, uses_direct: bool) -> bool {
    matches!(transport_kind, EventTransportKind::Zmq) && uses_direct
}

#[cfg(test)]
mod tests {
    use std::sync::atomic::AtomicUsize;
    use std::time::Duration;

    use dynamo_runtime::discovery::{DiscoveryQuery, EventChannelQuery};
    use dynamo_runtime::{DistributedRuntime, Runtime, distributed::DistributedConfig};
    use serde::Serialize;
    use serial_test::serial;

    use super::*;

    const TEST_SUBJECT: &str = "replica_bus_test_events";

    /// Waits until `topic` has `expected` publishers registered under `endpoint`.
    async fn wait_for_publishers(
        drt: &DistributedRuntime,
        endpoint: &Endpoint,
        topic: &str,
        expected: usize,
    ) {
        let query =
            DiscoveryQuery::EventChannels(EventChannelQuery::endpoint_topic(endpoint.id(), topic));
        tokio::time::timeout(Duration::from_secs(5), async {
            while drt.discovery().list(query.clone()).await.unwrap().len() != expected {
                tokio::time::sleep(Duration::from_millis(10)).await;
            }
        })
        .await
        .unwrap_or_else(|_| panic!("`{topic}` should have {expected} publishers in discovery"));
    }

    #[test]
    fn direct_sync_is_selected_only_for_unbrokered_zmq() {
        assert!(should_use_direct_sync(EventTransportKind::Zmq, true));
        assert!(!should_use_direct_sync(EventTransportKind::Zmq, false));
        assert!(!should_use_direct_sync(EventTransportKind::Nats, true));
        assert!(!should_use_direct_sync(EventTransportKind::Nats, false));
    }

    #[tokio::test]
    #[serial]
    async fn subject_bus_validates_inputs_mints_fresh_ids_and_skips_encode_after_close() {
        struct CountingSerialize<'a>(&'a AtomicUsize);
        impl Serialize for CountingSerialize<'_> {
            fn serialize<S: serde::Serializer>(&self, serializer: S) -> Result<S::Ok, S::Error> {
                self.0.fetch_add(1, Ordering::Relaxed);
                serializer.serialize_u64(1)
            }
        }

        temp_env::async_with_vars(
            [
                ("DYN_EVENT_PLANE", Some("zmq")),
                ("DYN_ZMQ_BROKER_ENABLED", None::<&str>),
                ("DYN_ZMQ_BROKER_URL", None::<&str>),
            ],
            async {
                let runtime = Runtime::from_current().unwrap();
                let drt = DistributedRuntime::new(runtime, DistributedConfig::process_local())
                    .await
                    .unwrap();
                let endpoint = drt
                    .namespace(format!("replica-bus-test-{}", uuid::Uuid::new_v4()))
                    .unwrap()
                    .component("workers")
                    .unwrap()
                    .endpoint("generate");

                assert!(
                    EventPlaneSubjectBus::start_default(endpoint.clone(), TEST_SUBJECT, 0)
                        .await
                        .is_err()
                );
                assert!(
                    EventPlaneSubjectBus::start(endpoint.clone(), TEST_SUBJECT, 16, usize::MAX, 16)
                        .await
                        .is_err()
                );

                let bus_a = EventPlaneSubjectBus::start_default(endpoint.clone(), TEST_SUBJECT, 16)
                    .await
                    .unwrap();
                let bus_b = EventPlaneSubjectBus::start_default(endpoint.clone(), TEST_SUBJECT, 16)
                    .await
                    .unwrap();
                assert_ne!(bus_a.replica_id(), bus_b.replica_id());

                assert!(matches!(
                    bus_a.open_channel("wrong_topic"),
                    Err(ReplicaBusError::UnsupportedTopic(_))
                ));

                let mut channel = bus_a.open_channel(TEST_SUBJECT).unwrap();
                let cloned_pub = channel.publisher.clone();
                assert!(matches!(
                    bus_a.open_channel(TEST_SUBJECT),
                    Err(ReplicaBusError::DuplicateTopic(_))
                ));

                channel.publisher.close();
                assert_eq!(
                    tokio::time::timeout(Duration::from_secs(1), channel.subscriber.recv())
                        .await
                        .expect("subscriber recv must terminate immediately after close"),
                    None
                );
                let encodes = AtomicUsize::new(0);
                assert!(matches!(
                    cloned_pub.try_publish_msgpack(&CountingSerialize(&encodes)),
                    Err(ReplicaMessageError::Publish(ReplicaPublishError::Closed))
                ));
                assert_eq!(encodes.load(Ordering::Relaxed), 0);
                assert!(matches!(
                    bus_a.open_channel(TEST_SUBJECT),
                    Err(ReplicaBusError::Closed)
                ));

                bus_b.shutdown_now();
                assert!(matches!(
                    bus_b.open_channel(TEST_SUBJECT),
                    Err(ReplicaBusError::Closed)
                ));
            },
        )
        .await;
    }

    #[tokio::test]
    #[serial]
    async fn two_subject_buses_round_trip_frames_and_filter_self() {
        temp_env::async_with_vars(
            [
                ("DYN_EVENT_PLANE", Some("zmq")),
                ("DYN_ZMQ_BROKER_ENABLED", None::<&str>),
                ("DYN_ZMQ_BROKER_URL", None::<&str>),
            ],
            async {
                let runtime = Runtime::from_current().unwrap();
                let drt = DistributedRuntime::new(runtime, DistributedConfig::process_local())
                    .await
                    .unwrap();
                let endpoint = drt
                    .namespace(format!("replica-bus-rt-{}", uuid::Uuid::new_v4()))
                    .unwrap()
                    .component("workers")
                    .unwrap()
                    .endpoint("generate");

                let bus_a = EventPlaneSubjectBus::start_default(endpoint.clone(), TEST_SUBJECT, 64)
                    .await
                    .unwrap();
                let bus_b = EventPlaneSubjectBus::start_default(endpoint.clone(), TEST_SUBJECT, 64)
                    .await
                    .unwrap();

                let query = DiscoveryQuery::EventChannels(EventChannelQuery::endpoint_topic(
                    endpoint.id(),
                    TEST_SUBJECT,
                ));
                tokio::time::timeout(Duration::from_secs(5), async {
                    while drt.discovery().list(query.clone()).await.unwrap().len() < 2 {
                        tokio::time::sleep(Duration::from_millis(10)).await;
                    }
                })
                .await
                .expect("both publishers should register in discovery");

                let (pub_a, mut sub_a) = bus_a.open_channel(TEST_SUBJECT).unwrap().split();
                let (_pub_b, mut sub_b) = bus_b.open_channel(TEST_SUBJECT).unwrap().split();

                let received = tokio::time::timeout(Duration::from_secs(5), async {
                    loop {
                        pub_a.try_publish(Bytes::from_static(b"hello")).unwrap();
                        if let Ok(Some(InboundItem::Message(env))) =
                            tokio::time::timeout(Duration::from_millis(25), sub_b.recv()).await
                        {
                            break env;
                        }
                    }
                })
                .await
                .expect("bus B should receive frame published by bus A");

                assert_eq!(received.source_id, bus_a.replica_id());
                assert_eq!(received.payload, Bytes::from_static(b"hello"));

                assert!(
                    tokio::time::timeout(Duration::from_millis(100), sub_a.recv())
                        .await
                        .is_err()
                );

                bus_a.shutdown_now();
                bus_b.shutdown_now();
            },
        )
        .await;
    }

    #[tokio::test]
    #[serial]
    async fn topic_bus_retries_a_failed_start_and_keeps_the_topic_reserved() {
        temp_env::async_with_vars(
            [
                ("DYN_EVENT_PLANE", Some("zmq")),
                ("DYN_ZMQ_BROKER_ENABLED", None::<&str>),
                ("DYN_ZMQ_BROKER_URL", None::<&str>),
            ],
            async {
                let runtime = Runtime::from_current().unwrap();
                let drt = DistributedRuntime::new(runtime, DistributedConfig::process_local())
                    .await
                    .unwrap();
                let endpoint = drt
                    .namespace(format!("topic-bus-retry-{}", uuid::Uuid::new_v4()))
                    .unwrap()
                    .component("workers")
                    .unwrap()
                    .endpoint("generate");
                const TOPIC: &str = "plugin.retry.v1";

                let bus_a = EventPlaneTopicBus::new(endpoint.clone(), 64, CancellationToken::new())
                    .expect("topic bus A");
                let bus_b = EventPlaneTopicBus::new(endpoint.clone(), 64, CancellationToken::new())
                    .expect("topic bus B");
                let (pub_b, _sub_b) = bus_b.open_channel(TOPIC).unwrap().split();

                // A's first two transport starts fail. The open has already succeeded, and the
                // topic stays A's while its start is retried.
                bus_a.fail_next_starts(2);
                let channel = bus_a.open_channel(TOPIC).unwrap();
                tokio::time::timeout(Duration::from_secs(5), async {
                    while bus_a.start_failures_left() > 0 {
                        tokio::time::sleep(Duration::from_millis(5)).await;
                    }
                })
                .await
                .expect("the failed start should be retried");
                assert!(matches!(
                    bus_a.open_channel(TOPIC),
                    Err(ReplicaBusError::DuplicateTopic(_))
                ));

                // The third attempt starts the transport.
                let (_pub_a, mut sub_a) = channel.split();
                let received = tokio::time::timeout(Duration::from_secs(10), async {
                    loop {
                        let _ = pub_b.try_publish(Bytes::from_static(b"after-retry"));
                        if let Ok(Some(InboundItem::Message(env))) =
                            tokio::time::timeout(Duration::from_millis(25), sub_a.recv()).await
                        {
                            break env;
                        }
                    }
                })
                .await
                .expect("bus A should receive once its topic has started");
                assert_eq!(received.payload, Bytes::from_static(b"after-retry"));

                bus_a.shutdown_now();
                bus_b.shutdown_now();
            },
        )
        .await;
    }

    #[tokio::test]
    #[serial]
    async fn event_plane_topic_bus_replicates_custom_plugin_topic() {
        temp_env::async_with_vars(
            [
                ("DYN_EVENT_PLANE", Some("zmq")),
                ("DYN_ZMQ_BROKER_ENABLED", None::<&str>),
                ("DYN_ZMQ_BROKER_URL", None::<&str>),
            ],
            async {
                let runtime = Runtime::from_current().unwrap();
                let drt = DistributedRuntime::new(runtime, DistributedConfig::process_local())
                    .await
                    .unwrap();
                let endpoint = drt
                    .namespace(format!("topic-bus-rt-{}", uuid::Uuid::new_v4()))
                    .unwrap()
                    .component("workers")
                    .unwrap()
                    .endpoint("generate");

                let (root_a, root_b) = (CancellationToken::new(), CancellationToken::new());
                let bus_a = EventPlaneTopicBus::new(endpoint.clone(), 64, root_a.clone())
                    .expect("topic bus A");
                let bus_b = EventPlaneTopicBus::new(endpoint.clone(), 64, root_b.clone())
                    .expect("topic bus B");
                let bus_c = EventPlaneTopicBus::new(endpoint.clone(), 64, CancellationToken::new())
                    .expect("topic bus C");

                assert!(matches!(
                    bus_a.open_channel("bad topic"),
                    Err(ReplicaBusError::UnsupportedTopic(_))
                ));

                const PLUGIN_TOPIC: &str = "plugin.thunderagent.programs.v1";
                let (pub_a, mut sub_a) = bus_a.open_channel(PLUGIN_TOPIC).unwrap().split();
                let (pub_b, mut sub_b) = bus_b.open_channel(PLUGIN_TOPIC).unwrap().split();
                // C keeps the subscriber alone: its topic stays open without the publisher.
                let (pub_c, mut sub_c) = bus_c.open_channel(PLUGIN_TOPIC).unwrap().split();
                drop(pub_c);
                assert!(matches!(
                    bus_a.open_channel(PLUGIN_TOPIC),
                    Err(ReplicaBusError::DuplicateTopic(_))
                ));

                // A and B publish; C gave its publisher up with the half it dropped.
                wait_for_publishers(&drt, &endpoint, PLUGIN_TOPIC, 2).await;

                let received = tokio::time::timeout(Duration::from_secs(5), async {
                    loop {
                        let _ = pub_a.try_publish(Bytes::from_static(b"program-v1"));
                        if let Ok(Some(InboundItem::Message(env))) =
                            tokio::time::timeout(Duration::from_millis(25), sub_b.recv()).await
                        {
                            break env;
                        }
                    }
                })
                .await
                .expect("bus B should receive plugin topic frame from bus A");

                assert_eq!(received.payload, Bytes::from_static(b"program-v1"));
                let received = tokio::time::timeout(Duration::from_secs(5), async {
                    loop {
                        let _ = pub_a.try_publish(Bytes::from_static(b"program-v1"));
                        if let Ok(Some(InboundItem::Message(env))) =
                            tokio::time::timeout(Duration::from_millis(25), sub_c.recv()).await
                        {
                            break env;
                        }
                    }
                })
                .await
                .expect("bus C should receive on its subscriber alone");
                assert_eq!(received.payload, Bytes::from_static(b"program-v1"));

                // A is not sent its own frames: the first thing its subscriber sees is B's
                // frame, though A's own were all published before it.
                let received = tokio::time::timeout(Duration::from_secs(5), async {
                    loop {
                        let _ = pub_b.try_publish(Bytes::from_static(b"from-b"));
                        if let Ok(Some(InboundItem::Message(env))) =
                            tokio::time::timeout(Duration::from_millis(25), sub_a.recv()).await
                        {
                            break env;
                        }
                    }
                })
                .await
                .expect("bus A should receive bus B's frame");
                assert_eq!(received.payload, Bytes::from_static(b"from-b"));

                // Closing a topic takes its publisher out of discovery and frees the name on
                // that bus, so the topic can be opened again.
                drop((pub_b, sub_b));
                wait_for_publishers(&drt, &endpoint, PLUGIN_TOPIC, 1).await;
                let _reopened = bus_b
                    .open_channel(PLUGIN_TOPIC)
                    .expect("a closed topic can be reopened");
                wait_for_publishers(&drt, &endpoint, PLUGIN_TOPIC, 2).await;

                // Shutting a bus down closes its topics, leaves the token it was given alone,
                // and refuses new topics. Cancelling that token closes the bus too.
                bus_a.shutdown_now();
                wait_for_publishers(&drt, &endpoint, PLUGIN_TOPIC, 1).await;
                assert!(matches!(
                    pub_a.try_publish(Bytes::from_static(b"late")),
                    Err(ReplicaPublishError::Closed)
                ));
                assert!(!root_a.is_cancelled());
                assert!(matches!(
                    bus_a.open_channel("plugin.other.v1"),
                    Err(ReplicaBusError::Closed)
                ));
                root_b.cancel();
                assert!(matches!(
                    bus_b.open_channel("plugin.other.v1"),
                    Err(ReplicaBusError::Closed)
                ));
                bus_c.shutdown_now();
            },
        )
        .await;
    }
}
