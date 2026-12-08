// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Dynamo runtime event-plane implementation of [`ReplicaBus`].
//!
//! Pre-binds one `(EventPublisher, direct-ZMQ fan-in / EventSubscriber)` pair
//! asynchronously during startup so [`ReplicaBus::open_channel`] remains
//! synchronous for router stages and plugins.

use std::sync::Arc;

use anyhow::{Context, Result};
use dynamo_runtime::{
    component::Endpoint,
    discovery::EventTransportKind,
    traits::DistributedRuntimeProvider,
    transports::event_plane::{
        EventPublisher, EventSubscriber, ValidatedEnvelope, uses_direct_zmq,
    },
};
use dynamo_state_sync_core::{
    ChannelSpec, EnvelopeKind, InboundItem, ReplicaBus, ReplicaBusError, ReplicaChannel,
    ReplicaEnvelope, ReplicaOp, ReplicaPublishError,
};
use parking_lot::Mutex;
use tokio::{sync::mpsc, task::JoinHandle};
use tokio_util::sync::CancellationToken;

use crate::direct_zmq_fan_in::{
    ContinuityMode, FanInEvent, FanInObservation, start_direct_zmq_fan_in,
};

struct BusTasks {
    cancel: CancellationToken,
    publisher_task: Mutex<Option<JoinHandle<()>>>,
    subscriber_task: Mutex<Option<JoinHandle<()>>>,
}

impl BusTasks {
    fn shutdown_now(&self) {
        self.cancel.cancel();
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

/// Event-plane-backed [`ReplicaBus`] bound to one `(Endpoint, subject)`.
///
/// Publishes raw payload bytes directly through [`EventPublisher::publish_bytes`]
/// so wire frames remain byte-for-byte compatible with legacy typed publishers.
pub struct EventPlaneSubjectBus {
    replica_id: u64,
    subject: &'static str,
    outbound_tx: mpsc::Sender<Vec<u8>>,
    inbound_rx: Mutex<Option<mpsc::Receiver<InboundItem>>>,
    tasks: Arc<BusTasks>,
}

impl EventPlaneSubjectBus {
    pub async fn start(
        endpoint: Endpoint,
        subject: &'static str,
        rcvhwm: i32,
        outbound_capacity: usize,
        inbound_capacity: usize,
    ) -> Result<Self> {
        let replica_id = endpoint.drt().discovery().instance_id();
        let transport_kind = endpoint.drt().default_event_transport_kind();
        let publisher =
            EventPublisher::for_endpoint_with_transport(&endpoint, subject, transport_kind)
                .await
                .with_context(|| format!("create event publisher for subject `{subject}`"))?;
        let publisher_id = publisher.publisher_id();

        let (inbound_tx, inbound_rx) = mpsc::channel(inbound_capacity.max(1));
        let cancel = CancellationToken::new();

        let subscriber_task =
            if should_use_direct_sync(transport_kind, uses_direct_zmq(transport_kind)) {
                let handler_tx = inbound_tx.clone();
                let handler = move |envelope: ValidatedEnvelope| {
                    let item = InboundItem::Message(ReplicaEnvelope {
                        source_id: envelope.publisher_id,
                        kind: EnvelopeKind::Delta,
                        payload: envelope.payload.to_vec(),
                    });
                    if let Err(error) = handler_tx.try_send(item) {
                        tracing::trace!(%error, subject, "dropping inbound replica event");
                    }
                    Ok(())
                };
                let gap_tx = inbound_tx;
                let observer = move |observation: FanInObservation| match observation.event {
                    FanInEvent::SequenceGap { missing } => {
                        let _ = gap_tx.try_send(InboundItem::SequenceGap {
                            source_id: observation.publisher_id,
                            missing,
                        });
                    }
                    FanInEvent::OutOfOrder => tracing::warn!(
                        publisher_id = observation.publisher_id,
                        generation = observation.generation,
                        subject,
                        "direct-ZMQ replica source received a non-increasing sequence"
                    ),
                    _ => {}
                };
                start_direct_zmq_fan_in(
                    endpoint,
                    subject,
                    rcvhwm,
                    Some(publisher_id),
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
                    subject,
                    transport_kind,
                )
                .await
                .with_context(|| format!("create event subscriber for subject `{subject}`"))?;
                let subscriber_cancel = cancel.clone();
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
                                if envelope.publisher_id == publisher_id {
                                    continue;
                                }
                                let item = InboundItem::Message(ReplicaEnvelope {
                                    source_id: envelope.publisher_id,
                                    kind: EnvelopeKind::Delta,
                                    payload: envelope.payload.to_vec(),
                                });
                                if let Err(error) = inbound_tx.try_send(item) {
                                    tracing::trace!(
                                        %error,
                                        subject,
                                        "dropping inbound replica event"
                                    );
                                }
                            }
                            Err(error) => {
                                tracing::trace!(
                                    %error,
                                    subject,
                                    "failed to receive best-effort replica event"
                                );
                            }
                        }
                    }
                })
            };

        let (outbound_tx, mut outbound_rx) = mpsc::channel::<Vec<u8>>(outbound_capacity.max(1));
        let publisher_cancel = cancel.clone();
        let publisher_task = tokio::spawn(async move {
            loop {
                let payload = tokio::select! {
                    _ = publisher_cancel.cancelled() => return,
                    payload = outbound_rx.recv() => payload,
                };
                let Some(payload) = payload else {
                    return;
                };
                if let Err(error) = publisher.publish_bytes(payload).await {
                    tracing::trace!(
                        %error,
                        subject,
                        "failed to publish best-effort replica event"
                    );
                }
            }
        });

        Ok(Self {
            replica_id,
            subject,
            outbound_tx,
            inbound_rx: Mutex::new(Some(inbound_rx)),
            tasks: Arc::new(BusTasks {
                cancel,
                publisher_task: Mutex::new(Some(publisher_task)),
                subscriber_task: Mutex::new(Some(subscriber_task)),
            }),
        })
    }

    pub fn shutdown_now(&self) {
        self.tasks.shutdown_now();
    }
}

impl ReplicaBus for EventPlaneSubjectBus {
    fn replica_id(&self) -> u64 {
        self.replica_id
    }

    fn open_channel(&self, spec: ChannelSpec) -> Result<ReplicaChannel, ReplicaBusError> {
        if spec.topic.as_ref() != self.subject {
            return Err(ReplicaBusError::InvalidTopic(format!(
                "subject bus bound to {:?} cannot open {:?}",
                self.subject, spec.topic
            )));
        }
        let Some(inbound_rx) = self.inbound_rx.lock().take() else {
            return Err(ReplicaBusError::DuplicateTopic(spec.topic.into_owned()));
        };

        let outbound_tx = self.outbound_tx.clone();
        let publish = Arc::new(move |op: ReplicaOp| {
            outbound_tx
                .try_send(op.into_payload())
                .map_err(|err| match err {
                    mpsc::error::TrySendError::Full(_) => ReplicaPublishError::Full,
                    mpsc::error::TrySendError::Closed(_) => ReplicaPublishError::Closed,
                })
        });
        let request_snapshot = Arc::new(|| Ok(()));
        let drop_tasks = Arc::clone(&self.tasks);

        Ok(ReplicaChannel::new(
            self.replica_id,
            spec.topic,
            publish,
            request_snapshot,
            inbound_rx,
            move || {
                drop_tasks.shutdown_now();
            },
        ))
    }
}

pub fn should_use_direct_sync(
    transport_kind: EventTransportKind,
    direct_zmq_topology: bool,
) -> bool {
    transport_kind == EventTransportKind::Zmq && direct_zmq_topology
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn direct_sync_is_selected_only_for_unbrokered_zmq() {
        assert!(should_use_direct_sync(EventTransportKind::Zmq, true));
        assert!(!should_use_direct_sync(EventTransportKind::Zmq, false));
        assert!(!should_use_direct_sync(EventTransportKind::Nats, false));
    }
}
