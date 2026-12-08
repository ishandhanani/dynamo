// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Runtime-free replica state-sync contract and safe typed handle.
//!
//! - [`ReplicaBus`] / [`ReplicaChannel`] / [`ReplicaOp`]: synchronous backend SPI
//!   implemented by `dynamo-state-sync` (EventPlane), standalone ZMQ mesh, BYO
//!   stores (such as Redis), and [`InMemoryReplicaCluster`].
//! - [`StateSyncHandle`]: thin, zero-storage user API for router stages and
//!   plugins providing namespaced topics, msgpack coding, [`HlcClock`] versions,
//!   keyed `Upsert`/`Delete` ops, snapshot hooks, and drop-safe teardown.

mod bus;
mod handle;
mod hlc;

#[cfg(test)]
mod tests;

pub use bus::{
    ChannelSpec, DEFAULT_CHANNEL_CAPACITY, DeliveryMode, EnvelopeKind, InFlightMessage,
    InMemoryReplicaBus, InMemoryReplicaCluster, InboundItem, ReplicaBus, ReplicaBusError,
    ReplicaChannel, ReplicaEnvelope, ReplicaMessageError, ReplicaOp, ReplicaPublishError,
    ReplicaPublisher, ReplicaSubscriber, SnapshotProvider,
};
pub use handle::{
    SnapshotItemsFn, StateSyncDriver, StateSyncEvent, StateSyncEventCallback, StateSyncHandle,
    StateSyncTopic,
};
pub use hlc::{
    HlcClock, HlcTimestamp, HlcVersion, ManualTimeSource, SystemTimeSource, TimeSource,
    generate_incarnation_id,
};
