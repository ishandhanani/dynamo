// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Experimental router plugin APIs.
//!
//! Items here have no compatibility guarantee: Dynamo can change or remove one in any release,
//! without a deprecation period. Each API has its own submodule and is imported by name, so
//! that a plugin's dependence on it is visible where it is used:
//!
//! ```
//! use dynamo_kv_router::plugins::experimental::dispatch_gate::{DispatchDecision, DispatchGate};
//! ```
//!
//! An experimental API's names move into the module for its kind of plugin,
//! [`super::worker_selection`] or [`super::request_classifier`], when it is ready.

/// How a request classifier holds a queued request back from dispatch.
pub mod dispatch_gate {
    pub use dynamo_admission::{
        DispatchDecision, DispatchGate, DispatchHead, DispatchRecheck, LaneKey,
    };
}

/// Per-rank resident block counts and cache-owner capacity, read by a worker-selection policy.
pub use dynamo_worker_selection::experimental::resident_blocks;

/// Live frontend-local decode progress, read by a worker-selection picker.
pub use dynamo_worker_selection::experimental::decode_progress;

/// Multi-replica state synchronization for stateful router plugins.
///
/// [`StateSyncHandle`](state_sync::StateSyncHandle) sends each update as its own frame.
/// [`BatchedStateSyncHandle`](state_sync::BatchedStateSyncHandle) queues updates and sends
/// those of a short window as one frame, or a frame as soon as it is full, for state that
/// changes with every request; [`encode_msgpack_into`](state_sync::encode_msgpack_into)
/// encodes such a frame.
pub mod state_sync {
    pub use dynamo_state_sync_core::{
        BatchPolicy, BatchedStateSyncEvent, BatchedStateSyncHandle, ReplicaBus, StateSyncEvent,
        StateSyncHandle, encode_msgpack_into,
    };
}
