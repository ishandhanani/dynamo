// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Request-scoped reads. The scheduler retains its native queue, tracker and index.
//! Keep live and indexed reads on their owners instead of materializing them on publication.

use crate::{DataLayer, PoolSnapshot};
use dynamo_router_protocol::worker::WorkerWithDpRank;
use std::ops::BitOr;

/// Request-local views of scheduler bookkeeping. No mutable handles escape.
#[derive(Clone, Copy, Default, PartialEq, Eq, Debug)]
pub struct RouterInputs(u8);

impl RouterInputs {
    pub const LOAD_READER: Self = Self(1);
    pub const OVERLAP_SCORES: Self = Self(2);
    pub const QUEUE: Self = Self(4);
    pub const INFLIGHT_REQUESTS: Self = Self(8);
    /// The partition's sampled state, including ranks outside this request's eligible set.
    pub const POOL_STATE: Self = Self(16);
    /// On-demand prompt membership queries and per-rank sequence snapshots.
    pub const SLOT_TRACKER: Self = Self(32);
    pub const NONE: Self = Self(0);
    pub fn contains(self, other: Self) -> bool {
        self.0 & other.0 == other.0
    }
}
impl BitOr for RouterInputs {
    type Output = Self;
    fn bitor(self, other: Self) -> Self {
        Self(self.0 | other.0)
    }
}

/// The host supplies its native views. Reads run only when the consumer calls an accessor.
/// This trait keeps the data layer independent of selection and scheduler types.
pub trait ReadSource {
    type Queue<'a>
    where
        Self: 'a;
    type Load;
    type SlotTracker<'a>
    where
        Self: 'a;
    fn slot_tracker(&self, include_prompts: bool) -> Option<Self::SlotTracker<'_>>;

    fn eligible(&self, worker: WorkerWithDpRank) -> bool;
    fn observed_load(&self, worker: WorkerWithDpRank) -> Option<Self::Load>;
    type Indexer<'a>
    where
        Self: 'a;
    fn indexer(&self) -> Option<Self::Indexer<'_>>;
    fn queue(&self) -> Option<Self::Queue<'_>>;
}

/// A decision's declared reads. Only the published pool state is pinned.
/// Admission and tracker reads retain their own consistency and cost semantics.
pub struct ReadView<'a, S: ?Sized> {
    source: Option<&'a S>,
    required: RouterInputs,
    pool: Option<&'a PoolSnapshot>,
}

impl<S: ?Sized> Copy for ReadView<'_, S> {}
impl<S: ?Sized> Clone for ReadView<'_, S> {
    fn clone(&self) -> Self {
        *self
    }
}

impl DataLayer {
    /// Bind a host's borrowed state and the snapshot pinned by the caller for this decision.
    pub fn read<'a, S: ReadSource + ?Sized>(
        source: Option<&'a S>,
        required: RouterInputs,
        pool: Option<&'a PoolSnapshot>,
    ) -> ReadView<'a, S> {
        ReadView {
            source,
            required,
            pool,
        }
    }
}

impl<'a, S: ReadSource + ?Sized> ReadView<'a, S> {
    fn source(self, input: RouterInputs) -> Option<&'a S> {
        self.source.filter(|_| self.required.contains(input))
    }

    /// Includes all partition metrics and ranks. Check eligibility separately.
    pub fn pool_state(self) -> Option<&'a PoolSnapshot> {
        self.pool
            .filter(|_| self.required.contains(RouterInputs::POOL_STATE))
    }

    /// Observed scheduler load at selection, without requesting prompt projections.
    pub fn load_reader(self) -> Option<LoadReader<'a, S>> {
        self.source(RouterInputs::LOAD_READER).map(LoadReader)
    }

    /// Completed prefix lookup for the current prompt, scoped to eligible ranks.
    pub fn indexer(self) -> Option<S::Indexer<'a>> {
        self.source(RouterInputs::OVERLAP_SCORES)?.indexer()
    }

    /// Waiting queue at selection. Absent for hosts without a queue.
    pub fn queue(self) -> Option<S::Queue<'a>> {
        self.source(RouterInputs::QUEUE)?.queue()
    }

    /// Borrow the native tracker for eligible ranks. INFLIGHT_REQUESTS grants
    /// booking reads only. SLOT_TRACKER also grants access to prompt membership.
    pub fn slot_tracker(self) -> Option<S::SlotTracker<'a>> {
        let full = self.required.contains(RouterInputs::SLOT_TRACKER);
        if !full && !self.required.contains(RouterInputs::INFLIGHT_REQUESTS) {
            return None;
        }
        self.source?.slot_tracker(full)
    }
}

pub struct LoadReader<'a, S: ?Sized>(&'a S);
impl<S: ReadSource + ?Sized> LoadReader<'_, S> {
    /// Missing for an ineligible rank or absent observation.
    pub fn get(&self, worker: WorkerWithDpRank) -> Option<S::Load> {
        if !self.0.eligible(worker) {
            return None;
        }
        self.0.observed_load(worker)
    }
}
