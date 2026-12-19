// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Live reads for a selection. Only borrow the tables, never the publisher or a lock guard.

use crate::host::{InflightRequest, SlotSnapshot};
use crate::prompt_registry::PromptRegistry;
use crate::sharded_lock::ShardedRwLock;
use crate::single::ActiveSequences;
use crate::topology::WorkerTable;
use crate::{ActiveSequencesMultiWorker, SequencePublisher};
use dynamo_router_protocol::worker::WorkerWithDpRank;

/// The host supplies its existing per-request eligibility check.
pub trait SlotEligibility {
    fn allows(&self, worker: WorkerWithDpRank) -> bool;
}

/// The host can read all ranks. Selection callbacks receive a narrower view.
pub struct AllRanks;
impl SlotEligibility for AllRanks {
    fn allows(&self, _: WorkerWithDpRank) -> bool {
        true
    }
}

pub type SlotReader<'a> = SlotTrackerView<'a, AllRanks>;

/// Live, read-only access restricted to the decision's eligible ranks.
/// Each call is independent. Missing or excluded ranks return None for booking reads.
/// No lock is held between calls or while plugin code runs.
pub struct SlotTrackerView<'a, S: ?Sized> {
    workers: &'a ShardedRwLock<WorkerTable>,
    prompts: Option<&'a PromptRegistry>,
    scope: &'a S,
}

impl<P: SequencePublisher + 'static> ActiveSequencesMultiWorker<P> {
    pub fn slot_reader(&self) -> SlotReader<'_> {
        SlotReader {
            workers: &self.workers,
            prompts: Some(&self.prompt_registry),
            scope: &AllRanks,
        }
    }
}

impl<'a> SlotReader<'a> {
    pub fn for_selection<S: SlotEligibility + ?Sized>(
        &self,
        scope: &'a S,
        include_prompts: bool,
    ) -> SlotTrackerView<'a, S> {
        SlotTrackerView {
            workers: self.workers,
            prompts: self.prompts.filter(|_| include_prompts),
            scope,
        }
    }
}

impl<S: SlotEligibility + ?Sized> SlotTrackerView<'_, S> {
    /// Count tracking hashes beyond the live prompt prefix. Requires full slot access.
    /// This reads the membership trie and says nothing about cache residency.
    pub fn additional_active_blocks(
        &self,
        worker: WorkerWithDpRank,
        hashes: &[u64],
    ) -> Option<usize> {
        let prompts = self.prompts?;
        self.scope
            .allows(worker)
            .then(|| prompts.additional_active_blocks(hashes, worker))
    }

    fn read_sequences<T>(
        &self,
        worker: WorkerWithDpRank,
        read: impl FnOnce(&ActiveSequences) -> T,
    ) -> Option<T> {
        if !self.scope.allows(worker) {
            return None;
        }
        let table = self.workers.read();
        let index = *table.index.get(&worker)?;
        Some(read(&table.slots.get(index)?.sequences.read()))
    }

    /// Look up a single booking without walking the rank or cloning other IDs.
    pub fn inflight_request(&self, worker: WorkerWithDpRank, id: &str) -> Option<InflightRequest> {
        self.read_sequences(worker, |sequences| sequences.inflight_request(id))?
    }

    /// Copy just this rank's live records. No tracker guard escapes the call.
    pub fn inflight_snapshot(&self, worker: WorkerWithDpRank) -> Option<Vec<InflightRequest>> {
        self.read_sequences(worker, ActiveSequences::inflight_snapshot)
    }

    /// Requires full slot access. Copy one rank's compressed prompt forest and requests, then count shared
    /// references after releasing both topology and sequence locks.
    pub fn slot_snapshot(&self, worker: WorkerWithDpRank) -> Option<SlotSnapshot> {
        self.prompts?;
        let mut snapshot = self.read_sequences(worker, ActiveSequences::slot_snapshot)?;
        let edges = &mut snapshot.prompt_edges;
        for index in (0..edges.len()).rev() {
            if let Some(parent) = edges[index].parent {
                edges[parent].references += edges[index].references;
            }
        }
        Some(snapshot)
    }
}
