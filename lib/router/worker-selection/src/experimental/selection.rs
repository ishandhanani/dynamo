// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Read-only selection over eligible worker ranks, without a prepared row batch.

use super::decode_progress::DecodeProgress;
use super::pool_state::PoolSnapshot;
use crate::{
    CandidateRowSource, WorkerCacheData, WorkerCacheInput, WorkerCopyInput, WorkerInfo,
    WorkerInputs, WorkerSelectionPolicyError, WorkerSelectionRequest,
};
use dynamo_router_protocol::worker::WorkerWithDpRank;

use crate::host::SelectionSignals;
pub use dynamo_slot_tracker::host::{InflightRequest, PromptEdge, SlotSnapshot, TrackedSequence};
use std::ops::BitOr;

/// Optional request facts for selection, independent of classifier lifecycle subscriptions.
#[derive(Clone, Copy, Default, PartialEq, Eq, Debug)]
pub struct RequestInputs(u8);

impl RequestInputs {
    pub const SEQUENCE_HASHES: Self = Self(1);
    pub const POLICY_CLASS: Self = Self(2);
    pub const TRACKING: Self = Self(4);
    pub const DEADLINE: Self = Self(8);
    pub const NONE: Self = Self(0);
    pub fn contains(self, other: Self) -> bool {
        self.0 & other.0 == other.0
    }
}
impl BitOr for RequestInputs {
    type Output = Self;
    fn bitor(self, other: Self) -> Self {
        Self(self.0 | other.0)
    }
}

pub use dynamo_router_data_layer::read::RouterInputs;
use dynamo_router_data_layer::{DataLayer, read};

/// Per-component requirements, captured once at construction. Calls accumulate.
#[derive(Clone, Copy, Default, PartialEq, Eq, Debug)]
pub struct SelectionInputs {
    pub(crate) worker: WorkerInputs,
    pub(crate) request: RequestInputs,
    pub(crate) router: RouterInputs,
}

impl SelectionInputs {
    pub fn worker(mut self, flags: WorkerInputs) -> Self {
        self.worker = self.worker | flags;
        self
    }
    pub fn request(mut self, flags: RequestInputs) -> Self {
        self.request = self.request | flags;
        self
    }
    pub fn router(mut self, flags: RouterInputs) -> Self {
        // Per-rank metric helpers read the same snapshot as the whole-pool view.
        if flags.contains(RouterInputs::POOL_STATE) {
            self.worker = self.worker | WorkerInputs::WORKER_METRICS;
        }
        self.router = self.router | flags;
        self
    }
    pub(crate) fn union(self, other: Self) -> Self {
        self.worker(other.worker)
            .request(other.request)
            .router(other.router)
    }
    pub(crate) fn contains(self, other: Self) -> bool {
        self.union(other) == self
    }
    pub(crate) fn needs_scope(self) -> bool {
        self.request != RequestInputs::NONE || self.router != RouterInputs::NONE
    }
    // Provision shared sources without granting extra row columns to any callback.
    pub(crate) fn host_inputs(self) -> WorkerInputs {
        if self.router.contains(RouterInputs::OVERLAP_SCORES) {
            self.worker | WorkerInputs::CACHE
        } else {
            self.worker
        }
    }

    #[inline]
    pub(crate) fn invoke<T>(
        self,
        request: &WorkerSelectionRequest<'_>,
        source: &dyn CandidateRowSource,
        call: impl FnOnce(&WorkerSelectionRequest<'_>) -> T,
    ) -> T {
        if !self.needs_scope() {
            return call(request);
        }
        let scope = Scope {
            source,
            required: self,
        };
        call(&WorkerSelectionRequest {
            selection: Some(&scope),
            ..*request
        })
    }
}

pub(crate) struct Scope<'a> {
    source: &'a dyn CandidateRowSource,
    required: SelectionInputs,
}

/// Additional inputs for both composed callbacks and whole programs.
impl<'a> WorkerSelectionRequest<'a> {
    /// Tracking hashes of complete prompt blocks, when supplied and declared.
    /// May be randomized when reuse is off. These are not physical block IDs.
    pub fn sequence_hashes(&self) -> Option<&'a [u64]> {
        self.signals(RequestInputs::SEQUENCE_HASHES)?
            .sequence_hashes
    }
    /// Scheduling class, if declared and assigned.
    pub fn policy_class(&self) -> Option<&'a str> {
        self.signals(RequestInputs::POLICY_CLASS)?.policy_class
    }
    /// Whether the scheduler intends to track this request. Does not confirm booking.
    pub fn is_tracked(&self) -> Option<bool> {
        self.signals(RequestInputs::TRACKING)?.tracked
    }
    /// Actor decision intent. Standalone selection has no admission context.
    pub fn is_advisory(&self) -> Option<bool> {
        Some(self.signals(RequestInputs::TRACKING)?.queue?.advisory)
    }
    /// Effective monotonic admission expiry, if this request can expire.
    pub fn deadline(&self) -> Option<std::time::Instant> {
        self.signals(RequestInputs::DEADLINE)?.queue?.deadline
    }
    fn signals(&self, flag: RequestInputs) -> Option<SelectionSignals<'a>> {
        let scope = self.selection?;
        scope
            .required
            .request
            .contains(flag)
            .then(|| scope.source.selection_signals())
    }
    /// Router inputs limited to this callback's own declaration.
    pub fn router(&self) -> RouterInputView<'a> {
        DataLayer::read(
            self.selection.map(|scope| scope.source),
            self.selection
                .map_or(RouterInputs::NONE, |scope| scope.required.router),
            self.pool_snapshot,
        )
    }
}

/// DataLayer reads bound to this decision and the current component's declarations.
pub type RouterInputView<'a> = read::ReadView<'a, dyn CandidateRowSource + 'a>;
pub type SlotTrackerView<'a> =
    dynamo_slot_tracker::host::SlotTrackerView<'a, dyn CandidateRowSource + 'a>;
pub type LoadReader<'a> = read::LoadReader<'a, dyn CandidateRowSource + 'a>;
pub use dynamo_kv_indexer::host::RankOverlap;
pub type IndexerView<'a> = dynamo_kv_indexer::host::IndexerView<'a, dyn CandidateRowSource + 'a>;

impl read::ReadSource for dyn CandidateRowSource + '_ {
    type Queue<'a>
        = QueueView<'a>
    where
        Self: 'a;
    type Load = ObservedLoad;
    type SlotTracker<'a>
        = dynamo_slot_tracker::host::SlotTrackerView<'a, Self>
    where
        Self: 'a;

    fn slot_tracker(&self, include_prompts: bool) -> Option<Self::SlotTracker<'_>> {
        Some(
            self.selection_signals()
                .queue?
                .slots
                .for_selection(self, include_prompts),
        )
    }

    fn eligible(&self, worker: WorkerWithDpRank) -> bool {
        CandidateRowSource::eligible(self, worker)
    }

    fn observed_load(&self, worker: WorkerWithDpRank) -> Option<ObservedLoad> {
        let load = self.load(worker);
        load.is_available().then_some(ObservedLoad(load))
    }

    type Indexer<'a>
        = dynamo_kv_indexer::host::IndexerView<'a, Self>
    where
        Self: 'a;
    fn indexer(&self) -> Option<Self::Indexer<'_>> {
        Some(self.selection_signals().tiers?.for_selection(self))
    }

    fn queue(&self) -> Option<QueueView<'_>> {
        Some(self.selection_signals().queue?.pending)
    }
}

impl dynamo_kv_indexer::host::IndexEligibility for dyn CandidateRowSource + '_ {
    fn allows(&self, worker: WorkerWithDpRank) -> bool {
        CandidateRowSource::eligible(self, worker)
    }
}

impl dynamo_slot_tracker::host::SlotEligibility for dyn CandidateRowSource + '_ {
    fn allows(&self, worker: WorkerWithDpRank) -> bool {
        CandidateRowSource::eligible(self, worker)
    }
}

/// One parked request, borrowing its original request metadata.
#[derive(Clone, Copy, Debug)]
pub struct QueuedRequest<'a> {
    pub info: crate::RequestInfo<'a>,
    pub policy_class: &'a str,
    pub enqueued_at: std::time::Instant,
    pub deadline: Option<std::time::Instant>,
    pub cached_tokens: usize,
    pub scheduling_cost_tokens: usize,
}

/// The partition's admission queue, borrowed for this callback.
pub type QueueView<'a> = &'a dyn crate::host::AdmissionReader;

impl<'a> IntoIterator for QueueView<'a> {
    type Item = QueuedRequest<'a>;
    type IntoIter = crate::host::QueueEntries<'a>;
    fn into_iter(self) -> Self::IntoIter {
        self.iter()
    }
}

pub struct ObservedLoad(crate::WorkerLoadInput);
impl ObservedLoad {
    pub fn active_requests(&self) -> usize {
        self.0.active_requests()
    }
    pub fn active_prefill_tokens(&self) -> usize {
        self.0.active_prefill_tokens()
    }
    pub fn active_decode_blocks(&self) -> usize {
        self.0.active_decode_blocks()
    }
}

/// A serialized decision program. The host validates the returned rank.
/// None rejects all eligible ranks. Never block the queue actor.
pub trait SelectionProgram: Send {
    fn required_inputs(&self) -> SelectionInputs {
        SelectionInputs::default()
    }
    fn select(
        &mut self,
        inputs: SelectionInputView<'_>,
    ) -> Result<Option<WorkerWithDpRank>, WorkerSelectionPolicyError>;
}

/// All views borrow the same selection. A program may retain its own scratch state.
#[derive(Clone, Copy)]
pub struct SelectionInputView<'a> {
    workers: EligibleWorkers<'a>,
}
impl<'a> SelectionInputView<'a> {
    pub(crate) fn new(workers: EligibleWorkers<'a>) -> Self {
        Self { workers }
    }
    pub fn request(self) -> &'a WorkerSelectionRequest<'a> {
        self.workers.request
    }
    pub fn workers(self) -> EligibleWorkers<'a> {
        self.workers
    }
    pub fn router(self) -> RouterInputView<'a> {
        self.request().router()
    }
}

/// A request-local view. Neither traversal nor lookup builds a candidate table.
#[derive(Clone, Copy)]
pub struct EligibleWorkers<'a> {
    source: &'a dyn CandidateRowSource,
    request: &'a WorkerSelectionRequest<'a>,
    inputs: WorkerInputs,
}

impl<'a> EligibleWorkers<'a> {
    pub(crate) fn new(
        source: &'a impl CandidateRowSource,
        request: &'a WorkerSelectionRequest<'a>,
        inputs: WorkerInputs,
    ) -> Self {
        Self {
            source,
            request,
            inputs,
        }
    }

    pub fn eligible(self, worker: WorkerWithDpRank) -> bool {
        self.source.eligible(worker)
    }

    /// Inspect one rank by identity. Absent and ineligible ranks both return None.
    pub fn get(self, worker: WorkerWithDpRank) -> Option<EligibleWorker<'a>> {
        self.eligible(worker).then_some(EligibleWorker {
            worker,
            state: self,
        })
    }

    /// Stream eligible ranks in unspecified order. One iterator allocation per walk.
    pub fn iter(self) -> impl Iterator<Item = EligibleWorker<'a>> {
        self.into_iter()
    }

    /// Visit eligible ranks in unspecified order until the predicate matches.
    /// Return false throughout to scan every rank.
    pub fn find(
        self,
        mut matches: impl FnMut(EligibleWorker<'_>) -> bool,
    ) -> Option<WorkerWithDpRank> {
        self.source.find_rank(&mut |worker| {
            matches(EligibleWorker {
                worker,
                state: self,
            })
        })
    }
}

impl<'a> IntoIterator for EligibleWorkers<'a> {
    type Item = EligibleWorker<'a>;
    type IntoIter = EligibleWorkerIter<'a>;
    fn into_iter(self) -> Self::IntoIter {
        EligibleWorkerIter {
            ids: self.source.rank_ids(),
            state: self,
        }
    }
}

pub struct EligibleWorkerIter<'a> {
    ids: Box<dyn Iterator<Item = WorkerWithDpRank> + 'a>,
    state: EligibleWorkers<'a>,
}
impl<'a> Iterator for EligibleWorkerIter<'a> {
    type Item = EligibleWorker<'a>;
    fn next(&mut self) -> Option<Self::Item> {
        Some(EligibleWorker {
            worker: self.ids.next()?,
            state: self.state,
        })
    }
}

/// One eligible rank during a lookup or walk. Signals are read on demand.
#[derive(Clone, Copy)]
pub struct EligibleWorker<'a> {
    worker: WorkerWithDpRank,
    state: EligibleWorkers<'a>,
}

impl<'a> EligibleWorker<'a> {
    pub(super) fn metric_snapshot(self) -> Option<&'a PoolSnapshot> {
        if !self.state.inputs.contains(WorkerInputs::WORKER_METRICS) {
            return None;
        }
        self.state.request.pool_snapshot
    }

    /// Registered worker identity and DP rank.
    pub fn worker(self) -> WorkerWithDpRank {
        self.worker
    }

    /// Capacity advertised at registration. Missing limits stay absent.
    pub fn info(self) -> WorkerInfo {
        WorkerInfo::new(self.worker(), self.state.source.capacity(self.worker))
    }

    /// Projected request count at admission, including prior bookings. Uses
    /// the scheduler's fallback for unseen ranks. None unless ACTIVE_REQUESTS was declared.
    pub fn active_requests(self) -> Option<usize> {
        self.state
            .inputs
            .contains(WorkerInputs::ACTIVE_REQUESTS)
            .then(|| self.state.source.load(self.worker()).active_requests())
    }

    /// Live frontend-local decode budget. None unless DECODE_PROGRESS was
    /// declared and the frontend can account for every active request on this rank.
    pub fn decode_progress(self) -> Option<DecodeProgress> {
        if !self.state.inputs.contains(WorkerInputs::DECODE_PROGRESS) {
            return None;
        }
        (self.state.request.decode_progress?)(self.worker())
    }

    /// Projected load, including the host's fallback for unseen ranks.
    pub fn load(self) -> Option<crate::WorkerLoadInput> {
        self.state
            .inputs
            .contains(WorkerInputs::LOAD)
            .then(|| self.state.source.load(self.worker))
    }

    /// Compute only this rank's overlap columns.
    pub fn cache(self) -> Option<WorkerCacheInput<'a, WorkerCacheData>> {
        self.state.inputs.contains(WorkerInputs::CACHE).then(|| {
            WorkerCacheInput::new(
                self.state.source.cache(self.worker),
                &self.state.request.cache_snapshot(),
            )
        })
    }

    /// The first lookup may build a transfer summary across ranks.
    pub fn kv_copy(self) -> Option<WorkerCopyInput> {
        if !self.state.inputs.contains(WorkerInputs::KV_COPY) {
            return None;
        }
        self.state.source.kv_copy(self.worker)
    }

    pub fn preferred_taint_multiplier(self) -> Option<f64> {
        if !self.state.inputs.contains(WorkerInputs::PREFERRED_TAINT) {
            return None;
        }
        self.state.source.preferred_taint_multiplier(self.worker)
    }

    pub fn resident_blocks(self) -> Option<u64> {
        self.counts()?.resident_blocks(self.worker)
    }

    pub fn cache_owner_blocks(self) -> Option<u64> {
        self.counts()?.cache_owner_blocks(self.worker)
    }

    fn counts(self) -> Option<&'a dyn crate::ResidentBlockSource> {
        self.state
            .inputs
            .contains(WorkerInputs::RESIDENT_BLOCKS)
            .then_some(self.state.request.resident_blocks)?
    }
}
