// SPDX-FileCopyrightText: Copyright (c) 2024-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Device scores and per-tier prefix matches retained for a routing decision.

use rustc_hash::FxHashMap;
use serde::{Deserialize, Serialize};

use crate::TieredMatchDetails;
use dynamo_kv_events::residency::StorageTier;
use dynamo_router_protocol::worker::WorkerWithDpRank;

/// Scores representing the overlap of workers (with their dp_rank).
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct OverlapScores {
    /// Map of worker (with dp_rank) to score.
    pub scores: FxHashMap<WorkerWithDpRank, u32>,
    /// List of frequencies that the blocks have been accessed. Entries with value 0 are omitted.
    pub frequencies: Vec<usize>,
}

impl Default for OverlapScores {
    fn default() -> Self {
        Self::new()
    }
}

impl OverlapScores {
    /// Create a new `OverlapScores`.
    ///
    /// ### Returns
    ///
    /// A new `OverlapScores`.
    pub fn new() -> Self {
        Self {
            scores: FxHashMap::default(),
            frequencies: Vec::new(),
        }
    }

    /// Update the scores with a set of workers.
    ///
    /// ### Arguments
    ///
    /// * `workers` - An iterator over `WorkerWithDpRank` references.
    pub fn update_scores<'a, I>(&mut self, workers: I)
    where
        I: IntoIterator<Item = &'a WorkerWithDpRank>,
    {
        for worker in workers {
            let score = self.scores.entry(*worker).or_insert(0);
            *score += 1;
        }
    }
}

/// Unweighted block counts for one prompt. Disk includes external storage.
#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct TierOverlapBlocks {
    #[serde(default)]
    pub device: FxHashMap<WorkerWithDpRank, usize>,
    #[serde(default)]
    pub host_pinned: FxHashMap<WorkerWithDpRank, usize>,
    #[serde(default)]
    pub disk: FxHashMap<WorkerWithDpRank, usize>,
}

pub fn tier_overlap_blocks_from_tiered_matches(
    tiered_matches: &TieredMatchDetails,
) -> TierOverlapBlocks {
    let mut tier_overlap_blocks = TierOverlapBlocks::default();
    tier_overlap_blocks.device.extend(
        tiered_matches
            .device
            .overlap_scores
            .scores
            .iter()
            .map(|(worker, hits)| (*worker, *hits as usize)),
    );

    if let Some(host_matches) = tiered_matches.lower_tier.get(&StorageTier::HostPinned) {
        tier_overlap_blocks.host_pinned.extend(
            host_matches
                .hits
                .iter()
                .map(|(worker, hits)| (*worker, *hits)),
        );
    }

    for tier in [StorageTier::Disk, StorageTier::External] {
        if let Some(matches) = tiered_matches.lower_tier.get(&tier) {
            for (worker, hits) in &matches.hits {
                *tier_overlap_blocks.disk.entry(*worker).or_default() += *hits;
            }
        }
    }

    tier_overlap_blocks
}

/// The host checks eligibility against the same rank set used for selection.
pub trait IndexEligibility {
    fn allows(&self, worker: WorkerWithDpRank) -> bool;
}

/// The current prompt's completed lookup. No index traversal or refresh occurs here.
pub struct IndexerView<'a, S: ?Sized> {
    tiers: &'a TierOverlapBlocks,
    scope: &'a S,
}

impl TierOverlapBlocks {
    pub fn for_selection<'a, S: IndexEligibility + ?Sized>(
        &'a self,
        scope: &'a S,
    ) -> IndexerView<'a, S> {
        IndexerView { tiers: self, scope }
    }
}

/// Unweighted matched blocks for one eligible rank. Counts are per tier, not cumulative.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct RankOverlap {
    device: usize,
    host_pinned: usize,
    disk: usize,
}

impl RankOverlap {
    pub fn device(self) -> usize {
        self.device
    }
    pub fn host_pinned(self) -> usize {
        self.host_pinned
    }
    /// Includes external storage.
    pub fn disk(self) -> usize {
        self.disk
    }
}

impl<S: IndexEligibility + ?Sized> IndexerView<'_, S> {
    /// Probe the three maps directly. Missing tiers contribute zero. Returns None for
    /// an excluded rank or one without a positive match on any tier.
    pub fn get(&self, worker: WorkerWithDpRank) -> Option<RankOverlap> {
        if !self.scope.allows(worker) {
            return None;
        }
        let blocks =
            |tier: &FxHashMap<WorkerWithDpRank, usize>| tier.get(&worker).copied().unwrap_or(0);
        let hits = RankOverlap {
            device: blocks(&self.tiers.device),
            host_pinned: blocks(&self.tiers.host_pinned),
            disk: blocks(&self.tiers.disk),
        };
        (hits.device > 0 || hits.host_pinned > 0 || hits.disk > 0).then_some(hits)
    }

    fn matches<'a>(
        &'a self,
        tier: &'a FxHashMap<WorkerWithDpRank, usize>,
    ) -> impl Iterator<Item = (WorkerWithDpRank, usize)> + 'a {
        tier.iter().filter_map(|(&id, &blocks)| {
            (blocks > 0 && self.scope.allows(id)).then_some((id, blocks))
        })
    }

    /// Positive device matches on eligible ranks, in blocks and unspecified order.
    pub fn device(&self) -> impl Iterator<Item = (WorkerWithDpRank, usize)> + '_ {
        self.matches(&self.tiers.device)
    }

    /// Positive pinned host matches on eligible ranks, in blocks and unspecified order.
    pub fn host_pinned(&self) -> impl Iterator<Item = (WorkerWithDpRank, usize)> + '_ {
        self.matches(&self.tiers.host_pinned)
    }

    /// Positive disk and external matches on eligible ranks, in blocks and unspecified order.
    pub fn disk(&self) -> impl Iterator<Item = (WorkerWithDpRank, usize)> + '_ {
        self.matches(&self.tiers.disk)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn point_reads_and_sparse_scans_agree_on_partial_and_zero_matches() {
        struct Allowed;
        impl IndexEligibility for Allowed {
            fn allows(&self, rank: WorkerWithDpRank) -> bool {
                rank.dp_rank == 0
            }
        }
        let host_only = WorkerWithDpRank::new(1, 0);
        let excluded = WorkerWithDpRank::new(1, 1);
        let zero = WorkerWithDpRank::new(2, 0);
        let mut tiers = TierOverlapBlocks::default();
        tiers.host_pinned.insert(host_only, 3);
        tiers.device.insert(excluded, 10);
        tiers.disk.insert(zero, 0);
        let view = tiers.for_selection(&Allowed);
        let hits = view.get(host_only).unwrap();
        assert_eq!((hits.device(), hits.host_pinned(), hits.disk()), (0, 3, 0));
        assert!(view.get(excluded).is_none());
        assert!(view.get(zero).is_none());
        assert_eq!(view.host_pinned().collect::<Vec<_>>(), [(host_only, 3)]);
        assert_eq!(view.device().count(), 0);
        assert_eq!(view.disk().count(), 0);
    }
}
