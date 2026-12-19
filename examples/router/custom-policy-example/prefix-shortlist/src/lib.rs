// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! One synchronous selection program. Bound live prompt-trie reads to two finalists.

use std::cmp::Reverse;
use std::collections::HashMap;
use std::sync::Arc;
use std::time::{SystemTime, UNIX_EPOCH};

use dynamo_kv_router::plugins::experimental::selection::{
    RequestInputs, RouterInputs, SelectionInputView, SelectionInputs, SelectionProgram,
};
use dynamo_kv_router::plugins::worker_selection::*;

#[derive(Default)]
pub struct PrefixShortlist {
    pinned: HashMap<WorkerWithDpRank, usize>,
}

impl SelectionProgram for PrefixShortlist {
    fn required_inputs(&self) -> SelectionInputs {
        SelectionInputs::default()
            .request(RequestInputs::SEQUENCE_HASHES)
            .router(RouterInputs::QUEUE | RouterInputs::LOAD_READER | RouterInputs::OVERLAP_SCORES)
            .router(RouterInputs::SLOT_TRACKER | RouterInputs::POOL_STATE)
    }

    fn select(
        &mut self,
        inputs: SelectionInputView<'_>,
    ) -> Result<Option<WorkerWithDpRank>, WorkerSelectionPolicyError> {
        let router = inputs.router();
        self.pinned.clear();
        if let Some(queue) = router.queue() {
            for request in queue {
                if let Some(rank) = request.info.pinned_worker() {
                    *self.pinned.entry(rank).or_default() += 1;
                }
            }
        }

        // Keep two ranks in order without collecting or sorting the worker pool.
        let loads = router.load_reader();
        let index = router.indexer();
        let mut finalists = [None, None];
        for worker in inputs.workers() {
            let rank = worker.worker();
            let active = loads
                .as_ref()
                .and_then(|l| l.get(rank))
                .map_or(usize::MAX, |load| load.active_requests());
            let pending = self.pinned.get(&rank).copied().unwrap_or(0);
            let pressure = active.saturating_add(pending);
            // A busier rank cannot enter the shortlist, even with a perfect hit.
            if let Some((limit, _, _)) = finalists[1]
                && pressure > limit
            {
                continue;
            }
            let cached = index
                .as_ref()
                .and_then(|i| i.get(rank))
                .map_or(0, |hits| hits.device());
            let mut candidate = (pressure, Reverse(cached), rank);
            for place in &mut finalists {
                match place {
                    None => {
                        *place = Some(candidate);
                        break;
                    }
                    Some(current) if candidate < *current => {
                        std::mem::swap(current, &mut candidate)
                    }
                    _ => {}
                }
            }
        }

        // Only a tie in request count can be broken by prefix sharing or wait time.
        let [Some((first, _, rank)), Some((second, _, _))] = finalists else {
            return Ok(finalists[0].map(|(_, _, rank)| rank));
        };
        if first != second {
            return Ok(Some(rank));
        }

        // A cached block saves prefill work. An active block also saves slot capacity.
        let slots = router.slot_tracker();
        let hashes = inputs.request().sequence_hashes();
        let pool = router.pool_state();
        let now_ms = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .unwrap_or_default()
            .as_millis() as u64;
        let best = finalists
            .into_iter()
            .flatten()
            .map(|(_, Reverse(cached), rank)| {
                let shared = slots
                    .as_ref()
                    .zip(hashes)
                    .and_then(|(s, hashes)| {
                        s.additional_active_blocks(rank, hashes)
                            .map(|n| hashes.len().saturating_sub(n))
                    })
                    .unwrap_or(0);
                let wait = pool
                    .and_then(|p| p.metric_value_by_name(rank, "est_wait_ms"))
                    .filter(|m| m.is_fresh(now_ms, 1_000) && m.value.is_finite() && m.value >= 0.0)
                    .map_or(f64::INFINITY, |m| m.value);
                (Reverse(cached.saturating_add(shared)), wait, rank)
            })
            .min_by(|a, b| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal));
        Ok(best.map(|(_, _, rank)| rank))
    }
}

#[derive(serde::Deserialize)]
#[serde(deny_unknown_fields)]
struct Parameters {}

fn provider(
    parameters: &WorkerSelectionPolicyParameters,
) -> Result<WorkerSelectionPolicyFactory, WorkerSelectionPolicyProviderError> {
    let _: Parameters = parameters.deserialize()?;
    Ok(Arc::new(|context| {
        WorkerSelectionPolicy::from_program(
            context.worker_type().as_str(),
            PrefixShortlist::default(),
        )
        .expect("prefix-shortlist only declares scheduler inputs")
    }))
}

pub fn register(
    registry: &mut RouterPluginRegistry,
) -> Result<(), WorkerSelectionPolicyRegistryError> {
    registry.register_worker_selection("prefix-shortlist", Arc::new(provider))
}

#[cfg(test)]
mod tests;
