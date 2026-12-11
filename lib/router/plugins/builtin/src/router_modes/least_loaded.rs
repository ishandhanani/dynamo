// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! `least-loaded`: the worker with the fewest active requests.

use super::{Samples, ThreadRandom, active_requests, no_candidates};
use dynamo_kv_router::plugins::worker_selection::*;

/// The worker with the fewest active requests, ties broken at random.
pub const LEAST_LOADED: &str = "least-loaded";

pub(super) struct LeastLoadedPicker;

impl WorkerPicker for LeastLoadedPicker {
    fn required_worker_inputs(&self) -> WorkerInputs {
        WorkerInputs::ACTIVE_REQUESTS
    }

    fn pick(
        &self,
        _request: &WorkerSelectionRequest<'_>,
        input: WorkerInputView<'_>,
    ) -> Result<usize, WorkerSelectionPolicyError> {
        least_loaded(input.len(), active_requests(input), &mut ThreadRandom)
            .ok_or_else(no_candidates)
    }
}

/// The lowest load, with ties broken uniformly by reservoir sampling. Reads every load once.
#[inline]
pub(super) fn least_loaded(
    len: usize,
    load: impl Fn(usize) -> u64,
    samples: &mut impl Samples,
) -> Option<usize> {
    least_loaded_by(len, load, samples)
}

/// The lowest comparable key, with ties broken uniformly by reservoir sampling. Reads every key once.
#[inline]
pub(crate) fn least_loaded_by<K: Ord>(
    len: usize,
    load: impl Fn(usize) -> K,
    samples: &mut impl Samples,
) -> Option<usize> {
    let mut best: Option<(usize, K)> = None;
    let mut ties = 0usize;
    for index in 0..len {
        let candidate_load = load(index);
        match &mut best {
            None => {
                best = Some((index, candidate_load));
                ties = 1;
            }
            Some((best_index, best_load)) => match candidate_load.cmp(best_load) {
                std::cmp::Ordering::Less => {
                    *best_index = index;
                    *best_load = candidate_load;
                    ties = 1;
                }
                std::cmp::Ordering::Equal => {
                    ties += 1;
                    if samples.index(ties) == 0 {
                        *best_index = index;
                    }
                }
                std::cmp::Ordering::Greater => {}
            },
        }
    }
    best.map(|(index, _)| index)
}
