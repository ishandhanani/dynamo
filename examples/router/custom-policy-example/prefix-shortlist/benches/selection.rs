// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Standalone selection with precomputed loads and overlap. Excludes queue and slot reads.
use criterion::{Criterion, black_box, criterion_group, criterion_main};
use dynamo_custom_policy_example_prefix_shortlist::PrefixShortlist;
use dynamo_kv_router::plugins::testing::{CaseWorker, SelectionCase};
use dynamo_kv_router::plugins::worker_selection::{WorkerSelectionPolicy, WorkerWithDpRank};
use std::time::Duration;

fn shortlist(c: &mut Criterion) {
    let mut group = c.benchmark_group("prefix_shortlist/10000_ranks");
    group.warm_up_time(Duration::from_secs(1));
    group.measurement_time(Duration::from_secs(3));
    group.sample_size(40);
    for (name, load_range) in [("tied", 1), ("mixed", 16)] {
        let mut case = SelectionCase::new(1024, 16);
        for id in 0..10_000 {
            let load = id % load_range;
            let hits = 64_usize.saturating_sub(id);
            case.set_worker(
                id as u64,
                CaseWorker::new()
                    .active_requests(load)
                    .device_overlap_blocks(hits),
            );
        }
        let policy =
            WorkerSelectionPolicy::from_program("aggregated", PrefixShortlist::default()).unwrap();
        assert_eq!(
            case.select(&policy).unwrap(),
            WorkerWithDpRank::from_worker_id(0)
        );
        group.bench_function(name, |b| {
            b.iter(|| black_box(case.select(&policy).unwrap()))
        });
    }
    group.finish();
}

criterion_group!(benches, shortlist);
criterion_main!(benches);
