// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

use super::*;
use dynamo_admission::{PolicyProfile, RouterQueuePolicy};
use dynamo_kv_router::plugins::testing::{CaseWorker, SelectionCase};
use dynamo_router_data_layer::DataLayer;
use dynamo_scheduler::test_utils::SimpleWorkerConfig;
use dynamo_scheduler::{ScheduleMode, SchedulerQueue, SchedulingRequest};
use dynamo_slot_tracker::{
    ActiveSequencesMultiWorker, NoopSequencePublisher, PrefillLoadHint, SequenceRequest,
};
use tokio::sync::{oneshot, watch};
use tokio::time::Instant;

fn policy() -> WorkerSelectionPolicy {
    use dynamo_kv_router::config::KvRouterConfig;
    use dynamo_kv_router::plugins::host::RouterPluginRegistryHostExt;
    let mut registry = RouterPluginRegistry::default()
        .with_default_factory(dynamo_scheduler::test_utils::reference_policy_factory());
    register(&mut registry).unwrap();
    let config = KvRouterConfig {
        router_policy_config: Some(concat!(env!("CARGO_MANIFEST_DIR"), "/policy.yaml").into()),
        ..Default::default()
    };
    let plugins = registry.resolve_plugins(&config).unwrap();
    plugins.worker_selection().unwrap()(WorkerSelectionPolicyContext::new(
        &SelectionConfig::from(&config),
        WorkerType::Aggregated,
        RoutingPartitionRef::new("model", "default"),
    ))
}

#[test]
fn standalone_host_without_live_sources_respects_eligibility() {
    let policy = policy();
    let case = SelectionCase::new(64, 16)
        .worker(1, CaseWorker::new().device_overlap_blocks(4))
        .worker(2, CaseWorker::new().device_overlap_blocks(1))
        .worker(3, CaseWorker::new().device_overlap_blocks(3))
        .worker(
            4,
            CaseWorker::new()
                .device_overlap_blocks(4)
                .without_load_observation(),
        )
        .allowed_worker_ids([2, 3, 4]);
    assert_eq!(
        case.select(&policy).unwrap(),
        WorkerWithDpRank::from_worker_id(3)
    );
    let pinned = WorkerWithDpRank::from_worker_id(2);
    assert_eq!(case.pinned_worker(pinned).select(&policy).unwrap(), pinned);
}

fn request() -> SchedulingRequest {
    SchedulingRequest {
        mode: ScheduleMode::QueryOnly { request_id: None },
        token_seq: Some(vec![10, 20]),
        isl_tokens: 32,
        overlap: Default::default(),
        kv_transfer_candidates: None,
        retain_kv_transfer_chain: false,
        worker_loads: Default::default(),
        track_prefill_tokens: true,
        router_config_override: None,
        caller_hints: Default::default(),
        policy_class: None,
        session_context: None,
        affinity_target: None,
        pinned_worker: None,
        allowed_worker_ids: None,
        routing_constraints: Default::default(),
        shared_cache_hits: None,
        resp_tx: None,
    }
}

#[tokio::test]
async fn each_source_changes_a_real_scheduler_decision() {
    let a = WorkerWithDpRank::from_worker_id(1);
    let b = WorkerWithDpRank::from_worker_id(2);
    let slots = Arc::new(ActiveSequencesMultiWorker::new(
        NoopSequencePublisher,
        16,
        HashMap::from([(1, (0, 1)), (2, (0, 1))]),
        false,
        0,
        "aggregated",
    ));
    let config = SimpleWorkerConfig {
        max_num_batched_tokens: Some(32),
        ..Default::default()
    };
    let (_tx, rx) = watch::channel(HashMap::from([(1, config.clone()), (2, config)]));
    let queue: SchedulerQueue<_, _, _> = SchedulerQueue::new(
        slots.clone(),
        rx,
        PolicyProfile::synthetic(Some(0.5), RouterQueuePolicy::Fcfs),
        16,
        policy(),
        None,
        None,
        None,
        None,
        None,
    );
    let (writer, handle) = DataLayer::channel();
    writer.set_workers(vec![
        (a, WorkerCapacity::default()),
        (b, WorkerCapacity::default()),
    ]);
    writer.flush();
    assert!(queue.set_pool_state(handle));
    let pick = |req| async {
        queue
            .select_without_admission(req)
            .await
            .unwrap()
            .response
            .best_worker
    };
    assert_eq!(pick(request()).await, a);
    let now = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .unwrap()
        .as_millis() as u64;
    // An expired wait estimate must not beat the deterministic rank tie-break.
    writer.set_custom_metric_by_name(b, "est_wait_ms", 1.0, now - 2_000, true);
    assert_eq!(pick(request()).await, a);
    writer.set_custom_metric_by_name(a, "est_wait_ms", 8.0, now, false);
    writer.set_custom_metric_by_name(b, "est_wait_ms", 1.0, now, true);
    assert_eq!(pick(request()).await, b);

    let cached = || {
        let mut req = request();
        req.overlap.tier_overlap_blocks.device.insert(a, 2);
        req
    };
    assert_eq!(pick(cached()).await, a);
    let book = |worker: WorkerWithDpRank, hashes: Vec<u64>| {
        slots
            .add_request(
                SequenceRequest {
                    request_id: format!("live-{}", worker.worker_id),
                    token_sequence: Some(hashes),
                    track_prefill_tokens: true,
                    expected_output_tokens: None,
                    prefill_load_hint: Some(PrefillLoadHint {
                        initial_effective_prefill_tokens: 32,
                        expected_prefill_duration: None,
                    }),
                    worker,
                },
                Instant::now(),
            )
            .unwrap();
    };
    // Projected load outweighs the cache hit. Equalize load, then vary only prompt hashes.
    book(a, vec![10, 20]);
    assert_eq!(pick(cached()).await, b);
    book(b, vec![30, 40]);
    let mut other = request();
    other.token_seq = Some(vec![30, 40]);
    assert_eq!(pick(other).await, b);
    assert_eq!(pick(request()).await, a);

    // The pinned request waits behind the prefill limit. A probe neither drains nor books.
    let (tx, _waiting) = oneshot::channel();
    let mut parked = request();
    parked.mode = ScheduleMode::Tracked {
        request_id: "parked".into(),
    };
    parked.pinned_worker = Some(a);
    parked.resp_tx = Some(tx);
    queue.enqueue(parked).await;
    queue.admission_barrier().await.unwrap();
    assert_eq!(queue.pending_count(), 1);
    assert_eq!(pick(request()).await, b);
    assert_eq!(queue.pending_count(), 1);
}
