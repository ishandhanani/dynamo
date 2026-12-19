// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! A worker-selection policy and a request classifier written against
//! `dynamo_kv_router::plugins::{worker_selection, request_classifier}` alone, with the
//! experimental dispatch gate imported by name: no other path from this crate, no other router
//! crate. This file is the surface
//! new plugins target. The tests below play the routing host, so they also name
//! `plugins::host` and the router configuration.

use std::sync::Arc;

use dynamo_kv_router::config::KvRouterConfig;
use dynamo_kv_router::plugins::experimental::dispatch_gate::{
    DispatchDecision, DispatchGate, DispatchHead, LaneKey,
};
use dynamo_kv_router::plugins::host::{
    HostedSelectionRequest, HostedWorkerPicker, RouterPluginRegistryHostExt, RouterPlugins,
    SelectionFailure, WorkerSelectionPolicyHostExt,
};
use dynamo_kv_router::plugins::request_classifier::*;
use dynamo_kv_router::plugins::worker_selection::*;

struct ContractPolicy;

impl WorkerFilter for ContractPolicy {
    fn required_worker_inputs(&self) -> WorkerInputs {
        WorkerInputs::CACHE
    }

    fn keep(
        &self,
        request: &WorkerSelectionRequest<'_>,
        candidate: WorkerCandidate<'_>,
    ) -> Result<bool, WorkerSelectionPolicyError> {
        let _: Option<&SessionContext> = request.info().session_context();
        let _: Option<u32> = request.info().expected_output_tokens();
        let _: WorkerWithDpRank = candidate.worker();
        let _: Option<u64> = candidate.info().max_num_seqs();
        let cache = candidate.cache().expect("requested cache inputs");
        Ok(cache.device_overlap_blocks() + cache.host_overlap_blocks() >= 0.0)
    }
}

impl WorkerScorer for ContractPolicy {
    fn required_worker_inputs(&self) -> WorkerInputs {
        WorkerInputs::LOAD
    }

    fn score(
        &self,
        request: &WorkerSelectionRequest<'_>,
        candidates: WorkerCandidates<'_>,
        costs: &mut [f64],
    ) -> Result<(), WorkerSelectionPolicyError> {
        for (candidate, cost) in candidates.iter().zip(costs) {
            let _: u64 = request.request_blocks();
            let _: u32 = request.block_size();
            let load = candidate.load().expect("requested load inputs");
            *cost = load.active_requests() as f64 + load.decode_cost_blocks();
        }
        Ok(())
    }
}

impl WorkerPicker for ContractPolicy {
    fn pick(
        &self,
        _request: &WorkerSelectionRequest<'_>,
        input: WorkerInputView<'_>,
    ) -> Result<usize, WorkerSelectionPolicyError> {
        input
            .candidates()
            .iter()
            .enumerate()
            .min_by(|(_, a), (_, b)| a.cost().total_cmp(&b.cost()))
            .map(|(row, _)| row)
            .ok_or_else(|| WorkerSelectionPolicyError::failed("empty candidate table"))
    }
}

struct ContractClassifier;

impl RequestClassifier for ContractClassifier {
    fn classify(
        &mut self,
        request: ClassifyRequest,
        _workers: WorkerCandidates<'_>,
    ) -> Result<ClassifyRequest, Box<RequestClassifierError>> {
        let info: RequestInfo<'_> = request.info();
        let _: Option<&str> = info.request_id();
        let _: usize = info.isl_tokens();
        let _: Option<u32> = info.expected_output_tokens();
        let _: f64 = info.priority_jump();
        let _: u32 = info.strict_priority();
        let _: Option<&[u64]> = request.sequence_hashes();
        let _: &RequestProgress = request.progress();
        let _: Option<tokio::time::Instant> = request.due_at();
        Ok(request)
    }

    fn required_request_inputs(&self) -> RequestInputs {
        RequestInputs::OUTPUT_HASHES
    }

    fn dispatch_gate(&self) -> Option<Arc<dyn DispatchGate>> {
        struct Open;
        impl DispatchGate for Open {
            fn prepare(
                &self,
                can_dispatch: &mut dyn FnMut(LaneKey, &str, Option<WorkerWithDpRank>) -> bool,
            ) {
                for (lane, request) in [("tenant-a", "r1"), ("tenant-b", "r2")] {
                    if can_dispatch(LaneKey::new(lane), request, None) {
                        break;
                    }
                }
            }

            fn check(&self, head: &DispatchHead<'_>) -> DispatchDecision {
                let info: RequestInfo<'_> = head.info();
                let _: Option<&str> = info.request_id();
                let _: Option<u32> = info.expected_output_tokens();
                let _: f64 = info.priority_jump();
                let _: u32 = info.strict_priority();
                DispatchDecision::Go {
                    target: None,
                    backend_priority: Some(10),
                }
            }
        }
        Some(Arc::new(Open))
    }
}

fn _assert_request_inputs_reexported(progress: &RequestProgress) {
    let inputs: RequestInputs = RequestInputs::NONE | RequestInputs::OUTPUT_HASHES;
    assert!(inputs.contains(RequestInputs::OUTPUT_HASHES));
    let _: Option<&[u64]> = progress.prompt_sequence_hashes();
    let _: Vec<u64> = progress.output_sequence_hashes();
}

fn contract_provider(
    _parameters: &WorkerSelectionPolicyParameters,
) -> Result<WorkerSelectionPolicyFactory, WorkerSelectionPolicyProviderError> {
    Ok(Arc::new(|context| {
        WorkerSelectionPolicy::new_with_filters(
            context.worker_type().as_str(),
            vec![Box::new(ContractPolicy)],
            vec![Box::new(ContractPolicy)],
            Box::new(ContractPolicy),
        )
    }))
}

#[test]
fn plugins_resolve_through_the_registry() {
    let _: Box<dyn WorkerFilter> = Box::new(ContractPolicy);
    let _: Box<dyn WorkerScorer> = Box::new(ContractPolicy);
    let _: Box<dyn WorkerPicker> = Box::new(ContractPolicy);
    let _: Box<dyn WorkerPicker> =
        Box::new(SoftmaxPicker::new(0.0).with_request_temperature_override(false));
    let _: Box<dyn WorkerPicker> = Box::new(SoftmaxPicker::with_seed(0.5, 42));
    let _: Option<usize> = SoftmaxPicker::pick_index(&[], 0.0);
    let _: Box<dyn RequestClassifier> = Box::new(ContractClassifier);

    let mut registry = RouterPluginRegistry::default();
    registry
        .register_worker_selection("contract", Arc::new(contract_provider))
        .unwrap();
    let registry: RouterPluginRegistry = registry;
    let policy = tempfile::NamedTempFile::new().unwrap();
    std::fs::write(policy.path(), "worker_selection:\n  aggregated: contract\n  prefill: contract\n  decode: contract\n  encode: contract\n").unwrap();
    let config = KvRouterConfig {
        router_policy_config: Some(policy.path().display().to_string()),
        ..Default::default()
    };
    let plugins: RouterPlugins = registry.resolve_plugins(&config).unwrap();
    let factory = plugins.worker_selection().unwrap();
    let _policy: WorkerSelectionPolicy = factory(WorkerSelectionPolicyContext::new(
        &SelectionConfig::from(&config),
        WorkerType::Aggregated,
        RoutingPartitionRef::new("model", "default"),
    ));
    let _: RoutingPartitionId = RoutingPartitionId::new("model", "default");
    let _: Result<RouterPlugins, RouterPluginRegistryError> = Ok(RouterPlugins::default());
}

/// Reads the host's in-flight counts lazily, the way a least-loaded picker does.
struct ActiveRequestsPicker;

impl WorkerPicker for ActiveRequestsPicker {
    fn required_worker_inputs(&self) -> WorkerInputs {
        WorkerInputs::ACTIVE_REQUESTS
    }

    fn pick(
        &self,
        _request: &WorkerSelectionRequest<'_>,
        input: WorkerInputView<'_>,
    ) -> Result<usize, WorkerSelectionPolicyError> {
        (0..input.len())
            .min_by_key(|&row| input.active_requests(row).unwrap_or(u64::MAX))
            .ok_or_else(|| WorkerSelectionPolicyError::failed("empty candidate table"))
    }
}

#[test]
fn active_requests_pickers_select_through_the_hosted_api() {
    let Ok(picker) =
        WorkerSelectionPolicy::new("decode", Vec::new(), Box::new(ActiveRequestsPicker))
            .into_hosted_picker()
    else {
        panic!("a picker-only ACTIVE_REQUESTS policy runs hosted");
    };
    let picker: HostedWorkerPicker = picker;
    assert_eq!(picker.inputs(), WorkerInputs::ACTIVE_REQUESTS);
    let counts = |worker_id: u64| if worker_id == 4 { 0 } else { 3 };
    let selected = picker
        .select(&[2, 4, 6], Some(&counts), &HostedSelectionRequest::new(32))
        .unwrap();
    assert_eq!(selected, 4);
    let _: Result<WorkerId, SelectionFailure> =
        picker.select(&[], None, &HostedSelectionRequest::new(0));
}

/// Picks the first CPU row, reading each row's device with no input group.
struct CpuFirstPicker;

impl WorkerPicker for CpuFirstPicker {
    fn pick(
        &self,
        _request: &WorkerSelectionRequest<'_>,
        input: WorkerInputView<'_>,
    ) -> Result<usize, WorkerSelectionPolicyError> {
        (0..input.len())
            .find(|&row| input.device(row) == Some(WorkerDevice::Cpu))
            .ok_or_else(|| WorkerSelectionPolicyError::failed("no CPU row"))
    }
}

#[test]
fn pickers_read_the_hosts_worker_devices() {
    let Ok(picker) = WorkerSelectionPolicy::new("encode", Vec::new(), Box::new(CpuFirstPicker))
        .into_hosted_picker()
    else {
        panic!("a picker-only policy runs hosted");
    };
    let lookups = std::cell::Cell::new(0);
    let devices = |worker_id: u64| {
        lookups.set(lookups.get() + 1);
        match worker_id {
            4 => Some(WorkerDevice::Cpu),
            6 => Some(WorkerDevice::Accelerator),
            _ => None,
        }
    };
    let selected = picker
        .select_with_devices(
            &[2, 6, 4, 8],
            None,
            &devices,
            &HostedSelectionRequest::new(0),
        )
        .unwrap();
    assert_eq!(selected, 4);
    assert_eq!(
        lookups.get(),
        3,
        "the host looks up only the rows the picker reads"
    );
}
mod unified_inputs {
    use super::*;
    use dynamo_kv_router::plugins::experimental::selection::{
        RequestInputs, RouterInputs, SelectionInputView, SelectionInputs, SelectionProgram,
        SlotTrackerView,
    };
    use dynamo_kv_router::plugins::testing::{CaseWorker, SelectionCase, SelectionCaseError};

    struct Sparse(WorkerWithDpRank);

    impl SelectionProgram for Sparse {
        fn required_inputs(&self) -> SelectionInputs {
            SelectionInputs::default()
                .request(RequestInputs::TRACKING)
                .worker(WorkerInputs::ACTIVE_REQUESTS)
                .router(RouterInputs::OVERLAP_SCORES | RouterInputs::LOAD_READER)
                .router(RouterInputs::QUEUE | RouterInputs::INFLIGHT_REQUESTS)
                .router(RouterInputs::POOL_STATE | RouterInputs::SLOT_TRACKER)
        }

        fn select(
            &mut self,
            inputs: SelectionInputView<'_>,
        ) -> Result<Option<WorkerWithDpRank>, WorkerSelectionPolicyError> {
            let first = WorkerWithDpRank::from_worker_id(1);
            let other = WorkerWithDpRank::from_worker_id(2);
            let workers = inputs.workers();
            let router = inputs.router();
            assert_eq!(inputs.request().is_tracked(), Some(false));
            assert!(router.pool_state().is_none());
            assert!(router.queue().is_none()); // SelectionCase has no queue.
            let slots: Option<SlotTrackerView<'_>> = router.slot_tracker();
            assert!(slots.is_none());
            assert!(workers.eligible(first));
            assert!(!workers.eligible(other));
            assert!(!workers.eligible(WorkerWithDpRank::new(1, 1)));
            let rank = workers.get(first).unwrap();
            assert!(rank.cache().is_none());
            assert_eq!(rank.active_requests(), Some(0));
            assert!(workers.get(other).is_none());
            assert!(
                workers
                    .into_iter()
                    .all(|rank| workers.eligible(rank.worker()))
            );
            let load = router.load_reader().unwrap();
            assert_eq!(load.get(first).unwrap().active_requests(), 0);
            assert!(load.get(other).is_none());
            assert!(load.get(WorkerWithDpRank::from_worker_id(3)).is_none());
            let overlaps = router.indexer().unwrap();
            let hits = overlaps.get(first).unwrap();
            assert_eq!((hits.device(), hits.host_pinned(), hits.disk()), (4, 2, 1));
            assert!(overlaps.get(other).is_none());
            assert!(overlaps.get(WorkerWithDpRank::from_worker_id(3)).is_none());
            assert_eq!(overlaps.device().collect::<Vec<_>>(), [(first, 4)]);
            assert_eq!(overlaps.host_pinned().collect::<Vec<_>>(), [(first, 2)]);
            assert_eq!(overlaps.disk().collect::<Vec<_>>(), [(first, 1)]);
            Ok(Some(self.0))
        }
    }

    #[test]
    fn sparse_reads_and_returned_choices_respect_eligibility() {
        let first = WorkerWithDpRank::from_worker_id(1);
        let case = || {
            SelectionCase::new(160, 16)
                .worker(
                    1,
                    CaseWorker::new()
                        .active_requests(0)
                        .device_overlap_blocks(4)
                        .host_overlap_blocks(2)
                        .disk_overlap_blocks(1),
                )
                .worker(
                    2,
                    CaseWorker::new()
                        .active_requests(1)
                        .device_overlap_blocks(9),
                )
                .worker(3, CaseWorker::new().without_load_observation())
        };
        for request in [
            case().pinned_worker(first),
            case().allowed_worker_ids([1, 3]),
        ] {
            let policy = |rank| WorkerSelectionPolicy::from_program("test", Sparse(rank)).unwrap();
            let valid = policy(first);
            assert!(valid.required_worker_inputs().contains(WorkerInputs::CACHE));
            assert!(!valid.required_worker_inputs().contains(WorkerInputs::LOAD));
            assert!(valid.candidate_preparer().is_none());
            assert_eq!(request.select(&valid).unwrap(), first);
            for invalid in [
                WorkerWithDpRank::from_worker_id(2),
                WorkerWithDpRank::new(1, 1),
            ] {
                assert!(matches!(
                    request.select(&policy(invalid)),
                    Err(SelectionCaseError::Policy(_))
                ));
            }
        }
    }

    struct Scoped;
    impl WorkerFilter for Scoped {
        fn required_inputs(&self) -> SelectionInputs {
            SelectionInputs::default().request(RequestInputs::TRACKING)
        }

        fn keep(
            &self,
            request: &WorkerSelectionRequest<'_>,
            row: WorkerCandidate<'_>,
        ) -> Result<bool, WorkerSelectionPolicyError> {
            assert_eq!(request.is_tracked(), Some(false));
            assert!(request.router().load_reader().is_none());
            assert!(row.cache().is_none());
            Ok(true)
        }
    }

    impl WorkerScorer for Scoped {
        fn required_inputs(&self) -> SelectionInputs {
            SelectionInputs::default()
                .worker(WorkerInputs::CACHE)
                .router(RouterInputs::LOAD_READER)
        }

        fn score(
            &self,
            request: &WorkerSelectionRequest<'_>,
            workers: WorkerCandidates<'_>,
            costs: &mut [f64],
        ) -> Result<(), WorkerSelectionPolicyError> {
            assert!(request.is_tracked().is_none());
            assert!(request.router().indexer().is_none());
            let loads = request.router().load_reader().unwrap();
            for (row, cost) in workers.iter().zip(costs) {
                assert!(row.cache().is_some());
                *cost = loads.get(row.worker()).unwrap().active_requests() as f64;
            }
            Ok(())
        }
    }

    impl WorkerPicker for Scoped {
        fn required_inputs(&self) -> SelectionInputs {
            SelectionInputs::default().router(RouterInputs::OVERLAP_SCORES)
        }
        fn pick(
            &self,
            request: &WorkerSelectionRequest<'_>,
            input: WorkerInputView<'_>,
        ) -> Result<usize, WorkerSelectionPolicyError> {
            assert!(request.router().load_reader().is_none());
            assert!(request.is_tracked().is_none());
            assert!(input.cache().is_none());
            assert_eq!(request.router().indexer().unwrap().device().count(), 1);
            Ok(0)
        }
    }

    #[test]
    fn composed_callbacks_have_independent_scopes() {
        let policy = WorkerSelectionPolicy::new_with_filters(
            "test",
            vec![Box::new(Scoped)],
            vec![Box::new(Scoped)],
            Box::new(Scoped),
        );
        let chosen = SelectionCase::new(160, 16)
            .worker(
                1,
                CaseWorker::new()
                    .active_requests(3)
                    .device_overlap_blocks(4),
            )
            .select(&policy)
            .unwrap();
        assert_eq!(chosen, WorkerWithDpRank::from_worker_id(1));
    }
}
