// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

use dynamo_kv_router::config::KvRouterConfig;
use dynamo_kv_router::plugins::experimental::worker_metrics::WORKER_METRICS;
use dynamo_kv_router::plugins::host::{
    HostedSelectionRequest, HostedWorkerPicker, RouterPluginRegistryHostExt,
    WorkerSelectionPolicyHostExt,
};
use dynamo_kv_router::plugins::worker_selection::*;

fn resolve_yaml(yaml: &str) -> Result<HostedWorkerPicker, WorkerSelectionPolicyRegistryError> {
    let file = tempfile::NamedTempFile::new().unwrap();
    std::fs::write(file.path(), yaml).unwrap();
    let cfg = KvRouterConfig {
        router_policy_config: Some(file.path().display().to_string()),
        ..Default::default()
    };
    let mut reg = dynamo_router_policies::default_registry();
    dynamo_router_policies::register(&mut reg).unwrap();
    let factory = reg.resolve(&cfg)?.expect("policy must resolve");
    let policy = factory(WorkerSelectionPolicyContext::new(
        &SelectionConfig::from(&cfg),
        WorkerType::Aggregated,
        RoutingPartitionRef::new("policy", "default"),
    ));
    Ok(policy
        .into_hosted_picker()
        .ok()
        .expect("dynamo-metric-load must run hosted"))
}

#[test]
fn metric_only_picks_lowest_named_metric() {
    let picker = resolve_yaml(
        r#"
worker_selection:
  aggregated:
    type: dynamo-metric-load
    parameters:
      metric: estimated_finish_ms
"#,
    )
    .unwrap();
    assert_eq!(picker.inputs(), WORKER_METRICS);
    let metrics = |id: WorkerId, key: &str| {
        assert_eq!(key, "estimated_finish_ms");
        match id {
            1 => Some(120),
            2 => Some(30),
            _ => Some(80),
        }
    };
    let chosen = picker
        .select_with_worker_metrics(
            &[1, 2, 3],
            None,
            None,
            Some(&metrics),
            &HostedSelectionRequest::new(0),
        )
        .unwrap();
    assert_eq!(chosen, 2);
}

#[test]
fn metric_plus_active_weight_combines_both_signals() {
    let picker = resolve_yaml(
        r#"
worker_selection:
  aggregated:
    type: dynamo-metric-load
    parameters:
      metric: estimated_finish_ms
      active_weight: 100
"#,
    )
    .unwrap();
    assert_eq!(
        picker.inputs(),
        WorkerInputs::ACTIVE_REQUESTS | WORKER_METRICS
    );
    // Worker 1: 20 + 2 * 100 = 220; Worker 2: 80 + 0 * 100 = 80.
    let active = |id: WorkerId| if id == 1 { 2 } else { 0 };
    let metrics = |id: WorkerId, _key: &str| if id == 1 { Some(20) } else { Some(80) };
    let chosen = picker
        .select_with_worker_metrics(
            &[1, 2],
            Some(&active),
            None,
            Some(&metrics),
            &HostedSelectionRequest::new(0),
        )
        .unwrap();
    assert_eq!(chosen, 2);
}

#[test]
fn missing_metric_loses_to_reported_metric_and_degrades_to_active_requests() {
    let picker = resolve_yaml(
        r#"
worker_selection:
  aggregated:
    type: dynamo-metric-load
    parameters:
      metric: queue_depth
      active_weight: 10
"#,
    )
    .unwrap();

    // Mixed: worker 1 has no reading (None), worker 2 reports 50 -> worker 2 wins.
    let active_zero = |_: WorkerId| 0;
    let mixed = |id: WorkerId, _key: &str| (id == 2).then_some(50);
    let chosen = picker
        .select_with_worker_metrics(
            &[1, 2],
            Some(&active_zero),
            None,
            Some(&mixed),
            &HostedSelectionRequest::new(0),
        )
        .unwrap();
    assert_eq!(chosen, 2);

    // All missing: degrades to ACTIVE_REQUESTS (worker 2 has fewer active requests).
    let active = |id: WorkerId| if id == 1 { 3 } else { 1 };
    let none_reported = |_: WorkerId, _: &str| None;
    let chosen = picker
        .select_with_worker_metrics(
            &[1, 2],
            Some(&active),
            None,
            Some(&none_reported),
            &HostedSelectionRequest::new(0),
        )
        .unwrap();
    assert_eq!(chosen, 2);
}

#[test]
fn omitted_metric_uses_active_requests_only() {
    let picker = resolve_yaml(
        r#"
worker_selection:
  aggregated:
    type: dynamo-metric-load
"#,
    )
    .unwrap();
    assert_eq!(picker.inputs(), WorkerInputs::ACTIVE_REQUESTS);
    let active = |id: WorkerId| if id == 1 { 4 } else { 1 };
    let chosen = picker
        .select(&[1, 2], Some(&active), &HostedSelectionRequest::new(0))
        .unwrap();
    assert_eq!(chosen, 2);
}

#[test]
fn rejects_empty_metric_or_unknown_parameter() {
    assert!(
        resolve_yaml(
            r#"
worker_selection:
  aggregated:
    type: dynamo-metric-load
    parameters:
      metric: "   "
"#,
        )
        .is_err()
    );
    assert!(
        resolve_yaml(
            r#"
worker_selection:
  aggregated:
    type: dynamo-metric-load
    parameters:
      unknown_key: 1
"#,
        )
        .is_err()
    );
}
