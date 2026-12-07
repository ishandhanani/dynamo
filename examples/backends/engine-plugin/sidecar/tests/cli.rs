// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! The sidecar's command line. Being an integration test, this also makes `cargo test` build
//! the binary that the testkit's engine plugin suite runs.

use std::process::Command;

const SIDECAR: &str = env!("CARGO_BIN_EXE_dynamo-example-toy-engine-sidecar");

#[test]
fn help_lists_the_engine_and_worker_flags() {
    let output = Command::new(SIDECAR).arg("--help").output().unwrap();
    assert!(output.status.success());
    let help = String::from_utf8(output.stdout).unwrap();
    for flag in ["--engine-url", "--namespace", "--discovery-backend"] {
        assert!(help.contains(flag), "{flag} missing from:\n{help}");
    }
}

#[test]
fn a_missing_engine_url_fails_before_the_runtime_starts() {
    let output = Command::new(SIDECAR)
        .env_remove("DYN_ENGINE_URL")
        .output()
        .unwrap();
    assert!(!output.status.success());
    let stderr = String::from_utf8(output.stderr).unwrap();
    assert!(stderr.contains("--engine-url"), "{stderr}");
}
