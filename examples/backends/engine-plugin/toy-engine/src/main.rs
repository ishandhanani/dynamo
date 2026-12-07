// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! `toy-engine <port> <model>`: serve the toy engine on `127.0.0.1:<port>`.

use dynamo_example_toy_engine::{ToyEngine, ToyEngineConfig};

#[tokio::main]
async fn main() -> anyhow::Result<()> {
    let mut args = std::env::args().skip(1);
    let usage = "usage: toy-engine <port> <model>";
    let port: u16 = args.next().ok_or_else(|| anyhow::anyhow!(usage))?.parse()?;
    let model = args.next().ok_or_else(|| anyhow::anyhow!(usage))?;
    let listener = tokio::net::TcpListener::bind(("127.0.0.1", port)).await?;
    println!("toy engine serving {model} on {}", listener.local_addr()?);
    ToyEngine::new(ToyEngineConfig {
        model,
        context_length: 4096,
        kv_block_size: 16,
    })
    .serve(listener)
    .await?;
    Ok(())
}
