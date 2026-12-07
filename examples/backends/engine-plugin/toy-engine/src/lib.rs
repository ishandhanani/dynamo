// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! A toy inference engine: a gRPC server with its own API (`toy.v1`) and no Dynamo dependency,
//! standing in for a bespoke engine. It "generates" by echoing the prompt's token ids back, one
//! per response, until it reaches `max_tokens`.
//!
//! [`proto`] is the API contract. A real engine would publish it in its own crate; the engine
//! plugin depends on that crate for the generated client.

use std::pin::Pin;
use std::sync::Arc;
use std::sync::atomic::{AtomicUsize, Ordering};

use futures::Stream;
use tokio::net::TcpListener;
use tokio_stream::wrappers::TcpListenerStream;
use tonic::{Request, Response, Status};

pub mod proto {
    tonic::include_proto!("toy.v1");
}

use proto::toy_engine_server::{ToyEngine as ToyEngineApi, ToyEngineServer};
use proto::{GenerateRequest, GenerateResponse, InfoRequest, InfoResponse};

/// What the engine serves, as its `Info` RPC reports it.
#[derive(Clone, Debug)]
pub struct ToyEngineConfig {
    pub model: String,
    pub context_length: u32,
    pub kv_block_size: u32,
}

/// The engine's gRPC service.
#[derive(Clone)]
pub struct ToyEngine {
    config: ToyEngineConfig,
    generated: Arc<AtomicUsize>,
}

impl ToyEngine {
    pub fn new(config: ToyEngineConfig) -> Self {
        Self {
            config,
            generated: Arc::default(),
        }
    }

    /// How many `Generate` calls the engine has served.
    pub fn generated(&self) -> usize {
        self.generated.load(Ordering::SeqCst)
    }

    /// Serve the engine on `listener` until the task is dropped.
    pub async fn serve(self, listener: TcpListener) -> Result<(), tonic::transport::Error> {
        tonic::transport::Server::builder()
            .add_service(ToyEngineServer::new(self))
            .serve_with_incoming(TcpListenerStream::new(listener))
            .await
    }
}

type GenerateStream = Pin<Box<dyn Stream<Item = Result<GenerateResponse, Status>> + Send>>;

#[tonic::async_trait]
impl ToyEngineApi for ToyEngine {
    async fn info(&self, _request: Request<InfoRequest>) -> Result<Response<InfoResponse>, Status> {
        Ok(Response::new(InfoResponse {
            model: self.config.model.clone(),
            context_length: self.config.context_length,
            kv_block_size: self.config.kv_block_size,
        }))
    }

    type GenerateStream = GenerateStream;

    // tonic's `Status` is the error type of every gRPC handler.
    #[allow(clippy::result_large_err)]
    async fn generate(
        &self,
        request: Request<GenerateRequest>,
    ) -> Result<Response<Self::GenerateStream>, Status> {
        let request = request.into_inner();
        if request.token_ids.is_empty() {
            return Err(Status::invalid_argument("the prompt has no tokens"));
        }
        self.generated.fetch_add(1, Ordering::SeqCst);
        let max_tokens = request.max_tokens as usize;
        let responses: Vec<_> = request
            .token_ids
            .iter()
            .cycle()
            .take(max_tokens)
            .enumerate()
            .map(|(index, token)| {
                let finish_reason = if index + 1 == max_tokens {
                    "length"
                } else {
                    ""
                };
                Ok(GenerateResponse {
                    token_ids: vec![*token],
                    finish_reason: finish_reason.to_string(),
                })
            })
            .collect();
        // A request for no tokens still ends with a finish reason.
        let responses = if responses.is_empty() {
            vec![Ok(GenerateResponse {
                token_ids: Vec::new(),
                finish_reason: "length".to_string(),
            })]
        } else {
            responses
        };
        Ok(Response::new(Box::pin(futures::stream::iter(responses))))
    }
}
