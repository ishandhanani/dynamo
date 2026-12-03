// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! WebSocket endpoint at `/v1/realtime/robot/openpi` for robot action policies.
//!
//! Wire-compatible with vLLM-Omni's OpenPI robot-policy endpoint: binary
//! MessagePack frames with NumPy markers, one action reply per observation.
//! Despite the `/realtime` prefix this is not the OpenAI Realtime schema.
//!
//! The frontend is a relay. It holds one bidirectional stream per WebSocket
//! connection to the worker that serves the policy, forwards every client
//! message to it as an [`ActionFrame`], and writes every frame the worker
//! yields back to the socket. The worker owns the whole protocol: the
//! `policy_server_config` handshake, payload decoding and limits, the idle
//! timeout, per-connection session tracking, and error replies. The frontend
//! never decodes a payload, so the bytes a client sees are the worker's.
//!
//! Model selection: `?model=<name>` when given, otherwise the only registered
//! action model. vLLM-Omni serves one policy per server and takes no model
//! name, so an unmodified client reaches the sole policy.

use std::sync::Arc;

use axum::{
    Router,
    extract::{
        Query, State,
        ws::{Message, Utf8Bytes, WebSocketUpgrade, close_code},
    },
    http::Method,
    response::Response,
    routing::get,
};
use dynamo_discovery::ModelManager;
use dynamo_frontend_protocols::types::{ActionBidirectionalEngine, ActionFrame, ActionFrameKind};
use dynamo_runtime::engine::AsyncEngineContextProvider;
use dynamo_runtime::pipeline::{Context, RequestStream};
use futures::{SinkExt, StreamExt};
use serde::Deserialize;
use tokio::sync::mpsc;
use tokio_stream::wrappers::ReceiverStream;
use tokio_tungstenite::tungstenite::{Error as WebSocketError, error::CapacityError};

use super::websocket::{self, SOCKET_WRITE_TIMEOUT, StopGeneration, close_message};
use super::{RouteDoc, service_v2};

#[cfg(test)]
mod tests;

pub const ROBOT_OPENPI_PATH: &str = "/v1/realtime/robot/openpi";

/// Largest client message the socket accepts: 16 MiB, the WebSocket transport
/// limit of the vLLM-Omni server. A larger message closes the connection with
/// 1009 there, before its 64 MiB OpenPI payload check (enforced here by the
/// worker) can answer, so the same bound keeps the two servers alike.
const MAX_CLIENT_MESSAGE_BYTES: usize = 16 * 1024 * 1024;

/// Bound on client messages queued for the worker. A policy answers one
/// observation at a time, so a full queue means the client is far ahead;
/// stop reading the socket until the worker catches up.
const REQUEST_CHANNEL_CAPACITY: usize = 16;

/// vLLM-Omni's reply when no robot policy is being served, byte for byte.
const POLICY_NOT_AVAILABLE: &str =
    r#"{"type":"error","error":"Robot policy not available","code":"unsupported"}"#;

#[derive(Debug, Default, Deserialize)]
struct RobotOpenPiQuery {
    model: Option<String>,
}

pub fn robot_openpi_router(
    state: Arc<service_v2::State>,
    path: Option<String>,
) -> (Vec<RouteDoc>, Router) {
    let path = path.unwrap_or_else(|| ROBOT_OPENPI_PATH.to_string());
    let docs = vec![RouteDoc::new(Method::GET, &path)];
    let router = Router::new()
        .route(&path, get(robot_openpi_ws_handler))
        .with_state(state);
    (docs, router)
}

async fn robot_openpi_ws_handler(
    State(state): State<Arc<service_v2::State>>,
    Query(query): Query<RobotOpenPiQuery>,
    upgrade: WebSocketUpgrade,
) -> Response {
    let upgrade = upgrade
        .max_message_size(MAX_CLIENT_MESSAGE_BYTES)
        .max_frame_size(MAX_CLIENT_MESSAGE_BYTES);
    websocket::upgrade(upgrade, state, "", move |writer, reader, state| {
        Box::pin(handle_socket(writer, reader, state, query.model))
    })
}

/// Pick the engine for a connection: the named model, or the only action model.
fn select_engine(manager: &ModelManager, model: Option<&str>) -> Option<ActionBidirectionalEngine> {
    let name = match model {
        Some(name) => name.to_string(),
        None => {
            let mut models = manager.list_action_models();
            if models.len() != 1 {
                tracing::debug!(
                    count = models.len(),
                    "robot OpenPI connection without ?model= needs exactly one action model"
                );
                return None;
            }
            models.remove(0)
        }
    };
    match manager.get_action_engine(&name) {
        Ok(engine) => Some(engine),
        Err(err) => {
            tracing::debug!(%err, model = %name, "robot OpenPI engine lookup failed");
            None
        }
    }
}

/// Relay one connection. Returns the Close frame to send, or `None` for a
/// normal close.
async fn handle_socket(
    ws_tx: &mut websocket::Writer,
    ws_rx: &mut websocket::Reader,
    state: &service_v2::State,
    model: Option<String>,
) -> Option<Message> {
    let Some(engine) = select_engine(state.manager(), model.as_deref()) else {
        let _ = ws_tx
            .send(Message::Text(Utf8Bytes::from_static(POLICY_NOT_AVAILABLE)))
            .await;
        return None;
    };
    relay(ws_rx, ws_tx, engine).await
}

async fn relay<S, T>(
    ws_rx: &mut S,
    ws_tx: &mut T,
    engine: ActionBidirectionalEngine,
) -> Option<Message>
where
    S: futures::Stream<Item = Result<Message, axum::Error>> + Unpin,
    T: futures::Sink<Message, Error = axum::Error> + Unpin,
{
    let (req_tx, req_rx) = mpsc::channel::<ActionFrame>(REQUEST_CHANNEL_CAPACITY);
    let input = Context::new(RequestStream::new(Box::pin(ReceiverStream::new(req_rx))));
    // Dropping this on any exit tells the worker the client is gone.
    let _stop = StopGeneration(input.context());

    let mut responses = match engine.generate(input).await {
        Ok(responses) => responses,
        Err(error) => {
            tracing::warn!(%error, "robot OpenPI worker connection failed");
            return Some(close_message(close_code::ERROR, "worker unavailable"));
        }
    };

    let mut pending: Option<ActionFrame> = None;
    let mut worker_reading = true;
    loop {
        tokio::select! {
            response = responses.next() => {
                let Some(annotated) = response else {
                    // The worker ended the connection (for example on idle timeout).
                    return None;
                };
                if let Some(error) = annotated.error {
                    tracing::warn!(?error, "robot OpenPI worker stream failed");
                    return Some(close_message(close_code::ERROR, "worker stream failed"));
                }
                let Some(frame) = annotated.data else { continue; };
                let message = match frame.kind {
                    ActionFrameKind::Binary => Message::Binary(frame.data),
                    ActionFrameKind::Text => match Utf8Bytes::try_from(frame.data) {
                        Ok(text) => Message::Text(text),
                        Err(_) => {
                            tracing::warn!("robot OpenPI worker sent a non-UTF-8 text frame");
                            return Some(close_message(close_code::ERROR, "worker stream failed"));
                        }
                    },
                    ActionFrameKind::Close => {
                        return Some(close_message(
                            frame.code.unwrap_or(close_code::NORMAL),
                            frame.reason.as_deref().unwrap_or(""),
                        ));
                    }
                };
                match tokio::time::timeout(SOCKET_WRITE_TIMEOUT, ws_tx.send(message)).await {
                    Ok(Ok(())) => {}
                    // The client is gone or not reading; nothing more to relay.
                    _ => return None,
                }
            }
            permit = req_tx.reserve(), if pending.is_some() && worker_reading => {
                match permit {
                    Ok(permit) => {
                        if let Some(frame) = pending.take() { permit.send(frame); }
                    }
                    // The worker stopped reading; keep draining its output until it ends.
                    Err(_) => {
                        worker_reading = false;
                        pending = None;
                    }
                }
            }
            msg = ws_rx.next(), if pending.is_none() && worker_reading => {
                match msg {
                    Some(Ok(Message::Binary(data))) => pending = Some(ActionFrame::binary(data)),
                    Some(Ok(Message::Text(text))) => {
                        pending = Some(ActionFrame::text(text));
                    }
                    Some(Ok(Message::Ping(_) | Message::Pong(_))) => {}
                    Some(Ok(Message::Close(_))) | None => return None,
                    Some(Err(error)) => {
                        tracing::debug!(%error, "robot OpenPI client socket error");
                        let oversized = matches!(
                            error.into_inner().downcast_ref::<WebSocketError>(),
                            Some(WebSocketError::Capacity(CapacityError::MessageTooLong { .. }))
                        );
                        return oversized.then(|| {
                            close_message(
                                close_code::SIZE,
                                &format!("frame exceeds limit of {MAX_CLIENT_MESSAGE_BYTES} bytes"),
                            )
                        });
                    }
                }
            }
        }
    }
}
