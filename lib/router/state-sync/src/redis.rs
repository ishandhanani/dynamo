// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Valkey / Redis RESP-compatible replica bus and [`DataLayerWriter`] backing store.
//!
//! Uses only core RESP2/RESP3 commands (`HSET`, `HGETALL`, `DEL`, `PEXPIRE`, `ZADD`,
//! `ZRANGEBYSCORE`, `PUBLISH`, `SUBSCRIBE`, `EVALSHA`) and `{pool}` cluster hash tags,
//! so the exact same code runs against standalone or clustered **Valkey 8+** and **Redis 7+**.
//!
//! Two composable building blocks:
//! - [`RedisReplicaBus`]: implements [`dynamo_state_sync_core::ReplicaBus`] over Pub/Sub for
//!   peer fan-out of [`dynamo_router_data_layer::DataLayerDelta`], `SessionAffinityUpdate`, etc.
//! - [`RedisDataLayerStore`]: durable-for-TTL backing store for [`DataLayerWriter`] providing
//!   atomic Lua last-writer-wins (`observed_at_ms`) custom-metric persistence, pipelined cold-start
//!   hydration, and short-TTL per-router load heartbeats for external readers (e.g. Planner).

use std::collections::HashMap;
use std::future::Future;
use std::pin::Pin;
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};
use std::time::Duration;

use ::redis::AsyncCommands;
use ::redis::aio::ConnectionManager;
use anyhow::{Context, Result, anyhow};
use bytes::{BufMut, BytesMut};
use dynamo_router_data_layer::{
    DataLayerWriter, PoolSnapshot, PoolStateHandle, WorkerLoadTotals, WorkerMetricBatch,
    now_epoch_ms,
};
use dynamo_router_protocol::worker::WorkerWithDpRank;
use dynamo_state_sync_core::{
    AsyncReplicaPublisher, Bytes, DEFAULT_CHANNEL_CAPACITY, InboundHandler, InboundItem,
    ReplicaBus, ReplicaBusError, ReplicaChannel, ReplicaEnvelope, ReplicaMessageError,
    ReplicaPublishError, ReplicaPublisher, ReplicaSubscriber,
};
use futures::StreamExt;
use parking_lot::Mutex;
use tokio::sync::{mpsc, mpsc::error::TrySendError, watch};
use tokio::task::JoinHandle;
use tokio_util::sync::CancellationToken;

const FRAME_HEADER_BYTES: usize = 8;

/// Atomic Lua LWW upsert for one worker's hash (`dyn:{pool}:wmetrics:{worker_id}:{dp}`).
///
/// KEYS[1] = worker metrics hash key
/// ARGV[1] = observed_at_ms (integer)
/// ARGV[2] = ttl_ms (integer)
/// ARGV[3] = kv_used_blocks (integer string, or "" when absent)
/// ARGV[4..] = alternating metric_name, metric_value_str pairs
///
/// Returns the number of fields updated.
const UPSERT_WORKER_METRICS_LUA: &str = r#"
local key = KEYS[1]
local ts = tonumber(ARGV[1])
local ttl_ms = tonumber(ARGV[2])
local kv_used = ARGV[3]
local updated = 0

if kv_used ~= "" then
    local cur_ts = tonumber(redis.call("HGET", key, "kv_used_ts") or "0")
    if ts >= cur_ts then
        redis.call("HSET", key, "kv_used", kv_used, "kv_used_ts", ARGV[1])
        updated = updated + 1
    end
end

for i = 4, #ARGV, 2 do
    local name = ARGV[i]
    local val = ARGV[i + 1]
    local ts_field = "t:" .. name
    local val_field = "m:" .. name
    local cur_ts = tonumber(redis.call("HGET", key, ts_field) or "0")
    if ts >= cur_ts then
        redis.call("HSET", key, val_field, val, ts_field, ARGV[1])
        updated = updated + 1
    end
end

if updated > 0 and ttl_ms > 0 then
    redis.call("PEXPIRE", key, ttl_ms)
end

return updated
"#;

/// Normalizes `valkey://` and `valkeys://` URLs to `redis://` and `rediss://`
/// for the RESP client driver while leaving `redis://` / `rediss://` untouched.
pub fn normalize_redis_url(url: &str) -> String {
    if let Some(rest) = url.strip_prefix("valkeys://") {
        format!("rediss://{rest}")
    } else if let Some(rest) = url.strip_prefix("valkey://") {
        format!("redis://{rest}")
    } else {
        url.to_string()
    }
}

fn encode_frame(source_id: u64, payload: &[u8]) -> Bytes {
    let mut buf = BytesMut::with_capacity(FRAME_HEADER_BYTES + payload.len());
    buf.put_u64_le(source_id);
    buf.put_slice(payload);
    buf.freeze()
}

fn decode_frame(raw: &[u8]) -> Option<(u64, Bytes)> {
    if raw.len() < FRAME_HEADER_BYTES {
        return None;
    }
    let mut hdr = [0u8; FRAME_HEADER_BYTES];
    hdr.copy_from_slice(&raw[..FRAME_HEADER_BYTES]);
    let source_id = u64::from_le_bytes(hdr);
    let payload = Bytes::copy_from_slice(&raw[FRAME_HEADER_BYTES..]);
    Some((source_id, payload))
}

fn random_replica_id() -> u64 {
    loop {
        let id: u64 = rand::random();
        if id != 0 {
            return id;
        }
    }
}

/// Configuration for [`RedisReplicaBus`].
#[derive(Debug, Clone)]
pub struct RedisReplicaBusConfig {
    pub key_prefix: String,
    pub outbound_capacity: usize,
    pub inbound_capacity: usize,
    pub reconnect_backoff: Duration,
    pub cancel: Option<CancellationToken>,
}

impl Default for RedisReplicaBusConfig {
    fn default() -> Self {
        Self {
            key_prefix: "dyn:bus".to_string(),
            outbound_capacity: DEFAULT_CHANNEL_CAPACITY,
            inbound_capacity: DEFAULT_CHANNEL_CAPACITY,
            reconnect_backoff: Duration::from_millis(200),
            cancel: None,
        }
    }
}

struct TopicState {
    ready_rx: watch::Receiver<bool>,
    cancel: CancellationToken,
    tasks: Vec<JoinHandle<()>>,
}

struct BusState {
    closed: AtomicBool,
    topics: Mutex<HashMap<String, TopicState>>,
    cancel: CancellationToken,
}

impl BusState {
    fn shutdown_all(&self) {
        if self.closed.swap(true, Ordering::AcqRel) {
            return;
        }
        self.cancel.cancel();
        let topics = std::mem::take(&mut *self.topics.lock());
        for (_, state) in topics {
            state.cancel.cancel();
            for task in state.tasks {
                task.abort();
            }
        }
    }

    fn close_topic(&self, topic: &str) {
        if let Some(state) = self.topics.lock().remove(topic) {
            state.cancel.cancel();
            for task in state.tasks {
                task.abort();
            }
        }
    }
}

/// Valkey / Redis Pub/Sub implementation of [`ReplicaBus`].
///
/// Each instance generates a fresh non-zero incarnation `replica_id`, prefixes every
/// frame with its `replica_id`, and filters self-echoed messages before invoking
/// inbound handlers.
pub struct RedisReplicaBus {
    replica_id: u64,
    client: ::redis::Client,
    conn_mgr: ConnectionManager,
    config: RedisReplicaBusConfig,
    runtime: tokio::runtime::Handle,
    state: Arc<BusState>,
}

impl RedisReplicaBus {
    /// Connects to Valkey or Redis (`valkey://`, `valkeys://`, `redis://`, `rediss://`)
    /// and verifies connectivity with `PING`.
    pub async fn connect(url: &str, config: RedisReplicaBusConfig) -> Result<Self> {
        let normalized = normalize_redis_url(url);
        let client = ::redis::Client::open(normalized.as_str())
            .with_context(|| format!("invalid Valkey/Redis URL: {url}"))?;
        let mut conn_mgr = client
            .get_connection_manager()
            .await
            .context("failed to connect to Valkey/Redis")?;
        let _: String = ::redis::cmd("PING")
            .query_async(&mut conn_mgr)
            .await
            .context("Valkey/Redis PING failed")?;

        let cancel = config
            .cancel
            .as_ref()
            .map(CancellationToken::child_token)
            .unwrap_or_default();

        Ok(Self {
            replica_id: random_replica_id(),
            client,
            conn_mgr,
            config,
            runtime: tokio::runtime::Handle::current(),
            state: Arc::new(BusState {
                closed: AtomicBool::new(false),
                topics: Mutex::new(HashMap::new()),
                cancel,
            }),
        })
    }

    /// Waits until the background Pub/Sub subscriber for `topic` has completed its
    /// initial `SUBSCRIBE` handshake.
    pub async fn wait_topic_subscribed(&self, topic: &str, timeout: Duration) -> Result<()> {
        let mut rx = {
            let topics = self.state.topics.lock();
            topics
                .get(topic)
                .map(|t| t.ready_rx.clone())
                .ok_or_else(|| anyhow!("topic {topic:?} is not open"))?
        };
        if *rx.borrow() {
            return Ok(());
        }
        tokio::time::timeout(timeout, async {
            while rx.changed().await.is_ok() {
                if *rx.borrow() {
                    return Ok(());
                }
            }
            Err(anyhow!(
                "subscriber for topic {topic:?} closed before ready"
            ))
        })
        .await
        .map_err(|_| anyhow!("timed out waiting for Valkey SUBSCRIBE on topic {topic:?}"))?
    }

    pub fn close(&self) {
        self.state.shutdown_all();
    }

    fn channel_name(&self, topic: &str) -> String {
        format!("{}:{topic}", self.config.key_prefix)
    }

    fn spawn_topic_subscriber(
        &self,
        topic: &str,
        on_item: InboundHandler,
    ) -> Result<CancellationToken, ReplicaBusError> {
        if self.state.closed.load(Ordering::Acquire) {
            return Err(ReplicaBusError::Closed);
        }

        let mut topics = self.state.topics.lock();
        if self.state.closed.load(Ordering::Acquire) {
            return Err(ReplicaBusError::Closed);
        }
        if topics.contains_key(topic) {
            return Err(ReplicaBusError::DuplicateTopic(topic.to_string()));
        }

        let topic_cancel = self.state.cancel.child_token();
        let (ready_tx, ready_rx) = watch::channel(false);
        let client = self.client.clone();
        let channel = self.channel_name(topic);
        let self_id = self.replica_id;
        let backoff = self.config.reconnect_backoff;
        let sub_cancel = topic_cancel.clone();

        let sub_task = self.runtime.spawn(async move {
            loop {
                if sub_cancel.is_cancelled() {
                    break;
                }
                let mut pubsub = match client.get_async_pubsub().await {
                    Ok(ps) => ps,
                    Err(err) => {
                        tracing::debug!(%err, %channel, "Valkey pubsub connect failed; retrying");
                        tokio::select! {
                            _ = sub_cancel.cancelled() => break,
                            _ = tokio::time::sleep(backoff) => continue,
                        }
                    }
                };
                if let Err(err) = pubsub.subscribe(&channel).await {
                    tracing::debug!(%err, %channel, "Valkey SUBSCRIBE failed; retrying");
                    tokio::select! {
                        _ = sub_cancel.cancelled() => break,
                        _ = tokio::time::sleep(backoff) => continue,
                    }
                }
                let _ = ready_tx.send(true);

                let mut stream = pubsub.into_on_message();
                loop {
                    tokio::select! {
                        biased;
                        _ = sub_cancel.cancelled() => return,
                        msg = stream.next() => {
                            let Some(msg) = msg else {
                                tracing::debug!(%channel, "Valkey pubsub stream ended; reconnecting");
                                break;
                            };
                            let Some((source_id, payload)) = decode_frame(msg.get_payload_bytes()) else {
                                continue;
                            };
                            if source_id == self_id {
                                continue;
                            }
                            on_item(InboundItem::Message(ReplicaEnvelope {
                                source_id,
                                payload,
                            }));
                        }
                    }
                }
                tokio::select! {
                    _ = sub_cancel.cancelled() => break,
                    _ = tokio::time::sleep(backoff) => {}
                }
            }
        });

        topics.insert(
            topic.to_string(),
            TopicState {
                ready_rx,
                cancel: topic_cancel.clone(),
                tasks: vec![sub_task],
            },
        );
        Ok(topic_cancel)
    }

    fn spawn_sync_publisher(
        &self,
        topic: &str,
        topic_cancel: CancellationToken,
    ) -> Result<ReplicaPublisher, ReplicaBusError> {
        let (outbound_tx, mut outbound_rx) =
            mpsc::channel::<Bytes>(self.config.outbound_capacity.max(1));
        let mut conn = self.conn_mgr.clone();
        let channel = self.channel_name(topic);
        let source_id = self.replica_id;
        let pub_cancel = topic_cancel.clone();

        let pub_task = self.runtime.spawn(async move {
            loop {
                tokio::select! {
                    biased;
                    _ = pub_cancel.cancelled() => break,
                    maybe_payload = outbound_rx.recv() => {
                        let Some(payload) = maybe_payload else {
                            break;
                        };
                        let frame = encode_frame(source_id, &payload);
                        let res: ::redis::RedisResult<i64> = conn.publish(&channel, frame.as_ref()).await;
                        if let Err(err) = res {
                            tracing::trace!(%err, %channel, "failed to PUBLISH best-effort Valkey replica event");
                        }
                    }
                }
            }
        });

        if let Some(topic_state) = self.state.topics.lock().get_mut(topic) {
            topic_state.tasks.push(pub_task);
        } else {
            pub_task.abort();
            return Err(ReplicaBusError::Closed);
        }

        let state = Arc::clone(&self.state);
        let close_state = Arc::clone(&self.state);
        let close_topic = topic.to_string();
        Ok(
            ReplicaPublisher::new_with_reserve(self.replica_id, move |encode| {
                if state.closed.load(Ordering::Acquire) || topic_cancel.is_cancelled() {
                    return Err(ReplicaMessageError::Publish(ReplicaPublishError::Closed));
                }
                let permit = outbound_tx.try_reserve().map_err(|err| match err {
                    TrySendError::Full(()) => {
                        ReplicaMessageError::Publish(ReplicaPublishError::Full)
                    }
                    TrySendError::Closed(()) => {
                        ReplicaMessageError::Publish(ReplicaPublishError::Closed)
                    }
                })?;
                let payload = encode()?;
                permit.send(payload);
                Ok(())
            })
            .with_close(move || {
                close_state.close_topic(&close_topic);
            }),
        )
    }
}

impl Drop for RedisReplicaBus {
    fn drop(&mut self) {
        self.state.shutdown_all();
    }
}

struct AsyncRedisPublisher {
    replica_id: u64,
    topic: String,
    channel: String,
    conn_mgr: ConnectionManager,
    state: Arc<BusState>,
    cancel: CancellationToken,
}

impl AsyncReplicaPublisher for AsyncRedisPublisher {
    fn publish_bytes<'a>(
        &'a self,
        payload: &'a [u8],
    ) -> Pin<Box<dyn Future<Output = Result<(), ReplicaPublishError>> + Send + 'a>> {
        let frame = encode_frame(self.replica_id, payload);
        Box::pin(async move {
            if self.state.closed.load(Ordering::Acquire) || self.cancel.is_cancelled() {
                return Err(ReplicaPublishError::Closed);
            }
            let mut conn = self.conn_mgr.clone();
            let res: ::redis::RedisResult<i64> = conn.publish(&self.channel, frame.as_ref()).await;
            if let Err(err) = res {
                tracing::trace!(%err, channel = %self.channel, "Redis async PUBLISH failed");
            }
            Ok(())
        })
    }

    fn cancellation_token(&self) -> CancellationToken {
        self.cancel.clone()
    }

    fn close(&self) {
        self.state.close_topic(&self.topic);
    }
}

impl ReplicaBus for RedisReplicaBus {
    fn replica_id(&self) -> u64 {
        self.replica_id
    }

    fn open_inline(
        &self,
        topic: &str,
        on_item: InboundHandler,
    ) -> Result<Option<ReplicaPublisher>, ReplicaBusError> {
        let topic_cancel = self.spawn_topic_subscriber(topic, on_item)?;
        let publisher = self.spawn_sync_publisher(topic, topic_cancel)?;
        Ok(Some(publisher))
    }

    fn open_inline_async(
        &self,
        topic: &str,
        on_item: InboundHandler,
    ) -> Result<Option<Arc<dyn AsyncReplicaPublisher>>, ReplicaBusError> {
        let topic_cancel = self.spawn_topic_subscriber(topic, on_item)?;
        Ok(Some(Arc::new(AsyncRedisPublisher {
            replica_id: self.replica_id,
            topic: topic.to_string(),
            channel: self.channel_name(topic),
            conn_mgr: self.conn_mgr.clone(),
            state: Arc::clone(&self.state),
            cancel: topic_cancel,
        })))
    }

    fn open_channel(&self, topic: &str) -> Result<ReplicaChannel, ReplicaBusError> {
        let (tx, rx) = mpsc::channel(self.config.inbound_capacity.max(1));
        let handler: InboundHandler = Arc::new(move |item| {
            let _ = tx.try_send(item);
        });
        let topic_cancel = self.spawn_topic_subscriber(topic, handler)?;
        let publisher = self.spawn_sync_publisher(topic, topic_cancel)?;
        let close_state = Arc::clone(&self.state);
        let close_topic = topic.to_string();
        Ok(
            ReplicaChannel::new(publisher, ReplicaSubscriber::new(rx)).with_close(move || {
                close_state.close_topic(&close_topic);
            }),
        )
    }
}

/// Configuration for [`RedisDataLayerStore`].
#[derive(Debug, Clone)]
pub struct RedisDataLayerConfig {
    /// Pool identifier used inside `{pool}` cluster hash tags.
    pub pool: String,
    /// TTL applied to per-worker custom metric hashes (`dyn:{pool}:wmetrics:{w}:{dp}`).
    pub worker_metrics_ttl: Duration,
    /// Short TTL applied to per-router load hashes (`dyn:{pool}:rload:{router_id}`).
    pub router_load_ttl: Duration,
    /// Heartbeat interval for [`RedisDataLayerStore::spawn_load_mirror`].
    pub load_mirror_interval: Duration,
}

impl RedisDataLayerConfig {
    pub fn new(pool: impl Into<String>) -> Self {
        Self {
            pool: pool.into(),
            worker_metrics_ttl: Duration::from_secs(30),
            router_load_ttl: Duration::from_secs(2),
            load_mirror_interval: Duration::from_millis(250),
        }
    }
}

fn worker_metrics_key(pool: &str, worker: WorkerWithDpRank) -> String {
    format!(
        "dyn:{{{pool}}}:wmetrics:{}:{}",
        worker.worker_id, worker.dp_rank
    )
}

fn router_load_key(pool: &str, router_id: u64) -> String {
    format!("dyn:{{{pool}}}:rload:{router_id}")
}

fn router_load_index_key(pool: &str) -> String {
    format!("dyn:{{{pool}}}:rload:index")
}

fn format_worker_field(worker: WorkerWithDpRank) -> String {
    format!("{}:{}", worker.worker_id, worker.dp_rank)
}

fn parse_worker_field(field: &str) -> Option<WorkerWithDpRank> {
    let (w, dp) = field.split_once(':')?;
    Some(WorkerWithDpRank::new(w.parse().ok()?, dp.parse().ok()?))
}

fn pack_load_totals(load: WorkerLoadTotals) -> String {
    format!(
        "{},{},{}",
        load.active_requests, load.active_prefill_tokens, load.active_decode_blocks
    )
}

fn unpack_load_totals(raw: &str) -> Option<WorkerLoadTotals> {
    let mut parts = raw.split(',');
    let active_requests = parts.next()?.parse().ok()?;
    let active_prefill_tokens = parts.next()?.parse().ok()?;
    let active_decode_blocks = parts.next()?.parse().ok()?;
    Some(WorkerLoadTotals {
        active_requests,
        active_prefill_tokens,
        active_decode_blocks,
    })
}

/// Durable-for-TTL Valkey / Redis backing store for [`DataLayerWriter`].
///
/// Never sits on the request selection path: request routing always reads local
/// `ArcSwap<PoolSnapshot>`, while this store provides atomic Lua LWW persistence,
/// pipelined cold-start hydration, and auto-expiring per-router load heartbeats.
#[derive(Clone)]
pub struct RedisDataLayerStore {
    conn_mgr: ConnectionManager,
    config: RedisDataLayerConfig,
    upsert_script: ::redis::Script,
}

impl RedisDataLayerStore {
    pub async fn connect(url: &str, config: RedisDataLayerConfig) -> Result<Self> {
        let normalized = normalize_redis_url(url);
        let client = ::redis::Client::open(normalized.as_str())
            .with_context(|| format!("invalid Valkey/Redis URL: {url}"))?;
        let mut conn_mgr = client
            .get_connection_manager()
            .await
            .context("failed to connect to Valkey/Redis")?;
        let _: String = ::redis::cmd("PING")
            .query_async(&mut conn_mgr)
            .await
            .context("Valkey/Redis PING failed")?;
        Ok(Self {
            conn_mgr,
            config,
            upsert_script: ::redis::Script::new(UPSERT_WORKER_METRICS_LUA),
        })
    }

    pub fn from_connection_manager(
        conn_mgr: ConnectionManager,
        config: RedisDataLayerConfig,
    ) -> Self {
        Self {
            conn_mgr,
            config,
            upsert_script: ::redis::Script::new(UPSERT_WORKER_METRICS_LUA),
        }
    }

    /// Atomically persists a [`WorkerMetricBatch`] using Lua LWW (`new_ts >= cur_ts`),
    /// returning the number of fields updated.
    pub async fn write_worker_batch(&self, batch: &WorkerMetricBatch) -> Result<u64> {
        let ts = batch.observed_at_ms.max(1);
        let ttl_ms = self.config.worker_metrics_ttl.as_millis() as u64;
        let key = worker_metrics_key(&self.config.pool, batch.worker);
        let kv_used_arg = batch
            .kv_used_blocks
            .map(|b| b.to_string())
            .unwrap_or_default();

        let mut inv = self.upsert_script.key(key);
        inv.arg(ts).arg(ttl_ms).arg(kv_used_arg);
        for (name, value) in &batch.metrics {
            if value.is_finite() {
                inv.arg(name).arg(value.to_string());
            }
        }

        let mut conn = self.conn_mgr.clone();
        let updated: u64 = inv
            .invoke_async(&mut conn)
            .await
            .context("Valkey LWW worker metric upsert failed")?;
        Ok(updated)
    }

    /// Hydrates a fresh (or reconnected) [`DataLayerWriter`] for `workers` in one
    /// pipelined `HGETALL` round-trip and flushes the snapshot.
    pub async fn hydrate(
        &self,
        writer: &DataLayerWriter,
        workers: &[WorkerWithDpRank],
    ) -> Result<usize> {
        if workers.is_empty() {
            return Ok(0);
        }

        let mut pipe = ::redis::pipe();
        for &worker in workers {
            pipe.hgetall(worker_metrics_key(&self.config.pool, worker));
        }

        let mut conn = self.conn_mgr.clone();
        let results: Vec<HashMap<String, String>> = pipe
            .query_async(&mut conn)
            .await
            .context("Valkey DataLayer hydration HGETALL pipeline failed")?;

        let mut hydrated = 0usize;
        for (&worker, fields) in workers.iter().zip(results) {
            if fields.is_empty() {
                continue;
            }
            let mut applied_worker = false;
            if let (Some(kv_str), Some(ts_str)) = (fields.get("kv_used"), fields.get("kv_used_ts"))
                && let (Ok(blocks), Ok(ts)) = (kv_str.parse::<u64>(), ts_str.parse::<u64>())
            {
                writer.set_kv_used_blocks(worker, blocks, ts);
                applied_worker = true;
            }
            for (k, v) in &fields {
                let Some(metric_name) = k.strip_prefix("m:") else {
                    continue;
                };
                let ts_key = format!("t:{metric_name}");
                let Some(ts) = fields.get(&ts_key).and_then(|s| s.parse::<u64>().ok()) else {
                    continue;
                };
                let Ok(value) = v.parse::<f64>() else {
                    continue;
                };
                if value.is_finite() {
                    writer.set_custom_metric_by_name(worker, metric_name, value, ts, false);
                    applied_worker = true;
                }
            }
            if applied_worker {
                hydrated += 1;
            }
        }
        writer.flush();
        Ok(hydrated)
    }

    /// Publishes one router replica's current `WorkerLoadTotals` with a short TTL so
    /// a crashed router's load expires automatically.
    pub async fn publish_router_loads(&self, router_id: u64, snap: &PoolSnapshot) -> Result<()> {
        let key = router_load_key(&self.config.pool, router_id);
        let index_key = router_load_index_key(&self.config.pool);
        let ttl_ms = self.config.router_load_ttl.as_millis().max(1) as i64;
        let now_ms = now_epoch_ms();
        let expires_ms = now_ms.saturating_add(ttl_ms as u64) as f64;

        let mut pipe = ::redis::pipe();
        pipe.atomic();
        pipe.del(&key);

        let mut wrote_any = false;
        if let Some(loads) = snap.loads.as_deref() {
            let pairs: Vec<(String, String)> = snap
                .workers
                .iter()
                .zip(loads.iter())
                .map(|(&w, &l)| (format_worker_field(w), pack_load_totals(l)))
                .collect();
            if !pairs.is_empty() {
                pipe.hset_multiple(&key, &pairs);
                pipe.pexpire(&key, ttl_ms);
                pipe.zadd(&index_key, router_id, expires_ms);
                wrote_any = true;
            }
        }
        if !wrote_any {
            pipe.zrem(&index_key, router_id);
        }
        pipe.zrembyscore(
            &index_key,
            f64::NEG_INFINITY,
            now_ms.saturating_sub(1) as f64,
        );

        let mut conn = self.conn_mgr.clone();
        let _: () = pipe
            .query_async(&mut conn)
            .await
            .context("Valkey publish_router_loads failed")?;
        Ok(())
    }

    /// Spawns a background task mirroring `handle`'s load column to Valkey on updates
    /// and on `load_mirror_interval` heartbeats (keeping the TTL alive at 0 QPS).
    pub fn spawn_load_mirror(
        &self,
        router_id: u64,
        mut handle: PoolStateHandle,
        cancel: CancellationToken,
    ) -> JoinHandle<()> {
        let store = self.clone();
        let interval = self.config.load_mirror_interval;
        tokio::spawn(async move {
            let mut ticker = tokio::time::interval(interval);
            ticker.set_missed_tick_behavior(tokio::time::MissedTickBehavior::Skip);
            loop {
                tokio::select! {
                    biased;
                    _ = cancel.cancelled() => break,
                    res = handle.changed() => match res {
                        Ok(snap) => {
                            if let Err(err) = store.publish_router_loads(router_id, &snap).await {
                                tracing::trace!(%err, router_id, "Valkey load mirror write failed");
                            }
                        }
                        Err(_) => break,
                    },
                    _ = ticker.tick() => {
                        let snap = handle.latest();
                        if let Err(err) = store.publish_router_loads(router_id, &snap).await {
                            tracing::trace!(%err, router_id, "Valkey load mirror heartbeat failed");
                        }
                    }
                }
            }
        })
    }

    /// Reads and sums `WorkerLoadTotals` across all non-expired router replicas in this pool.
    pub async fn read_cluster_loads(&self) -> Result<HashMap<WorkerWithDpRank, WorkerLoadTotals>> {
        let index_key = router_load_index_key(&self.config.pool);
        let now_ms = now_epoch_ms() as f64;
        let mut conn = self.conn_mgr.clone();
        let router_ids: Vec<u64> = conn
            .zrangebyscore(&index_key, now_ms, f64::INFINITY)
            .await
            .context("Valkey read_cluster_loads ZRANGEBYSCORE failed")?;
        if router_ids.is_empty() {
            return Ok(HashMap::new());
        }

        let mut pipe = ::redis::pipe();
        for &router_id in &router_ids {
            pipe.hgetall(router_load_key(&self.config.pool, router_id));
        }
        let per_router: Vec<HashMap<String, String>> = pipe
            .query_async(&mut conn)
            .await
            .context("Valkey read_cluster_loads HGETALL pipeline failed")?;

        let mut totals: HashMap<WorkerWithDpRank, WorkerLoadTotals> = HashMap::new();
        for fields in per_router {
            for (k, v) in fields {
                let Some(worker) = parse_worker_field(&k) else {
                    continue;
                };
                let Some(load) = unpack_load_totals(&v) else {
                    continue;
                };
                let entry = totals.entry(worker).or_default();
                entry.active_requests = entry.active_requests.saturating_add(load.active_requests);
                entry.active_prefill_tokens = entry
                    .active_prefill_tokens
                    .saturating_add(load.active_prefill_tokens);
                entry.active_decode_blocks = entry
                    .active_decode_blocks
                    .saturating_add(load.active_decode_blocks);
            }
        }
        Ok(totals)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use dynamo_router_data_layer::DataLayer;
    use dynamo_router_protocol::worker::WorkerCapacity;

    fn cap() -> WorkerCapacity {
        WorkerCapacity::new(Some(1024), Some(512)).with_max_num_seqs(Some(16))
    }

    fn valkey_test_url() -> Option<String> {
        std::env::var("VALKEY_URL")
            .ok()
            .or_else(|| std::env::var("REDIS_URL").ok())
            .filter(|s| !s.is_empty())
    }

    #[test]
    fn url_normalization_handles_valkey_and_redis_schemes() {
        assert_eq!(
            normalize_redis_url("valkey://127.0.0.1:6379/0"),
            "redis://127.0.0.1:6379/0"
        );
        assert_eq!(
            normalize_redis_url("valkeys://cache.internal:6380"),
            "rediss://cache.internal:6380"
        );
        assert_eq!(
            normalize_redis_url("redis://localhost:6379"),
            "redis://localhost:6379"
        );
    }

    #[test]
    fn pubsub_frame_and_key_helpers_round_trip() {
        let frame = encode_frame(42, b"hello");
        assert_eq!(
            decode_frame(&frame),
            Some((42, Bytes::from_static(b"hello")))
        );
        assert_eq!(decode_frame(&[1, 2, 3]), None);

        let w = WorkerWithDpRank::new(7, 2);
        assert_eq!(
            worker_metrics_key("qwen-prefill", w),
            "dyn:{qwen-prefill}:wmetrics:7:2"
        );
        assert_eq!(
            router_load_key("qwen-prefill", 99),
            "dyn:{qwen-prefill}:rload:99"
        );
        assert_eq!(parse_worker_field(&format_worker_field(w)), Some(w));

        let load = WorkerLoadTotals {
            active_requests: 5,
            active_prefill_tokens: 4096,
            active_decode_blocks: 32,
        };
        assert_eq!(unpack_load_totals(&pack_load_totals(load)), Some(load));
    }

    #[tokio::test]
    async fn redis_replica_bus_syncs_data_layer_across_two_routers() {
        let Some(url) = valkey_test_url() else {
            return;
        };
        let prefix = format!("dyn:test:bus:{}", rand::random::<u64>());
        let bus_a = RedisReplicaBus::connect(
            &url,
            RedisReplicaBusConfig {
                key_prefix: prefix.clone(),
                ..Default::default()
            },
        )
        .await
        .expect("connect bus A");
        let bus_b = RedisReplicaBus::connect(
            &url,
            RedisReplicaBusConfig {
                key_prefix: prefix,
                ..Default::default()
            },
        )
        .await
        .expect("connect bus B");
        assert_ne!(bus_a.replica_id(), bus_b.replica_id());

        let (writer_a, _handle_a) = DataLayer::channel();
        let (writer_b, mut handle_b) = DataLayer::channel();
        let w1 = WorkerWithDpRank::new(1, 0);
        let w2 = WorkerWithDpRank::new(2, 0);
        writer_a.set_workers(vec![(w1, cap()), (w2, cap())]);
        writer_b.set_workers(vec![(w1, cap()), (w2, cap())]);
        writer_a.flush();
        writer_b.flush();

        let _rep_a = writer_a
            .attach_replica_bus(&bus_a, "pool-a")
            .expect("attach A");
        let _rep_b = writer_b
            .attach_replica_bus(&bus_b, "pool-a")
            .expect("attach B");
        bus_a
            .wait_topic_subscribed("pool-a", Duration::from_secs(2))
            .await
            .expect("bus A subscribed");
        bus_b
            .wait_topic_subscribed("pool-a", Duration::from_secs(2))
            .await
            .expect("bus B subscribed");

        let pen_a = writer_a.register_metric("est_wait_ms");
        let pen_b = handle_b.resolve_or_register_metric("est_wait_ms");
        writer_a.set_custom_metric(w1, pen_a, 123.5, 50_000, true);
        writer_a.set_kv_used_blocks(w1, 88, 50_001);

        let deadline = tokio::time::Instant::now() + Duration::from_secs(3);
        loop {
            let snap = handle_b.latest();
            if snap.metric_value(w1, pen_b).map(|s| s.value) == Some(123.5)
                && snap.get(w1).and_then(|r| r.kv_used_blocks()) == Some(88)
            {
                break;
            }
            tokio::time::timeout_at(deadline, handle_b.changed())
                .await
                .expect("timed out waiting for Valkey Pub/Sub convergence")
                .expect("handle B open");
        }

        bus_a.close();
        bus_b.close();
    }

    #[tokio::test]
    async fn redis_data_layer_store_lww_hydrate_and_cluster_load_ttl() {
        let Some(url) = valkey_test_url() else {
            return;
        };
        let pool = format!("test-pool-{}", rand::random::<u64>());
        let store = RedisDataLayerStore::connect(
            &url,
            RedisDataLayerConfig {
                pool,
                worker_metrics_ttl: Duration::from_secs(10),
                router_load_ttl: Duration::from_millis(400),
                load_mirror_interval: Duration::from_millis(100),
            },
        )
        .await
        .expect("connect store");

        let w1 = WorkerWithDpRank::new(1, 0);
        let w2 = WorkerWithDpRank::new(2, 0);

        // 1. Atomic Lua LWW: newer timestamp wins, stale timestamp is rejected.
        let batch1 = WorkerMetricBatch::new(w1, 10_000)
            .with_kv_used_blocks(Some(40))
            .push_metric("est_wait_ms", 15.0)
            .push_metric("penalty_ms", 5.0);
        assert_eq!(store.write_worker_batch(&batch1).await.unwrap(), 3);

        let stale = WorkerMetricBatch::new(w1, 9_000)
            .with_kv_used_blocks(Some(999))
            .push_metric("est_wait_ms", 999.0);
        assert_eq!(store.write_worker_batch(&stale).await.unwrap(), 0);

        let newer = WorkerMetricBatch::new(w1, 12_000).push_metric("est_wait_ms", 2.5);
        assert_eq!(store.write_worker_batch(&newer).await.unwrap(), 1);

        // 2. Cold-start hydration into a brand-new DataLayer.
        let (fresh_writer, fresh_handle) = DataLayer::channel();
        fresh_writer.set_workers(vec![(w1, cap()), (w2, cap())]);
        fresh_writer.flush();

        let hydrated = store.hydrate(&fresh_writer, &[w1, w2]).await.unwrap();
        assert_eq!(hydrated, 1);

        let snap = fresh_handle.latest();
        let row = snap.get(w1).unwrap();
        assert_eq!(row.kv_used_blocks(), Some(40));
        assert_eq!(row.metric_by_name("est_wait_ms").unwrap().value, 2.5);
        assert_eq!(row.metric_by_name("penalty_ms").unwrap().value, 5.0);

        // 3. Per-router load summing + automatic crash TTL expiry.
        let (w_r1, h_r1) = DataLayer::channel();
        let (w_r2, h_r2) = DataLayer::channel();
        w_r1.set_workers(vec![(w1, cap()), (w2, cap())]);
        w_r2.set_workers(vec![(w1, cap()), (w2, cap())]);
        w_r1.update_loads(&[(
            w1,
            WorkerLoadTotals {
                active_requests: 3,
                active_prefill_tokens: 300,
                active_decode_blocks: 6,
            },
        )]);
        w_r2.update_loads(&[(
            w1,
            WorkerLoadTotals {
                active_requests: 4,
                active_prefill_tokens: 500,
                active_decode_blocks: 10,
            },
        )]);
        w_r1.flush();
        w_r2.flush();

        store
            .publish_router_loads(101, &h_r1.latest())
            .await
            .unwrap();
        store
            .publish_router_loads(202, &h_r2.latest())
            .await
            .unwrap();

        let summed = store.read_cluster_loads().await.unwrap();
        assert_eq!(
            summed.get(&w1),
            Some(&WorkerLoadTotals {
                active_requests: 7,
                active_prefill_tokens: 800,
                active_decode_blocks: 16,
            })
        );

        // Simulate router 101 crashing while router 202 keeps heartbeating.
        tokio::time::sleep(Duration::from_millis(250)).await;
        store
            .publish_router_loads(202, &h_r2.latest())
            .await
            .unwrap();
        tokio::time::sleep(Duration::from_millis(250)).await;

        let after_crash = store.read_cluster_loads().await.unwrap();
        assert_eq!(
            after_crash.get(&w1),
            Some(&WorkerLoadTotals {
                active_requests: 4,
                active_prefill_tokens: 500,
                active_decode_blocks: 10,
            })
        );
    }
}
