# lib/router/state-sync-core

`dynamo-state-sync-core` is the runtime-free leaf crate for router replica state synchronization. Both runtime-free router crates (`dynamo-session-affinity`, `dynamo-admission`, `dynamo-kv-router`) and transport backends (`dynamo-state-sync`, BYO stores) depend on it.

## Guardrails

- Never depend on `dynamo-runtime` or any other `dynamo-*` workspace crate.
- Keep `ReplicaBus::open_channel` synchronous so plugin construction (`RequestClassifierContext`) stays synchronous.
- `StateSyncHandle<T>` owns no replicated data table; consumers keep one local copy of their state.
- Preserve keyed `ReplicaOp::{Upsert, Delete}` metadata so key-value backends (such as Redis) can persist entries natively while pub/sub backends (ZMQ, NATS) broadcast the encoded payload.
- Preserve the TLA+-verified invariants in `specs/StateSync.tla` (fresh incarnation writer IDs, idempotent HLC `observe`, bounded TTL propagation, tombstone retention >= entry TTL).

## Test

```bash
cargo test -p dynamo-state-sync-core --lib
cargo clippy --locked --no-deps -p dynamo-state-sync-core --all-targets -- -D warnings
```
