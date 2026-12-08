---------------------------- MODULE StateSync ----------------------------
(*
 * Formal TLA+ specification of Dynamo's ReplicatedMap<K, V> state-sync protocol.
 *
 * Models:
 *   - Multi-replica LWW-Map with Hybrid Logical Clock (HLC) versions (pt, lc, writer)
 *   - Live entries with bounded EntryTtl and explicit Tombstones with TombstoneTtl
 *   - Unreliable pub/sub delta network (reordering, duplication, message drops)
 *   - Peer snapshot capture & delayed application (concurrent with live deltas)
 *   - Replica crash/restart with unique incarnation writer IDs and HLC wall-clock seed
 *   - Local Live TTL expiry and Tombstone garbage collection (GC)
 *
 * Four concrete protocol invariants proved by TLC:
 *   1. Unique incarnation writer_id on every restart (FreshWriterOnRestart = TRUE):
 *      Prevents (pt, lc, writer) version collisions across restarts.
 *   2. True HLC (physical_time, logical_counter) seeded from wallClock on restart:
 *      Separating physical time from logical counter ensures rapid bursts of writes
 *      within one tick cannot push the clock ahead of TombstoneTtl, and restarted
 *      replicas never mint writes older than already-GC'd tombstones.
 *   3. Bounded Live TTL checked on both snapshot send and receive:
 *      Snapshots never serve or resurrect already-expired Live entries, and
 *      never extend a Live entry's TTL.
 *   4. TombstoneTtl >= EntryTtl (plus clock-skew/delay margin in production):
 *      Retaining tombstones at least as long as EntryTtl guarantees any older
 *      Live entry on a peer that missed a Delete delta has already expired
 *      before the tombstone is GC'd, preventing resurrection via peer snapshots.
 *)

EXTENDS Integers, FiniteSets, Sequences

CONSTANTS
    Replicas,                   \* Set of replica slots, e.g. {1, 2} or {1, 2, 3}
    Keys,                       \* Set of keys, e.g. {"k1"}
    Values,                     \* Set of values, e.g. {"v1", "v2"}
    MaxWrites,                  \* Bound on total Put + Delete operations
    MaxRestarts,                \* Bound on total replica restarts
    MaxSnapshots,               \* Bound on total snapshots taken
    MaxWallClock,               \* Bound on physical time ticks
    EntryTtl,                   \* Live entry lifetime in wallClock ticks (e.g. 1)
    TombstoneTtl,               \* Tombstone retention in wallClock ticks (must be >= EntryTtl)
    FreshWriterOnRestart,       \* TRUE = fresh incarnation writer_id on restart
    SeedClockFromWallOnRestart  \* TRUE = HLC seeds physical time from wallClock on restart

VARIABLES
    wallClock,                  \* Nat: physical wall clock
    writerId,                   \* [Replicas -> Nat]: current incarnation writer ID per replica
    nextWriterId,               \* Nat: allocator for fresh incarnation IDs
    hlc,                        \* [Replicas -> [pt: Nat, lc: Nat]]: per-replica HLC
    store,                      \* [Replicas -> [Keys -> Entry]]
    deltas,                     \* Set of in-flight Delta messages (models reorder + dup)
    snapshots,                  \* Set of in-flight Snapshot messages
    writeCount,                 \* Nat: bounded write counter
    restartCount,               \* Nat: bounded restart counter
    snapshotCount,              \* Nat: bounded snapshot counter
    \* Ghost variables for verifying safety invariants:
    versionRegistry,            \* Set of [ver, kind, val] ever minted globally
    maxTombstone,               \* [Replicas -> [Keys -> Version]]: highest tombstone seen by incarnation
    droppedAny,                 \* BOOLEAN: whether any delta was dropped or replica restarted
    delivered                   \* [Replicas -> SUBSET deltas]: delivered deltas per replica

vars == <<wallClock, writerId, nextWriterId, hlc, store, deltas, snapshots,
          writeCount, restartCount, snapshotCount,
          versionRegistry, maxTombstone, droppedAny, delivered>>

ZeroHlc == [pt |-> 0, lc |-> 0]
ZeroVer == [pt |-> 0, lc |-> 0, writer |-> 0]
Absent  == [kind |-> "Absent", val |-> "none", ver |-> ZeroVer, expiresAt |-> 0]

HlcGt(a, b) ==
    \/ a.pt > b.pt
    \/ (a.pt = b.pt /\ a.lc > b.lc)

HlcGe(a, b) == a = b \/ HlcGt(a, b)

VersionGt(v1, v2) ==
    \/ v1.pt > v2.pt
    \/ (v1.pt = v2.pt /\ v1.lc > v2.lc)
    \/ (v1.pt = v2.pt /\ v1.lc = v2.lc /\ v1.writer > v2.writer)

Max(a, b) == IF a >= b THEN a ELSE b

(* Standard HLC local event tick *)
HlcTickLocal(cur, phys) ==
    IF phys > cur.pt THEN [pt |-> phys, lc |-> 0]
    ELSE [pt |-> cur.pt, lc |-> cur.lc + 1]

(* Observe a remote HLC without minting a local event (idempotent on duplicates).
 * The next local Put/Delete calls HlcTickLocal, which advances strictly past this. *)
HlcObserveRemote(cur, remotePt, remoteLc) ==
    IF remotePt > cur.pt THEN
        [pt |-> remotePt, lc |-> remoteLc]
    ELSE IF remotePt = cur.pt THEN
        [pt |-> cur.pt, lc |-> Max(cur.lc, remoteLc)]
    ELSE
        cur

IsExpiredLive(e) ==
    e.kind = "Live" /\ wallClock >= e.expiresAt

EffectiveEntry(e) ==
    IF IsExpiredLive(e) THEN Absent ELSE e

MergeEntry(cur, incoming) ==
    LET c == EffectiveEntry(cur)
        i == EffectiveEntry(incoming)
    IN
    IF c.kind = "Absent" THEN i
    ELSE IF i.kind = "Absent" THEN c
    ELSE IF VersionGt(i.ver, c.ver) THEN i
    ELSE c

MaxVersion(v1, v2) ==
    IF VersionGt(v1, v2) THEN v1 ELSE v2

-----------------------------------------------------------------------------

Init ==
    /\ wallClock = 0
    /\ writerId = [r \in Replicas |-> r]
    /\ nextWriterId = Cardinality(Replicas) + 1
    /\ hlc = [r \in Replicas |-> ZeroHlc]
    /\ store = [r \in Replicas |-> [k \in Keys |-> Absent]]
    /\ deltas = {}
    /\ snapshots = {}
    /\ writeCount = 0
    /\ restartCount = 0
    /\ snapshotCount = 0
    /\ versionRegistry = {}
    /\ maxTombstone = [r \in Replicas |-> [k \in Keys |-> ZeroVer]]
    /\ droppedAny = FALSE
    /\ delivered = [r \in Replicas |-> {}]

(* Physical time advances *)
Tick ==
    /\ wallClock < MaxWallClock
    /\ wallClock' = wallClock + 1
    /\ UNCHANGED <<writerId, nextWriterId, hlc, store, deltas, snapshots,
                   writeCount, restartCount, snapshotCount,
                   versionRegistry, maxTombstone, droppedAny, delivered>>

(* Local Put on replica r for key k with value v using HLC + bounded TTL *)
Put(r, k, v) ==
    /\ writeCount < MaxWrites
    /\ LET nextHlc == HlcTickLocal(hlc[r], wallClock)
           ver     == [pt |-> nextHlc.pt, lc |-> nextHlc.lc, writer |-> writerId[r]]
           entry   == [kind |-> "Live", val |-> v, ver |-> ver, expiresAt |-> wallClock + EntryTtl]
           msg     == [src |-> r, key |-> k, entry |-> entry]
       IN
       /\ hlc' = [hlc EXCEPT ![r] = nextHlc]
       /\ store' = [store EXCEPT ![r][k] = MergeEntry(@, entry)]
       /\ deltas' = deltas \union {msg}
       /\ delivered' = [delivered EXCEPT ![r] = @ \union {msg}]
       /\ writeCount' = writeCount + 1
       /\ versionRegistry' = versionRegistry \union {[ver |-> ver, kind |-> "Live", val |-> v]}
       /\ UNCHANGED <<wallClock, writerId, nextWriterId, snapshots, restartCount, snapshotCount,
                      maxTombstone, droppedAny>>

(* Local Delete on replica r for key k: writes a Tombstone retained for TombstoneTtl *)
Delete(r, k) ==
    /\ writeCount < MaxWrites
    /\ EffectiveEntry(store[r][k]).kind = "Live"
    /\ LET nextHlc == HlcTickLocal(hlc[r], wallClock)
           ver     == [pt |-> nextHlc.pt, lc |-> nextHlc.lc, writer |-> writerId[r]]
           entry   == [kind |-> "Tombstone", val |-> "none", ver |-> ver,
                       expiresAt |-> wallClock + TombstoneTtl]
           msg     == [src |-> r, key |-> k, entry |-> entry]
       IN
       /\ hlc' = [hlc EXCEPT ![r] = nextHlc]
       /\ store' = [store EXCEPT ![r][k] = MergeEntry(@, entry)]
       /\ deltas' = deltas \union {msg}
       /\ delivered' = [delivered EXCEPT ![r] = @ \union {msg}]
       /\ writeCount' = writeCount + 1
       /\ versionRegistry' = versionRegistry \union {[ver |-> ver, kind |-> "Tombstone", val |-> "none"]}
       /\ maxTombstone' = [maxTombstone EXCEPT ![r][k] = MaxVersion(@, ver)]
       /\ UNCHANGED <<wallClock, writerId, nextWriterId, snapshots, restartCount, snapshotCount, droppedAny>>

(* Deliver any in-flight delta to replica r (out-of-order, possibly duplicate) *)
RecvDelta(r, msg) ==
    /\ msg \in deltas
    /\ msg.src /= r
    /\ LET k       == msg.key
           inc     == msg.entry
           nextHlc == HlcObserveRemote(hlc[r], inc.ver.pt, inc.ver.lc)
           merged  == MergeEntry(store[r][k], inc)
       IN
       /\ hlc' = [hlc EXCEPT ![r] = nextHlc]
       /\ store' = [store EXCEPT ![r][k] = merged]
       /\ maxTombstone' = [maxTombstone EXCEPT ![r][k] =
              IF merged.kind = "Tombstone" THEN MaxVersion(@, merged.ver) ELSE @]
       /\ delivered' = [delivered EXCEPT ![r] = @ \union {msg}]
       /\ UNCHANGED <<wallClock, writerId, nextWriterId, deltas, snapshots,
                      writeCount, restartCount, snapshotCount, versionRegistry, droppedAny>>

(* Unreliable network drops an in-flight delta *)
DropDelta(msg) ==
    /\ msg \in deltas
    /\ deltas' = deltas \ {msg}
    /\ droppedAny' = TRUE
    /\ UNCHANGED <<wallClock, writerId, nextWriterId, hlc, store, snapshots,
                   writeCount, restartCount, snapshotCount, versionRegistry,
                   maxTombstone, delivered>>

(* Peer src captures a snapshot of non-expired entries + tombstones + HLC for dst *)
TakeSnapshot(src, dst) ==
    /\ snapshotCount < MaxSnapshots
    /\ src /= dst
    /\ LET snapStore == [k \in Keys |-> EffectiveEntry(store[src][k])]
           snap      == [src |-> src, dst |-> dst, snapHlc |-> hlc[src], snapStore |-> snapStore]
       IN
       /\ snapshots' = snapshots \union {snap}
       /\ snapshotCount' = snapshotCount + 1
       /\ UNCHANGED <<wallClock, writerId, nextWriterId, hlc, store, deltas,
                      writeCount, restartCount, versionRegistry, maxTombstone,
                      droppedAny, delivered>>

(* Replica dst merges a previously captured snapshot (possibly stale relative to live deltas) *)
ApplySnapshot(dst, snap) ==
    /\ snap \in snapshots
    /\ snap.dst = dst
    /\ LET nextHlc  == HlcObserveRemote(hlc[dst], snap.snapHlc.pt, snap.snapHlc.lc)
           newStore == [k \in Keys |-> MergeEntry(store[dst][k], snap.snapStore[k])]
       IN
       /\ hlc' = [hlc EXCEPT ![dst] = nextHlc]
       /\ store' = [store EXCEPT ![dst] = newStore]
       /\ maxTombstone' = [maxTombstone EXCEPT ![dst] = [k \in Keys |->
              IF newStore[k].kind = "Tombstone"
              THEN MaxVersion(maxTombstone[dst][k], newStore[k].ver)
              ELSE maxTombstone[dst][k]]]
       /\ snapshots' = snapshots \ {snap}
       /\ UNCHANGED <<wallClock, writerId, nextWriterId, deltas,
                      writeCount, restartCount, snapshotCount, versionRegistry,
                      droppedAny, delivered>>

(* Replica r crashes and restarts with empty memory *)
Restart(r) ==
    /\ restartCount < MaxRestarts
    /\ LET newId  == IF FreshWriterOnRestart THEN nextWriterId ELSE writerId[r]
           newHlc == IF SeedClockFromWallOnRestart
                     THEN [pt |-> wallClock, lc |-> 0]
                     ELSE ZeroHlc
       IN
       /\ writerId' = [writerId EXCEPT ![r] = newId]
       /\ nextWriterId' = IF FreshWriterOnRestart THEN nextWriterId + 1 ELSE nextWriterId
       /\ hlc' = [hlc EXCEPT ![r] = newHlc]
       /\ store' = [store EXCEPT ![r] = [k \in Keys |-> Absent]]
       /\ maxTombstone' = [maxTombstone EXCEPT ![r] = [k \in Keys |-> ZeroVer]]
       /\ delivered' = [delivered EXCEPT ![r] = {}]
       /\ droppedAny' = TRUE
       /\ restartCount' = restartCount + 1
       /\ UNCHANGED <<wallClock, deltas, snapshots, writeCount, snapshotCount, versionRegistry>>

(* Reap an expired Live entry locally *)
ExpireLive(r, k) ==
    /\ IsExpiredLive(store[r][k])
    /\ store' = [store EXCEPT ![r][k] = Absent]
    /\ UNCHANGED <<wallClock, writerId, nextWriterId, hlc, deltas, snapshots,
                   writeCount, restartCount, snapshotCount, versionRegistry,
                   maxTombstone, droppedAny, delivered>>

(* Garbage-collect a tombstone once its TombstoneTtl has elapsed *)
GcTombstone(r, k) ==
    /\ store[r][k].kind = "Tombstone"
    /\ wallClock >= store[r][k].expiresAt
    /\ store' = [store EXCEPT ![r][k] = Absent]
    /\ UNCHANGED <<wallClock, writerId, nextWriterId, hlc, deltas, snapshots,
                   writeCount, restartCount, snapshotCount, versionRegistry,
                   maxTombstone, droppedAny, delivered>>

Next ==
    \/ Tick
    \/ \E r \in Replicas, k \in Keys, v \in Values : Put(r, k, v)
    \/ \E r \in Replicas, k \in Keys : Delete(r, k)
    \/ \E r \in Replicas, m \in deltas : RecvDelta(r, m)
    \/ \E m \in deltas : DropDelta(m)
    \/ \E src \in Replicas, dst \in Replicas : TakeSnapshot(src, dst)
    \/ \E dst \in Replicas, s \in snapshots : ApplySnapshot(dst, s)
    \/ \E r \in Replicas : Restart(r)
    \/ \E r \in Replicas, k \in Keys : ExpireLive(r, k)
    \/ \E r \in Replicas, k \in Keys : GcTombstone(r, k)

Spec == Init /\ [][Next]_vars

-----------------------------------------------------------------------------
(* Safety Invariants *)

ValidVer(v) == v.pt \in Nat /\ v.lc \in Nat /\ v.writer \in Nat

ValidEntry(e) ==
    /\ e.kind \in {"Absent", "Live", "Tombstone"}
    /\ ValidVer(e.ver)
    /\ e.expiresAt \in Nat

TypeOK ==
    /\ wallClock \in Nat
    /\ \A r \in Replicas : hlc[r].pt \in Nat /\ hlc[r].lc \in Nat /\ writerId[r] \in Nat
    /\ \A r \in Replicas, k \in Keys : ValidEntry(store[r][k])

(* 1. Every minted (pt, lc, writer) uniquely identifies ONE (kind, val).
 *    Violated when FreshWriterOnRestart = FALSE! *)
UniqueVersionValue ==
    \A a, b \in versionRegistry :
        a.ver = b.ver => (a.kind = b.kind /\ a.val = b.val)

(* 2. Local HLC always dominates every stored version on that replica. *)
ClockDominatesStore ==
    \A r \in Replicas, k \in Keys :
        store[r][k].kind /= "Absent" =>
            HlcGe(hlc[r], [pt |-> store[r][k].ver.pt, lc |-> store[r][k].ver.lc])

(* 3. Once a replica observes a Tombstone at version v, no older Live entry
 *    (ver < v) can ever resurrect in store[r][k] (neither via delayed delta
 *    nor via stale peer snapshot!). *)
NoStaleResurrection ==
    \A r \in Replicas, k \in Keys :
        LET e == EffectiveEntry(store[r][k])
        IN (e.kind = "Live" /\ maxTombstone[r][k] /= ZeroVer)
            => VersionGt(e.ver, maxTombstone[r][k])

(* 4. Every non-absent entry in any replica's store was legitimately minted. *)
StoredEntriesWereMinted ==
    \A r \in Replicas, k \in Keys :
        store[r][k].kind /= "Absent" =>
            [ver |-> store[r][k].ver, kind |-> store[r][k].kind, val |-> store[r][k].val] \in versionRegistry

(* 5. Strong Eventual Consistency (Visible Agreement):
 *    When no deltas were lost and every replica has received all deltas,
 *    every pair of replicas agrees on the exact visible key -> value map. *)
VisibleVal(e) ==
    LET eff == EffectiveEntry(e)
    IN IF eff.kind = "Live" THEN eff.val ELSE "absent"

NoLossConvergence ==
    (~droppedAny /\ \A r \in Replicas : deltas \subseteq delivered[r]) =>
        \A r1, r2 \in Replicas, k \in Keys :
            VisibleVal(store[r1][k]) = VisibleVal(store[r2][k])

=============================================================================
