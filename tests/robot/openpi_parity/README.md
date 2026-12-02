# OpenPI parity harness

Checks that Dynamo's `/v1/realtime/robot/openpi` endpoint behaves like the reference vLLM-Omni server for the same policy. It replays the same scripted OpenPI conversations against both servers and compares every server frame byte for byte.

## Run

Start the reference and the Dynamo deployment with the same model and deploy config, on different GPUs:

```bash
# Reference (GPU 1)
CUDA_VISIBLE_DEVICES=1 vllm serve nvidia/Cosmos3-Nano-Policy-DROID --omni --port 8091 \
  --deploy-config <vllm_omni>/deploy/cosmos3_policy_droid.yaml

# Dynamo (GPU 2)
CUDA_VISIBLE_DEVICES=2 examples/backends/vllm/launch/agg_omni_openpi.sh
```

Cosmos3 policies need the [cosmos-framework](https://github.com/NVIDIA/cosmos-framework) source on `PYTHONPATH` for both.

```bash
A=ws://127.0.0.1:8091/v1/realtime/robot/openpi   # reference
B=ws://127.0.0.1:8000/v1/realtime/robot/openpi   # Dynamo

# 1. Floor: the reference against itself. Any mismatch here is nondeterminism in the policy, not a Dynamo bug.
python -m tests.robot.openpi_parity.run_parity --a $A --b $A

# 2. Parity: 19 scenarios (add --skip-slow to drop the oversize and idle-close ones).
python -m tests.robot.openpi_parity.run_parity --a $A --b $B --report parity.json

# 3. Soak: seeded closed-loop robots; byte-identical replies and latency for each server.
python -m tests.robot.openpi_parity.soak --a $A --b $B --connections 4 --requests 125
```

Each mismatch is printed with a fingerprint (what differed, where) and mismatches are grouped by fingerprint, so one bug shows up as one group.

## Files

- `wire.py`: client-side OpenPI codec (MessagePack with openpi-client and legacy vLLM NumPy markers), independent of both servers.
- `scenarios.py`: the scripted conversations.
- `run_parity.py`: replay and diff.
- `soak.py`: seeded load and latency comparison.
