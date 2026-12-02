#!/bin/bash
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

# Serve a robot action policy over the OpenPI WebSocket protocol
# (/v1/realtime/robot/openpi), wire-compatible with `vllm serve --omni`.

set -e
trap 'echo Cleaning up...; kill 0' EXIT

SCRIPT_DIR="$(dirname "$(readlink -f "$0")")"
source "$SCRIPT_DIR/../../../common/gpu_utils.sh"
source "$SCRIPT_DIR/../../../common/launch_utils.sh"

MODEL="nvidia/Cosmos3-Nano-Policy-DROID"
# The policy's vLLM-Omni deploy config; it must provide policy_server_config.
DEPLOY_CONFIG=""

# Parse command line arguments
EXTRA_ARGS=()
while [[ $# -gt 0 ]]; do
    case $1 in
        --model)
            MODEL="$2"
            shift 2
            ;;
        --deploy-config)
            DEPLOY_CONFIG="$2"
            shift 2
            ;;
        *)
            EXTRA_ARGS+=("$1")
            shift
            ;;
    esac
done

if [[ -z "$DEPLOY_CONFIG" ]]; then
    # Default: the Cosmos3 DROID policy config that ships with vLLM-Omni.
    DEPLOY_CONFIG="$(python -c 'import os, vllm_omni; print(os.path.join(os.path.dirname(vllm_omni.__file__), "deploy", "cosmos3_policy_droid.yaml"))')"
fi

HTTP_PORT="${DYN_HTTP_PORT:-8000}"
print_launch_banner --no-curl "Launching vLLM-Omni OpenPI robot policy" "$MODEL" "$HTTP_PORT"
print_curl_footer <<TEST
  # /v1/realtime/robot/openpi is a WebSocket endpoint that speaks the OpenPI
  # protocol (binary MessagePack frames). Point an OpenPI policy client at:
  #   ws://localhost:${HTTP_PORT}/v1/realtime/robot/openpi
  # Cosmos3 policies need the cosmos-framework source on PYTHONPATH:
  #   https://github.com/NVIDIA/cosmos-framework
TEST

python -m dynamo.frontend &

echo "Starting Omni OpenPI worker..."
# --openpi serves a ModelType.Actions bidirectional endpoint: one stream per
# robot connection, running vLLM-Omni's own OpenPI connection handler.
DYN_SYSTEM_PORT=${DYN_SYSTEM_PORT:-8081} \
    python -m dynamo.vllm.omni \
    --openpi \
    --model "$MODEL" \
    --stage-configs-path "$DEPLOY_CONFIG" \
    "${EXTRA_ARGS[@]}" &

# Exit on first worker failure; kill 0 in the EXIT trap tears down the rest
wait_any_exit
