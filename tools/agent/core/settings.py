"""Shared paths, versions and model request limits for agent sessions."""

import os
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
API = Path(os.environ.get("EMBODIGRADE_API_DIR") or ROOT / "tools/agent/api").expanduser().resolve()
HARNESS_VERSION = "1.0.0"

# Model requests through the host proxy.
MODEL_REQUEST_RETRIES = 50
MODEL_RETRY_DELAY_S = 1
MODEL_TRANSIENT_ERROR_MAX_DELAY_S = 15
MODEL_RATE_LIMIT_MAX_DELAY_S = 60
MODEL_VERSION_MISMATCH_MAX_RETRIES = 50
MODEL_VERSION_MISMATCH_RETRY_DELAY_S = 1
EMPTY_REFUSAL_MAX_RETRIES = 20
EMPTY_REFUSAL_RETRY_DELAY_S = 1
MODEL_STREAM_IDLE_S = 300
# Shared visual context budget, including any explicit reference images.
RESPONSES_IMAGE_LIMIT = 50
MODEL_REQUEST_TIMEOUT_S = 600
# The proxy retries inside one CLI request and hands over only complete replies, so CLI-side
# request and stream timeouts must outlast every proxy attempt.
CLI_REQUEST_TIMEOUT_S = (
    (MODEL_REQUEST_RETRIES + 1) * MODEL_REQUEST_TIMEOUT_S
    + MODEL_REQUEST_RETRIES * MODEL_RATE_LIMIT_MAX_DELAY_S
    + 60
)

# Default for evaluation sessions whose harness exposes a context window.
CONTEXT_WINDOW_TOKENS = 200_000
MAX_OUTPUT_TOKENS = 64_000
DSH_MAX_OUTPUT_TOKENS = 64_000
