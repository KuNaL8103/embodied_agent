"""Independent evaluation utilities, trace recording, and privileged-state client."""

from .hashing import (
    canonical_hash,
    configuration_hash,
    episode_identity,
    physical_state_hash,
    scenario_identity_hash,
)
from .trace import (
    EPISODE_SCHEMA_VERSION,
    TRACE_SCHEMA_VERSION,
    ControllerEvent,
    EpisodeRecord,
    EvaluationOutcome,
    SafetyEventRecord,
    TimingInfo,
    TraceRecorder,
    completed_episode_ids,
    load_trace_events,
    new_run_id,
)

__version__ = "0.1.0"

__all__ = [
    "EPISODE_SCHEMA_VERSION",
    "TRACE_SCHEMA_VERSION",
    "ControllerEvent",
    "EpisodeRecord",
    "EvaluationOutcome",
    "SafetyEventRecord",
    "TimingInfo",
    "TraceRecorder",
    "canonical_hash",
    "completed_episode_ids",
    "configuration_hash",
    "episode_identity",
    "load_trace_events",
    "new_run_id",
    "physical_state_hash",
    "scenario_identity_hash",
]
