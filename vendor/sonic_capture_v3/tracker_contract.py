"""Pinned, dependency-free ScaleBFM runtime identity and ownership contract."""

from __future__ import annotations


SCALEBFM_MODEL = "ScaleBFM-M"
SCALEBFM_MODE = "WholeBody-14"
SCALEBFM_MODE_INDEX = 7
SCALEBFM_BODY_JOINT_COUNT = 29
SCALEBFM_FINGER_JOINT_COUNT = 0
SCALEBFM_HAND_CONTROL_OWNER = "handd"
# Five missed 50 Hz command periods are enough to prove that the body DDS
# publisher is no longer keeping up.  This value is shared by the live start
# gate and the persisted-take audit so neither can accept a stale success.
SCALEBFM_PUBLISH_MAX_AGE_S = 0.10
# IK runs on an isolated latest-frame worker.  The 50 Hz balance loop may use
# up to two frames of the six-frame prediction horizon, but never an older
# result.  Worker wall time is diagnostic; freshness/lag are the safety gate.
SCALEBFM_RETARGET_MAX_AGE_S = 0.12
SCALEBFM_RETARGET_MAX_FRAME_LAG = 2
SCALEBFM_RETARGET_MAX_WORKER_MS = 100.0
SCALEBFM_CHECKPOINT_SHA256 = (
    "88d5a79946c03ed25503f48b2af71d16290844ef066ca9b6c8fa8dc3837422e3"
)
SCALEBFM_COMMIT = "abd6f17c02fe0baabc14709feb8d9ea4959aa621"
SCALEBFM_TRANSFORMER_SHA256 = (
    "0f09be3a6c5a7396ef7f28ea8a5365b9c723bb896eb4da71cc8809c840dccdec"
)
SCALEBFM_G1_XML_SHA256 = (
    "3773fff8e969da20c9c76ad82666a08877be04f94676911d913f33e981149f4c"
)
