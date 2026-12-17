import pytest

from lerobot_infer.analyze_inference import simulate, summarize
from lerobot_infer.config import PARAMETERS


def test_legacy_log_has_no_measured_control_gaps():
    report = summarize([{"kind": "result", "status": "actions", "roundtrip_ms": 5.0}])
    assert report["requests"] == 1
    assert report["gaps"] is None


def test_feedback_recovery_before_first_command():
    report = summarize([
        dict(kind="end", generation=3, reason="RM75 joint feedback stale or invalid"),
        dict(kind="feedback_restored", generation=3, elapsed_s=3.5),
    ])
    assert report["feedback_restored"] == [dict(generation=3, elapsed_s=3.5)]
    assert report["tick_count"] == 0


def test_observations_exclude_late_replies_and_match_generation():
    events = [
        dict(kind="request", generation=1, request_id=1, feedback_offsets_ns=[-8000000, 9000000],
             positions=[0.0] * 8, age_ms=40.0),
        dict(kind="result", generation=1, request_id=1, status="late"),
        dict(kind="request", generation=2, request_id=1, feedback_offsets_ns=[-1500000, 3000000],
             positions=[0.0] * 7 + [0.24], age_ms=10.0),
        dict(kind="result", generation=2, request_id=1, status="actions"),
        dict(kind="tick", generation=2, request_id=1, target=[0.1] * 7 + [0.8],
             current=[0.0] * 7, command=[0.01] * 7, opening=0.8, scale=10.0),
    ]
    report = summarize(events)
    assert report["max_camera_joint_ms"] == 1.5
    assert report["max_camera_gripper_ms"] == 3.0
    assert report["observation_age_ms"]["max"] == 10.0
    assert report["measured_opening"] == [0.24, 0.24]
    assert report["predicted_opening"]["p50"] == 0.8
    assert report["target_vs_measured_max_axis_rad"]["max"] == 0.1


def test_replay_does_not_join_episodes_or_hide_peaks():
    block = [[0.0] * 7] * 50
    rows = [
        {"episode": episode, "frame": f, "request_id": f + 1, "positions": block[0],
         "actions": [[episode * 0.1 + f / 20] * 7] * 50, "labels": block[:30 - f]}
        for episode in (1, 2) for f in range(0, 30, 5)
    ]
    params = dict(PARAMETERS, execution_mode="timestamp")
    report = summarize(list(simulate(rows, params, [130])))
    assert report["gaps"] == 0 and not report["stops"]
    assert report["switch_rad"]["max"] == pytest.approx(0.25)
    assert report["chunk_peak_rad"]["max"] == pytest.approx(0.25)
    assert report["limited_ticks"] > 0
    assert report["velocity_fraction"]["max"] <= 0.25 + 1e-10
    assert report["reference_mae_rad"] > 0


def test_published_actions_are_matched_only_with_their_own_session():
    tick = dict(kind="tick", target=[0.4] * 7, sequence=1, generation=1, request_id=1, tick=0.)
    report = summarize([dict(tick, session_id=1)])
    assert report["command_error_rad"] is None
    event = dict(kind="published", session_id=2, sequence=1, command=[0.15] * 7, scale=2., stamp_ns=100)
    report = summarize([dict(tick, session_id=1), dict(tick, session_id=2, generation=2), event])
    assert report["limited_ticks"] == 1 and report["command_error_rad"]["max"] == 0.25
