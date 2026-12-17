"""Summarize recorded control ticks or replay cached ACT predictions on a 30 Hz clock."""

import argparse
import json
import math
from collections import Counter
from itertools import groupby
from pathlib import Path

import numpy as np

from .arm_controller import limit_command
from .config import JOINT_COUNT, JOINT_SPEEDS, PERIOD, MODEL_DEFAULTS, PARAMETERS, load_yaml, validate_execution
from .trajectory import ActionSchedule, StartupRetry


def percentiles(values):
    if not values:
        return None
    return dict(zip(("p50", "p95", "p99", "max"), np.percentile(values, [50, 95, 99, 100]).tolist()))


def timing(results):
    names = set().union(*(r.get("timings", {}) for r in results))
    return {
        "requests": len(results),
        "first_roundtrip_ms": results[0].get("roundtrip_ms") if results else None,
        "roundtrip_ms": percentiles([r["roundtrip_ms"] for r in results if r.get("roundtrip_ms") is not None]),
        "model_ms": percentiles([r["model_ms"] for r in results if r.get("model_ms") is not None]),
        "stages": {k: percentiles([r["timings"][k] for r in results if k in r.get("timings", {})])
                   for k in sorted(names)},
    }


def observation_stats(events, results, ticks):
    """Match accepted requests only, excluding discarded and late replies."""
    accepted = {(e["generation"], e["request_id"]) for e in results
                if "generation" in e and "request_id" in e}
    requests = [e for e in events if e["kind"] == "request"
                and (e.get("generation"), e.get("request_id")) in accepted]
    if not requests:
        return {}
    offsets = [e["feedback_offsets_ns"] for e in requests if e.get("feedback_offsets_ns")]
    measurements = [e.get("measured_positions", e.get("positions", [])) for e in requests]
    measured = [q[JOINT_COUNT] for q in measurements if len(q) > JOINT_COUNT]
    deltas = [max(abs(a - b) for a, b in zip(t["target"][:JOINT_COUNT], t["current"]))
              for t in ticks if t.get("current")]
    return {
        "observation_age_ms": percentiles([e["age_ms"] for e in requests if "age_ms" in e]),
        "max_camera_joint_ms": max((abs(o[0]) / 1e6 for o in offsets), default=None),
        "max_camera_gripper_ms": max((abs(o[1]) / 1e6 for o in offsets if len(o) > 1), default=None),
        "measured_opening": [min(measured), max(measured)] if measured else None,
        "predicted_opening": percentiles([t["opening"] for t in ticks if t.get("opening") is not None]),
        "target_vs_measured_max_axis_rad": percentiles(deltas),
    }


def summarize(events):
    sent = {(e["session_id"], e["sequence"]): e for e in events if e["kind"] == "published"}
    ticks = []
    for event in events:
        if event["kind"] != "tick":
            continue
        command = sent.get((event.get("session_id"), event.get("sequence")))
        if command:
            event = dict(event, command=command["command"], scale=command["scale"], sent_ns=command["stamp_ns"])
        ticks.append(event)
    results = [e for e in events if e["kind"] == "result" and e["status"] == "actions"]
    gaps = sum(e["kind"] == "idle" and e["reason"] == "gap" for e in events)
    report = {
        **timing(results),
        "stops": [e["reason"] for e in events if e["kind"] == "end"],
        "tick_count": len(ticks),
        "gaps": gaps if ticks else None,
        "responses": dict(Counter(e["status"] for e in events if e["kind"] == "result")),
        "feedback_restored": [
            {"generation": e["generation"], "elapsed_s": e["elapsed_s"]}
            for e in events if e["kind"] == "feedback_restored"
        ],
    }
    if ticks:
        report.update(observation_stats(events, results, ticks))
        report.update(motion_stats(ticks))
    return report


def motion_stats(ticks):
    jumps, changes, deviations, speeds, chunk_peaks = [], [], [], [], []
    longest = streak = 0
    previous = None
    reference_error = []
    last_switch_generation = None
    for e in ticks:
        q = np.array(e["target"][:JOINT_COUNT])
        if "command" in e:
            deviations.append(float(np.abs(q - e["command"]).max()))
        if "reference" in e:
            reference_error.append(float(np.abs(q - e["reference"][:JOINT_COUNT]).mean()))
        if previous is None or previous["generation"] != e["generation"]:
            streak = 0
        else:
            delta = float(np.abs(q - previous["target"][:JOINT_COUNT]).max())
            changes.append(delta)
            if previous["request_id"] != e["request_id"]:
                jumps.append(delta)
                chunk_peaks.append(delta)
                last_switch_generation = e["generation"]
            elif chunk_peaks and last_switch_generation == e["generation"]:
                chunk_peaks[-1] = max(chunk_peaks[-1], delta)
            if "command" in e and "command" in previous:
                dt = e["tick"] - previous["tick"]
                if "sent_ns" in e and "sent_ns" in previous:
                    dt = (e["sent_ns"] - previous["sent_ns"]) * 1e-9
                if dt > 0:
                    step = np.abs(np.array(e["command"]) - previous["command"])
                    speeds.append(float((step / (np.array(JOINT_SPEEDS) * min(PERIOD, dt))).max()))
        streak = streak + 1 if e.get("scale", 1) > 1 else 0
        longest = max(streak, longest)
        previous = e
    return {
        "switches": len(jumps),
        "switch_rad": percentiles(jumps),
        "chunk_peak_rad": percentiles(chunk_peaks),
        "all_steps_rad": percentiles(changes),
        "command_error_rad": percentiles(deviations),
        "velocity_fraction": percentiles(speeds),
        "limited_ticks": sum(e.get("scale", 1) > 1 for e in ticks),
        "longest_limited_run": longest,
        "tick_ms": percentiles([e["tick_ms"] for e in ticks if e.get("tick_ms") is not None]),
        "motion_rad": sum(changes),
        "reference_mae_rad": float(np.mean(reference_error)) if reference_error else None,
    }


def simulate(rows, params, delays):
    """Consume only observations available at each tick. Reset at episode boundaries."""
    for episode, group in groupby(rows, key=lambda r: r["episode"]):
        frames = {r["frame"]: r for r in group}
        if 0 not in frames or not delays:
            raise ValueError("Replay requires the first observation and a latency trace")
        labels = {r["frame"] + k + 1: q for r in frames.values() for k, q in enumerate(r["labels"])}
        schedule = ActionSchedule(params)
        previous = None
        last = -1
        pending = None
        used = -1
        # The last observation's labels run to the real end of the episode.
        for tick in range(max(frames) + len(frames[max(frames)]["labels"]) + 1):
            now = tick * PERIOD
            if tick in frames:
                latest = frames[tick]
            try:
                if pending and pending[0] == tick:
                    _, item, overlap = pending
                    pending = None
                    try:
                        schedule.accept(item["request_id"], item["frame"] * PERIOD, item["actions"], overlap, now)
                    except StartupRetry as exc:
                        yield {"kind": "result", "status": "discarded", "generation": episode, "error": str(exc)}
                sample = schedule.sample(now)
                if sample:
                    if previous is None:
                        previous = latest["positions"][:JOINT_COUNT]
                    dt = (tick - last) * PERIOD
                    previous, scale = limit_command(previous, sample.action[:JOINT_COUNT], dt,
                                                    params.get("velocity_scale", 0.25), params.get("velocity_limit_mode", "per_joint"))
                    yield {
                        "kind": "tick",
                        "tick": now,
                        "tick_ms": 1000 * PERIOD,
                        "generation": episode,
                        "target": sample.action,
                        "command": previous,
                        "scale": scale,
                        "request_id": sample.request_id,
                        "reference": labels[tick],
                    }
                    last = tick
                elif schedule.started:
                    yield {"kind": "idle", "reason": "gap", "generation": episode}
                if schedule.due and not pending and latest["frame"] > used:
                    used = latest["frame"]
                    delay = delays[(latest["request_id"] - 1) % len(delays)]
                    pending = (tick + max(1, math.ceil(delay / (1000 * PERIOD))), latest, schedule.requested())
            except ValueError as exc:
                yield {"kind": "end", "generation": episode, "reason": f"{episode}/{tick}: {exc}"}
                break


def load(path):
    return [json.loads(line) for line in path.read_text().splitlines() if line]


def benchmark(root, config_dir):
    # Historical T0–T5 files also contain hardware settings. Only the offline
    # simulator accepts those fields alongside model parameters.
    legacy = dict(velocity_scale=0.25, velocity_limit_mode="per_joint", control_enabled=False,
                  arm_command_mode="canfd", emergency_ack_timeout_s=2.0)
    configs = {f"T{i}": load_yaml(config_dir / f"t{i}.yaml", {**PARAMETERS, **legacy},
                                  {**MODEL_DEFAULTS, **legacy}, validate_execution) for i in range(6)}
    data = {name: load(root / f"{name}.jsonl") for name in ("T0", "T1", "T5")}
    validation = {name: load(root / f"validation_{name}.jsonl") for name in ("T1", "T5")}
    fp32, fp16 = validation["T1"], validation["T5"]
    if not fp32 or any(not rows for rows in data.values()):
        raise ValueError("Empty benchmark input")
    if [(r["episode"], r["frame"]) for r in fp32] != [(r["episode"], r["frame"]) for r in fp16]:
        raise ValueError("Validation samples differ")
    diff = np.abs(np.array([r["actions"] for r in fp16]) - np.array([r["actions"] for r in fp32]))
    report = {
        "recorded": {k: timing(v) for k, v in data.items()},
        "validation": {k: timing(v) for k, v in validation.items()},
        "fp16_max_joint_rad": float(diff[:, :, :7].max()),
        "fp16_max_gripper": float(diff[:, :, 7].max()),
        "episodes": sorted({r["episode"] for r in fp32}),
        "simulation": {},
    }
    report["fp32_error_by_step"] = {}
    for step in (1, 5, 10, 15, 21, 30, 50):
        error = np.abs([np.subtract(r["actions"][step - 1], r["labels"][step - 1])
                        for r in fp32 if len(r["labels"]) >= step])
        if len(error):
            report["fp32_error_by_step"][step] = {
                "samples": len(error), "joint_mae_rad": float(error[:, :7].mean()),
                "gripper_mae": float(error[:, 7].mean()),
            }
    # Hold the latency trace fixed across all scheduling / limiting comparisons.
    delays = [r["roundtrip_ms"] for r in data["T1"]]
    runs = {}
    stopped = set()
    for name, params in configs.items():
        rows = fp16 if params["torch_precision"] == "fp16" else fp32
        events = list(simulate(rows, params, delays))
        report["simulation"][name] = summarize(events)
        runs[name] = events
        stopped.update(e["generation"] for e in events if e["kind"] == "end")
    # Compare identical complete episodes, without hiding early terminations in the full report.
    report["complete_episodes"] = sorted(set(report["episodes"]) - stopped)
    report["matched"] = {
        k: summarize([e for e in events if e["generation"] not in stopped])
        for k, events in runs.items()
    }
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("path", type=Path, help="Recording session or directory of cached benchmark files")
    parser.add_argument("--benchmark", action="store_true")
    parser.add_argument("--config-dir", type=Path, help="Directory containing t0.yaml through t5.yaml")
    args = parser.parse_args()
    if args.benchmark != (args.config_dir is not None):
        parser.error("Use --benchmark and --config-dir together")
    if args.benchmark:
        report = benchmark(args.path, args.config_dir.expanduser().resolve())
    else:
        report = summarize(load(args.path / "diagnostics/events.jsonl"))
    print(json.dumps(report, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
