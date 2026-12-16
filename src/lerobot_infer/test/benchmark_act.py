"""Replay recorded JPEGs or held-out frames through the actual worker, without ROS."""

import argparse
from dataclasses import fields
import json
import math
from pathlib import Path
from time import perf_counter, sleep

from lerobot_infer.config import IMAGE_KEY, load_config
from lerobot_infer.model import ModelSettings
from lerobot_infer.recording import read_history
from lerobot_infer.worker import Worker


def observations(args, checkpoint, steps):
    if args.session:
        root = args.session / "diagnostics"
        for event in map(json.loads, (root / "events.jsonl").read_text().splitlines()):
            if event["kind"] == "request":
                yield event, (root / event["jpeg"]).read_bytes(), read_history(root, event, steps)
        return

    import pyarrow.parquet as pq

    protocol = json.loads((checkpoint / "evaluation_protocol.json").read_text())
    # Resolve the actual parquet shard for each held-out episode.
    missing = set(protocol["eval_episodes"])
    for path in sorted(args.dataset.glob("data/*/*.parquet")):
        episode = pq.read_table(path, columns=["episode_index"])["episode_index"][0].as_py()
        if episode not in protocol["eval_episodes"]:
            continue
        missing.remove(episode)
        table = pq.read_table(path, columns=["episode_index", "observation.state", IMAGE_KEY, "action"])
        if len(set(table["episode_index"].to_pylist())) != 1:
            raise ValueError("This benchmark expects one episode per JPEG shard")
        for i in range(0, len(table), args.stride):
            # stride 只控制预测起点，相邻观测仍相差一帧。
            history = [dict(positions=table["observation.state"][j].as_py(),
                            jpeg=table[IMAGE_KEY][j].as_py()["bytes"])
                       for j in (max(0, k) for k in range(i - steps + 1, i))]
            yield dict(episode=episode, frame=i, positions=table["observation.state"][i].as_py(),
                       labels=table["action"].slice(i, 50).to_pylist()), table[IMAGE_KEY][i].as_py()["bytes"], history

    if missing:
        raise ValueError(f"Missing validation episodes: {sorted(missing)}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--session", type=Path)
    source.add_argument("--dataset", type=Path)
    parser.add_argument("--stride", type=int, default=5)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--idle-s", type=float, default=0.0, help="Idle after model warmup, before the first input")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if not 1 <= args.stride <= 50:
        parser.error("Choose a validation stride from 1 to 50")
    if not math.isfinite(args.idle_s) or args.idle_s < 0:
        parser.error("Idle time must be finite and nonnegative")
    path = args.config.expanduser().resolve()
    params = load_config(path, prediction_only=True)
    worker = Worker(params["worker_python"], ModelSettings(**{f.name: params[f.name] for f in fields(ModelSettings)}))
    try:
        ready = worker.outbox.get(timeout=params["model_startup_timeout_s"])
        if ready["kind"] != "ready" or ready["state_dim"] != 8 or ready["steps"] != 50:
            raise RuntimeError(ready)
        print(ready, flush=True)
        with args.output.open("x") as out:
            samples = observations(args, Path(ready["model_path"]), ready["n_obs_steps"])
            for rid, (event, jpeg, history) in enumerate(samples, 1):
                if rid == 1 and args.idle_s:
                    sleep(args.idle_s)
                start = perf_counter()
                worker.submit(dict(positions=event["positions"], history=history, generation=1, request_id=rid), jpeg)
                response = worker.outbox.get(timeout=30)
                if response["kind"] != "actions":
                    raise RuntimeError(response)
                response["roundtrip_ms"] = (perf_counter() - start) * 1000
                out.write(json.dumps({**event, **response, "config_path": str(path),
                                      "params": params, "n_obs_steps": ready["n_obs_steps"],
                                      "idle_s": args.idle_s if rid == 1 else 0,
                                      "cuda_keepalive": params["cuda_keepalive"]}, allow_nan=False) + "\n")
                if rid % 100 == 0:
                    print(rid, flush=True)
    finally:
        worker.close()


if __name__ == "__main__":
    main()
