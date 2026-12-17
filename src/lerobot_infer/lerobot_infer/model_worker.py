"""通过 ROS 进程提供的管道处理模型推理请求并输出运行统计。"""

import argparse
from dataclasses import fields
import os
import select
from threading import Thread
from time import monotonic, perf_counter

from .model import ModelSettings, create_model
from .protocol import receive, send, window_inputs


def wait_for_request(reader, pulse):
    # The parent submits only one request at a time. Readable includes pipe EOF.
    while pulse is not None and not select.select([reader], [], [], 0.25)[0]:
        pulse.zero_()
    return receive(reader)


def prefetch_images(fd, decoder):
    with os.fdopen(fd, "rb") as reader:
        try:
            while True:
                _, data = receive(reader)
                decoder.prefetch(data)
        except (EOFError, OSError, ValueError):
            return


def main():
    """加载模型并处理请求，向标准输出打印结果，返回进程退出码。"""
    parser = argparse.ArgumentParser()
    parser.add_argument("read_fd", type=int)
    parser.add_argument("write_fd", type=int)
    parser.add_argument("--image-fd", type=int)
    for field in fields(ModelSettings):
        convert = (lambda value: value == "True") if field.type is bool else field.type
        parser.add_argument(f"--{field.name.replace('_', '-')}", required=True, type=convert)
    args = vars(parser.parse_args())
    image_fd = args.pop("image_fd")
    with os.fdopen(args.pop("read_fd"), "rb") as reader, os.fdopen(args.pop("write_fd"), "wb") as writer:
        try:
            model = create_model(ModelSettings(**args))
            model.warmup(args["model_warmup_steps"])
            pulse = None
            if args["cuda_keepalive"] and model.device.type == "cuda":
                pulse = model.torch.zeros(1, device=model.device)
        except Exception as exc:
            send(writer, {"kind": "fatal", "message": f"{type(exc).__name__}: {exc}"})
            return 1
        if image_fd is not None:
            Thread(target=prefetch_images, args=(image_fd, model.decoder), daemon=True).start()
        send(writer, {"kind": "ready", **model.capabilities})
        generation = None
        # 按模型进程累计成功请求数和处理耗时，排除预热和等待时间。
        success_count = 0
        total_ms = 0.0
        while True:
            try:
                request, jpeg = wait_for_request(reader, pulse)
            except (EOFError, ConnectionError):
                return 0
            response = {"request_id": request["request_id"], "generation": request["generation"]}
            response["worker_started"] = monotonic()
            started = perf_counter()
            try:
                if generation != request["generation"]:
                    model.reset()
                    generation = request["generation"]
                model.prepare_request(request)
                inputs = window_inputs(request, jpeg, model.n_obs_steps)
                response.update(kind="actions", actions=model.predict(*inputs))
                response["timings"] = model.timings
            except Exception as exc:
                response.update(kind="error", message=f"{type(exc).__name__}: {exc}")
            response["model_ms"] = (perf_counter() - started) * 1000
            response["worker_finished"] = monotonic()
            send(writer, response)
            if response["kind"] == "actions":
                success_count += 1
                total_ms += response["model_ms"]
            # 一个动作序列计为一次推理。
            avg_fps = success_count * 1000 / total_ms if total_ms else 0.0
            print(
                f"[推理] request_id={response['request_id']} 耗时={response['model_ms']:.2f} ms "
                f"平均 FPS={avg_fps:.2f}",
                flush=True,
            )


if __name__ == "__main__":
    raise SystemExit(main())
