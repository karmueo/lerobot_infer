"""Serve the model over the private pipes passed by the ROS process."""

import argparse
from dataclasses import fields
import os

from .model import ActModel, ModelSettings
from .protocol import receive, send


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("read_fd", type=int)
    parser.add_argument("write_fd", type=int)
    for field in fields(ModelSettings):
        parser.add_argument(f"--{field.name.replace('_', '-')}", required=True)
    args = vars(parser.parse_args())
    with os.fdopen(args.pop("read_fd"), "rb") as reader, os.fdopen(args.pop("write_fd"), "wb") as writer:
        try:
            model = ActModel(ModelSettings(**args))
        except Exception as exc:
            send(writer, {"kind": "fatal", "message": f"{type(exc).__name__}: {exc}"})
            return 1
        send(writer, {"kind": "ready"})
        while True:
            try:
                request, jpeg = receive(reader)
            except (EOFError, ConnectionError):
                return 0
            response = {"request_id": request["request_id"], "generation": request["generation"]}
            try:
                response.update(kind="actions", actions=model.predict(request["positions"], jpeg))
            except Exception as exc:
                response.update(kind="error", message=f"{type(exc).__name__}: {exc}")
            send(writer, response)


if __name__ == "__main__":
    raise SystemExit(main())
