from __future__ import annotations

import importlib.util
import io
import os
import sys

import numpy as np

INPUTS = ("steps", "sleep", "shared_hr", "weekend", "season", "weather")
BLOCKED_PACKAGE = "healthtwin"


def score_persons(make_service, inputs: dict[str, np.ndarray], seeds: np.ndarray) -> np.ndarray:
    n_days = inputs[INPUTS[0]].shape[1]
    y = np.empty((len(seeds), n_days))
    for k, seed in enumerate(seeds):
        score = make_service(np.random.default_rng([int(s) for s in seed]))
        cols = [inputs[name][k] for name in INPUTS]
        for t in range(n_days):
            y[k, t] = score(t, *(c[:t + 1] for c in cols))
    return y


def read_request(raw: bytes) -> tuple[dict[str, np.ndarray], np.ndarray]:
    with np.load(io.BytesIO(raw), allow_pickle=False) as doc:
        if set(doc.files) != set(INPUTS) | {"seeds"}:
            raise ValueError(f"the request must hold exactly {sorted(INPUTS)} and seeds; got {sorted(doc.files)}")
        inputs = {name: doc[name] for name in INPUTS}
        seeds = doc["seeds"]
    for arr in inputs.values():
        arr.flags.writeable = False
    return inputs, seeds


def load_make_service(path: str):
    spec = importlib.util.spec_from_file_location("blind_service", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module.make_service


def main(argv: list[str]) -> int:
    reply = os.fdopen(os.dup(1), "wb")
    os.dup2(os.open(os.devnull, os.O_WRONLY), 1)
    sys.modules[BLOCKED_PACKAGE] = None
    inputs, seeds = read_request(sys.stdin.buffer.read())
    y, error = np.empty((0, 0)), ""
    try:
        y = score_persons(load_make_service(argv[1]), inputs, seeds)
    except (Exception, SystemExit) as err:
        error = f"{type(err).__name__}: {err}"
    buf = io.BytesIO()
    np.savez(buf, y=y, error=np.array(error))
    reply.write(buf.getvalue())
    reply.close()
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv))
