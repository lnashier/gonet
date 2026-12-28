"""Runs a model with onnxruntime, for "go run . compare" to compare with.

It saves the inputs and results in the folder of the model, and prints how long
the model takes. The inputs are random words, of different lengths and in a
batch with words to ignore.
"""

import json
import statistics
import sys
import time
from pathlib import Path

import numpy as np
import onnxruntime

folder = Path(sys.argv[1])
cores = int(sys.argv[2]) if len(sys.argv) > 2 else 1

options = onnxruntime.SessionOptions()
options.intra_op_num_threads = cores
session = onnxruntime.InferenceSession(folder / "model.onnx", options, providers=["CPUExecutionProvider"])
names = [i.name for i in session.get_inputs()]
random = np.random.default_rng(1)


def inputs(texts, parts):
    ids = random.integers(1000, 30000, (texts, parts))
    ids[:, 0] = 101  # the start of a text
    mask = np.ones_like(ids)
    for i in range(1, texts):
        used = parts * i // texts + 1
        ids[i, used:] = mask[i, used:] = 0
    values = {"input_ids": ids, "attention_mask": mask, "token_type_ids": np.zeros_like(ids)}
    return {name: values[name] for name in names}


cases = []
for texts, parts in [(1, 3), (1, 16), (1, 128), (1, 256), (1, 512), (4, 32)]:
    values = inputs(texts, parts)
    outputs = session.run(None, values)
    for output, result in zip(session.get_outputs(), outputs):
        result.astype("<f4").tofile(folder / f"expected-{len(cases)}-{output.name}.f32")
    cases.append({"Shape": [texts, parts], "Inputs": {name: v.ravel().tolist() for name, v in values.items()}})

    if texts == 1:
        times = []
        end = time.perf_counter() + 1.5
        while time.perf_counter() < end or len(times) < 5:
            start = time.perf_counter()
            session.run(None, values)
            times.append(time.perf_counter() - start)
        print(f"{parts:4} word parts, {cores} cores: {statistics.median(times) * 1000:7.1f} ms")
(folder / "cases.json").write_text(json.dumps(cases))
