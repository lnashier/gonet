"""Runs a model with onnxruntime, for "go run . compare" to compare with.

It saves the inputs and results in the folder of the model, and prints how long
the model takes for one image. The images are waves of random colors with some
noise, so that they have both smooth areas and fine details.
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
options.log_severity_level = 4  # a size that the model does not take is no error here
session = onnxruntime.InferenceSession(folder / "model.onnx", options, providers=["CPUExecutionProvider"])
info = session.get_inputs()[0]
random = np.random.default_rng(1)


def image(height, width):
    y, x = np.mgrid[0:height, 0:width]
    channels = []
    for _ in range(3):
        waves = sum(np.sin(x * random.uniform(0, 0.2) + y * random.uniform(0, 0.2) + random.uniform(0, 6)) for _ in range(5))
        channels.append(waves / 2 + random.normal(0, 0.2, (height, width)))
    return np.stack(channels).astype(np.float32)


# The last part of the shape has the size of an image if the model has a fixed
# one. EfficientNet takes the colors as the last dimension, and the others as
# the first one of an image.
colors_last = info.shape[-1] == 3
fixed = isinstance(info.shape[2], int)
sizes = [(224, 224), (224, 224)] if fixed else [(224, 224), (224, 224), (256, 320)]
batches = [1, 1] if info.shape[0] == 1 else [1, 2]

cases = []
for i, size in enumerate(sizes):
    values = np.stack([image(*size) for _ in range((batches + [1])[i])])
    if colors_last:
        values = np.ascontiguousarray(values.transpose(0, 2, 3, 1))
    try:
        outputs = session.run(None, {info.name: values})
    except Exception:
        if i == 0:
            raise
        continue  # some models take 224 x 224 only, although they do not say so
    values.astype("<f4").tofile(folder / f"input-{len(cases)}.f32")
    for output, result in zip(session.get_outputs(), outputs):
        result.astype("<f4").tofile(folder / f"expected-{len(cases)}-{output.name}.f32")
    cases.append(values.shape)

    if i == 0:
        times = []
        end = time.perf_counter() + 2
        while time.perf_counter() < end or len(times) < 5:
            start = time.perf_counter()
            session.run(None, {info.name: values})
            times.append(time.perf_counter() - start)
        print(f"{cores} cores: {statistics.median(times) * 1000:7.1f} ms")
(folder / "cases.json").write_text(json.dumps(cases))
