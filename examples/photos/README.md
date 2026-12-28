# Photo recognition example

This example says what is in a photo. A small image model, trained with PyTorch, runs in Go with gonet's packages
`pixels` and `onnx`. It knows 1,000 things, such as kinds of animals, vehicles, food and landscapes.

We also use the example to compare the package with `onnxruntime`, the most widely used program for such models.

Run all commands from this folder:

```shell
cd examples/photos
```

## Recognize a photo

Download the model MobileNetV4 first. It takes 15 MB in `bin/`, which is not tracked by git:

```shell
go run . download
go run . recognize photo.jpg
```

For a photo of misty mountains, it answers:

```
photo.jpg, in 7ms:
 45.7%  alp
 37.0%  valley, vale
  5.4%  volcano
```

JPEG, PNG and GIF files work, and you can name several at once. `-n 5` shows five guesses.

**For your own service,** copy `recognize.go`, and note:

- **Every model needs its own preparation:** the size, how much of the edges to cut off, and the averages and spreads of the
  colors. The file `preprocessor_config.json` next to a model says what it needs, and the package `pixels` follows it.
- **JPEG files** are read a little differently by Go and Pillow. The guesses were the same in our tests, but the
  percentages moved by up to 4 points.
- **The model always answers,** even if a photo shows nothing that it knows. Low percentages are a sign of that.

## Results

Times are for one image of 224 x 224 points, in milliseconds, on an Apple M1 Max. We measured with `onnxruntime` 1.32.0 on
December 27, 2026:

| Model                              | Use              | Size   | gonet, 1 core | onnxruntime, 1 core | gonet, 8 cores | onnxruntime, 8 cores |
|------------------------------------|------------------|--------|---------------|---------------------|----------------|----------------------|
| `mobilenetv4`: MobileNetV4 small   | recognize        | 15 MB  | 7             | 8                   | 5              | 2                    |
| `efficientnet`: EfficientNet-Lite4 | recognize        | 52 MB  | 54            | 62                  | 20             | 18                   |
| `resnet50`: ResNet-50              | recognize        | 102 MB | 115           | 99                  | 28             | 26                   |
| `yolos`: YOLOS tiny                | find objects     | 26 MB  | 64            | 61                  | 29             | 19                   |
| `dinov2`: DINOv2 small             | compare images   | 88 MB  | 167           | 150                 | 49             | 26                   |
| `vit`: ViT base                    | recognize        | 347 MB | 423           | 398                 | 90             | 61                   |

- **MobileNetV4** has become faster since then, so its times with gonet are from December 28.
- **On one core, gonet is about as fast:** between 14% faster and 16% slower.
- **On eight cores, it depends on the model.** EfficientNet-Lite4 and ResNet-50 take 7 to 8% longer, and the others 1.5 to 2.8
  times as long. The work of a small model like MobileNetV4 comes in many short pieces, and Go needs time to wake up the other
  cores for each.
- **The results are the same,** except for rounding: the largest difference is 0.002% of the largest value.

**On servers,** we measured with the workflow "Compare with onnxruntime" on December 28, 2026, on an AMD EPYC 9V74 (x86-64)
and a Neoverse N2 (ARM64). GitHub's servers are shared, so these times vary. Each cell has the milliseconds of gonet and
of `onnxruntime`, and how many times as long gonet takes:

| Model          | x86-64, 1 core  | x86-64, 4 cores | ARM64, 1 core   | ARM64, 4 cores  |
|----------------|-----------------|-----------------|-----------------|-----------------|
| `mobilenetv4`  | 10 / 3.7 (2.7)  | 7.9 / 2.0 (4.0) | 14 / 12 (1.2)   | 8.0 / 3.8 (2.1) |
| `efficientnet` | 55 / 28 (1.9)   | 35 / 14 (2.4)   | 87 / 91 (1.0)   | 36 / 28 (1.3)   |
| `resnet50`     | 113 / 75 (1.5)  | 64 / 38 (1.7)   | 200 / 182 (1.1) | 70 / 53 (1.3)   |
| `yolos`        | 60 / 50 (1.2)   | 42 / 36 (1.2)   | 117 / 110 (1.1) | 52 / 40 (1.3)   |
| `dinov2`       | 154 / 120 (1.3) | 90 / 63 (1.4)   | 315 / 276 (1.1) | 109 / 75 (1.5)  |
| `vit`          | 379 / 340 (1.1) | 202 / 190 (1.1) | 805 / 743 (1.1) | 237 / 192 (1.2) |

- **On x86-64,** YOLOS, DINOv2 and ViT take 1.1 to 1.4 times as long, and ResNet-50 1.5 to 1.7 times. The gap is larger for
  EfficientNet-Lite4, with 1.9 to 2.4 times, and for MobileNetV4, with 2.7 to 4 times. Both should be faster now, because we
  have since improved the loops that they need most. We have not measured them again on a server.
- **On ARM64,** all six take between 4% less and 17% more time on one core. On four cores, they take 1.2 to 1.5 times as
  long, and MobileNetV4 2.1 times.

## Compare them yourself

This needs Python 3.12 or newer, and about 150 MB for the packages:

```shell
go run . download mobilenetv4
python3 -m venv bin/venv
bin/venv/bin/pip install -r requirements.txt
bin/venv/bin/python compare.py bin/mobilenetv4 1
GOMAXPROCS=1 go run . compare bin/mobilenetv4
```

The number after the model is how many cores to use. `go run . compare` fails if the results differ by more than 0.01% of
the largest value. The other models are `efficientnet`, `resnet50`, `yolos`, `dinov2` and `vit`. Close other programs first,
because they change the times.

## Licenses of the models

The original models have the Apache 2.0 license, by the pages of their authors on Hugging Face. They are not part of gonet.
