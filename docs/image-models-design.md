# Running image models in pure Go

Status: built. One goal was just missed; see the end of the build order.

## Goal

Run models that recognize, compare or find things in images, with the same `onnx` package and API as language models. No
cgo and no dependencies.

## What is missing

The `onnx` package has 30 operators. We read which ones ten popular models use:

| Model                 | Use                      | Size   | Missing operators                                              |
|-----------------------|--------------------------|--------|----------------------------------------------------------------|
| ViT base              | recognize                | 347 MB | `Conv`                                                         |
| CLIP, image part      | compare images and texts | 352 MB | `Conv`                                                         |
| ConvNeXt tiny         | recognize                | 115 MB | `Conv`                                                         |
| MobileNetV4 small     | recognize                | 15 MB  | `Conv`, `GlobalAveragePool`, `Flatten`                         |
| ResNet-50             | recognize                | 102 MB | `Conv`, `GlobalAveragePool`, `Flatten`, `MaxPool`              |
| MobileNetV2           | recognize                | 14 MB  | `Conv`, `GlobalAveragePool`, `Clip`                            |
| EfficientNet-Lite4    | recognize                | 52 MB  | `Conv`, `AveragePool`, `Clip`, `BatchNormalization`            |
| DINOv2 small          | compare images           | 88 MB  | `Conv`, `Resize`                                               |
| YOLOS tiny            | find objects             | 26 MB  | `Conv`, `Resize`                                               |
| DETR with ResNet-50   | find objects             | 167 MB | `Conv`, `MaxPool`, `Flatten`, `Resize`, `CumSum`, `Sin`, `Cos`, `Tile` |

- **`Conv` alone is enough for three of them.** ViT and CLIP are close relatives of the language models that already
  run.
- **Seven more operators,** all but one simple, bring it to nine: `MaxPool`, `AveragePool`, `GlobalAveragePool`,
  `Flatten`, `Clip`, `BatchNormalization` and `Resize`.
- **DETR** needs four more for a single model, so we left it out at first and added them later.

## The work: convolutions

`Conv` slides small filters over an image. It comes in three forms in these models, and each needs its own way to be
fast:

| Form                                  | Where                                    | How                                                                    |
|---------------------------------------|------------------------------------------|------------------------------------------------------------------------|
| filters of 1 x 1 pixels               | most of ResNet, MobileNet, EfficientNet  | this is a matrix multiplication; the loops exist                       |
| larger filters over all channels      | ResNet; the first step of every model    | copy the pixels under each filter into a matrix, then multiply         |
| one filter per channel ("depthwise")  | MobileNet, EfficientNet, ConvNeXt        | new loops in assembly for ARM64 and x86-64: too little work per pixel for matrices |

`Resize` is the other one that takes care: it has many settings that change the result slightly. We build the ones these
models use, linear and cubic, and return `ErrUnsupported` for others.

**Merging steps:** `Relu` and `Clip` after a convolution run while the values are still in the processor's cache, and
`BatchNormalization` becomes part of the weights when the model loads.

## What to expect

Our prototype ran a network of ResNet-50's size, with random weights, on an Apple M1 Max:

|             | Go     | `onnxruntime` |
|-------------|--------|---------------|
| One core    | 115 ms | 98 ms         |
| Eight cores | 46 ms  | 21 ms         |

**Goals:** at most 1.3 times the time of `onnxruntime` on one core and 2.5 times on eight. We have not measured the
depthwise form yet. It decides how fast MobileNet and EfficientNet are, so step 3 starts with it.

## Images to numbers

Models take pixels as a tensor: resized to a fixed size, often 224 x 224, with colors scaled in a way that each model
defines. Go's standard library reads JPEG and PNG, but does not resize. How an image is resized changes the results a
little, so it should be done as in training.

We suggest starting with this in an example, and moving it into the SDK once we know what the models have in common.

## Not part of this

- **Models with 8-bit or 16-bit numbers,** and GPUs. We added 8-bit models later.
- **Training.**
- **Drawing boxes** and other steps after the model, except in the example.

## How we test

- **Each operator** against the official ONNX test cases, as before. The test file must stay below 256 KB.
- **Whole models** against `onnxruntime`, with real photos: MobileNetV4, ResNet-50, EfficientNet-Lite4, ViT, DINOv2 and
  YOLOS. That is a temporary download of about 630 MB, never in git.
- **Assembly** against ordinary Go, and the same result on any number of cores.
- **Damaged files:** convolutions have many settings that can ask for huge results, so the fuzz test gets them too.

## Build order

1. **Done:** `Conv` in all forms and the simple operators, correct but not fast. They pass 43 official test cases, and
   match a slow reference for 800 random settings. We expect seven of the ten models to run with these, but have not tried
   real ones yet. Images with three dimensions, such as scans of a body, are not supported.
2. **Done:** `Resize` for DINOv2 and YOLOS, linear and cubic. It passes 14 official test cases, and matches a slow
   reference for 400 random settings. In one detail, `align_corners` with a size that is rounded down, we follow
   `onnxruntime` instead of the official cases.
   Later, we added the mode `nearest`, and the operators `Split`, `Tile`, `Sin`, `Cos` and `CumSum`. They pass 41 more
   official cases. With them, YOLOv8 and DETR run as well; see the end of this document.
3. **Done:** fast convolutions: prepared weights, several cores, depthwise loops in assembly, merged steps. These are the
   times for networks with random weights on an Apple M1 Max, in milliseconds. `BenchmarkImages` measures them. The
   comparison with `onnxruntime` on real models follows in step 4.

   | Size of     | Before, 1 core | Now, 1 core | Before, 8 cores | Now, 8 cores |
   |-------------|----------------|-------------|-----------------|--------------|
   | ResNet-50   | 7,182          | 118         | 617             | 29           |
   | MobileNetV2 | 254            | 15          | 72              | 7            |

4. **Done:** comparison with `onnxruntime`, an example that recognizes photos, and documentation. The numbers are in
   [the example](../examples/photos/README.md#results).

**The goals, compared with the results:**

- **All six test models work** without changes, and give the results of `onnxruntime` except for rounding: the largest
  difference is 0.002% of the largest value.
- **One core:** 0.86 to 1.16 times the time of `onnxruntime`, better than our goal of 1.3.
- **Eight cores:** 1.1 to 1.9 times for five models, within our goal of 2.5. MobileNetV4, the smallest one, takes 2.8 times as
  long, 5 ms instead of 2.
- **x86-64 with AVX2:** 1.1 to 1.2 times on one core of an AMD EPYC 7763 for YOLOS, DINOv2 and ViT, which meets our goal. The
  others miss it: ResNet-50 takes 1.4 times as long, EfficientNet-Lite4 1.6 times and MobileNetV4 2 times.
- **x86-64 with AVX-512:** 1.1 to 1.4 times on one core of an Intel Xeon 6973P-C for YOLOS, DINOv2 and ViT, 1.8 times for
  ResNet-50, 2 times for EfficientNet-Lite4 and 2.3 times for MobileNetV4.
- **Where MobileNetV4 lost its time,** measured on an Apple M1 Max:
  - Filters that move two points at a time collected their points one by one. Now every line is first split into its even
    and odd points. The three layers with larger filters take 2.3 ms instead of 3.2.
  - Filters that see one channel each added products to a single group of sums, and each addition waited for the one before.
    Now there are four groups.
  - The last layers have images with one point. gonet computed whole tiles for them, and threw most of the values away.

  All changes together save about a fifth of the time on the M1 Max: 7 ms instead of 9. On a Neoverse N2, MobileNetV4 now
  takes 0.97 times the time of `onnxruntime` on one core, before 1.17.
- **After that,** filters that see one channel each still gained nothing from AVX-512. Now they compute four rows at once, so
  that each weight is read once for all four. These layers take 8 to 23% less time on an M1 Max. On
  the Xeon, AVX-512 still changes them by 6% at most, compared with AVX2.

**Models that find objects,** compared later in the same way, with a photo of two people. Times are in milliseconds:

| Model                          | gonet, 1 core | `onnxruntime`, 1 core | gonet, 8 cores | `onnxruntime`, 8 cores |
|--------------------------------|---------------|-----------------------|----------------|------------------------|
| YOLOv8 nano, poses, 640 x 640  | 164           | 133                   | 41             | 30                     |
| DETR, 480 x 640                | 813           | 670                   | 169            | 165                    |
| DETR, 800 x 1066               | 2,309         | 1,889                 | 421            | 397                    |
| YOLOv4, 416 x 416              | 789           | 757                   | 150            | 152                    |

The results are the same except for rounding. The largest difference in the position of a box is 0.0014 of the size of the
image, for DETR with the larger image. `onnxruntime` differs from itself by up to 0.001 there, depending on its settings and
the number of cores.

**8-bit models,** also compared later. Times are in milliseconds:

| Model                                 | Memory | gonet, 1 core | `onnxruntime`, 1 core | gonet, 8 cores | `onnxruntime`, 8 cores |
|---------------------------------------|--------|---------------|-----------------------|----------------|------------------------|
| all-MiniLM-L6-v2, 128 word parts      | 21 MB  | 17            | 15                    | 11             | 4                      |
| MobileNetV4 small                     | 11 MB  | 9             | 8                     | 7              | 7                      |

- **Loops for bytes:** at first, gonet converted the weights to 32-bit numbers just before using them, and took 46 and 16 ms
  on one core. Now it uses the instruction `SDOT`, which multiplies four pairs of bytes at once, on ARM64 processors that
  have it. The results are the same to the last bit. We measured the new times with 8-bit versions that we made from the
  normal models. The old loops take the same time for those as for the published ones.
- **x86-64** still converts the weights. AVX-512 has a similar instruction, `VPDPBUSD`.
- **Precision:** the matrix products are exact. Whole results of MiniLM still differ by up to 0.23 with values up to 6, because
  rounding to 8 bits turns tiny differences into larger ones. `onnxruntime` differs from itself by up to 0.43 when its
  optimizations are off. MobileNetV4 agrees within 0.00001.

## Decisions

1. **The six models in the test list:** small and large, for recognizing, comparing and finding things.
2. **Images to numbers** in the example first.
