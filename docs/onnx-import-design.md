# Importing ONNX models

Status: steps 1, 2 and 4 are built. Step 3 is a plan.

## Summary

gonet could export its networks to ONNX, but not import models from other tools. We proposed to build this in steps:

1. **Done:** import plain feedforward networks, such as those from PyTorch and scikit-learn, as a normal gonet network.
2. **Done:** add the missing activations, batch normalization and linear models.
3. **Then:** tree models and preprocessing steps.
4. **Done, for language and image models:** any ONNX model, in the package `gonet/onnx`. It became a part of the same
   module, not a separate one. See the designs for [language models](onnx-runtime-design.md) and
   [image models](image-models-design.md). A prototype showed that Go is fast enough; see
   [the measurements](#is-go-fast-enough).

Everything stays pure Go: no cgo and no libraries written in other languages. Assembly files that the Go toolchain builds
are allowed, as in Go's own standard library.

## Why gonet cannot import every ONNX model

- **A gonet network is a simple chain.** Each layer is fully connected and gets its input from the layer before. An ONNX
  model is a graph: values can branch, skip steps, join again, and have several inputs and outputs.
- **gonet knows few operations.** It has fully connected layers and nine activations. ONNX 1.16 has about 190 standard
  operators, and 19 more for classic machine learning, such as decision trees.
- **gonet works with lists of `float64`.** ONNX also has images and sequences with more dimensions, and other types such as
  integers and text.

A plain feedforward network needs none of these solved. Importing everything needs all three.

## What works in which step

| Model                                                        | Import     | What it needs                                                |
|--------------------------------------------------------------|------------|--------------------------------------------------------------|
| A network exported by gonet                                  | **step 1** | the reader                                                   |
| PyTorch `nn.Sequential` of `Linear`, `ReLU`, `Tanh`, `Sigmoid`, `Softmax` | **step 1** | recognize `Gemm`, or `MatMul` and `Add`, as one layer |
| The same with `Dropout`                                      | **step 1** | skip it, as it does nothing when predicting                  |
| scikit-learn `MLPRegressor`                                  | **step 1** | also skip `Cast` and `Reshape`                               |
| scikit-learn `MLPClassifier`                                 | **step 1** | also leave out the steps that turn probabilities into labels |
| These in a pipeline with `StandardScaler`                    | **step 1** | turn the scaler into `Scaling`                               |
| Networks with `LeakyReLU`, `ELU`, `GELU` or `SiLU`           | **step 2** | new activations in gonet                                     |
| Networks with `BatchNorm1d` after a `Linear` layer           | **step 2** | include it in the weights of that layer; PyTorch's newer exporter already does this |
| Logistic and linear regression from scikit-learn             | **step 2** | read `LinearClassifier` and `LinearRegressor` as one layer   |
| XGBoost, LightGBM, random forests                            | step 3     | a tree predictor, which is not a neural network              |
| scikit-learn pipelines with an imputer, scaler or one-hot encoder | step 3 | turn those steps into a gonet `Encoder`, or run them     |
| Networks with skip connections, such as ResNet-style tables  | step 4     | values that branch and join                                  |
| Models with several inputs, or embeddings of categories      | step 4     | named inputs, integers, and `Gather`                         |
| Image models, such as ResNet or MobileNet                    | step 4     | convolution and pooling on 4-dimensional data                |
| LSTM and GRU models for time series                          | step 4     | sequences and an internal state                              |
| Transformers, such as BERT                                   | step 4     | attention, layer normalization, much faster matrix products  |
| Quantized models                                             | step 4     | 8-bit arithmetic                                             |

## Step 1: plain feedforward networks

```go
// ImportONNX reads a feedforward network from an ONNX model. It returns
// ErrUnsupported if the model is valid but contains something gonet does not have.
func ImportONNX(r io.Reader) (*Network, error)
```

The result is a normal network. It can predict, be saved as JSON, and be trained further with `Fit`.

**How it works**

1. Read the file. ONNX uses Protocol Buffers, and we need only a small part of that format, so gonet stays free of
   dependencies.
2. Follow the graph from the input to the output, and turn each step into a part of the network:

   | ONNX                                                    | gonet                                        |
   |---------------------------------------------------------|----------------------------------------------|
   | `Gemm`, or `MatMul` and `Add`                           | weights and biases of a layer                |
   | `Relu`, `Sigmoid`, `Tanh`, `Softmax`                    | activation of that layer                     |
   | `Sub`, `Div`, `Mul`, `Add` with constants, before the first layer | `Scaling`                          |
   | `Mul`, `Add` with constants, after a linear output      | `TargetScaling`                              |
   | `Identity`, `Dropout`, `Cast` to a float type, `Flatten` or `Reshape` that keep one list per sample | nothing |
   | `ArgMax` and other steps that only produce the label    | left out; use `Argmax`                       |

3. Reject everything else, with an error that names the step: `operator Conv (node "conv1") is not supported`.

**Decisions**

- **Classifiers with two classes.** scikit-learn adds steps that turn the probability `p` into `[1-p, p]`. The import
  gives `p` alone, as gonet networks do.
- **A softmax in the middle of a network** is rejected, because gonet allows it only at the end.
- **PyTorch models often leave out the last activation,** because the loss includes it. The import then gives a `Linear`
  output, which is correct but not a probability. `WithOutput` adds the activation.
- **Precision.** Most models use 32-bit numbers. gonet computes with 64 bits, so results differ slightly from other tools.
- **Safety.** Sizes in the file must be checked before memory is reserved, as `Load` does. Weights in separate files are
  rejected.

**How we tested it**

- Networks exported by gonet come back with the same predictions, up to 32-bit rounding.
- We exported 10 kinds of PyTorch networks with both of its exporters, and 8 kinds of scikit-learn models. Each one was
  either imported, with predictions within 0.0000002 of `onnxruntime`, or rejected with the name of the unsupported step.
  Four of these files are in `testdata/onnx`.
- A fuzz test ran 3.5 million damaged files without a crash.

## Step 2: more networks and linear models

- **Activations:** `LeakyReLU`, `ELU`, `GELU` and `SiLU` work in gonet itself, for training as well. Models that use them are
  saved as version 4 of the file format. Slopes and other settings are fixed to PyTorch's defaults, and an import with
  other values is rejected. This keeps `Activation` a simple name.
- **GELU and SiLU** often come as several steps, such as a product with a sigmoid. The import recognizes these.
- **Batch normalization** only shifts and scales values when predicting, so it is merged into the layer next to it. The
  imported network predicts the same, but training it further is not the same as in the original tool.
- **Linear models** are a network with one layer.

We exported 13 kinds of PyTorch networks and 13 kinds of scikit-learn models. All that were accepted gave predictions
within 0.000001 of `onnxruntime`; most of the difference comes from 32-bit numbers in the file.

## Step 3: trees and preprocessing

- **Trees** need a new type next to `Network`, for example `Trees`, with its own prediction code and file format. They
  could not be trained in gonet. gonet would then be more than a neural network library, which is a decision of its own.
- **Preprocessing** in scikit-learn pipelines matches `Encoder` only in part. For example, scikit-learn can replace
  missing numbers by a median, where `Encoder` uses the average.

## Step 4: any ONNX model

This was our plan. What we built is in the designs for [language models](onnx-runtime-design.md) and
[image models](image-models-design.md).

This is the largest step, because it needs:

1. **Data with any number of dimensions** and several types, instead of lists of `float64`.
2. **A graph runner** that computes steps in the right order, with branches, several inputs and outputs, loops and
   conditions.
3. **The operators.** About 190, many with variants, and new versions of ONNX change or add some. ONNX publishes test cases
   for them, which show whether each one is right.
4. **Fast matrix code** for each processor type, written in Go assembly or with the `simd` package.
5. **Maintenance** with each ONNX release.

It should be a separate module that can only predict, so that gonet stays small. The operators can be added one model
family at a time.

## Is Go fast enough?

Yes. We built a prototype to find out, and compared it with C and with `onnxruntime` 1.32.0 on an Apple M1 Max.

**The core of the work** is multiplying matrices. This is the speed of the innermost loop on one core, in billions of
operations per second with 32-bit numbers:

| Code                                           | Speed   |
|------------------------------------------------|---------|
| ordinary Go                                    | 12      |
| Go with the experimental `simd` package        | 45–50   |
| Go with an assembly loop                       | **101** |
| C with vector instructions, compiled by clang  | **101** |

**Whole networks.** We ran three networks with random weights, but the sizes of real models. For the sentence encoder and
ResNet-50, Go and `onnxruntime` used the same weights, and their results agreed to within 0.000001 of the largest output.
Times are for one input, in milliseconds:

| Network                          | Go, 1 core | onnxruntime, 1 core | Go, 8 cores | onnxruntime, 8 cores |
|----------------------------------|------------|---------------------|-------------|----------------------|
| Sentence encoder (MiniLM size)   | 41         | 33                  | 14          | 6                    |
| BERT-base size, 128 tokens       | 267        | 242                 | 68          | 38                   |
| ResNet-50 size                   | 115        | 98                  | 46          | 21                   |

With one core, the prototype takes 10–24% more time. With eight, it takes about twice as long. The first version took
almost three to four times as long on eight cores; reusing memory and prepared weights brought it down, so more seems
possible.

**What limits Go:**

- **The compiler does not use vector instructions by itself.** This is the main reason why ordinary Go is 8 times slower
  here. It needs hand-written loops, about one for each processor family.
- **The `simd` package is not there yet.** It reaches half the speed of C, because the compiler keeps moving values between
  registers and memory, and some instructions are missing, such as 8-bit dot products on ARM. It also needs
  `GOEXPERIMENT=simd`. Go 1.28 is expected to add more.
- **GPUs** need the driver of the operating system. Projects such as [gogpu/wgpu](https://github.com/gogpu/wgpu) call it
  without cgo, but we have not tried them.
- **Not a limit:** garbage collection took less than 0.1% of the time.

**What the prototype does not show:** other processors, such as x86-64; 8-bit models; large language models; and the many
special cases of a complete library.

## Others in pure Go

- [GoMLX](https://github.com/gomlx/gomlx) has a pure Go backend with assembly loops, and
  [onnx-gomlx](https://github.com/gomlx/onnx-gomlx) loads ONNX models for it.
  [One project](https://github.com/Hello-CTF/NexTerm/pull/145) replaced `onnxruntime` with it, and measured about the
  same speed for a 32-bit language model on an ARM Linux server.
- In [another test](https://github.com/CHbobray/onnx-gomlx-benchmark), an image model was more than 100 times slower than
  with `onnxruntime`, because convolutions were not optimized. Each kind of model needs its own work.
- [gonnx](https://github.com/AdvancedClimateSystems/gonnx) supports part of the operators, and last changed in March 2025.

We build our own, because gonet has no dependencies and should stay that way. It will also be smaller and share gonet's
style.

## Next

1. ~~Step 1.~~ Done.
2. ~~Fast loops in `gonet` for ARM64 and x86-64.~~ Done. A large network now predicts in 13 µs instead of 22 µs on an Apple
   M1 Max, with exactly the same results.
3. Start `gonet/onnx` with one model family, language models of BERT size, and publish each comparison with `onnxruntime`.
   Add image models next. GPUs come later, if they can be used without dependencies.
