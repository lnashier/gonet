# Changelog

This file lists the changes that matter to users of gonet. Until v1.0, a new minor version may change the API.

## Unreleased

### Added

- `Encoder` accepts pointers, `json.Number` and your own types. Whole numbers and bools can be categories, so codes work
  the same in Go and in JSON.
- `Network.PredictRecords` predicts many records on all cores.
- `Split` divides samples into parts for training, validation and testing.
- `MAE` and `R2` measure predicted numbers.
- Package `pixels` turns photos into the numbers that image models take, with the settings that come with a model. It
  changes sizes exactly as Pillow 13 does.
- Package `onnx` runs 8-bit models. They need about a quarter of the memory. On ARM64 processors that can multiply bytes
  directly, all-MiniLM-L6-v2 takes less than half the time of the normal model. On x86-64, 8-bit models are not faster.
- Package `onnx` uses AVX-512 on x86-64 processors that have it.
- Package `onnx` normalizes and adds with vector instructions. all-MiniLM-L6-v2 takes about 13% less time on eight cores.
- Package `onnx` runs small image models faster: MobileNetV4 takes 7 ms instead of 9 on one core of an Apple M1 Max.
- Package `onnx` runs YOLOv4, with the operators `LeakyRelu`, `Exp`, `Log` and `Mish`.

## v0.2.0 (2026-12-27)

gonet now also runs language and image models that were trained elsewhere. Code for v0.1.0 works without changes.

### Added

- `ImportONNX` reads feedforward networks from PyTorch, scikit-learn and gonet itself, including batch normalization and
  linear models.
- Activations `LeakyReLU`, `ELU`, `GELU` and `SiLU`. Models that use them are saved as version 4 of the file format, which
  v0.1.0 cannot read.
- `Network.WithOutput` adds the last activation that many PyTorch models leave out.
- Package `onnx` runs language models of BERT size from ONNX files. We tested four models: the results match `onnxruntime`,
  and one core of an Apple M1 Max needs about the same time. Eight cores need about twice the time.
- Package `onnx` also runs image models. We tested eight, among them ResNet-50, ViT, DETR and YOLOv8: the results match
  `onnxruntime`, and one core needs up to 1.3 times the time.
- Package `wordpiece` turns text into the numbers that BERT and similar models take, in all languages.
- Examples that search texts by meaning and recognize photos.
- `ErrUnsupported`, for models from other tools that contain something that gonet does not have.

### Changed

- Training and prediction use vector instructions on ARM64, and on x86-64 with AVX2. On an Apple M1 Max, a large network
  predicts in 13 µs instead of 22 µs. The results are the same. The build tag `purego` turns this off.

## v0.1.0 (2026-12-27)

This version replaces the whole API of v0.0.1. See
[how to move your code](docs/migration.md). Models saved by v0.0.1 cannot be loaded, so train them again.

### Added

- One package, `gonet`, to create, train, save and use networks. It has no dependencies.
- Activations `Linear`, `Sigmoid`, `Tanh`, `ReLU` and `Softmax`.
- Losses `MeanSquaredError`, `BinaryCrossEntropy` and `CrossEntropy`. `Fit` returns an error if one does not suit the
  output layer.
- Optimizers `SGD`, with momentum, and `Adam`, both with weight decay.
- Training in batches on several CPU cores, with validation data, early stopping and cancelling.
- `Scaling` and `TargetScaling`, saved with the network.
- `Encoder` for records with categories and missing values, saved with the network.
- `Dataset.Weights` and `BalancedWeights`, for data in which some classes are rare.
- Metrics: confusion matrix, accuracy, precision, recall, F1, average precision and ROC AUC.
- Model files with a format version, which later versions of gonet can read.
- `ExportONNX`, to run networks outside Go.
- An example that scores real card transactions and compares gonet with scikit-learn.

### Fixed

- Biases are now learned. v0.0.1 replaced them in each step instead of adjusting them.
- The derivative of ReLU was wrong.
- Reading the progress during training was a data race.

### Removed

- The packages `feedforward`, `fns`, `help` and `stats`.

### Changed

- gonet now requires Go 1.27.
