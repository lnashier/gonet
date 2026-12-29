# gonet

[![Go Reference](https://pkg.go.dev/badge/github.com/lnashier/gonet.svg)](https://pkg.go.dev/github.com/lnashier/gonet)
[![CI](https://github.com/lnashier/gonet/actions/workflows/ci.yml/badge.svg)](https://github.com/lnashier/gonet/actions/workflows/ci.yml)

gonet trains small neural networks and runs them inside your Go service.

We built it for tabular data: rows of numbers and categories, such as transactions, customers or sensor readings. If
your service is written in Go and your model fits in a few megabytes, you don't need a Python server next to it. You
train, save, load and predict with one library that uses only the Go standard library.

It also runs models that others have trained: [language models](#run-language-models), for example to search texts by
meaning, and [image models](#run-image-models), for example to recognize photos.

```go
nn, err := gonet.LoadFile("fraud.json")
if err != nil {
	return err
}
output, err := nn.PredictRecord(gonet.Record{"amount": 80, "country": "DE"})
```

**Contents:** [Where gonet shines](#where-gonet-shines) · [Install](#install) · [Quick start](#quick-start) ·
[Prepare your data](#prepare-your-data) · [Train](#train) · [Measure](#measure) · [Save and load](#save-and-load) ·
[Run language models](#run-language-models) · [Run image models](#run-image-models) ·
[Run in production](#run-in-production) · [Know the limits](#know-the-limits) · [Examples](#examples)

## Where gonet shines

- **Predictions inside a request.** There is no network call and no second process. Our
  [fraud network](examples/fraud/README.md#results) scores a transaction in 0.5 µs on an Apple M1 Max.
- **Simple deployment.** gonet is plain Go without cgo, so your service stays a single binary that cross-compiles.
- **Preprocessing that can't drift.** Scaling and the encoding of categories are saved with the network. Your service
  passes in raw values, and they are always prepared the way they were in training.
- **Repeatable training.** With the same seed, data and settings, you get the same network on any number of CPU cores.
- **Mistakes that show up early.** Wrong sizes, NaN inputs, misspelled columns and unsuitable losses return errors
  instead of bad predictions.

It suits fraud and risk scores, churn, demand forecasts, anomaly detection and similar problems. On a public
dataset of 284,807 card transactions, gonet did about as well as scikit-learn's neural network, gradient boosting and
logistic regression. The differences were too small to rank them; see
[the comparison](examples/fraud/README.md#results).

**When to use something else:**

| You need                                             | Consider                                       |
|------------------------------------------------------|------------------------------------------------|
| To train on images, audio or text                    | PyTorch or a pretrained model                  |
| To train on GPUs, or networks with many millions of weights | PyTorch or JAX                          |
| The best score on tabular data, whatever the tooling | Try gradient boosting, such as XGBoost, as well |
| To run tree models or chatbots                       | An ONNX runtime, or a tool made for them       |

## Install

```shell
go get github.com/lnashier/gonet
```

gonet requires Go 1.27 or newer. The API may still change before v1.0.

## Quick start

This network learns XOR: the answer is 1 when exactly one of the two inputs is 1.

```go
package main

import (
	"context"
	"fmt"
	"log"

	"github.com/lnashier/gonet"
)

func main() {
	nn, err := gonet.New(gonet.Config{
		Inputs: 2,
		Layers: []gonet.Layer{
			{Size: 8, Activation: gonet.Tanh},    // hidden layer
			{Size: 1, Activation: gonet.Sigmoid}, // output layer
		},
		Seed: 1, // omit for random starting weights
	})
	if err != nil {
		log.Fatal(err)
	}

	data := gonet.Dataset{
		Inputs:  [][]float64{{0, 0}, {0, 1}, {1, 0}, {1, 1}},
		Targets: [][]float64{{0}, {1}, {1}, {0}},
	}
	_, err = nn.Fit(context.Background(), data, gonet.TrainConfig{
		Loss:      gonet.BinaryCrossEntropy,
		Optimizer: gonet.Adam{LearningRate: 0.05},
		Epochs:    500,
		Seed:      1,
	})
	if err != nil {
		log.Fatal(err)
	}

	output, err := nn.Predict([]float64{0, 1})
	if err != nil {
		log.Fatal(err)
	}
	fmt.Printf("%.2f\n", output[0]) // 1.00
}
```

## Prepare your data

Split your data into three parts: one to train on, one for validation while you choose settings, and one to test the
final network.

- **If your data has dates,** sort it, and put the oldest rows in training and the newest in the test part, because that is
  how the network will be used.
- **Otherwise,** `Split` shuffles your samples and cuts them, always in the same way for the same seed:

  ```go
  // 60% for training, 20% for validation and 20% for the test, with seed 1
  training, validation, test, err := gonet.Split(customers, 0.2, 0.2, 1)
  ```

  Several rows about the same customer must stay together, so split the customers and not the rows.

### Records with categories and missing values

An `Encoder` turns records into the numbers a network needs. It learns the categories and the range of each number from
your training data:

```go
encoder, err := gonet.NewEncoder([]gonet.Column{
	{Name: "amount", Type: gonet.Number},
	{Name: "country", Type: gonet.Category},
}, records) // []gonet.Record, such as {"amount": 12.5, "country": "US"}
if err != nil {
	return err
}
inputs, err := encoder.EncodeAll(records)
if err != nil {
	return err
}
nn, err := gonet.New(gonet.Config{
	Encoder: encoder, // sets the number of inputs
	Layers: []gonet.Layer{
		{Size: 32, Activation: gonet.ReLU},
		{Size: 1, Activation: gonet.Sigmoid},
	},
})
```

Train with the encoded `inputs`, then predict with `nn.PredictRecord`, which encodes for you. `nn.PredictRecords` takes many
records and uses all cores.

- **Values** can be strings, numbers, bools, your own types based on them, `json.Number`, and pointers to all of these.
- **Codes** such as 8001 can be categories, also as numbers. Keep codes that can start with a zero as strings, because the
  number 1234 is not the postal code "01234".
- **Missing values** are `nil`, nil pointers, NaN, empty strings and columns that are not in the record. If a column has
  missing values in the training data, the network can learn what they mean. Otherwise a missing number counts as
  average, and a missing category as unknown.
- **New categories** are accepted and count as unknown. Categories are compared exactly, so "us" and "US" are different.
- **Rare categories:** set `MinCount` to treat categories below that count as unknown. This keeps the network small. Each
  category is one more input, and `encoder.Size()` tells how many there are. If it is surprisingly large, a column with
  amounts may be marked as `Category`.

### Plain numbers

If all your inputs are numbers, you can skip the encoder. Networks learn poorly when inputs have very different ranges,
such as an age next to an income, so let the network scale them:

```go
scaling, err := gonet.Standardize(training.Inputs)
if err != nil {
	return err
}
nn, err := gonet.New(gonet.Config{
	Inputs:  len(training.Inputs[0]),
	Scaling: scaling,
	Layers:  layers,
})
```

`Fit` and `Predict` then take raw values. Use training data only for `Standardize` and `NewEncoder`. If they see your
test data, your results will look better than they are.

### Large targets

When you predict large numbers, such as house prices, set `TargetScaling` to `gonet.Standardize(training.Targets)` in the
same way. `Predict` still returns prices. Losses are measured on the scaled values: 0 is perfect, and 1 is as good as
always predicting the average.

## Train

Choose the output layer and loss by task:

| Task                                    | Output activation | Loss                 | Targets                        |
|-----------------------------------------|-------------------|----------------------|--------------------------------|
| Predict a number                        | `Linear`          | `MeanSquaredError`   | any numbers                    |
| Yes or no, or several yes/no questions  | `Sigmoid`         | `BinaryCrossEntropy` | 0 to 1                         |
| One class out of many                   | `Softmax`         | `CrossEntropy`       | `gonet.OneHot(class, classes)` |

`Fit` returns an error for combinations that don't work together. For hidden layers, we suggest starting with one or two
`ReLU` layers of 16 to 64 nodes. `LeakyReLU`, `ELU`, `GELU`, `SiLU` and `Tanh` are alternatives to try.

A network that trains for too long starts to memorize its training data and gets worse on new data. Pass validation data
to stop in time:

```go
result, err := nn.Fit(ctx, training, gonet.TrainConfig{
	Loss:       gonet.BinaryCrossEntropy,
	Optimizer:  gonet.Adam{},
	Epochs:     100,
	Validation: &validation,
	Patience:   5, // stop after 5 epochs without improvement
	OnEpoch: func(e gonet.Epoch) {
		log.Printf("epoch %d: loss %.4f, validation %.4f", e.Number, e.TrainLoss, e.ValidationLoss)
	},
})
```

The network keeps the weights of its best epoch, `result.BestEpoch`. Cancelling `ctx` stops training early and keeps the
best weights so far.

If the results are not good enough, try these in order, and compare them on your validation data:

1. **Learning rate:** `gonet.Adam{LearningRate: 0.003}` or `0.0003`. The default is 0.001. Lower it if `Fit` returns
   `ErrDiverged`.
2. **Layer sizes:** more nodes if the training loss stays high, fewer if only the validation loss does.
3. **Weight decay:** `gonet.Adam{WeightDecay: 0.1}` keeps weights small, which can help on new data. Try 0.01, 0.1
   and 1.

### Rare classes

When one class is rare, a network may hardly ever predict it. We suggest trying these in order:

1. **Lower the threshold.** If the network puts the right samples first, call them positive from a score of 0.1 instead
   of 0.5, for example. Choose the threshold on your validation data with `NewBinaryConfusion`.
2. **Weight the samples.** `Dataset.Weights` says how much each sample counts, and `BalancedWeights` makes all classes
   count the same in total:

   ```go
   training.Weights, err = gonet.BalancedWeights(training.Targets)
   ```

Always compare with a network without weights. Weights make the outputs overestimate the rare class, and in our fraud
example, balanced weights [made the ranking clearly worse](examples/fraud/README.md#results).

## Measure

The loss tells you that a network is learning, but not whether it is useful. These functions compare predictions with
the truth:

| Question                                              | Use                                                              |
|-------------------------------------------------------|------------------------------------------------------------------|
| Do the highest scores go to the right samples?        | `AveragePrecision` when they are rare, such as fraud; or `ROCAUC` |
| How good are my yes/no decisions at a threshold?      | `NewBinaryConfusion`, then `Precision(1)` and `Recall(1)`        |
| Which classes get mixed up?                           | `NewConfusion`, with `Argmax` for the predicted class            |
| How far off are predicted numbers, such as prices?    | `MAE`, in the unit of the numbers                                |
| How much better are they than the average?            | `R2`: 1 is perfect, and 0 is as good as the average              |

```go
confusion, err := gonet.NewBinaryConfusion(isFraud, scores, 0.5)
if err != nil {
	return err
}
log.Printf("precision %.2f, recall %.2f", confusion.Precision(1), confusion.Recall(1))
```

Use the test data once, at the end. If you choose settings by it, it no longer tells you how the network does on new
data.

## Save and load

```go
if err := nn.SaveFile("models/fraud.json"); err != nil {
	return err
}

nn, err := gonet.LoadFile("models/fraud.json")
```

The file is JSON and holds the weights, scaling and encoder. `Save` and `Load` do the same with an `io.Writer` and an
`io.Reader`. New versions of gonet read the files of older ones, from version 1 of the file format.

### Exchange models with other tools

You can train in Python and predict in Go. Export your model to [ONNX](https://onnx.ai), then import it:

```go
file, err := os.Open("model.onnx")
if err != nil {
	return err
}
defer file.Close()
nn, err := gonet.ImportONNX(file)
```

The result is a normal network: you can use it, save it as JSON and train it further.

| Can be imported                                                                  | Returns `ErrUnsupported`                       |
|----------------------------------------------------------------------------------|------------------------------------------------|
| PyTorch: `Linear`, `Dropout`, `BatchNorm1d` and gonet's activations              | other activations, such as `Hardswish`         |
| scikit-learn: `MLPClassifier`, and `MLPRegressor` with one target                | decision trees and support vector machines     |
| scikit-learn: linear and logistic regression                                     | `SGDClassifier` with three or more classes     |
| scikit-learn: these in a pipeline with `StandardScaler`                          | other preprocessing, such as one-hot encoding  |
| Networks that gonet exported                                                     | convolutions, skip connections, several inputs |

- **PyTorch classifiers** often leave out the last activation, because the loss contains it. Add it with
  `nn.WithOutput(gonet.Softmax)`, or `gonet.Sigmoid` for yes or no.
- **scikit-learn classifiers with two classes** give one output: the probability of the second class.
- **`LeakyReLU` and `ELU`** need their default settings, a slope of 0.01 and an alpha of 1. `GELU` must be the exact form.
- **Batch normalization** becomes part of the weights. Predictions are the same, but `Fit` continues without it.
- **PyTorch's newer exporter** writes weights to a second file by default. Pass `external_data=False` to
  `torch.onnx.export` to keep them in one.

We test this with files from PyTorch 2.16 and scikit-learn 1.10.

In the other direction, `nn.ExportONNX(w)` writes a network for use outside Go. The ONNX model includes `Scaling` but not
the `Encoder`, and uses 32-bit numbers. Inputs that are large but differ little, such as Unix timestamps, lose precision;
subtract a fixed start time before you train.

## Run language models

Two packages run language models of BERT size in pure Go: `gonet/wordpiece` turns text into numbers, and `gonet/onnx` runs
the model. Use them to search texts by meaning, find similar ones or sort them into categories. You need two files, which
many models on Hugging Face include: `model.onnx` and `tokenizer.json`.

```go
words, err := wordpiece.LoadFile("tokenizer.json")
if err != nil {
	return err
}
model, err := onnx.LoadFile("model.onnx")
if err != nil {
	return err
}

batch, err := words.Encode(256, "How do I reset my password?", "Where is my parcel?")
if err != nil {
	return err
}
outputs, err := model.Run(ctx, map[string]onnx.Tensor{
	"input_ids":      onnx.Ints(batch.IDs, batch.Shape...),
	"attention_mask": onnx.Ints(batch.Mask, batch.Shape...),
	"token_type_ids": onnx.Ints(batch.Types, batch.Shape...),
})
if err != nil {
	return err
}
states := outputs["last_hidden_state"].Floats()
```

`model.Inputs()` and `model.Outputs()` tell you the names. Any number of goroutines can use one model and one tokenizer.
When `ctx` is done, for example because a user has gone, `Run` stops early.

We tested all-MiniLM-L6-v2, bge-small-en-v1.5, DistilBERT and bert-base-uncased. Their results match `onnxruntime`, and
on one core of an Apple M1 Max, they take 4% less to 11% more time for a text of 128 word parts. On eight cores, they
take about twice as long. On one core of x86-64 servers, they take 1.1 to 1.4 times as long, and on
four 1.2 to 1.7 times; see [the comparison](examples/embeddings/README.md#results).

- **The limit,** 256 above, is how many word parts of a text to read. Use the one that the model was trained with; its
  description usually says. `batch.Cut` tells you which texts were longer.
- **Text to numbers:** `wordpiece` gives the same numbers as the original, the `tokenizers` library, in all languages. It
  works for BERT and most of its relatives. Models that split text in another way, such as RoBERTa and multilingual-e5,
  return `ErrUnsupported`.
- **Other models** work if they use only the operators that the package has. If not, `LoadFile` returns `ErrUnsupported`
  with the names of those that are missing. Models with 16-bit numbers, or with weights in a second file, are not supported.
- **8-bit models** need about a quarter of the memory: 21 MB instead of 86 MB for all-MiniLM-L6-v2. On ARM64 processors
  that can multiply bytes directly, such as every Mac with an Apple processor, they are also faster: that model takes 17 ms
  instead of 38 ms for 128 word parts on one core. On x86-64, they are not. The results are less precise, whatever runs
  them.
- **Memory:** a model takes about as much as its file. While it is loaded, it briefly needs more: 204 MB for a file of
  90 MB.
- **Files you don't trust:** a damaged file gives an error, but a model can ask for a lot of memory and time. Load only
  models from sources you trust.

To train a simple network from an ONNX file further, [import it](#exchange-models-with-other-tools) instead.

## Run image models

`gonet/onnx` also runs models that recognize, compare or find things in images, and `gonet/pixels` turns photos into the
numbers that they take. Many models on Hugging Face include the two files that you need:

```go
settings, err := pixels.LoadFile("preprocessor_config.json")
if err != nil {
	return err
}
model, err := onnx.LoadFile("model.onnx")
if err != nil {
	return err
}

photo, err := pixels.DecodeFile("photo.jpg")
if err != nil {
	return err
}
batch, err := settings.Prepare(photo)
if err != nil {
	return err
}
outputs, err := model.Run(ctx, map[string]onnx.Tensor{
	"pixel_values": onnx.Floats(batch.Values, batch.Shape...),
})
```

We tested MobileNetV4, EfficientNet-Lite4, ResNet-50, YOLOS, DINOv2 and ViT. Their results match `onnxruntime`. On one
core of an Apple M1 Max, they take between 14% less and 16% more time; MobileNetV4 needs 7 ms for a photo. On eight cores, they
take 1.1 to 2.8 times as long. On x86-64 servers, they take between about the same time and 3.8
times as long, small models the longest; see [the comparison](examples/photos/README.md#results).

- **Photos to numbers:** `pixels` changes the size of photos exactly as Pillow does, the library that most models were
  trained with, and turns photos from phones upright. It reads the settings of models like ResNet, ViT, CLIP and DINOv2.
  Those that take photos of any size, such as DETR, return `ErrUnsupported`. Fill in `pixels.Settings` for models without
  a file.
- **Finding objects:** we also tested DETR, YOLOv8 and YOLOv4. The results match, and they take 1.0 to 1.2 times as long on
  one core, and up to 1.4 times on eight.
- **Other models** work if they use only the operators that the package has. `LoadFile` names those that are missing. 3D
  images are not supported.

## Run in production

- **Concurrency:** any number of goroutines can predict with one network at the same time. Nothing else may use a
  network while `Fit` trains it. To retrain without downtime, train `nn.Clone()` and then switch to it.
- **Errors:** check them with `errors.Is` against `ErrConfig`, `ErrShape`, `ErrValue`, `ErrModel`, `ErrUnsupported` and
  `ErrDiverged`. `ErrShape` and `ErrValue` mean that the data is wrong, so a service can answer those with status 400.
- **CPU:** `Fit`, `Evaluate`, `PredictBatch`, `PredictRecords` and `Run` in package `onnx` use several cores when there
  is enough work, up to `GOMAXPROCS`. `Predict` and `PredictRecord` use one.
- **Vector instructions:** on ARM64, and on x86-64 with AVX2, the innermost loops are written in Go assembly; `onnx` also
  has some for AVX-512. This needs no cgo. In `gonet`, it does not change any result, and in `onnx` only by rounding.
  Build with `-tags purego` to use ordinary Go everywhere.
- **Logs:** gonet prints nothing. Use `OnEpoch` to follow the training.

The [fraud example](examples/fraud/README.md#score-a-transaction) has a small HTTP service that shows these together.

## Know the limits

- **Predictions far from the training data mean little.** A network gives an answer for an amount of 10 million even if it
  never saw one above 1,000. Check ranges in your service if that can happen.
- **Columns that never change in training are not scaled.** If such a value changes later, it can dominate the
  prediction. Leave these columns out.
- **Continuing a training can make a network worse.** Each `Fit` keeps the best epoch of that call, and doesn't compare it
  with the weights it started from. Train a clone, and compare both with `Evaluate`.
- **An encoder never changes.** To add new categories, make a new encoder and train a new network.
- **Results can differ slightly between processor types,** such as ARM and x86-64, because they round differently.

## Examples

- [Fraud scoring](examples/fraud/README.md): trains on 170,000 real transactions, compares the results with
  scikit-learn, and serves the model over HTTP.
- [Whom to call first](examples/bank/README.md): uses customer records with categories and missing values, and shows two
  mistakes that make results look better than they are.
- [Text search](examples/embeddings/README.md): finds texts by meaning with a language model, and compares four models with
  `onnxruntime`.
- [Recipes to cooking steps](examples/recipes/README.md): takes instructions apart, with a language model in `onnx` and a
  network that labels words. [A version for phones](examples/recipes/phone/README.md) has only 75 KB, and
  [a guide](examples/recipes/TRAIN.md) explains how we train both.
- [Photo recognition](examples/photos/README.md): says what is in a photo with an image model, and compares six models with
  `onnxruntime`.
- [OR, XOR, sine and handwritten digits](examples/feedforward/README.md): small examples for each kind of task.

The [package documentation](https://pkg.go.dev/github.com/lnashier/gonet) describes every function.

## Moving from v0.0.1

One package, `gonet`, replaces `feedforward`, `fns`, `help` and `stats`. See
[what replaces what](docs/migration.md). Models saved by v0.0.1 cannot be loaded, so train them again.

## Contributing

We welcome bug reports, questions and pull requests; see [CONTRIBUTING.md](CONTRIBUTING.md). Changes in each version are
in [CHANGELOG.md](CHANGELOG.md). To report a security problem, see [SECURITY.md](SECURITY.md).

## License

[Apache 2.0](LICENSE)
