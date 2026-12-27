# gonet

[![GoDoc](https://pkg.go.dev/badge/github.com/lnashier/gonet)](https://pkg.go.dev/github.com/lnashier/gonet)
[![Go Report Card](https://goreportcard.com/badge/github.com/lnashier/gonet)](https://goreportcard.com/report/github.com/lnashier/gonet)

Train small neural networks and run them inside Go programs: no Python, no cgo, no dependencies.

gonet builds feedforward networks, which suit problems where each sample is a list of numbers, such as risk scoring,
anomaly detection and forecasting. It is not meant for large models, and does not use GPUs.

```shell
go get github.com/lnashier/gonet
```

It requires Go 1.27 or newer. The API may still change before v1.0.

## Train

```go
nn, err := gonet.New(gonet.Config{
	Inputs: 2,
	Layers: []gonet.Layer{
		{Size: 8, Activation: gonet.Tanh},    // hidden layer
		{Size: 1, Activation: gonet.Sigmoid}, // output layer
	},
	Seed: 1, // the same seed gives the same network; leave it out for a random one
})
if err != nil {
	return err
}

// XOR: 1 when exactly one input is 1.
data := gonet.Dataset{
	Inputs:  [][]float64{{0, 0}, {0, 1}, {1, 0}, {1, 1}},
	Targets: [][]float64{{0}, {1}, {1}, {0}},
}

_, err = nn.Fit(ctx, data, gonet.TrainConfig{
	Loss:      gonet.BinaryCrossEntropy,
	Optimizer: gonet.Adam{LearningRate: 0.05},
	Epochs:    500,
	OnEpoch: func(e gonet.Epoch) {
		if e.Number%100 == 0 {
			log.Printf("epoch %d: loss %.4f", e.Number, e.TrainLoss)
		}
	},
})
if err != nil {
	return err
}

output, err := nn.Predict([]float64{0, 1}) // about [0.9998]
```

### Scaling

Networks learn poorly from inputs with very different ranges, such as an age next to an income. Let the network scale
them:

```go
scaling, err := gonet.Standardize(training.Inputs)
if err != nil {
	return err
}
nn, err := gonet.New(gonet.Config{
	Inputs:  2,
	Scaling: scaling,
	Layers:  layers,
})
```

The scaling is saved with the network, so you always pass raw values to `Fit` and `Predict`. Use only training data for
`Standardize`, and not the data you validate or test with.

When you predict large numbers, such as house prices, scale the targets too. Set `TargetScaling` to
`gonet.Standardize(training.Targets)` in the same way. `Predict` still returns prices, but losses are measured on the
scaled values: 1 is as good as always predicting the average, and 0 is perfect.

### Choosing the output layer and loss

| Task                            | Output activation | Loss                 | Targets                      |
|---------------------------------|-------------------|----------------------|------------------------------|
| Predict a number                | `Linear`          | `MeanSquaredError`   | any numbers                  |
| Yes or no, or several of these  | `Sigmoid`         | `BinaryCrossEntropy` | 0 to 1                       |
| One class out of many           | `Softmax`         | `CrossEntropy`       | `gonet.OneHot(class, count)` |

`Fit` rejects combinations that do not work together. For hidden layers, start with `ReLU`. For the class with the
highest probability, use `gonet.Argmax(output)`.

### Stopping at the right time

A network that trains for too long gets worse on data it has not seen. Set some data aside to measure that:

```go
result, err := nn.Fit(ctx, training, gonet.TrainConfig{
	Loss:       gonet.CrossEntropy,
	Optimizer:  gonet.Adam{},
	Epochs:     100,
	Validation: &validation,
	Patience:   5, // stop after 5 epochs without improvement
})
```

The network ends up with the weights of the epoch that did best on `validation`. Cancelling `ctx` also stops training.

Another remedy is weight decay, which keeps the weights small: `gonet.Adam{WeightDecay: 0.1}`. It is off by default. Try
0.01, 0.1 and 1, compare them on `validation`, and scale the inputs first.

## Save and load

```go
if err := nn.SaveFile("models/xor.json"); err != nil {
	return err
}

nn, err := gonet.LoadFile("models/xor.json")
```

The file holds everything needed to predict or to continue training with `Fit`. `Save` and `Load` do the same with an
`io.Writer` and an `io.Reader`.

## Use in a service

- **Goroutines:** any number of them can call `Predict` and `PredictBatch` on one network at the same time. Nothing else
  may use a network while `Fit` runs on it. To retrain while serving, train `nn.Clone()` and then switch to it.
- **Errors:** wrong sizes, NaN and similar problems are returned as errors: `ErrConfig`, `ErrShape`, `ErrValue`,
  `ErrModel` and `ErrDiverged`, to be checked with `errors.Is`.
- **Output:** the library prints nothing.

## Examples

- [Fraud scoring](examples/fraud/README.md): trains on 170,000 real transactions, compares the results with scikit-learn,
  and serves the model over HTTP.
- [OR, XOR, sine and handwritten digits](examples/feedforward/README.md)

## Moving from v0.1

v0.2 replaces the packages `feedforward`, `fns`, `help` and `stats`. See
[what replaces what](docs/v0.2-design.md#moving-from-v01). Models saved by v0.1 cannot be loaded and need retraining.

## Planned

- [ ] Encoding of categories and missing values, saved with the model
- [ ] Accuracy and AUC metrics
- [ ] Faster batch prediction
- [ ] ONNX export
