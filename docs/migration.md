# Moving from v0.0.1

v0.1.0 replaces the whole API. One package, `gonet`, takes the place of `feedforward`, `fns`, `help` and `stats`.

| v0.0.1                                                           | v0.1.0                                            |
|------------------------------------------------------------------|---------------------------------------------------|
| `feedforward.New(Shapes, Activation, ...)`                       | `gonet.New(Config)`                               |
| `feedforward.Shapes([]int{3, 4, 1})`                             | `Config{Inputs: 3, Layers: ...}` with sizes 4 and 1 |
| `feedforward.Activation(fns.Sigmoid)`, one for the whole network | `Layer.Activation`, one for each layer            |
| `feedforward.ActivationDerivative`                               | not needed, built into each activation            |
| `feedforward.LearningRate`                                       | `LearningRate` in `SGD` or `Adam`                 |
| `nn.Train`, `help.Train`                                         | `nn.Fit`                                          |
| `nn.EpochStats`, the `stats` package                             | `TrainConfig.OnEpoch` and `Result`                |
| `help.Save`, `help.LoadFeedforward`                              | `nn.SaveFile`, `gonet.LoadFile`                   |
| `fns.Argmax`                                                     | `gonet.Argmax`                                    |
| functions in `fns` for vectors and matrices                      | removed                                           |

What else is different:

- **Errors:** functions return errors. `Predict` returns the output and an error.
- **Learning rates:** training now averages over batches, so rates from v0.0.1 need tuning again. We suggest starting with
  `gonet.Adam{}`.
- **Saved models:** models from v0.0.1 cannot be loaded. Train them again.
