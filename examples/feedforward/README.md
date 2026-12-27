# Feedforward examples

These small examples show one network for each kind of task: yes or no, a number, and one class out of many. We suggest
starting with XOR.

Run all commands from this folder:

```shell
cd examples/feedforward
```

| Example           | Command                            | Saved model                  |
|-------------------|------------------------------------|------------------------------|
| OR                | `go run . build or`                | not saved                    |
| XOR               | `go run . build xor`               | `bin/xor.json`               |
| XOR, three inputs | `go run . build xor3`              | not saved                    |
| XOR, two classes  | `go run . build xorclassification` | `bin/xorclassification.json` |
| Sine              | `go run . build sine`              | `bin/sine.json`              |
| MNIST             | [see below](#mnist)                | `bin/mnist.json`             |

Trained models are saved in `bin/`, which is created when needed and is not tracked by git.

If a saved model exists, the example loads it and skips training. To continue training it, add `1` at the end of the
command, for example `go run . build sine 1`. To start from scratch, move or delete the saved model first.

Try changing the layers, epochs and learning rate to see what happens.

## OR

OR is so simple that a single node can learn it, so this network has no hidden layer.

```shell
go run . build or
```

```text
Epoch 1: loss 0.910802
Epoch 200: loss 0.088552
Epoch 400: loss 0.033048
Epoch 600: loss 0.017665
Epoch 800: loss 0.011143
Epoch 1000: loss 0.007717
Trained in 2.180917ms
[0 0] -> [0.0168]
[0 1] -> [0.9939]
[1 0] -> [0.9922]
[1 1] -> [1.0000]
```

## XOR

A single node cannot learn XOR, so this network has a hidden layer. The output is the probability that the answer is 1.

```shell
go run . build xor
```

```text
Creating a new network
Epoch 1: loss 0.686187
Epoch 100: loss 0.002202
Epoch 200: loss 0.000767
Epoch 300: loss 0.000404
Epoch 400: loss 0.000253
Epoch 500: loss 0.000175
Trained in 1.596792ms
[0 0] -> [0.0001]
[0 1] -> [0.9998]
[1 0] -> [0.9998]
[1 1] -> [0.0002]
```

## XOR, three inputs

The answer is 1 when an odd number of inputs are 1.

```shell
go run . build xor3
```

```text
Epoch 1: loss 0.713787
Epoch 100: loss 0.001214
Epoch 200: loss 0.000512
Epoch 300: loss 0.000280
Epoch 400: loss 0.000176
Epoch 500: loss 0.000121
Trained in 27.284416ms
[0 0 0] -> [0.0002]
[0 0 1] -> [0.9999]
[0 1 0] -> [0.9999]
[0 1 1] -> [0.0001]
[1 0 0] -> [0.9999]
[1 0 1] -> [0.0001]
[1 1 0] -> [0.0001]
[1 1 1] -> [0.9999]
```

## XOR, two classes

XOR again, as a choice between two classes with one output for each.

```shell
go run . build xorclassification
```

```text
Creating a new network
Epoch 1: loss 0.834019
Epoch 100: loss 0.002605
Epoch 200: loss 0.001017
Epoch 300: loss 0.000569
Epoch 400: loss 0.000370
Epoch 500: loss 0.000262
Trained in 1.677375ms
[0 0] -> [0.9997 0.0003], class 0, want 0
[0 1] -> [0.0003 0.9997], class 1, want 1
[1 0] -> [0.0003 0.9997], class 1, want 1
[1 1] -> [0.9997 0.0003], class 0, want 0
```

## Sine

This network predicts a number, and uses validation data to choose the best epoch. The samples are random, so your numbers will differ.

```shell
go run . build sine
```

```text
Creating a new network
Epoch 1: loss 0.223915, validation loss 0.155058
Epoch 50: loss 0.000149, validation loss 0.000329
Epoch 100: loss 0.000101, validation loss 0.000075
Epoch 150: loss 0.000074, validation loss 0.000009
Epoch 200: loss 0.000029, validation loss 0.000011
Trained in 1.889202583s, best epoch 175
sin(5.6146) = -0.6199, predicted -0.6224
sin(5.4878) = -0.7142, predicted -0.7142
sin(5.1020) = -0.9251, predicted -0.9209
sin(3.2516) = -0.1098, predicted -0.1073
sin(2.1157) = 0.8552, predicted 0.8563
sin(1.5016) = 0.9976, predicted 0.9982
sin(3.2143) = -0.0726, predicted -0.0703
sin(3.2883) = -0.1461, predicted -0.1437
sin(6.1278) = -0.1547, predicted -0.1567
sin(5.5536) = -0.6666, predicted -0.6679
```

## MNIST

This network recognizes handwritten digits from the [MNIST database](https://en.wikipedia.org/wiki/MNIST_database). Each
image of 28x28 pixels becomes a list of 784 numbers from 0 to 255, which the network scales to 0 to 1. There is one
output for each of the ten digits.

A feedforward network does not know which pixels are next to each other. Convolutional networks use that and do better
on images, but gonet does not have them.

[Download the dataset](https://www.kaggle.com/datasets/hojjatk/mnist-dataset), create `bin/data/mnist` and put these four
files there. If your download has uncompressed files, compress them with `gzip` and rename them to match:

- `train-images-idx3-ubyte.gz`
- `train-labels-idx1-ubyte.gz`
- `t10k-images-idx3-ubyte.gz`
- `t10k-labels-idx1-ubyte.gz`

The example trains on 55,000 images, uses 5,000 to decide when to stop, and then measures the accuracy on the 10,000
test images. Ctrl+C stops the training early and keeps the best network so far.

```shell
go run . build mnist \
  bin/data/mnist/train-images-idx3-ubyte.gz bin/data/mnist/train-labels-idx1-ubyte.gz \
  bin/data/mnist/t10k-images-idx3-ubyte.gz bin/data/mnist/t10k-labels-idx1-ubyte.gz
```

```text
Creating a new network
Training on 55000 images, validating on 5000
Epoch 1: loss 0.271052, validation loss 0.123262
Epoch 2: loss 0.117891, validation loss 0.094277
Epoch 3: loss 0.082208, validation loss 0.084550
Epoch 4: loss 0.061171, validation loss 0.088431
Epoch 5: loss 0.046427, validation loss 0.077110
Epoch 6: loss 0.038137, validation loss 0.077244
Epoch 7: loss 0.028648, validation loss 0.086404
Epoch 8: loss 0.024404, validation loss 0.084234
Trained in 27.567855458s, best epoch 5
Test images: 10000, correct: 9766, accuracy: 97.66%
```
