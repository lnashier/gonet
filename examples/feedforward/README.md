# Feedforward Examples

You may want to experiment with hyperparameters like the structure of hidden layers, epochs, and learning rate.

## Running the examples

Run all commands from this folder:

```shell
cd examples/feedforward
```

| Example             | Command                               | Saved model             |
|---------------------|---------------------------------------|-------------------------|
| XOR                 | `go run . build xor`                  | `bin/xor`               |
| XOR, two classes    | `go run . build xorclassification`    | `bin/xorclassification` |
| XOR, three inputs   | `go run . build xor3`                 | not saved               |
| OR                  | `go run . build or`                   | not saved               |
| Sine                | `go run . build sine`                 | `bin/sine`              |
| MNIST               | [see below](#train-the-network-to-learn-mnist) | `bin/mnist`    |

Trained models are saved in `bin/`, which is created when needed and is not tracked by git.

If a saved model exists, the example loads it and skips training. To continue training it, add `1` at the end of the
command, for example `go run . build sine 1`. To start from scratch, move or delete the saved model first.

## Train Network to learn a XOR function

```shell
go run . build xor
```

```text
%go run . build xor
Loaded false
Shapes: [2 4 1]
Hidden Layers: 1

Epoch:(0) Inputs:(4) Duration:(1.833µs)
Epoch 0000, Loss: 0.250862
Epoch:(10000) Inputs:(4) Duration:(1.042µs)
Epoch 10000, Loss: 0.241301
Epoch:(20000) Inputs:(4) Duration:(792ns)
Epoch 20000, Loss: 0.001718
Epoch:(30000) Inputs:(4) Duration:(792ns)
Epoch 30000, Loss: 0.000705
Epoch:(40000) Inputs:(4) Duration:(958ns)
Epoch 40000, Loss: 0.000433
Epoch:(50000) Inputs:(4) Duration:(917ns)
Epoch 50000, Loss: 0.000310
Epoch:(60000) Inputs:(4) Duration:(833ns)
Epoch 60000, Loss: 0.000240
Epoch:(70000) Inputs:(4) Duration:(875ns)
Epoch 70000, Loss: 0.000196
Epoch:(80000) Inputs:(4) Duration:(4.375µs)
Epoch 80000, Loss: 0.000165
Epoch:(90000) Inputs:(4) Duration:(958ns)
Epoch 90000, Loss: 0.000142
Training Duration 123.951458ms
[0 0] -> [0.010468877034245176]
[0 1] -> [0.9876130892136348]
[1 0] -> [0.9895058884326368]
[1 1] -> [0.011211722834630325]
```
## Train Network to learn an OR function

```shell
go run . build or
```

```text
%go run . build or
Shapes: [2 4 1]
Hidden Layers: 1

Epoch:(0) Inputs:(4) Duration:(1.959µs)
Epoch 0000, Loss: 0.188705
Epoch:(100000) Inputs:(4) Duration:(1.042µs)
Epoch 100000, Loss: 0.000381
Epoch:(200000) Inputs:(4) Duration:(1µs)
Epoch 200000, Loss: 0.000161
Epoch:(300000) Inputs:(4) Duration:(1.375µs)
Epoch 300000, Loss: 0.000100
Epoch:(400000) Inputs:(4) Duration:(1.333µs)
Epoch 400000, Loss: 0.000072
Epoch:(500000) Inputs:(4) Duration:(1.125µs)
Epoch 500000, Loss: 0.000055
Epoch:(600000) Inputs:(4) Duration:(917ns)
Epoch 600000, Loss: 0.000045
Epoch:(700000) Inputs:(4) Duration:(2.417µs)
Epoch 700000, Loss: 0.000038
Epoch:(800000) Inputs:(4) Duration:(875ns)
Epoch 800000, Loss: 0.000033
Epoch:(900000) Inputs:(4) Duration:(1.667µs)
Epoch 900000, Loss: 0.000029
Training Duration 1.3970995s
[0 0] -> [0.007098479924329217]
[0 1] -> [0.9948993506040836]
[1 0] -> [0.9949428932012878]
[1 1] -> [0.9996294238967066]
```

## Train Network to learn the sine function

Per-epoch timing lines are left out below.

```shell
go run . build sine
```

```text
% go run . build sine
Loaded false
Shapes: [1 100 1]
Hidden Layers: 1

Epoch 0000, Loss: 0.202958
Epoch 1000, Loss: 0.000025
Epoch 2000, Loss: 0.000020
Epoch 3000, Loss: 0.000018
Epoch 4000, Loss: 0.000019
Epoch 5000, Loss: 0.000020
Epoch 6000, Loss: 0.000021
Epoch 7000, Loss: 0.000021
Epoch 8000, Loss: 0.000021
Epoch 9000, Loss: 0.000020
Training Duration 6m51.152254333s
Input: 1.827139, Predicted Sine: 0.970210, True Sine: 0.967324
Input: 3.290421, Predicted Sine: -0.148655, True Sine: -0.148280
Input: 5.432532, Predicted Sine: -0.752467, True Sine: -0.751711
Input: 4.310863, Predicted Sine: -0.920309, True Sine: -0.920466
Input: 5.567469, Predicted Sine: -0.660302, True Sine: -0.656158
Input: 5.285197, Predicted Sine: -0.840779, True Sine: -0.840382
Input: 0.773132, Predicted Sine: 0.700388, True Sine: 0.698380
Input: 2.862975, Predicted Sine: 0.275781, True Sine: 0.275026
Input: 5.043626, Predicted Sine: -0.949360, True Sine: -0.945641
Input: 2.739323, Predicted Sine: 0.391878, True Sine: 0.391508
```

## Train Network to learn image classes

Before we do

### Would Feedforward Neural network work for image classification?

A basic feedforward neural network, which can be used for simple tasks such as the XOR function or other basic
classification tasks is not suitable for tasks for predicting image classes directly.

In the tasks like image classification, we would typically use convolutional neural networks (CNNs). CNNs are
specifically designed to handle image data efficiently by exploiting the spatial structure of the images. They consist
of convolutional layers followed by pooling layers, and they are widely used in image-related tasks.

While we could technically use a feedforward neural network for image prediction by flattening the images into
one-dimensional arrays and feeding them into the network, the performance would likely be poor compared to CNNs,
especially in image classification where spatial relationships are important.

If we want to work with image data, I recommend looking into CNN architectures and libraries/frameworks that support
them. These frameworks provide high-level APIs for building and training CNNs and have pre-built models that we can use
or adapt for specific tasks.

## Image classification with Feedforward network, how would we do that?

Using the simple feedforward neural network for image classification would involve some preprocessing steps to flatten
the images and prepare them as input for the network. However, it's important to note that this approach may not yield
satisfactory results compared to using convolutional neural networks (CNNs), which are better suited for image
classification tasks due to their ability to capture spatial relationships in images.

Nevertheless, we want to proceed with using the simple feedforward neural network for image classification as an
exercise, here's a general outline of how we would approach it:

1. **Data Preprocessing**: Flatten the images and prepare them as input vectors for the neural network. Depending on the
   size of the images and the input size of the neural network, we may need to resize or down sample the images.

2. **Training**: Train the neural network using the flattened image data and their corresponding labels. This involves
   passing the flattened image vectors through the network, computing the loss, and updating the network parameters
   using backpropagation.

3. **Evaluation**: Evaluate the performance of the trained neural network on a separate test dataset. This involves
   passing the test images through the network, computing predictions, and comparing them to the ground truth labels to
   measure accuracy or other evaluation metrics.

### Train the network to learn MNIST

[MNIST Wiki](https://en.wikipedia.org/wiki/MNIST_database)

[Download](https://www.kaggle.com/datasets/hojjatk/mnist-dataset)

The example reads the four gzip-compressed files below. Create `bin/data/mnist` and put them there. If your download has
uncompressed files, compress them with `gzip` and rename them to match:

- `train-images-idx3-ubyte.gz`
- `train-labels-idx1-ubyte.gz`
- `t10k-images-idx3-ubyte.gz`
- `t10k-labels-idx1-ubyte.gz`

In this example, we're using MNIST dataset. The input images are 28x28 grayscale images. We flatten each image into a 1D
array of length 784 (28x28), which serves as the input to the neural network. The output size is set to 10, corresponding
to the 10 classes of digits (0-9) in the MNIST dataset.

```shell
go run . build mnist bin/data/mnist/train-images-idx3-ubyte.gz bin/data/mnist/train-labels-idx1-ubyte.gz bin/data/mnist/t10k-images-idx3-ubyte.gz bin/data/mnist/t10k-labels-idx1-ubyte.gz
```

With two hidden layers (`Shapes` set to `{28 * 28, 128, 128, 10}` in `mnist/net.go`). Per-epoch timing lines are left out below.

```text
% go run . build mnist bin/data/mnist/train-images-idx3-ubyte.gz bin/data/mnist/train-labels-idx1-ubyte.gz bin/data/mnist/t10k-images-idx3-ubyte.gz bin/data/mnist/t10k-labels-idx1-ubyte.gz
Loaded false
Shapes: [784 128 128 10]
Hidden Layers: 2

Normalizing 60000 images and 60000 labels
Testing on training-data before (re)training
Total Predictions: 60000, Correct Predictions: 7649, Accuracy: 12.75%
Epoch 0000, Loss: 0.402030
Epoch 0001, Loss: 0.287733
Epoch 0002, Loss: 0.227387
Epoch 0003, Loss: 0.189212
Epoch 0004, Loss: 0.165718
Epoch 0005, Loss: 0.150482
Epoch 0006, Loss: 0.137654
Epoch 0007, Loss: 0.127947
Epoch 0008, Loss: 0.118473
Epoch 0009, Loss: 0.110295
Training Duration 4m5.586388459s
Testing on training-data after (re)training
Total Predictions: 60000, Correct Predictions: 59345, Accuracy: 98.91%
Total Predictions: 10000, Correct Predictions: 9724, Accuracy: 97.24%
```

With one hidden layer, the default:

```text
% go run . build mnist bin/data/mnist/train-images-idx3-ubyte.gz bin/data/mnist/train-labels-idx1-ubyte.gz bin/data/mnist/t10k-images-idx3-ubyte.gz bin/data/mnist/t10k-labels-idx1-ubyte.gz
Loaded false
Shapes: [784 128 10]
Hidden Layers: 1

Normalizing 60000 images and 60000 labels
Testing on training-data before (re)training
Total Predictions: 60000, Correct Predictions: 5743, Accuracy: 9.57%
Epoch 0000, Loss: 0.438514
Epoch 0001, Loss: 0.325860
Epoch 0002, Loss: 0.268101
Epoch 0003, Loss: 0.231278
Epoch 0004, Loss: 0.205372
Epoch 0005, Loss: 0.186876
Epoch 0006, Loss: 0.172873
Epoch 0007, Loss: 0.160939
Epoch 0008, Loss: 0.150273
Epoch 0009, Loss: 0.141369
Training Duration 3m20.3845105s
Testing on training-data after (re)training
Total Predictions: 60000, Correct Predictions: 59170, Accuracy: 98.62%
Total Predictions: 10000, Correct Predictions: 9744, Accuracy: 97.44%
```
