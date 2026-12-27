package feedforward

import (
	"encoding/gob"
	"errors"
	"fmt"
	"github.com/lnashier/gonet/fns"
	"github.com/lnashier/gonet/stats"
	"io"
	"math/rand"
	"slices"
	"sync"
	"time"
)

type Node struct {
	Weights []float64
	Bias    float64
}

type Layer struct {
	Nodes []*Node
}

type Network struct {
	shapes []int
	layers []*Layer
	mu     sync.Mutex // guards stats, which may be read while training
	stats  *stats.Training
	af     func(float64) float64
	fd     func(float64) float64
	lr     float64
}

// Load reads a network written by Save. Activation is required because
// functions are not stored with the network; ActivationDerivative is required
// only to resume training.
func Load(src io.Reader, opt ...NetworkOpt) (*Network, error) {
	var layers []*Layer
	if err := gob.NewDecoder(src).Decode(&layers); err != nil {
		return nil, err
	}
	if err := validateLayers(layers); err != nil {
		return nil, err
	}

	opts := defaultNetworkOpts
	opts.apply(opt)
	if opts.activation == nil {
		return nil, errors.New("feedforward: activation function is required")
	}

	nn := &Network{layers: layers}
	nn.shapes = make([]int, len(nn.layers)+1)
	nn.shapes[0] = len(nn.layers[0].Nodes[0].Weights)
	for i, layer := range nn.layers {
		nn.shapes[i+1] = len(layer.Nodes)
	}
	// prediction
	nn.af = opts.activation
	// network may be retrained (resume training)
	nn.fd = opts.activationDerivative
	nn.lr = opts.learningRate

	return nn, nil
}

func validateLayers(layers []*Layer) error {
	if len(layers) == 0 {
		return errors.New("feedforward: invalid model: no layers")
	}
	for l, layer := range layers {
		if layer == nil || len(layer.Nodes) == 0 {
			return fmt.Errorf("feedforward: invalid model: layer %d has no nodes", l)
		}
		var want int
		if l > 0 {
			want = len(layers[l-1].Nodes)
		} else if layer.Nodes[0] != nil {
			want = len(layer.Nodes[0].Weights)
		}
		for i, node := range layer.Nodes {
			if node == nil || len(node.Weights) == 0 || len(node.Weights) != want {
				return fmt.Errorf("feedforward: invalid model: layer %d node %d has wrong number of weights", l, i)
			}
		}
	}
	return nil
}

// New creates a network with random weights. It panics if Shapes has fewer than
// two sizes, if any size is not positive, or if Activation is not set.
func New(opt ...NetworkOpt) *Network {
	opts := defaultNetworkOpts
	opts.apply(opt)

	if len(opts.shapes) < 2 {
		panic("feedforward: Shapes needs at least an input and an output size")
	}
	for _, size := range opts.shapes {
		if size <= 0 {
			panic(fmt.Sprintf("feedforward: Shapes sizes must be positive, got %v", opts.shapes))
		}
	}
	if opts.activation == nil {
		panic("feedforward: Activation is required")
	}

	nn := &Network{shapes: slices.Clone(opts.shapes)}

	// input, hidden(s), output
	nn.layers = make([]*Layer, len(nn.shapes)-1)

	for i := 1; i < len(nn.shapes); i++ {
		layer := &Layer{
			Nodes: make([]*Node, nn.shapes[i]),
		}

		for j := range layer.Nodes {
			layer.Nodes[j] = &Node{
				Weights: fns.RandomVector(nn.shapes[i-1]),
				Bias:    rand.Float64() - 0.5,
			}
		}

		nn.layers[i-1] = layer
	}

	nn.af = opts.activation
	nn.fd = opts.activationDerivative
	nn.lr = opts.learningRate

	return nn
}

// Train fits the network to targets, minimizing squared error. After each epoch
// it calls callback, if not nil, and stops when callback returns false.
// It panics if ActivationDerivative is not set or if the data does not match
// the network's shape.
func (nn *Network) Train(epochs int, inputs, targets [][]float64, callback func(int) bool) {
	nn.checkTrainingData(inputs, targets)

	nn.mu.Lock()
	nn.stats = &stats.Training{
		Start: time.Now(),
	}
	nn.mu.Unlock()
	defer func() {
		nn.mu.Lock()
		nn.stats.End = time.Now()
		nn.mu.Unlock()
	}()

	for epoch := range epochs {
		epochStat := &stats.Epoch{
			ID:    epoch,
			Start: time.Now(),
		}
		nn.stats.Epochs.Store(epoch, epochStat)
		for i, input := range inputs {
			nn.mu.Lock()
			epochStat.Inputs++
			nn.mu.Unlock()
			nn.backward(input, targets[i])
		}
		nn.mu.Lock()
		epochStat.End = time.Now()
		nn.mu.Unlock()
		if callback != nil && !callback(epoch) {
			break
		}
	}
}

func (nn *Network) checkTrainingData(inputs, targets [][]float64) {
	if nn.fd == nil {
		panic("feedforward: ActivationDerivative is required for training")
	}
	if len(inputs) != len(targets) {
		panic(fmt.Sprintf("feedforward: got %d inputs but %d targets", len(inputs), len(targets)))
	}
	outputSize := nn.shapes[len(nn.shapes)-1]
	for i := range inputs {
		if len(inputs[i]) != nn.shapes[0] {
			panic(fmt.Sprintf("feedforward: input %d has %d values, network expects %d", i, len(inputs[i]), nn.shapes[0]))
		}
		if len(targets[i]) != outputSize {
			panic(fmt.Sprintf("feedforward: target %d has %d values, network expects %d", i, len(targets[i]), outputSize))
		}
	}
}

func (nn *Network) String() string {
	return fmt.Sprintf("Shapes: %v\nHidden Layers: %d\n", nn.shapes, len(nn.layers)-1)
}

func (nn *Network) TrainingDuration() time.Duration {
	nn.mu.Lock()
	defer nn.mu.Unlock()
	if nn.stats == nil || nn.stats.Start.IsZero() {
		return -1
	}
	if nn.stats.End.IsZero() {
		return time.Since(nn.stats.Start)
	}
	return nn.stats.End.Sub(nn.stats.Start)
}

func (nn *Network) EpochStats(epoch int) stats.Epoch {
	nn.mu.Lock()
	defer nn.mu.Unlock()
	if nn.stats == nil {
		return stats.Epoch{}
	}
	epochStats, ok := nn.stats.Epochs.Load(epoch)
	if ok {
		return *epochStats.(*stats.Epoch)
	}
	return stats.Epoch{}
}

// Predict returns the network's output for input. It panics if the input size
// does not match the network's first shape.
func (nn *Network) Predict(input []float64) []float64 {
	if len(input) != nn.shapes[0] {
		panic(fmt.Sprintf("feedforward: input has %d values, network expects %d", len(input), nn.shapes[0]))
	}
	activation := input
	for l := range len(nn.layers) {
		activation = nn.forward(activation, l)
	}
	return activation
}

func (nn *Network) Save(w io.Writer) error {
	layers := nn.layers
	return gob.NewEncoder(w).Encode(layers)
}

func (nn *Network) forward(prevActivation []float64, atLayer int) []float64 {
	layer := nn.layers[atLayer]
	activation := make([]float64, len(layer.Nodes))
	for i, node := range layer.Nodes {
		sum := node.Bias
		for j := range prevActivation {
			sum += prevActivation[j] * node.Weights[j]
		}
		activation[i] = nn.af(sum)
	}
	return activation
}

func (nn *Network) backward(input []float64, target []float64) {
	activations := make([][]float64, len(nn.layers))
	activation := input
	for l := range len(nn.layers) {
		activation = nn.forward(activation, l)
		activations[l] = activation
	}

	deltas := make([][]float64, len(nn.layers))

	// deltas
	for l := len(nn.layers) - 1; l >= 0; l-- {
		currLayer := nn.layers[l]
		currActivation := activations[l]
		var nextLayer *Layer
		if l+1 < len(nn.layers) {
			nextLayer = nn.layers[l+1]
		}

		deltas[l] = make([]float64, len(currLayer.Nodes))

		for i := range deltas[l] {
			err := 0.0
			if nextLayer != nil {
				// current is a hidden layer
				for j, node := range nextLayer.Nodes {
					err += deltas[l+1][j] * node.Weights[i]
				}
			} else {
				// current is the output layer
				err = target[i] - currActivation[i]
			}
			deltas[l][i] = err * nn.fd(currActivation[i])
		}
	}

	// update
	for l := len(nn.layers) - 1; l >= 0; l-- {
		var prevLayer *Layer
		var prevActivation []float64
		if l-1 >= 0 {
			prevLayer = nn.layers[l-1]
			prevActivation = activations[l-1]
		}
		currLayer := nn.layers[l]

		for i, currNode := range currLayer.Nodes {
			delta := deltas[l][i]
			currNode.Bias += nn.lr * delta

			if prevLayer != nil {
				// current layer represents either the output layer or a hidden layer beyond the first
				for j, _ := range prevLayer.Nodes {
					currNode.Weights[j] += nn.lr * prevActivation[j] * delta
				}
			} else {
				// current layer is the first hidden layer
				for j := range len(input) {
					currNode.Weights[j] += nn.lr * input[j] * delta
				}
			}
		}
	}
}
