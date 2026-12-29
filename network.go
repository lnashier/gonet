// Package gonet trains small feedforward neural networks and runs them inside
// Go programs. It is meant for tabular data and uses only the standard library.
//
// Create a network with [New], train it with [Network.Fit] and use it with
// [Network.Predict]. [Network.SaveFile] and [LoadFile] store it between runs.
//
// Networks learn best from inputs of similar size. For plain numbers, set
// Config.Scaling to the result of [Standardize]. For records with categories or
// missing values, use an [Encoder] and [Network.PredictRecord]. Both are saved
// with the network, so that predictions prepare inputs the same way as training.
//
// Check errors with errors.Is and the variables below, such as [ErrShape].
package gonet

import (
	"fmt"
	"math"
	"math/rand/v2"
	"slices"

	"github.com/lnashier/gonet/internal/cpu"
)

// maxParams limits the weights and biases of a network to 1 GB of memory.
const maxParams = 1 << 27

// Layer describes one layer of a network. Every node in it is connected to all
// nodes of the layer before.
type Layer struct {
	Size       int        // number of nodes; required
	Activation Activation // required
}

// Config describes the network that New creates.
type Config struct {
	Inputs int     // number of values in one input; optional with an Encoder
	Layers []Layer // hidden layers, then the output layer
	Seed   uint64  // for the starting weights; 0 picks a random seed

	// Scaling is applied to every input. It is optional; see Standardize.
	Scaling Scaling
	// Encoder lets PredictRecord take records, and is saved with the network.
	// Fit, Evaluate and Predict still take encoded inputs. It is optional, and
	// cannot be combined with Scaling because it already scales numbers.
	Encoder *Encoder
	// TargetScaling is applied to every target during training and undone by
	// Predict, so both use the original units. Losses are measured on the scaled
	// values. It is optional and requires a Linear output layer.
	TargetScaling Scaling
}

func (cfg Config) validate() error {
	if cfg.Encoder != nil {
		if cfg.Encoder.size == 0 {
			return fmt.Errorf("gonet: %w: Encoder is empty; make it with NewEncoder", ErrConfig)
		}
		if cfg.Inputs != cfg.Encoder.size {
			return fmt.Errorf("gonet: %w: Inputs is %d, but Encoder gives %d values", ErrConfig, cfg.Inputs, cfg.Encoder.size)
		}
		if !cfg.Scaling.isZero() {
			return fmt.Errorf("gonet: %w: Scaling cannot be combined with Encoder", ErrConfig)
		}
	}
	if cfg.Inputs <= 0 {
		return fmt.Errorf("gonet: %w: Inputs is %d, must be positive", ErrConfig, cfg.Inputs)
	}
	if err := cfg.Scaling.check("Scaling", cfg.Inputs); err != nil {
		return fmt.Errorf("gonet: %w", err)
	}
	if len(cfg.Layers) == 0 {
		return fmt.Errorf("gonet: %w: no layers", ErrConfig)
	}
	params, inputs := 0, cfg.Inputs
	for i, l := range cfg.Layers {
		if l.Size <= 0 {
			return fmt.Errorf("gonet: %w: layer %d: Size is %d, must be positive", ErrConfig, i, l.Size)
		}
		if !l.Activation.valid() {
			return fmt.Errorf("gonet: %w: layer %d: unknown activation %q", ErrConfig, i, l.Activation)
		}
		if l.Activation == Softmax && i != len(cfg.Layers)-1 {
			return fmt.Errorf("gonet: %w: layer %d: softmax is only for the output layer", ErrConfig, i)
		}
		// Each node has a weight per input and a bias. Dividing avoids overflow.
		if inputs >= maxParams || l.Size > (maxParams-params)/(inputs+1) {
			return fmt.Errorf("gonet: %w: more than %d weights and biases", ErrConfig, maxParams)
		}
		params += l.Size * (inputs + 1)
		inputs = l.Size
	}
	output := cfg.Layers[len(cfg.Layers)-1]
	if err := cfg.TargetScaling.check("TargetScaling", output.Size); err != nil {
		return fmt.Errorf("gonet: %w", err)
	}
	if !cfg.TargetScaling.isZero() && output.Activation != Linear {
		return fmt.Errorf("gonet: %w: TargetScaling requires a linear output layer, not %q", ErrConfig, output.Activation)
	}
	return nil
}

// Network is a feedforward neural network. Create one with New or Load.
//
// Multiple goroutines may use a Network at the same time, except while Fit is
// training it. To train while predicting, train a Clone.
type Network struct {
	inputs int
	layers []layer

	// These never change, so clones share them.
	encoder       *Encoder // nil without one
	scaling       Scaling
	targetScaling Scaling
}

type layer struct {
	activation Activation
	weights    []float64 // one node after another, each with a weight per input
	biases     []float64 // one per node
}

// New creates an untrained network with random starting weights. It returns
// ErrConfig if cfg is invalid.
func New(cfg Config) (*Network, error) {
	if cfg.Encoder != nil && cfg.Inputs == 0 {
		cfg.Inputs = cfg.Encoder.size
	}
	if err := cfg.validate(); err != nil {
		return nil, err
	}

	seed := cfg.Seed
	if seed == 0 {
		seed = rand.Uint64()
	}
	rng := rand.New(rand.NewPCG(seed, 0))

	nn := &Network{
		inputs:        cfg.Inputs,
		layers:        make([]layer, len(cfg.Layers)),
		encoder:       cfg.Encoder,
		scaling:       cfg.Scaling.clone(),
		targetScaling: cfg.TargetScaling.clone(),
	}
	inputs := cfg.Inputs
	for i, l := range cfg.Layers {
		nn.layers[i] = newLayer(inputs, l, rng)
		inputs = l.Size
	}
	return nn, nil
}

func newLayer(inputs int, cfg Layer, rng *rand.Rand) layer {
	l := layer{
		activation: cfg.Activation,
		weights:    make([]float64, inputs*cfg.Size),
		biases:     make([]float64, cfg.Size),
	}
	// Glorot initialization, or He for ReLU and similar ones: weights are uniform in
	// [-limit, limit), sized to keep the signal's scale from layer to layer.
	limit := math.Sqrt(6 / float64(inputs+cfg.Size))
	if cfg.Activation.likeReLU() {
		limit = math.Sqrt(6 / float64(inputs))
	}
	for i := range l.weights {
		l.weights[i] = (2*rng.Float64() - 1) * limit
	}
	return l
}

// Predict returns the network's output for one input, with one value per node of
// the output layer. It returns ErrShape if input has the wrong length, and
// ErrValue if it contains NaN or an infinite value, or is so large that the
// output would.
func (nn *Network) Predict(input []float64) ([]float64, error) {
	if err := nn.checkInput(input); err != nil {
		return nil, fmt.Errorf("gonet: %w", err)
	}
	output, err := nn.predict(input)
	if err != nil {
		return nil, fmt.Errorf("gonet: %w", err)
	}
	return output, nil
}

// PredictRecord encodes a record with the network's Encoder and returns the
// network's output for it. It returns ErrConfig if the network has no Encoder.
func (nn *Network) PredictRecord(r Record) ([]float64, error) {
	if nn.encoder == nil {
		return nil, fmt.Errorf("gonet: %w: the network has no Encoder", ErrConfig)
	}
	input, err := nn.encoder.encode(r)
	if err != nil {
		return nil, fmt.Errorf("gonet: %w", err)
	}
	return nn.Predict(input)
}

// PredictRecords returns the network's output for each record, using several CPU
// cores if there is enough work. If any record is invalid, it returns an error
// that says which one, and no outputs. It returns ErrConfig if the network has no
// Encoder.
func (nn *Network) PredictRecords(records []Record) ([][]float64, error) {
	if nn.encoder == nil {
		return nil, fmt.Errorf("gonet: %w: the network has no Encoder", ErrConfig)
	}
	outputs, errs := make([][]float64, len(records)), make([]error, len(records))
	// Encoding a column takes about as long as computing 200 weights.
	work := len(records) * (nn.countWeights() + 200*len(nn.encoder.columns))
	cpu.Parallel(cores(len(records), work), len(records), func(from, to int) {
		input := make([]float64, nn.encoder.size)
		for i := from; i < to; i++ {
			if errs[i] = nn.encoder.encodeTo(input, records[i]); errs[i] == nil {
				outputs[i], errs[i] = nn.predict(input)
			}
		}
	})
	for i, err := range errs {
		if err != nil {
			return nil, fmt.Errorf("gonet: record %d: %w", i, err)
		}
	}
	return outputs, nil
}

func (nn *Network) countWeights() int {
	n := 0
	for _, l := range nn.layers {
		n += len(l.weights)
	}
	return n
}

// Encoder returns the network's encoder, or nil if it has none. Use it to encode
// more training data for a network that was loaded from a file.
func (nn *Network) Encoder() *Encoder { return nn.encoder }

// PredictBatch returns the network's output for each input, using several CPU
// cores if there is enough work. If any input is invalid, it returns an error and
// no outputs.
func (nn *Network) PredictBatch(inputs [][]float64) ([][]float64, error) {
	for i, input := range inputs {
		if err := nn.checkInput(input); err != nil {
			return nil, fmt.Errorf("gonet: input %d: %w", i, err)
		}
	}
	outputs, errs := make([][]float64, len(inputs)), make([]error, len(inputs))
	cpu.Parallel(cores(len(inputs), len(inputs)*nn.countWeights()), len(inputs), func(from, to int) {
		for i := from; i < to; i++ {
			outputs[i], errs[i] = nn.predict(inputs[i])
		}
	})
	for i, err := range errs {
		if err != nil {
			return nil, fmt.Errorf("gonet: input %d: %w", i, err)
		}
	}
	return outputs, nil
}

// Clone returns an independent copy of the network. Training one does not affect
// the other.
func (nn *Network) Clone() *Network {
	c := *nn
	c.layers = slices.Clone(nn.layers)
	for i := range c.layers {
		c.layers[i].weights = slices.Clone(c.layers[i].weights)
		c.layers[i].biases = slices.Clone(c.layers[i].biases)
	}
	return &c
}

func (nn *Network) checkInput(input []float64) error {
	if len(input) != nn.inputs {
		return fmt.Errorf("%w: got %d values, want %d", ErrShape, len(input), nn.inputs)
	}
	return nn.scaling.checkValues(input)
}

func (nn *Network) predict(input []float64) ([]float64, error) {
	if !nn.scaling.isZero() {
		scaled := make([]float64, len(input))
		nn.scaling.apply(scaled, input)
		input = scaled
	}
	for i := range nn.layers {
		output := make([]float64, len(nn.layers[i].biases))
		nn.layers[i].forward(output, input)
		input = output
	}
	if !nn.targetScaling.isZero() {
		nn.targetScaling.revert(input)
	}
	for i, y := range input {
		if !finite(y) {
			return nil, fmt.Errorf("%w: output %d is %v, because the input or the weights are too large", ErrValue, i, y)
		}
	}
	return input, nil
}

// forward writes the layer's output for input to output.
func (l *layer) forward(output, input []float64) {
	l.sum(output, input)
	l.activation.apply(output)
}

// sum writes each node's weighted sum of input, before activation, to sums.
func (l *layer) sum(sums, input []float64) {
	sumRows(sums, l.weights, input)
	for i, bias := range l.biases {
		sums[i] = bias + sums[i]
	}
}

// dot returns the dot product of a and b, which must have the same length.
// Four independent sums let the CPU work on them in parallel.
func dot(a, b []float64) float64 {
	var s0, s1, s2, s3 float64
	for len(a) >= 4 && len(b) >= 4 {
		s0 += a[0] * b[0]
		s1 += a[1] * b[1]
		s2 += a[2] * b[2]
		s3 += a[3] * b[3]
		a, b = a[4:], b[4:]
	}
	for i := range a {
		s0 += a[i] * b[i]
	}
	return s0 + s1 + s2 + s3
}

// dot2 returns dot(a, x) and dot(b, x), with exactly the same results. Doing
// both at once keeps more of the CPU busy.
func dot2(a, b, x []float64) (float64, float64) {
	var s0, s1, s2, s3, t0, t1, t2, t3 float64
	a, b = a[:len(x)], b[:len(x)]
	for len(x) >= 4 && len(a) >= 4 && len(b) >= 4 {
		x0, x1, x2, x3 := x[0], x[1], x[2], x[3]
		s0 += a[0] * x0
		s1 += a[1] * x1
		s2 += a[2] * x2
		s3 += a[3] * x3
		t0 += b[0] * x0
		t1 += b[1] * x1
		t2 += b[2] * x2
		t3 += b[3] * x3
		a, b, x = a[4:], b[4:], x[4:]
	}
	for i, v := range x {
		s0 += a[i] * v
		t0 += b[i] * v
	}
	return s0 + s1 + s2 + s3, t0 + t1 + t2 + t3
}
