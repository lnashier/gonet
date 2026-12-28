package gonet

import (
	"errors"
	"fmt"
	"io"
	"slices"

	"github.com/lnashier/gonet/internal/onnxfile"
)

// ImportONNX reads a feedforward network from an ONNX model, such as one
// exported from PyTorch or scikit-learn. The result can be used, trained and
// saved like any other network.
//
// It supports fully connected layers with the activations of this package,
// batch normalization, constants that scale the inputs or outputs, and
// scikit-learn's StandardScaler and linear models. Batch normalization becomes
// part of the weights, so training continues without it. Dropout is ignored, and
// so are steps that turn a classifier's probabilities into labels; use Argmax.
// For a scikit-learn classifier with two classes, the only output is the
// probability of the second class. Anything else returns ErrUnsupported, with the
// name of the step. A file that is not a valid model returns ErrModel.
//
// Many PyTorch models end with a Linear layer because their loss contains the
// last activation. Use WithOutput to add it.
//
// ImportONNX reads r to the end, so limit the size of files that you do not
// trust.
func ImportONNX(r io.Reader) (*Network, error) {
	data, err := io.ReadAll(r)
	if err != nil {
		return nil, fmt.Errorf("gonet: import ONNX: %w", err)
	}
	g, err := newONNXModel(data)
	if err != nil {
		return nil, fmt.Errorf("gonet: import ONNX: %w: %w", ErrModel, err)
	}
	nn, err := g.network()
	if err != nil {
		if !errors.Is(err, ErrUnsupported) {
			err = fmt.Errorf("%w: %w", ErrModel, err)
		}
		return nil, fmt.Errorf("gonet: import ONNX: %w", err)
	}
	return nn, nil
}

// WithOutput returns a copy of the network with another activation for the
// output layer, which must be Linear. This completes an imported classifier
// whose last activation was left out.
func (nn *Network) WithOutput(activation Activation) (*Network, error) {
	if current := nn.output().activation; current != Linear {
		return nil, fmt.Errorf("gonet: %w: the output activation is %q, not linear", ErrConfig, current)
	}
	if !activation.valid() {
		return nil, fmt.Errorf("gonet: %w: unknown activation %q", ErrConfig, activation)
	}
	if !nn.targetScaling.isZero() && activation != Linear {
		return nil, fmt.Errorf("gonet: %w: TargetScaling requires a linear output layer, not %q", ErrConfig, activation)
	}
	c := nn.Clone()
	c.output().activation = activation
	return c, nil
}

// onnxModel is an ONNX model with an index of which steps use each value.
type onnxModel struct {
	*onnxfile.Model
	users map[string][]*onnxfile.Node
}

func newONNXModel(data []byte) (*onnxModel, error) {
	file, err := onnxfile.Parse(data)
	if err != nil {
		return nil, err
	}
	m := &onnxModel{Model: file, users: map[string][]*onnxfile.Node{}}
	for _, n := range m.Nodes {
		for i, in := range n.Inputs {
			if in != "" && !slices.Contains(n.Inputs[:i], in) {
				m.users[in] = append(m.users[in], n)
			}
		}
	}
	return m, nil
}

// isOutput reports whether value is an output of the model.
func (m *onnxModel) isOutput(value string) bool {
	return slices.ContainsFunc(m.Outputs, func(v onnxfile.Value) bool { return v.Name == value })
}

// constantValues returns the numbers of a constant, which must be finite.
func constantValues(t *onnxfile.Tensor) ([]float64, error) {
	if slices.Contains(t.Dims, 0) {
		return nil, fmt.Errorf("invalid tensor shape %v", t.Dims)
	}
	values, err := t.Float64s()
	if err != nil {
		return nil, err
	}
	for _, v := range values {
		if !finite(v) {
			return nil, fmt.Errorf("tensor contains %v", v)
		}
	}
	return values, nil
}
