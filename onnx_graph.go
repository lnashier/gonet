package gonet

import (
	"errors"
	"fmt"
	"math"
	"slices"
)

// network turns the model into a Network. It follows the only input through the
// model, where each step must take the result of the one before.
func (m *onnxModel) network() (*Network, error) {
	if len(m.inputs) != 1 {
		return nil, fmt.Errorf("%w: %d inputs, want 1", ErrUnsupported, len(m.inputs))
	}
	if len(m.outputs) == 0 {
		return nil, errors.New("no outputs")
	}
	b := &onnxBuilder{model: m, rank: 2}
	value, dims := m.inputs[0].name, m.inputs[0].dims
	if dims != nil {
		b.rank = len(dims)
	}
	if b.rank == 0 {
		return nil, fmt.Errorf("%w: the input is a single number", ErrUnsupported)
	}
	if b.rank <= 2 && dims != nil {
		b.size = max(0, dims[b.rank-1]) // checked against the first layer
	}

	// Each value is defined once, so this cannot go in circles.
	for {
		derived, rest := m.labels(value, b.label)
		if rest == nil {
			for _, out := range m.outputs {
				if !derived[out] {
					return nil, fmt.Errorf("%w: several outputs, such as %q", ErrUnsupported, out)
				}
			}
			return b.finish()
		}
		if a, next := m.gated(value); a != "" {
			if err := b.activate(a); err != nil {
				return nil, fmt.Errorf("activation %q: %w", a, err)
			}
			value = next
			continue
		}
		if users := m.users[value]; len(users) > 1 {
			return nil, fmt.Errorf("%w: %s, because the model has branches", ErrUnsupported, rest)
		}
		n := m.users[value][0]
		if err := b.step(n, value); err != nil {
			if slices.Contains([]string{"ArgMax", "ZipMap", "Binarizer"}, n.operator) {
				n = rest // the labels are fine, but not what follows
			}
			return nil, fmt.Errorf("%s: %w", n, err)
		}
		output := 0
		if n.operator == "LinearClassifier" {
			output = 1 // the first is the label
		}
		if output >= len(n.outputs) || n.outputs[output] == "" {
			return nil, fmt.Errorf("%s: no output", n)
		}
		if output == 1 {
			b.label = n.outputs[0]
		}
		value = n.outputs[output]
	}
}

func (n *onnxNode) String() string {
	return fmt.Sprintf("operator %s (node %q)", n.operator, n.name)
}

// labels checks if everything that depends on value only turns it, as the
// probabilities of a classifier, into labels. If so, it returns all values that
// were derived; if not, it returns a node that does something else. The label is
// a value that already is one, or empty.
func (m *onnxModel) labels(value, label string) (derived map[string]bool, rest *onnxNode) {
	derived = map[string]bool{value: true}
	add := func(n *onnxNode) (added []string) {
		for _, out := range n.outputs {
			if out != "" && !derived[out] {
				derived[out] = true
				added = append(added, out)
			}
		}
		return added
	}
	probabilities, labels := []string{value}, []string(nil)
	if label != "" {
		derived[label] = true
		labels = append(labels, label)
	}
	for len(probabilities) > 0 {
		p := probabilities[0]
		probabilities = probabilities[1:]
		for _, n := range m.users[p] {
			switch n.operator {
			case "ArgMax", "ZipMap", "Binarizer":
				labels = append(labels, add(n)...)
			case "Identity":
				probabilities = append(probabilities, add(n)...)
			case "Sub", "Concat":
				concat := m.bothClasses(p)
				if concat == nil {
					return nil, n
				}
				probabilities = append(probabilities, add(concat)...)
			default:
				return nil, n
			}
		}
	}
	for len(labels) > 0 {
		l := labels[0]
		labels = labels[1:]
		for _, n := range m.users[l] {
			switch n.operator {
			case "ArrayFeatureExtractor", "Cast", "Identity", "Reshape", "Squeeze":
				labels = append(labels, add(n)...)
			default:
				return nil, n
			}
		}
	}
	return derived, nil
}

// bothClasses returns the node that joins 1-p and p, if that is what the model
// does with p.
func (m *onnxModel) bothClasses(p string) *onnxNode {
	var sub, concat *onnxNode
	for _, n := range m.users[p] {
		switch n.operator {
		case "Sub":
			sub = n
		case "Concat":
			concat = n
		}
	}
	if sub == nil || concat == nil || len(sub.inputs) != 2 || len(sub.outputs) != 1 || sub.inputs[1] != p {
		return nil
	}
	one := m.constants[sub.inputs[0]]
	if one == nil {
		return nil
	}
	if v, err := one.values(); err != nil || len(v) != 1 || v[0] != 1 {
		return nil
	}
	axis := concat.integer("axis", 0)
	if !slices.Equal(concat.inputs, []string{sub.outputs[0], p}) || axis != 1 && axis != -1 ||
		len(m.users[sub.outputs[0]]) != 1 {
		return nil
	}
	return concat
}

// gated recognizes activations that models compute in several steps: SiLU, which
// is x * sigmoid(x), and GELU, which is x * (1 + erf(x / sqrt(2))) / 2. It
// returns the activation and the name of its result.
func (m *onnxModel) gated(x string) (a Activation, result string) {
	users := m.users[x]
	if len(users) != 2 || slices.Contains(m.outputs, x) {
		return "", ""
	}
	for i, product := range users {
		if product.operator != "Mul" || len(product.inputs) != 2 || len(product.outputs) != 1 {
			continue
		}
		factor := product.inputs[0]
		if factor == x {
			factor = product.inputs[1]
		}
		if len(m.users[factor]) != 1 || slices.Contains(m.outputs, factor) {
			continue
		}
		result = product.outputs[0]
		other := users[1-i]
		if other.operator == "Sigmoid" && len(other.outputs) == 1 && other.outputs[0] == factor {
			return SiLU, result
		}

		scaled, ok := m.scaledBy(other, x, 1/math.Sqrt2)
		if !ok {
			continue
		}
		erf := m.onlyUser(scaled)
		if erf == nil || erf.operator != "Erf" {
			continue
		}
		add := m.onlyUser(erf.outputs[0])
		if add == nil || add.operator != "Add" {
			continue
		}
		if one, ok := m.number(add, erf.outputs[0]); !ok || one != 1 {
			continue
		}
		// The division by 2 comes before or after the product.
		if whole := add.outputs[0]; whole != factor {
			if half := m.onlyUser(whole); half != nil {
				if name, ok := m.scaledBy(half, whole, 0.5); ok && name == factor {
					return GELU, result
				}
			}
			continue
		}
		if half := m.onlyUser(result); half != nil {
			if name, ok := m.scaledBy(half, result, 0.5); ok {
				return GELU, name
			}
		}
	}
	return "", ""
}

// onlyUser returns the step that takes value, if there is just one, it has one
// output, and value is not an output of the model.
func (m *onnxModel) onlyUser(value string) *onnxNode {
	users := m.users[value]
	if len(users) != 1 || len(users[0].outputs) != 1 || slices.Contains(m.outputs, value) {
		return nil
	}
	return users[0]
}

// number returns the constant that n combines value with, if it is one number.
func (m *onnxModel) number(n *onnxNode, value string) (float64, bool) {
	if len(n.inputs) != 2 {
		return 0, false
	}
	name := n.inputs[0]
	if name == value {
		name = n.inputs[1]
	}
	t := m.constants[name]
	if t == nil || len(t.dims) > 1 {
		return 0, false
	}
	v, err := t.values()
	if err != nil || len(v) != 1 {
		return 0, false
	}
	return v[0], true
}

// scaledBy returns the result of n if it multiplies value by about factor.
func (m *onnxModel) scaledBy(n *onnxNode, value string, factor float64) (result string, ok bool) {
	c, ok := m.number(n, value)
	if !ok || len(n.outputs) != 1 {
		return "", false
	}
	switch {
	case n.operator == "Mul":
	case n.operator == "Div" && n.inputs[0] == value:
		c = 1 / c
	default:
		return "", false
	}
	return n.outputs[0], math.Abs(c-factor) < 1e-6
}

func (n *onnxNode) integer(attribute string, missing int) int {
	if a := n.attributes[attribute]; a != nil {
		return a.i
	}
	return missing
}

func (n *onnxNode) float(attribute string, missing float64) float64 {
	if a := n.attributes[attribute]; a != nil {
		return a.f
	}
	return missing
}

// onnxBuilder builds a network step by step.
type onnxBuilder struct {
	model   *onnxModel
	rank    int // of the current value: 2 for a list per sample, 1 for one sample
	size    int // values per sample; 0 if not known yet
	scaling Scaling
	layers  []layer
	label   string // the value with a classifier's label, if there is one

	// oneOutput means that a linear classifier has two classes, of which only the
	// second is kept.
	oneOutput bool

	open     bool         // the last layer has no activation yet
	needBias bool         // and may still get a bias
	total    int          // values in all constants used so far
	pending  []onnxChange // changes to the current value, not yet part of the network
}

// onnxChange is an operator with a constant, which has one value or one for
// each value of a sample.
type onnxChange struct {
	operator string
	values   []float64
	first    bool // the constant is the first input
}

func (b *onnxBuilder) step(n *onnxNode, value string) error {
	if n.domain == "ai.onnx.ml" {
		switch n.operator {
		case "Scaler":
			return b.scaler(n)
		case "LinearClassifier", "LinearRegressor":
			return b.linear(n)
		case "Normalizer":
			return b.normalizer(n)
		}
	}
	if !standardDomain(n.domain) {
		return fmt.Errorf("%w: domain %q", ErrUnsupported, n.domain)
	}
	switch n.operator {
	case "Identity":
		return nil
	case "Dropout":
		return b.dropout(n, value)
	case "Cast":
		if to := n.integer("to", 0); to != onnxFloat && to != onnxDouble {
			return fmt.Errorf("%w: conversion to type %d", ErrUnsupported, to)
		}
		return nil
	case "Flatten":
		if n.integer("axis", 1) != 1 || b.rank < 2 {
			return fmt.Errorf("%w: shape", ErrUnsupported)
		}
		b.rank = 2
		return nil
	case "Reshape":
		return b.reshape(n, value)
	}
	if b.rank > 2 {
		return fmt.Errorf("%w: input with %d dimensions", ErrUnsupported, b.rank)
	}
	switch n.operator {
	case "Gemm", "MatMul":
		return b.dense(n, value)
	case "Add", "Sub", "Mul", "Div":
		return b.change(n, value)
	case "Relu":
		return b.activate(ReLU)
	case "Sigmoid":
		return b.activate(Sigmoid)
	case "Tanh":
		return b.activate(Tanh)
	case "LeakyRelu":
		if slope := n.float("alpha", leakySlope); math.Abs(slope-leakySlope) > 1e-6 {
			return fmt.Errorf("%w: slope %.4g, want %v", ErrUnsupported, slope, leakySlope)
		}
		return b.activate(LeakyReLU)
	case "Elu", "Swish":
		if alpha := n.float("alpha", 1); alpha != 1 {
			return fmt.Errorf("%w: alpha %.4g, want 1", ErrUnsupported, alpha)
		}
		if n.operator == "Swish" {
			return b.activate(SiLU)
		}
		return b.activate(ELU)
	case "Gelu":
		if a := n.attributes["approximate"]; a != nil && a.s != "none" {
			return fmt.Errorf("%w: approximation %q", ErrUnsupported, a.s)
		}
		return b.activate(GELU)
	case "BatchNormalization":
		return b.normalize(n, value)
	case "Softmax":
		missing := -1
		if b.model.opset < 13 {
			missing = 1
		}
		if axis := n.integer("axis", missing); axis != -1 && axis != b.rank-1 {
			return fmt.Errorf("%w: axis %d", ErrUnsupported, axis)
		}
		return b.activate(Softmax)
	}
	return ErrUnsupported
}

// constant returns the shape and values of an input that must be a constant.
func (b *onnxBuilder) constant(n *onnxNode, input int) (dims []int, values []float64, err error) {
	if input >= len(n.inputs) || n.inputs[input] == "" {
		return nil, nil, fmt.Errorf("input %d is missing", input)
	}
	t := b.model.constants[n.inputs[input]]
	if t == nil {
		return nil, nil, fmt.Errorf("%w: input %q is not a constant", ErrUnsupported, n.inputs[input])
	}
	if values, err = t.values(); err != nil {
		return nil, nil, err
	}
	// A small file can use a large constant many times.
	if b.total += len(values); b.total > maxParams {
		return nil, nil, fmt.Errorf("%w: more than %d values", ErrUnsupported, maxParams)
	}
	return t.dims, values, nil
}

func (b *onnxBuilder) dropout(n *onnxNode, value string) error {
	if n.inputs[0] != value {
		return fmt.Errorf("%w: computed ratio", ErrUnsupported)
	}
	// Since version 12, the third input can turn it on.
	if len(n.inputs) > 2 && n.inputs[2] != "" {
		t := b.model.constants[n.inputs[2]]
		if t == nil || !slices.Equal(t.raw, []byte{0}) && !slices.Equal(t.ints, []float64{0}) {
			return fmt.Errorf("%w: training mode", ErrUnsupported)
		}
	}
	return nil
}

// reshape accepts shapes that keep a list of values for each sample.
func (b *onnxBuilder) reshape(n *onnxNode, value string) error {
	if n.inputs[0] != value {
		return fmt.Errorf("%w: computed shape", ErrUnsupported)
	}
	_, shape, err := b.constant(n, 1)
	if err != nil {
		return err
	}
	if len(shape) != 2 || shape[0] != -1 && shape[0] != 0 || shape[0] == shape[1] {
		return fmt.Errorf("%w: shape %v", ErrUnsupported, shape)
	}
	size := shape[1]
	switch {
	case b.rank > 2 && size > 0:
		b.size = int(size) // checked against the first layer
	case b.rank == 2 && (size == 0 || size == -1 || b.size > 0 && int(size) == b.size):
	case b.rank > 2 && size == -1:
	default:
		return fmt.Errorf("%w: shape %v", ErrUnsupported, shape)
	}
	b.rank = 2
	return nil
}

// change notes an operator with a constant.
func (b *onnxBuilder) change(n *onnxNode, value string) error {
	if len(n.inputs) != 2 {
		return fmt.Errorf("%d inputs, want 2", len(n.inputs))
	}
	c := onnxChange{operator: n.operator, first: n.inputs[1] == value}
	other := 1
	if c.first {
		other = 0
	}
	dims, values, err := b.constant(n, other)
	if err != nil {
		return err
	}
	if len(dims) > b.rank || len(dims) > 0 && len(values) != dims[len(dims)-1] {
		return fmt.Errorf("%w: constant of shape %v", ErrUnsupported, dims)
	}
	if b.size > 0 && len(values) != 1 && len(values) != b.size {
		return fmt.Errorf("%w: constant with %d values for %d", ErrUnsupported, len(values), b.size)
	}
	if c.first && c.operator == "Div" {
		return fmt.Errorf("%w: division by the input", ErrUnsupported)
	}
	c.values = values
	if b.needBias && c.operator == "Add" && len(b.pending) == 0 {
		b.needBias = false
		biases := b.layers[len(b.layers)-1].biases
		for i := range biases {
			biases[i] = c.at(i)
		}
		return nil
	}
	b.needBias = false
	b.pending = append(b.pending, c)
	return nil
}

// scaler notes a Scaler, which computes (x - offset) * scale.
func (b *onnxBuilder) scaler(n *onnxNode) error {
	b.needBias = false
	for _, part := range []struct{ operator, attribute string }{{"Sub", "offset"}, {"Mul", "scale"}} {
		a := n.attributes[part.attribute]
		if a == nil || len(a.floats) == 0 {
			continue
		}
		if b.size > 0 && len(a.floats) != 1 && len(a.floats) != b.size {
			return fmt.Errorf("%s has %d values for %d", part.attribute, len(a.floats), b.size)
		}
		if b.rank > 2 || !allFinite(a.floats) {
			return fmt.Errorf("%w: %s", ErrUnsupported, part.attribute)
		}
		b.pending = append(b.pending, onnxChange{operator: part.operator, values: a.floats})
	}
	return nil
}

func allFinite(values []float64) bool {
	return !slices.ContainsFunc(values, func(v float64) bool { return !finite(v) })
}

func (c onnxChange) at(i int) float64 {
	if len(c.values) == 1 {
		return c.values[0]
	}
	return c.values[i]
}

// takeScaling returns the pending changes as (x - offset) / scale.
func (b *onnxBuilder) takeScaling(size int) (Scaling, error) {
	s := Scaling{Offsets: make([]float64, size), Scales: make([]float64, size)}
	for i := range size {
		offset, scale := 0.0, 1.0
		for _, c := range b.pending {
			switch v := c.at(i); c.operator {
			case "Add":
				offset -= v * scale
			case "Sub":
				offset += v * scale
				if c.first {
					scale = -scale
				}
			case "Mul":
				scale /= v
			case "Div":
				scale *= v
			}
		}
		if !finite(offset) || !finite(scale) || scale == 0 {
			return Scaling{}, fmt.Errorf("%w: constant 0, or too large a range", ErrUnsupported)
		}
		s.Offsets[i], s.Scales[i] = offset, scale
	}
	b.pending = nil
	return s, nil
}

// takeFactors returns the pending changes as x*factor + term.
func (b *onnxBuilder) takeFactors(size int) (factors, terms []float64) {
	factors, terms = make([]float64, size), make([]float64, size)
	for i := range size {
		factor, term := 1.0, 0.0
		for _, c := range b.pending {
			switch v := c.at(i); c.operator {
			case "Add":
				term += v
			case "Sub":
				term -= v
				if c.first {
					factor, term = -factor, -term
				}
			case "Mul":
				factor, term = factor*v, term*v
			case "Div":
				factor, term = factor/v, term/v
			}
		}
		factors[i], terms[i] = factor, term
	}
	b.pending = nil
	return factors, terms
}

// dense adds a layer: y = alpha * x * weights + beta * biases.
func (b *onnxBuilder) dense(n *onnxNode, value string) error {
	if n.inputs[0] != value {
		return fmt.Errorf("%w: the weights come first", ErrUnsupported)
	}
	dims, w, err := b.constant(n, 1)
	if err != nil {
		return err
	}
	if len(dims) != 2 {
		return fmt.Errorf("%w: weights of shape %v", ErrUnsupported, dims)
	}
	alpha, beta, transposed, hasBias := 1.0, 1.0, false, false
	if n.operator == "Gemm" {
		if n.integer("transA", 0) != 0 || b.rank != 2 {
			return fmt.Errorf("%w: transposed input", ErrUnsupported)
		}
		alpha, beta = n.float("alpha", 1), n.float("beta", 1)
		transposed = n.integer("transB", 0) != 0
		hasBias = len(n.inputs) > 2 && n.inputs[2] != ""
	}
	inputs, size := dims[0], dims[1]
	if transposed {
		inputs, size = size, inputs
	}
	l := layer{activation: Linear, weights: make([]float64, len(w)), biases: make([]float64, size)}
	for i := range size {
		for j := range inputs {
			if transposed {
				l.weights[i*inputs+j] = alpha * w[i*inputs+j]
			} else {
				l.weights[i*inputs+j] = alpha * w[j*size+i]
			}
		}
	}
	if hasBias {
		dims, biases, err := b.constant(n, 2)
		if err != nil {
			return err
		}
		if len(dims) > 0 && len(biases) != dims[len(dims)-1] || len(biases) != 1 && len(biases) != size {
			return fmt.Errorf("%w: biases of shape %v", ErrUnsupported, dims)
		}
		for i := range l.biases {
			l.biases[i] = beta * onnxChange{values: biases}.at(i)
		}
	}

	if err := b.addLayer(l, inputs); err != nil {
		return err
	}
	b.needBias = n.operator == "MatMul"
	return nil
}

// addLayer adds a layer whose activation is not known yet.
func (b *onnxBuilder) addLayer(l layer, inputs int) error {
	if b.oneOutput {
		return fmt.Errorf("%w: a layer after a classifier", ErrUnsupported)
	}
	if b.size > 0 && b.size != inputs {
		return fmt.Errorf("weights for %d values, but there are %d", inputs, b.size)
	}
	if err := b.closeLayer(Linear); err != nil {
		return err
	}
	for _, c := range b.pending {
		if len(c.values) != 1 && len(c.values) != inputs {
			return fmt.Errorf("constant with %d values for %d", len(c.values), inputs)
		}
	}
	if len(b.pending) > 0 {
		if err := b.prepareInput(&l, inputs); err != nil {
			return err
		}
	}
	b.layers = append(b.layers, l)
	b.size, b.open = len(l.biases), true
	return nil
}

// linear adds the layer of a LinearClassifier or LinearRegressor.
func (b *onnxBuilder) linear(n *onnxNode) error {
	if b.rank != 2 {
		return fmt.Errorf("%w: input with %d dimensions", ErrUnsupported, b.rank)
	}
	var weights, biases []float64
	if a := n.attributes["coefficients"]; a != nil {
		weights = slices.Clone(a.floats)
	}
	if a := n.attributes["intercepts"]; a != nil {
		biases = slices.Clone(a.floats)
	}
	if len(biases) == 0 || len(weights) == 0 || len(weights)%len(biases) != 0 {
		return fmt.Errorf("%d coefficients with %d intercepts", len(weights), len(biases))
	}
	if !allFinite(weights) || !allFinite(biases) {
		return errors.New("a coefficient is not finite")
	}
	transform := "NONE"
	if a := n.attributes["post_transform"]; a != nil {
		transform = a.s
	}
	activation, ok := map[string]Activation{"NONE": Linear, "LOGISTIC": Sigmoid, "SOFTMAX": Softmax}[transform]
	if !ok {
		return fmt.Errorf("%w: post_transform %q", ErrUnsupported, transform)
	}
	if n.operator == "LinearClassifier" && len(biases) == 1 {
		return fmt.Errorf("%w: one row of coefficients", ErrUnsupported)
	}

	// For two classes, scikit-learn writes the second one and its opposite.
	inputs, oneOutput := len(weights)/len(biases), false
	if len(biases) == 2 && activation == Sigmoid && biases[0] == -biases[1] {
		opposite := true
		for i, w := range weights[:inputs] {
			opposite = opposite && w == -weights[inputs+i]
		}
		if opposite {
			weights, biases, oneOutput = weights[inputs:], biases[1:], true
		}
	}
	if err := b.addLayer(layer{weights: weights, biases: biases}, inputs); err != nil {
		return err
	}
	b.oneOutput = oneOutput
	return b.closeLayer(activation)
}

// normalizer accepts a Normalizer that has no effect, because the values
// already add up to 1.
func (b *onnxBuilder) normalizer(n *onnxNode) error {
	a := n.attributes["norm"]
	isSoftmax := len(b.layers) > 0 && !b.open && b.layers[len(b.layers)-1].activation == Softmax
	if a == nil || a.s != "L1" || len(b.pending) > 0 || !isSoftmax && !b.oneOutput {
		return ErrUnsupported
	}
	return nil
}

// normalize notes a BatchNormalization, which computes
// (x - mean) / sqrt(variance + epsilon) * scale + offset when predicting.
func (b *onnxBuilder) normalize(n *onnxNode, value string) error {
	if n.inputs[0] != value || b.rank != 2 || n.integer("training_mode", 0) != 0 {
		return ErrUnsupported
	}
	var parts [4][]float64 // scale, offset, mean and variance
	for i := range parts {
		dims, values, err := b.constant(n, i+1)
		if err != nil {
			return err
		}
		if len(dims) != 1 || i > 0 && len(values) != len(parts[0]) || b.size > 0 && len(values) != b.size {
			return fmt.Errorf("constant of shape %v for %d values", dims, b.size)
		}
		parts[i] = values
	}
	scale, epsilon := slices.Clone(parts[0]), n.float("epsilon", 1e-5)
	for i, variance := range parts[3] {
		if !(variance+epsilon > 0) {
			return fmt.Errorf("variance %v", variance)
		}
		scale[i] /= math.Sqrt(variance + epsilon)
	}
	b.needBias = false
	b.pending = append(b.pending, onnxChange{operator: "Sub", values: parts[2]},
		onnxChange{operator: "Mul", values: scale}, onnxChange{operator: "Add", values: parts[1]})
	return nil
}

// prepareInput makes the pending changes part of the network's scaling if
// possible, and of the weights of l, the next layer, if not.
func (b *onnxBuilder) prepareInput(l *layer, inputs int) error {
	if len(b.layers) == 0 {
		pending := b.pending
		s, err := b.takeScaling(inputs)
		if err != nil {
			return err
		}
		if slices.Min(s.Scales) > 0 {
			b.scaling = s
			return nil
		}
		b.pending = pending
	}
	factors, terms := b.takeFactors(inputs)
	for i := range l.biases {
		weights := l.weights[i*inputs : (i+1)*inputs]
		l.biases[i] += dot(weights, terms)
		for j := range weights {
			weights[j] *= factors[j]
		}
	}
	return nil
}

func (b *onnxBuilder) activate(a Activation) error {
	if !b.open {
		return fmt.Errorf("%w: no layer before it", ErrUnsupported)
	}
	return b.closeLayer(a)
}

// closeLayer sets the activation of the last layer, if it is still open, after
// making the pending changes part of its weights.
func (b *onnxBuilder) closeLayer(a Activation) error {
	if len(b.layers) == 0 {
		return nil
	}
	l := &b.layers[len(b.layers)-1]
	if !b.open {
		if l.activation == Softmax {
			return fmt.Errorf("%w: softmax before another layer", ErrUnsupported)
		}
		return nil
	}
	if len(b.pending) > 0 {
		factors, terms := b.takeFactors(len(l.biases))
		inputs := len(l.weights) / len(l.biases)
		for i := range l.biases {
			l.biases[i] = l.biases[i]*factors[i] + terms[i]
			for j := range inputs {
				l.weights[i*inputs+j] *= factors[i]
			}
		}
	}
	l.activation = a
	b.open, b.needBias = false, false
	return nil
}

func (b *onnxBuilder) finish() (*Network, error) {
	if len(b.layers) == 0 {
		return nil, fmt.Errorf("%w: no layers", ErrUnsupported)
	}
	nn := &Network{layers: b.layers, scaling: b.scaling}
	nn.inputs = len(b.layers[0].weights) / len(b.layers[0].biases)
	if len(b.pending) > 0 {
		if !b.open {
			return nil, fmt.Errorf("%w: calculation after the last activation", ErrUnsupported)
		}
		pending := b.pending
		factors, terms := b.takeFactors(b.size)
		if slices.Min(factors) > 0 {
			nn.targetScaling = Scaling{Offsets: terms, Scales: factors}
		} else {
			b.pending = pending
			if err := b.closeLayer(Linear); err != nil {
				return nil, err
			}
		}
	}

	cfg := Config{Inputs: nn.inputs, Scaling: nn.scaling, TargetScaling: nn.targetScaling}
	for _, l := range nn.layers {
		cfg.Layers = append(cfg.Layers, Layer{Size: len(l.biases), Activation: l.activation})
	}
	if err := cfg.validate(); err != nil {
		return nil, err
	}
	if !nn.finite() {
		return nil, errors.New("the weights are too large")
	}
	return nn, nil
}
