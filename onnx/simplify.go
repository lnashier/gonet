package onnx

import (
	"maps"
	"math"
	"slices"

	"github.com/lnashier/gonet/internal/onnxfile"
)

// simplify replaces groups of nodes by one that computes the same. Exporters
// write layer normalization and GELU as many small steps, unless they use a
// recent version of ONNX. Convolutions take over the simple steps after them.
func simplify(file *onnxfile.Model) {
	replaceGroups(file, func(g *graph, n *onnxfile.Node) {
		switch n.Operator {
		case "Erf":
			g.findGelu(n)
		case "Exp":
			g.findMish(n)
		case "MatMulInteger":
			g.findScale(n, scaledMul)
		case "ConvInteger":
			g.findScale(n, scaledConv)
		case "ReduceMean":
			g.findNormalization(n)
		case "Conv":
			g.findBatchNormalization(n)
		}
	})
	// This comes second, because a batch normalization can be in between.
	replaceGroups(file, func(g *graph, n *onnxfile.Node) {
		if n.Operator == "Conv" {
			g.findLimits(n)
		}
	})
}

// replaceGroups calls find for each node that it did not replace yet.
func replaceGroups(file *onnxfile.Model, find func(g *graph, n *onnxfile.Node)) {
	g := &graph{file: file, users: map[string][]*onnxfile.Node{}, makers: map[string]*onnxfile.Node{}, replaced: map[*onnxfile.Node]*onnxfile.Node{}}
	for _, n := range file.Nodes {
		for _, name := range n.Inputs {
			g.users[name] = append(g.users[name], n)
		}
		for _, name := range n.Outputs {
			g.makers[name] = n
		}
	}
	for _, out := range file.Outputs {
		g.users[out.Name] = append(g.users[out.Name], nil) // someone outside
	}
	for _, n := range file.Nodes {
		if _, done := g.replaced[n]; !done {
			find(g, n)
		}
	}
	var nodes []*onnxfile.Node
	for _, n := range file.Nodes {
		if other, ok := g.replaced[n]; ok {
			n = other
		}
		if n != nil {
			nodes = append(nodes, n)
		}
	}
	file.Nodes = nodes
}

type graph struct {
	file     *onnxfile.Model
	users    map[string][]*onnxfile.Node // that take a value
	makers   map[string]*onnxfile.Node   // of a value
	replaced map[*onnxfile.Node]*onnxfile.Node
}

// next returns the only node that takes the output of n, if it has the given
// operator, and otherwise nil.
func (g *graph) next(n *onnxfile.Node, operator string) *onnxfile.Node {
	if n == nil || len(n.Outputs) != 1 {
		return nil
	}
	users := g.users[n.Outputs[0]]
	if len(users) != 1 || !is(users[0], operator) {
		return nil
	}
	return users[0]
}

// is reports whether n is a node with the given operator and one output.
func is(n *onnxfile.Node, operator string) bool {
	return n != nil && n.Operator == operator && len(n.Outputs) == 1
}

// other returns the input of a node with two inputs that is not the given one,
// or an empty name.
func other(n *onnxfile.Node, name string) string {
	if n == nil || len(n.Inputs) != 2 {
		return ""
	}
	switch name {
	case n.Inputs[0]:
		return n.Inputs[1]
	case n.Inputs[1]:
		return n.Inputs[0]
	}
	return ""
}

// number returns the value of a constant with one value and at most one
// dimension, or NaN.
func (g *graph) number(name string) float64 {
	if c := g.file.Constants[name]; c == nil || len(c.Dims) > 1 {
		return math.NaN()
	}
	return g.single(name)
}

// single is number for a constant with any number of dimensions.
func (g *graph) single(name string) float64 {
	c := g.file.Constants[name]
	if c == nil {
		return math.NaN()
	}
	if size, err := c.Size(); err != nil || size != 1 {
		return math.NaN()
	}
	v, err := c.Float64s()
	if err != nil {
		return math.NaN()
	}
	return v[0]
}

// replace puts one node in the place of the last of the given ones, and removes
// the others.
func (g *graph) replace(nodes []*onnxfile.Node, operator string, inputs []string, attributes map[string]*onnxfile.Attribute) {
	for _, n := range nodes {
		g.replaced[n] = nil
	}
	last := nodes[len(nodes)-1]
	g.replaced[last] = &onnxfile.Node{Name: last.Name, Operator: operator, Inputs: inputs, Outputs: last.Outputs, Attributes: attributes}
}

// findGelu replaces x * (1 + erf(x/√2)) / 2, where e computes erf.
func (g *graph) findGelu(e *onnxfile.Node) {
	near := func(a, b float64) bool { return math.Abs(a-b) < 1e-6 }
	if !is(e, "Erf") || len(e.Inputs) != 1 {
		return
	}
	scaled := g.makers[e.Inputs[0]]
	if scaled == nil || len(scaled.Inputs) != 2 || len(g.users[e.Inputs[0]]) != 1 {
		return
	}
	x := ""
	switch {
	case is(scaled, "Div") && near(g.number(scaled.Inputs[1]), math.Sqrt2):
		x = scaled.Inputs[0]
	case is(scaled, "Mul") && near(g.number(scaled.Inputs[1]), 1/math.Sqrt2):
		x = scaled.Inputs[0]
	case is(scaled, "Mul") && near(g.number(scaled.Inputs[0]), 1/math.Sqrt2):
		x = scaled.Inputs[1]
	default:
		return
	}
	plus := g.next(e, "Add")
	if plus == nil || g.number(other(plus, e.Outputs[0])) != 1 {
		return
	}
	product := g.next(plus, "Mul")
	if product == nil {
		return
	}
	factor := other(product, plus.Outputs[0])
	if factor == x {
		if half := g.next(product, "Mul"); half != nil && g.number(other(half, product.Outputs[0])) == 0.5 {
			g.replace([]*onnxfile.Node{scaled, e, plus, product, half}, "Gelu", []string{x}, nil)
		}
		return
	}
	if half := g.makers[factor]; is(half, "Mul") && len(g.users[factor]) == 1 && g.number(other(half, x)) == 0.5 {
		g.replace([]*onnxfile.Node{scaled, e, half, plus, product}, "Gelu", []string{x}, nil)
	}
}

// findScale replaces a product of integers that is turned into floating-point
// numbers and multiplied by a scale.
func (g *graph) findScale(n *onnxfile.Node, operator string) {
	cast := g.next(n, "Cast")
	product := g.next(cast, "Mul")
	if product == nil || onnxfile.Kind(cast.Int("to", 0)) != onnxfile.Float32 || len(n.Inputs) != 4 || slices.Contains(n.Inputs, "") {
		return
	}
	scale := other(product, cast.Outputs[0])
	g.replace([]*onnxfile.Node{n, cast, product}, operator, append(slices.Clone(n.Inputs), scale), n.Attributes)
}

// findMish replaces x * tanh(ln(1 + e^x)), where e computes e^x.
func (g *graph) findMish(e *onnxfile.Node) {
	plus := g.next(e, "Add")
	if plus == nil || len(e.Inputs) != 1 {
		return
	}
	x, one := e.Inputs[0], other(plus, e.Outputs[0])
	number := one
	if m := g.makers[one]; is(m, "Reshape") && len(m.Inputs) == 2 {
		number = m.Inputs[0]
	}
	tanh := g.next(g.next(plus, "Log"), "Tanh")
	product := g.next(tanh, "Mul")
	if g.single(number) != 1 || product == nil || other(product, tanh.Outputs[0]) != x {
		return
	}
	g.replace([]*onnxfile.Node{e, plus, g.next(plus, "Log"), tanh, product}, longMish, []string{x, one}, nil)
}

// findNormalization replaces a layer normalization over the last dimension,
// where m computes the average.
func (g *graph) findNormalization(m *onnxfile.Node) {
	if !g.averagesLast(m) {
		return
	}
	x := m.Inputs[0]
	centered := g.next(m, "Sub")
	if centered == nil || len(centered.Inputs) != 2 || centered.Inputs[0] != x || centered.Inputs[1] != m.Outputs[0] {
		return
	}
	// The difference is needed twice: for the variance and for the result.
	c := centered.Outputs[0]
	var square, quotient *onnxfile.Node
	for _, n := range g.users[c] {
		switch {
		case is(n, "Pow") && len(n.Inputs) == 2 && n.Inputs[0] == c && g.number(n.Inputs[1]) == 2,
			is(n, "Mul") && slices.Equal(n.Inputs, []string{c, c}):
			square = n
		case is(n, "Div") && len(n.Inputs) == 2 && n.Inputs[0] == c:
			quotient = n
		default:
			return
		}
	}
	variance := g.next(square, "ReduceMean")
	if quotient == nil || !g.averagesLast(variance) {
		return
	}
	plus := g.next(variance, "Add")
	if plus == nil {
		return
	}
	epsilon := g.number(other(plus, variance.Outputs[0]))
	root := g.next(plus, "Sqrt")
	if root == nil || g.next(root, "Div") != quotient || quotient.Inputs[1] != root.Outputs[0] || !(epsilon >= 0) {
		return
	}
	scaled := g.next(quotient, "Mul")
	if scaled == nil {
		return
	}
	scale := other(scaled, quotient.Outputs[0])
	moved := g.next(scaled, "Add")
	if moved == nil {
		return
	}
	offset := other(moved, scaled.Outputs[0])
	for _, name := range []string{scale, offset} {
		if t := g.file.Constants[name]; t == nil || len(t.Dims) != 1 {
			return
		}
	}
	g.replace([]*onnxfile.Node{m, centered, square, variance, plus, root, quotient, scaled, moved}, "LayerNormalization",
		[]string{x, scale, offset}, map[string]*onnxfile.Attribute{"axis": {Int: -1}, "epsilon": {Float: epsilon}})
}

// findLimits lets a convolution do the Relu or Clip after it, while the values
// are still in the cache of the processor.
func (g *graph) findLimits(c *onnxfile.Node) {
	low, high := math.Inf(-1), math.Inf(1)
	limits := g.next(c, "Relu")
	if limits != nil {
		low = 0
	} else if limits = g.next(c, "Clip"); limits != nil {
		low, high = limits.Float("min", low), limits.Float("max", high)
		for i, limit := range []*float64{&low, &high} {
			if len(limits.Inputs) > i+1 && limits.Inputs[i+1] != "" {
				*limit = g.number(limits.Inputs[i+1])
			}
		}
	}
	if limits == nil || !(low <= high) || len(limits.Inputs) == 0 || limits.Inputs[0] != c.Outputs[0] {
		return
	}
	attributes := maps.Clone(c.Attributes)
	if attributes == nil {
		attributes = map[string]*onnxfile.Attribute{}
	}
	attributes[lowest], attributes[highest] = &onnxfile.Attribute{Float: low}, &onnxfile.Attribute{Float: high}
	g.replace([]*onnxfile.Node{c, limits}, "Conv", c.Inputs, attributes)
}

// findBatchNormalization makes a batch normalization after a convolution a part
// of its weights and offsets.
func (g *graph) findBatchNormalization(c *onnxfile.Node) {
	b := g.next(c, "BatchNormalization")
	if b == nil || len(b.Inputs) != 5 || b.Inputs[0] != c.Outputs[0] || len(c.Inputs) < 2 || len(c.Inputs) > 3 ||
		b.Int("training_mode", 0) != 0 || b.Int("spatial", 1) == 0 {
		return
	}
	// If other steps use the filters too, keep them, so that a damaged model
	// cannot ask for any number of copies.
	filters := g.file.Constants[c.Inputs[1]]
	if filters == nil || len(g.users[c.Inputs[1]]) != 1 || len(filters.Dims) < 3 || filters.Dims[0] < 1 {
		return
	}
	weights, err := filters.Float32s()
	if err != nil || !filters.IsFloat() || len(weights) == 0 {
		return
	}
	count := filters.Dims[0]
	// The scales, offsets, averages and variances, and the offsets of the
	// convolution.
	names := b.Inputs[1:]
	if len(c.Inputs) == 3 && c.Inputs[2] != "" {
		names = append(slices.Clone(names), c.Inputs[2])
	}
	values := [5][]float64{4: make([]float64, count)}
	for i, name := range names {
		t := g.file.Constants[name]
		if t == nil || !t.IsFloat() || !slices.Equal(t.Dims, []int{count}) {
			return
		}
		if values[i], err = t.Float64s(); err != nil {
			return
		}
	}
	epsilon := b.Float("epsilon", 1e-5)
	weights = slices.Clone(weights)
	offsets := make([]float32, count)
	each := len(weights) / count
	for i := range count {
		factor := values[0][i] / math.Sqrt(values[3][i]+epsilon)
		for j := range weights[i*each:][:each] {
			weights[i*each+j] = float32(float64(weights[i*each+j]) * factor)
		}
		offsets[i] = float32((values[4][i]-values[2][i])*factor + values[1][i])
	}
	merged, moved := c.Outputs[0]+" weights", c.Outputs[0]+" offsets"
	if g.taken(merged) || g.taken(moved) {
		return
	}
	g.file.Constants[merged] = onnxfile.FromFloat32s(weights, filters.Dims...)
	g.file.Constants[moved] = onnxfile.FromFloat32s(offsets, count)
	g.replace([]*onnxfile.Node{c, b}, "Conv", []string{c.Inputs[0], merged, moved}, c.Attributes)
}

// taken reports whether a value has the name.
func (g *graph) taken(name string) bool {
	return g.file.Constants[name] != nil || g.makers[name] != nil || g.users[name] != nil ||
		slices.ContainsFunc(g.file.Inputs, func(v onnxfile.Value) bool { return v.Name == name })
}

// averagesLast reports whether n computes averages over the last dimension only,
// and keeps it with a size of 1.
func (g *graph) averagesLast(n *onnxfile.Node) bool {
	if !is(n, "ReduceMean") || n.Int("keepdims", 1) == 0 {
		return false
	}
	if a := n.Attributes["axes"]; a != nil {
		return len(n.Inputs) == 1 && slices.Equal(a.Ints, []int{-1})
	}
	return len(n.Inputs) == 2 && g.number(n.Inputs[1]) == -1
}

// foldable has the operators that are computed when the model is loaded if all
// their inputs are constants. Their results are never larger than their inputs,
// so that a damaged model cannot make them use up all memory.
var foldable = map[string]bool{"Cast": true, "Reshape": true, "Shape": true, "Slice": true, "Sqrt": true, "Squeeze": true, "Transpose": true, "Unsqueeze": true}

// fold returns the results of a step whose inputs are all constants, or nil if
// it must wait until the model runs.
func (m *Model) fold(n *onnxfile.Node, s step, left *int) []*Tensor {
	if !foldable[n.Operator] {
		return nil
	}
	var inputs []*Tensor
	size := 0
	for _, i := range s.inputs {
		var t *Tensor
		if i >= 0 {
			if t = m.constants[i]; t == nil {
				return nil
			}
			size += t.len()
		}
		inputs = append(inputs, t)
	}
	if *left -= size; *left < 0 {
		return nil // for models that change the same weights again and again
	}
	results, err := s.run(inputs)
	if err != nil || len(results) < len(s.outputs) {
		return nil // Run reports it
	}
	return results
}
