package onnx

import (
	"math"
	"slices"

	"github.com/lnashier/gonet/internal/onnxfile"
)

// simplify replaces groups of nodes by one that computes the same. Exporters
// write layer normalization and GELU as many small steps, unless they use a
// recent version of ONNX.
func simplify(file *onnxfile.Model) {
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
		if _, done := g.replaced[n]; done {
			continue
		}
		switch n.Operator {
		case "Erf":
			g.findGelu(n)
		case "ReduceMean":
			g.findNormalization(n)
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
	c := g.file.Constants[name]
	if c == nil || len(c.Dims) > 1 {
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
