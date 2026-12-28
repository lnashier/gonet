package onnx

import (
	"errors"
	"fmt"
	"math"
	"slices"

	"github.com/lnashier/gonet"
	"github.com/lnashier/gonet/internal/cpu"
	"github.com/lnashier/gonet/internal/onnxfile"
)

// The least number of values that are worth another core: for simple operations
// such as adding, for functions that have an assembly version, and for others.
const (
	minSimple   = 1 << 16
	minFunction = 1 << 14
	minSlow     = 1 << 12
)

// operators has a function for each ONNX operator that this package supports. It
// checks the node's attributes and returns the operator to run. The meaning of
// some operators depends on the opset, their version.
var operators map[string]func(n *onnxfile.Node, opset int) (operator, error)

func init() {
	operators = map[string]func(*onnxfile.Node, int) (operator, error){
		"Add":                arithmetic(addLists, func(a, b int64) int64 { return a + b }),
		"Sub":                arithmetic(subtractLists, func(a, b int64) int64 { return a - b }),
		"Mul":                arithmetic(multiplyLists, func(a, b int64) int64 { return a * b }),
		"Div":                arithmetic(divideLists, nil),
		"Pow":                simple(2, 2, power),
		"Equal":              simple(2, 2, equal),
		"Where":              simple(3, 3, where),
		"Sqrt":               each(math.Sqrt),
		"Erf":                each(math.Erf),
		"Tanh":               each(math.Tanh),
		"Exp":                each(math.Exp),
		"Log":                each(math.Log),
		"Mish":               lists(mishList),
		longMish:             simple(2, 2, mishWithOne),
		"LeakyRelu":          leakyRelu,
		"Sin":                each(math.Sin),
		"Cos":                each(math.Cos),
		"Sigmoid":            lists(sigmoidList),
		"Relu":               simple(1, 1, relu),
		"Gelu":               gelu,
		"Softmax":            softmax,
		"CumSum":             cumulativeSum,
		"ReduceMean":         reduceMean,
		"LayerNormalization": layerNormalization,
		"MatMul":             simple(2, 2, func(in []*Tensor) (*Tensor, error) { return matMul(in[0], in[1]) }),
		"Gemm":               gemm,

		"Conv":               convolution,
		"MaxPool":            maxPool,
		"AveragePool":        averagePool,
		"GlobalAveragePool":  simple(1, 1, globalAveragePool),
		"BatchNormalization": batchNormalization,
		"Clip":               clip,
		"Resize":             resize,

		"QuantizeLinear":        quantize,
		"DequantizeLinear":      dequantize,
		"DynamicQuantizeLinear": func(*onnxfile.Node, int) (operator, error) { return dynamicQuantize, nil },
		"MatMulInteger":         simple(2, 4, matMulInteger),
		"ConvInteger":           convInteger,
		scaledMul:               simple(5, 5, scaledMatMul),
		scaledConv:              scaledConvolution,

		"Cast":            cast,
		"Concat":          concat,
		"ConstantOfShape": constantOfShape,
		"Expand":          simple(2, 2, expand),
		"Flatten":         flatten,
		"Gather":          gather,
		"Identity":        simple(1, 1, func(in []*Tensor) (*Tensor, error) { return in[0], nil }),
		"Reshape":         reshape,
		"Shape":           shape,
		"Slice":           slice,
		"Split":           split,
		"Squeeze":         squeeze,
		"Tile":            simple(2, 2, tile),
		"Transpose":       transpose,
		"Unsqueeze":       unsqueeze,
	}
}

type factory = func(*onnxfile.Node, int) (operator, error)

// checked returns an operator with one output that takes from least to most
// inputs, of which the first least must not be left out.
func checked(least, most int, f func([]*Tensor) (*Tensor, error)) operator {
	return func(in []*Tensor) ([]*Tensor, error) {
		if len(in) < least || len(in) > most {
			return nil, fmt.Errorf("%w: %d inputs", gonet.ErrModel, len(in))
		}
		for i := range least {
			if in[i] == nil {
				return nil, fmt.Errorf("%w: input %d is missing", gonet.ErrModel, i)
			}
		}
		out, err := f(in)
		if err != nil {
			return nil, err
		}
		return []*Tensor{out}, nil
	}
}

// simple returns the factory of an operator without attributes.
func simple(least, most int, f func([]*Tensor) (*Tensor, error)) factory {
	return func(*onnxfile.Node, int) (operator, error) { return checked(least, most, f), nil }
}

// optional returns input i, or nil if it is left out.
func optional(in []*Tensor, i int) *Tensor {
	if i < len(in) {
		return in[i]
	}
	return nil
}

// want returns an error if t is not of the given kind.
func want(t *Tensor, k kind) error {
	if t.kind != k {
		return fmt.Errorf("%w: got a tensor of type %s, want %s", gonet.ErrModel, t.kind, k)
	}
	return nil
}

// list returns the values of a tensor with one dimension, such as a shape.
func list(t *Tensor) ([]int64, error) {
	if err := want(t, intKind); err != nil {
		return nil, err
	}
	if len(t.shape) > 1 {
		return nil, fmt.Errorf("%w: list of shape %v", gonet.ErrShape, t.shape)
	}
	return t.ints, nil
}

// each returns the factory of an operator that computes every value by itself.
func each(f func(float64) float64) factory {
	return simple(1, 1, func(in []*Tensor) (*Tensor, error) {
		x := in[0]
		if err := want(x, floatKind); err != nil {
			return nil, err
		}
		out := reuse(x)
		n := len(x.floats)
		cpu.Parallel(cpu.Cores(n, n, minSlow), n, func(from, to int) {
			for i, v := range x.floats[from:to] {
				out.floats[from+i] = float32(f(float64(v)))
			}
		})
		return out, nil
	})
}

// lists is each for a function that takes lists. The result for a value must not
// depend on where it is in the list.
func lists(f func(dst, src []float32)) factory {
	return simple(1, 1, func(in []*Tensor) (*Tensor, error) {
		x := in[0]
		if err := want(x, floatKind); err != nil {
			return nil, err
		}
		out := reuse(x)
		n := len(x.floats)
		cpu.Parallel(cpu.Cores(n, n, minFunction), n, func(from, to int) { f(out.floats[from:to], x.floats[from:to]) })
		return out, nil
	})
}

// mishWithOne is a Mish that was several steps. The second input is the 1 that
// they added. It can only add dimensions of size 1 to the result.
func mishWithOne(in []*Tensor) (*Tensor, error) {
	x := in[0]
	if err := want(x, floatKind); err != nil {
		return nil, err
	}
	out := reuse(x)
	n := len(x.floats)
	cpu.Parallel(cpu.Cores(n, n, minFunction), n, func(from, to int) { mishList(out.floats[from:to], x.floats[from:to]) })
	if more := len(in[1].shape) - len(x.shape); more > 0 {
		return out.withShape(append(slices.Repeat([]int{1}, more), x.shape...)), nil
	}
	return out, nil
}

// leakyRelu multiplies negative values by a small number.
func leakyRelu(n *onnxfile.Node, opset int) (operator, error) {
	alpha := float32(n.Float("alpha", 0.01))
	return lists(func(dst, src []float32) {
		for i, v := range src {
			if v < 0 {
				v *= alpha
			}
			dst[i] = v
		}
	})(n, opset)
}

func gelu(n *onnxfile.Node, opset int) (operator, error) {
	if a := n.Attributes["approximate"]; a != nil && a.Text == "tanh" {
		return each(func(x float64) float64 {
			return x * (1 + math.Tanh(math.Sqrt(2/math.Pi)*(x+0.044715*x*x*x))) / 2
		})(n, opset)
	}
	return lists(geluList)(n, opset)
}

// arithmetic returns the factory of an operator on two tensors of the same
// kind. Without a function for integers, it divides them.
func arithmetic(floats func(dst, a, b []float32), ints func(a, b int64) int64) factory {
	return simple(2, 2, func(in []*Tensor) (*Tensor, error) {
		a, b := in[0], in[1]
		if a.kind != b.kind || a.kind == boolKind {
			return nil, fmt.Errorf("%w: tensors of type %s and %s", gonet.ErrModel, a.kind, b.kind)
		}
		p, err := pair(a.shape, b.shape)
		if err != nil {
			return nil, err
		}
		if a.kind == floatKind {
			var out *Tensor
			switch {
			case slices.Equal(a.shape, p.shape) && a.buffer != nil && a.buffer.free:
				out = reuse(a)
			case slices.Equal(b.shape, p.shape):
				out = reuse(b)
			default:
				if _, err := sizeOf(p.shape); err != nil {
					return nil, err
				}
				out = newFloats(p.shape)
			}
			combineLists(p, out.floats, a.floats, b.floats, floats)
			return out, nil
		}
		out, err := newTensor(a.kind, p.shape)
		if err != nil {
			return nil, err
		}
		f := ints
		if f == nil {
			if len(out.ints) > 0 && slices.Contains(b.ints, 0) {
				return nil, fmt.Errorf("%w: division by 0", gonet.ErrValue)
			}
			f = func(a, b int64) int64 { return a / b }
		}
		combine(p, out.ints, a.ints, b.ints, f)
		return out, nil
	})
}

func power(in []*Tensor) (*Tensor, error) {
	base, exponent := in[0], in[1]
	if base.kind != floatKind {
		// The result has the type of the base.
		out, err := power([]*Tensor{toFloats(base), exponent})
		if err != nil {
			return nil, err
		}
		return toInts(out), nil
	}
	if exponent.kind != floatKind {
		exponent = toFloats(exponent)
	}
	p, err := pair(base.shape, exponent.shape)
	if err != nil {
		return nil, err
	}
	out, err := newTensor(floatKind, p.shape)
	if err != nil {
		return nil, err
	}
	combine(p, out.floats, base.floats, exponent.floats, func(x, y float32) float32 {
		if y == 2 { // for normalization
			return x * x
		}
		return float32(math.Pow(float64(x), float64(y)))
	})
	return out, nil
}

func equal(in []*Tensor) (*Tensor, error) {
	a, b := in[0], in[1]
	if a.kind != b.kind {
		return nil, fmt.Errorf("%w: tensors of type %s and %s", gonet.ErrModel, a.kind, b.kind)
	}
	p, err := pair(a.shape, b.shape)
	if err != nil {
		return nil, err
	}
	out, err := newTensor(boolKind, p.shape)
	if err != nil {
		return nil, err
	}
	if a.kind == floatKind {
		combine(p, out.ints, a.floats, b.floats, func(x, y float32) int64 { return number(x == y) })
	} else {
		combine(p, out.ints, a.ints, b.ints, func(x, y int64) int64 { return number(x == y) })
	}
	return out, nil
}

func number(yes bool) int64 {
	if yes {
		return 1
	}
	return 0
}

// where picks values from the second input where the first one is true, and from
// the third where it is not.
func where(in []*Tensor) (*Tensor, error) {
	condition, a, b := in[0], in[1], in[2]
	if err := want(condition, boolKind); err != nil {
		return nil, err
	}
	if a.kind != b.kind {
		return nil, fmt.Errorf("%w: tensors of type %s and %s", gonet.ErrModel, a.kind, b.kind)
	}
	p, err := pair(a.shape, b.shape)
	if err != nil {
		return nil, err
	}
	if p, err = pair(condition.shape, p.shape); err != nil {
		return nil, err
	}
	// All three get the same shape first, which is simple; the tensors are small.
	var parts [3]*Tensor
	for i, t := range []*Tensor{condition, a, b} {
		if parts[i], err = expandTo(t, p.shape); err != nil {
			return nil, err
		}
	}
	out, err := newTensor(a.kind, p.shape)
	if err != nil {
		return nil, err
	}
	for i, c := range parts[0].ints {
		from := parts[2]
		if c != 0 {
			from = parts[1]
		}
		if a.kind == floatKind {
			out.floats[i] = from.floats[i]
		} else {
			out.ints[i] = from.ints[i]
		}
	}
	return out, nil
}

func softmax(n *onnxfile.Node, opset int) (operator, error) {
	missing := -1
	if opset < 13 {
		missing = 1
	}
	axis := n.Int("axis", missing)
	return checked(1, 1, func(in []*Tensor) (*Tensor, error) {
		x := in[0]
		if err := want(x, floatKind); err != nil {
			return nil, err
		}
		a, err := axisOf(int64(axis), len(x.shape))
		if err != nil {
			return nil, err
		}
		// Before version 13, everything from the axis on was one list.
		size, stride := x.shape[a], product(x.shape[a+1:])
		if opset < 13 {
			size, stride = size*stride, 1
		}
		out := reuse(x)
		if len(x.floats) == 0 {
			return out, nil
		}
		// Every list starts at one of the first stride values of a block.
		lists := len(x.floats) / size
		cpu.Parallel(cpu.Cores(lists, len(x.floats), minFunction), lists, func(from, to int) {
			if stride == 1 {
				for l := from; l < to; l++ {
					softmaxList(out.floats[l*size:][:size], x.floats[l*size:][:size])
				}
				return
			}
			list := make([]float32, size)
			for l := from; l < to; l++ {
				first := l/stride*size*stride + l%stride
				for i := range list {
					list[i] = x.floats[first+i*stride]
				}
				softmaxList(list, list)
				for i, v := range list {
					out.floats[first+i*stride] = v
				}
			}
		})
		return out, nil
	}), nil
}

func reduceMean(n *onnxfile.Node, opset int) (operator, error) {
	keep := n.Int("keepdims", 1) != 0
	nothing := n.Int("noop_with_empty_axes", 0) != 0
	var axes []int64
	if a := n.Attributes["axes"]; a != nil {
		for _, v := range a.Ints {
			axes = append(axes, int64(v))
		}
	}
	return checked(1, 2, func(in []*Tensor) (*Tensor, error) {
		x, axes := in[0], axes
		if err := want(x, floatKind); err != nil {
			return nil, err
		}
		if t := optional(in, 1); t != nil {
			var err error
			if axes, err = list(t); err != nil {
				return nil, err
			}
		}
		if len(axes) == 0 && nothing {
			return x, nil
		}
		reduced := make([]bool, len(x.shape))
		for i := range reduced {
			reduced[i] = len(axes) == 0
		}
		for _, v := range axes {
			a, err := axisOf(v, len(x.shape))
			if err != nil {
				return nil, err
			}
			reduced[a] = true
		}

		var kept, shape []int // with a size of 1 for reduced dimensions, or without them
		count := 1
		for i, d := range x.shape {
			switch {
			case !reduced[i]:
				kept, shape = append(kept, d), append(shape, d)
			case keep:
				kept, shape = append(kept, 1), append(shape, 1)
				count *= d
			default:
				kept = append(kept, 1)
				count *= d
			}
		}
		out, err := newTensor(floatKind, shape)
		if err != nil {
			return nil, err
		}
		sums := make([]float64, len(out.floats))
		p, err := pair(x.shape, kept)
		if err != nil {
			return nil, err
		}
		p.each(func(_, i, j int) { sums[j] += float64(x.floats[i]) })
		for i, sum := range sums {
			out.floats[i] = float32(sum / float64(count))
		}
		return out, nil
	}), nil
}

func layerNormalization(n *onnxfile.Node, opset int) (operator, error) {
	axis, epsilon := n.Int("axis", -1), n.Float("epsilon", 1e-5)
	return func(in []*Tensor) ([]*Tensor, error) {
		if len(in) < 2 || len(in) > 3 || in[0] == nil || in[1] == nil {
			return nil, fmt.Errorf("%w: inputs", gonet.ErrModel)
		}
		x, scale, offset := in[0], in[1], optional(in, 2)
		for _, t := range in {
			if t != nil && t.kind != floatKind {
				return nil, want(t, floatKind)
			}
		}
		a, err := axisOf(int64(axis), len(x.shape))
		if err != nil {
			return nil, err
		}
		size := product(x.shape[a:])
		// The other outputs are the average and the factor for each block.
		shape := slices.Clone(x.shape)
		for i := a; i < len(shape); i++ {
			shape[i] = 1
		}
		means, err := newTensor(floatKind, shape)
		if err != nil {
			return nil, err
		}
		factors, err := newTensor(floatKind, shape)
		if err != nil {
			return nil, err
		}
		out := reuse(x)
		n := len(means.floats)
		if len(x.floats) == 0 {
			n = 0
		}
		// Usually, scale and offset have one value for each of a block.
		simple := slices.Equal(scale.shape, x.shape[a:]) && (offset == nil || slices.Equal(offset.shape, x.shape[a:]))
		cpu.Parallel(cpu.Cores(n, len(x.floats), minSimple), n, func(first, last int) {
			for i := first; i < last; i++ {
				to := out.floats[i*size:][:size]
				mean, factor := normalizeList(to, x.floats[i*size:][:size], epsilon)
				means.floats[i], factors.floats[i] = float32(mean), float32(factor)
				if simple {
					multiplyLists(to, to, scale.floats)
					if offset != nil {
						addLists(to, to, offset.floats)
					}
				}
			}
		})
		if !simple {
			if out, err = into(out, scale, func(a, b float32) float32 { return a * b }); err != nil {
				return nil, err
			}
			if offset != nil {
				if out, err = into(out, offset, func(a, b float32) float32 { return a + b }); err != nil {
					return nil, err
				}
			}
		}
		return []*Tensor{out, means, factors}, nil
	}, nil
}

// into combines b with t, in place. The shape of b must fit into that of t.
func into(t, b *Tensor, f func(a, b float32) float32) (*Tensor, error) {
	p, err := pair(t.shape, b.shape)
	if err != nil {
		return nil, err
	}
	if len(p.shape) != len(t.shape) || product(p.shape) != len(t.floats) {
		return nil, fmt.Errorf("%w: shape %v does not fit into %v", gonet.ErrShape, b.shape, t.shape)
	}
	combine(p, t.floats, t.floats, b.floats, f)
	return t, nil
}

func cast(n *onnxfile.Node, opset int) (operator, error) {
	to, err := kindOf(onnxfile.Kind(n.Int("to", 0)))
	if err != nil {
		return nil, err
	}
	return checked(1, 1, func(in []*Tensor) (*Tensor, error) {
		x := in[0]
		switch {
		case x.kind == to:
			return x, nil
		case to == floatKind:
			return toFloats(x), nil
		}
		out := &Tensor{shape: x.shape, kind: to, ints: x.ints}
		if x.kind == floatKind {
			if to == intKind {
				return toInts(x), nil
			}
			out.ints = make([]int64, len(x.floats))
			for i, v := range x.floats {
				out.ints[i] = number(v != 0)
			}
		} else if to == boolKind {
			out.ints = make([]int64, len(x.ints))
			for i, v := range x.ints {
				out.ints[i] = number(v != 0)
			}
		}
		return out, nil
	}), nil
}

func toFloats(x *Tensor) *Tensor {
	out := &Tensor{shape: x.shape, floats: make([]float32, len(x.ints))}
	for i, v := range x.ints {
		out.floats[i] = float32(v)
	}
	return out
}

func toInts(x *Tensor) *Tensor {
	out := &Tensor{shape: x.shape, kind: intKind, ints: make([]int64, len(x.floats))}
	for i, v := range x.floats {
		out.ints[i] = int64(v)
	}
	return out
}

func gemm(n *onnxfile.Node, opset int) (operator, error) {
	alpha, beta := float32(n.Float("alpha", 1)), float32(n.Float("beta", 1))
	transposeA, transposeB := n.Int("transA", 0) != 0, n.Int("transB", 0) != 0
	return checked(2, 3, func(in []*Tensor) (*Tensor, error) {
		a, b, c := in[0], in[1], optional(in, 2)
		// In newer versions, the first can have any number of dimensions.
		if len(a.shape) < 2 && transposeA || len(b.shape) != 2 {
			return nil, fmt.Errorf("%w: matrices of shape %v and %v", gonet.ErrShape, a.shape, b.shape)
		}
		if transposeA {
			order := make([]int, len(a.shape))
			for i := range order {
				order[i] = i
			}
			last := len(order) - 1
			order[last], order[last-1] = last-1, last
			a = permute(a, order)
		}
		if transposeB && b.prepared == nil { // the model did it already if so
			b = permute(b, []int{1, 0})
		}
		out, err := matMul(a, b)
		if err != nil {
			return nil, err
		}
		if alpha != 1 {
			for i := range out.floats {
				out.floats[i] *= alpha
			}
		}
		if c == nil {
			return out, nil
		}
		if err := want(c, floatKind); err != nil {
			return nil, err
		}
		return into(out, c, func(x, y float32) float32 { return x + beta*y })
	}), nil
}

var errAttribute = errors.New("an attribute is missing")
