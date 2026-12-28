package onnx

import (
	"fmt"
	"math"
	"slices"

	"github.com/lnashier/gonet"
	"github.com/lnashier/gonet/internal/cpu"
	"github.com/lnashier/gonet/internal/onnxfile"
)

// Some models store numbers in 8 bits. A byte q stands for (q - zero) * scale,
// where zero and scale belong to a whole tensor, or to a part of it. The weights
// stay bytes in memory. The loops for matrices take 32-bit numbers, so each part
// of the weights is converted just before it is needed.

// isBytes reports whether t holds 8-bit integers.
func (t *Tensor) isBytes() bool { return t.kind == byteKind || t.kind == signedKind }

// byteValue returns the integer that a byte of a tensor stands for.
func (k kind) byteValue(v uint8) int64 {
	if k == signedKind {
		return int64(int8(v))
	}
	return int64(v)
}

// widened returns t with ordinary integers if it holds 8-bit ones, and
// otherwise t.
func (t *Tensor) widened() *Tensor {
	if t == nil || !t.isBytes() || t.prepared != nil {
		return t
	}
	out := &Tensor{shape: t.shape, kind: intKind, ints: make([]int64, len(t.bytes))}
	for i, v := range t.bytes {
		out.ints[i] = t.kind.byteValue(v)
	}
	return out
}

// narrowed is the opposite of widened, for a tensor from outside. It returns an
// error if a value does not fit into 8 bits.
func (t *Tensor) narrowed(k kind) (*Tensor, error) {
	out := &Tensor{shape: t.shape, kind: k, bytes: make([]uint8, len(t.ints))}
	for i, v := range t.ints {
		out.bytes[i] = uint8(v)
		if k.byteValue(uint8(v)) != v {
			return nil, fmt.Errorf("%w: %d in a tensor of type %s", gonet.ErrValue, v, k)
		}
	}
	return out, nil
}

// These are not operators of ONNX. The function simplify makes them.
const scaledMul, scaledConv, longMish = "gonet.ScaledMatMul", "gonet.ScaledConv", "gonet.Mish"

// readsBytes has the operators that take 8-bit integers as they are. The others
// get ordinary integers.
var readsBytes = map[string]bool{
	"ConvInteger": true, scaledConv: true, scaledMul: true, "DequantizeLinear": true, "DynamicQuantizeLinear": true, "Flatten": true, "Gather": true, "Identity": true,
	"MatMulInteger": true, "QuantizeLinear": true, "Reshape": true, "Shape": true, "Squeeze": true, "Unsqueeze": true,
}

// withoutBytes returns an operator that gets ordinary integers.
func withoutBytes(run operator) operator {
	return func(in []*Tensor) ([]*Tensor, error) {
		wide := in
		for i, t := range in {
			if t != nil && t.isBytes() {
				if &wide[0] == &in[0] {
					wide = slices.Clone(in)
				}
				wide[i] = t.widened()
			}
		}
		return run(wide)
	}
}

// integers returns the values of a tensor with integers of any size.
func (t *Tensor) integers() ([]int64, error) {
	t = t.widened()
	if err := want(t, intKind); err != nil {
		return nil, err
	}
	return t.ints, nil
}

// zerosOf returns the zeros of a tensor: one for all, or a list of the given
// length. Without a tensor, zero is 0.
func zerosOf(t *Tensor, count int) ([]int64, error) {
	if t == nil {
		return []int64{0}, nil
	}
	zeros, err := t.integers()
	if err != nil {
		return nil, err
	}
	if len(t.shape) > 1 || len(zeros) != 1 && len(zeros) != count {
		return nil, fmt.Errorf("%w: zero points of shape %v, want 1 or %d", gonet.ErrShape, t.shape, count)
	}
	if len(zeros) > 1 && !slices.ContainsFunc(zeros, func(v int64) bool { return v != zeros[0] }) {
		zeros = zeros[:1] // all are the same
	}
	return zeros, nil
}

// differences has q - zero for each byte q.
type differences [256]float32

func newDifferences(k kind, zero int64) *differences {
	var d differences
	for i := range d {
		d[i] = float32(k.byteValue(uint8(i)) - zero)
	}
	return &d
}

func (d *differences) convert(dst []float32, src []uint8) {
	dst = dst[:len(src)]
	for i, v := range src {
		dst[i] = d[v]
	}
}

// centered returns the values of t minus their zeros. Zeros change with
// dimension axis if there are several.
func centered(t *Tensor, zeros []int64, axis int) (*Tensor, error) {
	out := newFloats(t.shape)
	if !t.isBytes() {
		values, err := t.integers()
		if err != nil {
			return nil, err
		}
		inner := product(t.shape[axis+1:])
		for i, v := range values {
			out.floats[i] = float32(v - zeros[i/inner%len(zeros)])
		}
		return out, nil
	}
	if len(zeros) == 1 {
		d := newDifferences(t.kind, zeros[0])
		n := len(t.bytes)
		cpu.Parallel(cpu.Cores(n, n, minSimple), n, func(from, to int) { d.convert(out.floats[from:to], t.bytes[from:to]) })
		return out, nil
	}
	inner := product(t.shape[axis+1:])
	for i, v := range t.bytes {
		out.floats[i] = float32(t.kind.byteValue(v) - zeros[i/inner%len(zeros)])
	}
	return out, nil
}

// centeredMatrices returns the matrices of a MatMulInteger minus their zeros. The
// second one may be prepared.
func centeredMatrices(in []*Tensor) (a, b *Tensor, err error) {
	a, b = in[0], in[1]
	if len(a.shape) == 0 || len(b.shape) == 0 {
		return nil, nil, fmt.Errorf("%w: a single number", gonet.ErrShape)
	}
	zeros, err := zerosOf(optional(in, 2), 1)
	if err != nil {
		return nil, nil, err
	}
	if a, err = centered(a, zeros, 0); err != nil || b.prepared != nil {
		return a, b, err
	}
	last := len(b.shape) - 1
	if zeros, err = zerosOf(optional(in, 3), b.shape[last]); err != nil {
		return nil, nil, err
	}
	b, err = centered(b, zeros, last)
	return a, b, err
}

// scaledMatMul is a MatMulInteger together with the steps after it, which turn
// the result into floating-point numbers and multiply it by the last input.
func scaledMatMul(in []*Tensor) (*Tensor, error) {
	if in[1].prepared != nil && in[1].prepared.dots != nil {
		return multiplyDots(in)
	}
	a, b, err := centeredMatrices(in)
	if err != nil {
		return nil, err
	}
	out, err := matMul(a, b)
	if err != nil {
		return nil, err
	}
	a.release()
	if b != in[1] {
		b.release()
	}
	return scaled(out, in[4])
}

// scaled multiplies the values of t, in place, by those of scale.
func scaled(t, scale *Tensor) (*Tensor, error) {
	if err := want(scale, floatKind); err != nil {
		return nil, err
	}
	p, err := pair(t.shape, scale.shape)
	if err != nil {
		return nil, err
	}
	if !slices.Equal(p.shape, t.shape) {
		// The scale makes the result larger, which is not usual.
		if _, err := sizeOf(p.shape); err != nil {
			return nil, err
		}
		out := newFloats(p.shape)
		combineLists(p, out.floats, t.floats, scale.floats, multiplyLists)
		return out, nil
	}
	combineLists(p, t.floats, t.floats, scale.floats, multiplyLists)
	return t, nil
}

// matMulInteger multiplies matrices of 8-bit integers, minus their zeros. The
// result is exact, although the loops use 32-bit floating-point numbers: those
// can hold every sum of blockDepth products.
func matMulInteger(in []*Tensor) (*Tensor, error) {
	a, b, err := centeredMatrices(in)
	if err != nil {
		return nil, err
	}
	var sums []int64
	out, err := multiplyMatrices(a, b, func(p *multiplication) {
		sums = make([]int64, len(p.dst))
		for start := 0; start < p.inner; start += blockDepth {
			if start > 0 {
				clear(p.dst)
			}
			for batches := range slices.Chunk(p.batches, p.batchesAtOnce(blockDepth)) {
				p.multiply(batches, start, min(blockDepth, p.inner-start))
			}
			for i, v := range p.dst {
				sums[i] += int64(v)
			}
		}
	})
	if err != nil {
		return nil, err
	}
	if sums == nil {
		sums = make([]int64, len(out.floats))
	}
	return &Tensor{shape: out.shape, kind: intKind, ints: sums}, nil
}

// prepareBytes is prepare for a matrix of 8-bit integers with the given zero. It
// keeps the values as bytes.
func prepareBytes(t *Tensor, zero int64) *Tensor {
	if !t.isBytes() || len(t.shape) != 2 || t.shape[0] == 0 || t.shape[1] < tileColumns || t.kind.byteValue(uint8(zero)) != zero {
		return nil
	}
	inner, columns := t.shape[0], t.shape[1]
	n := roundUp(columns, tileColumns) / tileColumns
	s := &strips{depth: inner, bytes: make([]uint8, n*inner*tileColumns), differences: newDifferences(t.kind, zero)}
	for i := range n {
		size := min(tileColumns, columns-i*tileColumns)
		for k := range inner {
			to := s.bytes[(i*inner+k)*tileColumns:][:tileColumns]
			for j := copy(to, t.bytes[k*columns+i*tileColumns:][:size]); j < len(to); j++ {
				to[j] = uint8(zero) // counts as 0
			}
		}
	}
	return &Tensor{shape: t.shape, kind: t.kind, prepared: s}
}

// convInteger is a convolution of 8-bit integers, minus their zeros. Sums above
// 2^24 are rounded as 32-bit floating-point numbers, which the models convert
// them to anyway.
func convInteger(n *onnxfile.Node, opset int) (operator, error) {
	run, err := integerConvolution(n, opset)
	if err != nil {
		return nil, err
	}
	return checked(2, 4, func(in []*Tensor) (*Tensor, error) {
		sums, err := run(in)
		if err != nil {
			return nil, err
		}
		out := &Tensor{shape: sums.shape, kind: intKind, ints: make([]int64, len(sums.floats))}
		for i, v := range sums.floats {
			out.ints[i] = int64(v)
		}
		return out, nil
	}), nil
}

// scaledConvolution is to convInteger what scaledMatMul is to matMulInteger.
func scaledConvolution(n *onnxfile.Node, opset int) (operator, error) {
	run, err := integerConvolution(n, opset)
	if err != nil {
		return nil, err
	}
	runDots, err := dotConvolution(n)
	if err != nil {
		return nil, err
	}
	return checked(5, 5, func(in []*Tensor) (*Tensor, error) {
		if in[1].prepared != nil && in[1].prepared.dots != nil {
			return runDots(in)
		}
		sums, err := run(in)
		if err != nil {
			return nil, err
		}
		return scaled(sums, in[4])
	}), nil
}

// integerConvolution returns a function that computes the sums of a ConvInteger.
func integerConvolution(n *onnxfile.Node, opset int) (func(in []*Tensor) (*Tensor, error), error) {
	run, err := convolution(n, opset)
	if err != nil {
		return nil, err
	}
	return func(in []*Tensor) (*Tensor, error) {
		zeros, err := zerosOf(optional(in, 2), 1)
		if err != nil {
			return nil, err
		}
		x, err := centered(in[0], zeros, 0)
		if err != nil {
			return nil, err
		}
		filters := in[1]
		if filters.kind != floatKind { // otherwise they are prepared
			if filters, err = centeredFilters(filters, optional(in, 3)); err != nil {
				return nil, err
			}
		}
		results, err := run([]*Tensor{x, filters})
		if err != nil {
			return nil, err
		}
		x.release()
		if filters != in[1] {
			filters.release()
		}
		return results[0], nil
	}, nil
}

// centeredFilters returns filters minus their zeros, of which each filter can
// have its own.
func centeredFilters(filters, zeroPoints *Tensor) (*Tensor, error) {
	if len(filters.shape) == 0 {
		return nil, fmt.Errorf("%w: a single number", gonet.ErrShape)
	}
	zeros, err := zerosOf(zeroPoints, filters.shape[0])
	if err != nil {
		return nil, err
	}
	return centered(filters, zeros, 0)
}

// scaling has the scales and zeros of a tensor, which may differ along one
// dimension.
type scaling struct {
	scales []float32
	zeros  []int64
	inner  int // how many values in a row have the same ones
}

func newScaling(x, scale, zero *Tensor, axis int) (scaling, error) {
	if err := want(scale, floatKind); err != nil {
		return scaling{}, err
	}
	s := scaling{scales: scale.floats, inner: max(1, x.len())}
	if len(scale.shape) > 1 {
		return s, fmt.Errorf("%w: scales of shape %v", gonet.ErrUnsupported, scale.shape)
	}
	if len(s.scales) != 1 {
		a, err := axisOf(int64(axis), len(x.shape))
		if err != nil {
			return s, err
		}
		if len(s.scales) != x.shape[a] {
			return s, fmt.Errorf("%w: %d scales for a size of %d", gonet.ErrShape, len(s.scales), x.shape[a])
		}
		s.inner = max(1, product(x.shape[a+1:]))
	}
	var err error
	s.zeros, err = zerosOf(zero, len(s.scales))
	return s, err
}

func (s scaling) at(i int) (scale float32, zero int64) {
	k := i / s.inner
	return s.scales[k%len(s.scales)], s.zeros[k%len(s.zeros)]
}

// dequantize turns integers into the numbers that they stand for.
func dequantize(n *onnxfile.Node, opset int) (operator, error) {
	if n.Int("block_size", 0) != 0 {
		return nil, fmt.Errorf("%w: block_size", gonet.ErrUnsupported)
	}
	axis := n.Int("axis", 1)
	return checked(2, 3, func(in []*Tensor) (*Tensor, error) {
		x := in[0]
		s, err := newScaling(x, in[1], optional(in, 2), axis)
		if err != nil {
			return nil, err
		}
		out := newFloats(x.shape)
		if x.isBytes() && len(s.scales) == 1 {
			d := newDifferences(x.kind, s.zeros[0])
			for i := range d {
				d[i] *= s.scales[0]
			}
			count := len(x.bytes)
			cpu.Parallel(cpu.Cores(count, count, minSimple), count, func(from, to int) { d.convert(out.floats[from:to], x.bytes[from:to]) })
			return out, nil
		}
		values, err := x.integers()
		if err != nil {
			return nil, err
		}
		for i, v := range values {
			scale, zero := s.at(i)
			out.floats[i] = float32(v-zero) * scale
		}
		return out, nil
	}), nil
}

// quantize is the opposite of dequantize. Numbers outside the range get the
// closest value in it.
func quantize(n *onnxfile.Node, opset int) (operator, error) {
	if n.Int("block_size", 0) != 0 {
		return nil, fmt.Errorf("%w: block_size", gonet.ErrUnsupported)
	}
	missing := byteKind
	switch k := onnxfile.Kind(n.Int("output_dtype", 0)); k {
	case 0, onnxfile.Uint8:
	case onnxfile.Int8:
		missing = signedKind
	default:
		return nil, fmt.Errorf("%w: values of type %d", gonet.ErrUnsupported, k)
	}
	axis := n.Int("axis", 1)
	return checked(2, 3, func(in []*Tensor) (*Tensor, error) {
		x, zero, k := in[0], optional(in, 2), missing
		if err := want(x, floatKind); err != nil {
			return nil, err
		}
		if zero != nil {
			if !zero.isBytes() {
				return nil, fmt.Errorf("%w: zero points of type %s", gonet.ErrUnsupported, zero.kind)
			}
			k = zero.kind
		}
		s, err := newScaling(x, in[1], zero, axis)
		if err != nil {
			return nil, err
		}
		out := newBytes(x.shape, k)
		for start := 0; start < len(x.floats); start += s.inner {
			end := min(start+s.inner, len(x.floats))
			scale, zero := s.at(start)
			quantizeList(out.bytes[start:end], x.floats[start:end], scale, zero, k)
		}
		return out, nil
	}), nil
}

func quantizeList(dst []uint8, x []float32, scale float32, zero int64, k kind) {
	low, high := 0.0, 255.0
	if k == signedKind {
		low, high = -128, 127
	}
	cpu.Parallel(cpu.Cores(len(x), len(x), minFunction), len(x), func(from, to int) {
		dst, x := dst[from:to], x[from:to]
		if n := len(x) / 16 * 16; useQuantize && n > 0 {
			if k == signedKind {
				quantizeVector(&dst[0], &x[0], n, scale, int32(zero)+128, 0x80)
			} else {
				quantizeVector(&dst[0], &x[0], n, scale, int32(zero), 0)
			}
			dst, x = dst[n:], x[n:]
		}
		for i, v := range x {
			// Half goes to the even number.
			q := math.RoundToEven(float64(v/scale)) + float64(zero)
			dst[i] = uint8(int32(min(max(q, low), high)))
		}
	})
}

// dynamicQuantize chooses a scale and zero that fit the values, and returns the
// bytes and both.
func dynamicQuantize(in []*Tensor) ([]*Tensor, error) {
	if len(in) != 1 || in[0] == nil {
		return nil, fmt.Errorf("%w: inputs", gonet.ErrModel)
	}
	x := in[0]
	if err := want(x, floatKind); err != nil {
		return nil, err
	}
	low, high := rangeOf(x.floats)
	low, high = min(low, 0), max(high, 0) // 0 must have an exact value
	scale := (high - low) / 255
	if scale == 0 {
		scale = 1
	}
	if !(scale <= math.MaxFloat32) {
		return nil, fmt.Errorf("%w: values from %v to %v", gonet.ErrValue, low, high)
	}
	zero := int64(math.RoundToEven(float64(min(max(-low/scale, 0), 255))))
	out := newBytes(x.shape, byteKind)
	quantizeList(out.bytes, x.floats, scale, zero, byteKind)
	return []*Tensor{out, {floats: []float32{scale}}, {kind: byteKind, bytes: []uint8{uint8(zero)}}}, nil
}

// rangeOf returns the smallest and largest value, or 0 without values.
func rangeOf(x []float32) (low, high float32) {
	if len(x) == 0 {
		return 0, 0
	}
	const size = 1 << 14
	n := (len(x) + size - 1) / size
	if n == 1 {
		return rangeOfPart(x)
	}
	lows, highs := make([]float32, n), make([]float32, n)
	cpu.Parallel(cpu.Cores(n, len(x), minFunction), n, func(from, to int) {
		for i := from; i < to; i++ {
			lows[i], highs[i] = rangeOfPart(x[i*size : min((i+1)*size, len(x))])
		}
	})
	return slices.Min(lows), slices.Max(highs)
}

func rangeOfPart(x []float32) (low, high float32) {
	low, high = x[0], x[0]
	if n := len(x) / 16 * 16; useQuantize && n > 0 {
		low, high = rangeVector(&x[0], n)
		x = x[n:]
	}
	for _, v := range x {
		low, high = min(low, v), max(high, v)
	}
	return low, high
}
