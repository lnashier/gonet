package onnx

import (
	"fmt"
	"math"
	"slices"

	"github.com/lnashier/gonet"
	"github.com/lnashier/gonet/internal/cpu"
	"github.com/lnashier/gonet/internal/onnxfile"
)

// resizing has the settings of Resize. It computes each new value from the 2 or
// 4 closest old ones in every dimension.
type resizing struct {
	cubic     bool
	a         float64 // the shape of the cubic curve
	positions string  // how old and new positions belong together
	inside    bool    // whether to leave out points outside the tensor, and not repeat the edge
	axes      []int   // the dimensions that the settings are for, or nil for all
}

func resize(n *onnxfile.Node, opset int) (operator, error) {
	text := func(name, missing string) string {
		if a := n.Attributes[name]; a != nil && a.Text != "" {
			return a.Text
		}
		return missing
	}
	r := resizing{a: n.Float("cubic_coeff_a", -0.75), positions: text("coordinate_transformation_mode", "half_pixel"), inside: n.Int("exclude_outside", 0) != 0}
	if opset < 11 {
		r.positions = "asymmetric" // the only way at that time
	}
	switch mode := text("mode", "nearest"); mode {
	case "linear":
	case "cubic":
		r.cubic = true
	default:
		return nil, fmt.Errorf("%w: mode %q", gonet.ErrUnsupported, mode)
	}
	if !slices.Contains([]string{"half_pixel", "half_pixel_symmetric", "pytorch_half_pixel", "align_corners", "asymmetric"}, r.positions) {
		return nil, fmt.Errorf("%w: coordinate_transformation_mode %q", gonet.ErrUnsupported, r.positions)
	}
	if n.Int("antialias", 0) != 0 {
		return nil, fmt.Errorf("%w: antialias", gonet.ErrUnsupported)
	}
	if policy := text("keep_aspect_ratio_policy", "stretch"); policy != "stretch" {
		return nil, fmt.Errorf("%w: keep_aspect_ratio_policy %q", gonet.ErrUnsupported, policy)
	}
	if a := n.Attributes["axes"]; a != nil {
		r.axes = a.Ints
	}

	return checked(1, 4, func(in []*Tensor) (*Tensor, error) {
		x := in[0]
		if err := want(x, floatKind); err != nil {
			return nil, err
		}
		// The second input is for a mode that we do not have. Before version 11,
		// it was the scales.
		scales, sizes := optional(in, 2), optional(in, 3)
		if opset < 11 {
			scales, sizes = optional(in, 1), nil
		}
		shape, factors, err := r.target(x.shape, scales, sizes)
		if err != nil {
			return nil, err
		}
		return r.run(x, shape, factors)
	}), nil
}

// target returns the shape of the result, and the factor for each dimension.
func (r resizing) target(from []int, scales, sizes *Tensor) (shape []int, factors []float64, err error) {
	if scales != nil && scales.len() == 0 {
		scales = nil // some exporters write an empty list for one that is left out
	}
	if sizes != nil && sizes.len() == 0 {
		sizes = nil
	}
	if (scales == nil) == (sizes == nil) {
		return nil, nil, fmt.Errorf("%w: want either scales or sizes", gonet.ErrModel)
	}
	shape, factors = slices.Clone(from), slices.Repeat([]float64{1}, len(from))
	axes := make([]int, len(from))
	for i := range axes {
		axes[i] = i
	}
	if r.axes != nil {
		axes = axes[:0]
		for _, v := range r.axes {
			a, err := axisOf(int64(v), len(from))
			if err != nil {
				return nil, nil, err
			}
			if slices.Contains(axes, a) {
				return nil, nil, fmt.Errorf("%w: axis %d occurs twice", gonet.ErrShape, v)
			}
			axes = append(axes, a)
		}
	}

	if sizes != nil {
		to, err := shapeFrom(sizes)
		if err != nil {
			return nil, nil, err
		}
		if len(to) != len(axes) {
			return nil, nil, fmt.Errorf("%w: %d sizes for %d dimensions", gonet.ErrShape, len(to), len(axes))
		}
		for i, a := range axes {
			if from[a] == 0 && to[i] != 0 {
				return nil, nil, fmt.Errorf("%w: a tensor without values", gonet.ErrShape)
			}
			if shape[a] = to[i]; from[a] != 0 {
				factors[a] = float64(to[i]) / float64(from[a])
			}
		}
		return shape, factors, nil
	}
	if err := want(scales, floatKind); err != nil {
		return nil, nil, err
	}
	if len(scales.shape) != 1 || len(scales.floats) != len(axes) {
		return nil, nil, fmt.Errorf("%w: scales of shape %v for %d dimensions", gonet.ErrShape, scales.shape, len(axes))
	}
	for i, a := range axes {
		// With 32 bits, 10 times 0.7 is 7, as in onnxruntime, and not just below.
		size := scales.floats[i] * float32(from[a])
		if !(scales.floats[i] > 0) || !(size <= float32(maxValues)) {
			return nil, nil, fmt.Errorf("%w: a scale of %v", gonet.ErrValue, scales.floats[i])
		}
		shape[a], factors[a] = int(size), float64(scales.floats[i])
	}
	return shape, factors, nil
}

// run resizes one dimension after the other.
func (r resizing) run(x *Tensor, shape []int, factors []float64) (*Tensor, error) {
	if _, err := sizeOf(shape); err != nil {
		return nil, err
	}
	// Those that get smaller come first. So no step needs more memory than the
	// tensor or the result.
	for _, grow := range []bool{false, true} {
		for i, factor := range factors {
			if (shape[i] > x.shape[i]) != grow || factor == 1 && shape[i] == x.shape[i] {
				continue
			}
			x = r.resizeAxis(x, i, shape[i], factor)
		}
	}
	return x, nil
}

func (r resizing) resizeAxis(x *Tensor, axis, size int, factor float64) *Tensor {
	shape := slices.Clone(x.shape)
	shape[axis] = size
	out := newFloats(shape)
	if len(out.floats) == 0 {
		return out
	}
	from, inner := x.shape[axis], product(shape[axis+1:])
	count := 2
	if r.cubic {
		count = 4
	}
	// The points and their weights are the same for every row.
	points, weights := make([]int, size*count), make([]float32, size*count)
	for i := range size {
		r.weigh(points[i*count:][:count], weights[i*count:][:count], i, from, size, factor)
	}

	n := len(out.floats) / inner
	cpu.Parallel(cpu.Cores(n, saturated(len(out.floats), count), minSimple), n, func(first, last int) {
		for i := first; i < last; i++ {
			block, at := i/size*from, i%size*count
			dst := out.floats[i*inner:][:inner]
			clear(dst)
			for k, w := range weights[at:][:count] {
				for j, v := range x.floats[(block+points[at+k])*inner:][:inner] {
					dst[j] += w * v
				}
			}
		}
	})
	return out
}

// weigh writes the old points that new point i depends on, and their weights.
func (r resizing) weigh(points []int, weights []float32, i, from, to int, factor float64) {
	position := (float64(i)+0.5)/factor - 0.5
	switch r.positions {
	case "asymmetric":
		position = float64(i) / factor
	case "align_corners":
		// The first and last points stay at the corners. ONNX's own tests use the
		// size before rounding down, which misses the last corner. We do as
		// onnxruntime does.
		position = 0
		if to > 1 {
			position = float64(i) * float64(from-1) / float64(to-1)
		}
	case "pytorch_half_pixel":
		if to == 1 {
			position = 0
		}
	case "half_pixel_symmetric":
		// The size was rounded down, so move the result to the middle.
		position += float64(from) / 2 * (1 - float64(to)/(factor*float64(from)))
	}

	below := math.Floor(position)
	t := position - below
	exact := [4]float64{1 - t, t}
	start := below
	if r.cubic {
		start--
		near := func(d float64) float64 { return ((r.a+2)*d-(r.a+3))*d*d + 1 }
		far := func(d float64) float64 { return ((d-5)*d+8)*d*r.a - 4*r.a }
		exact = [4]float64{far(1 + t), near(t), near(1 - t), far(2 - t)}
	}
	sum := 0.0
	for k := range points {
		// Beyond the edge, use the point at the edge.
		at := start + float64(k)
		points[k] = int(min(max(at, 0), float64(from-1)))
		if r.inside && at != float64(points[k]) {
			exact[k] = 0
		}
		sum += exact[k]
	}
	for k := range points {
		if r.inside {
			exact[k] /= sum
		}
		weights[k] = float32(exact[k])
	}
}
