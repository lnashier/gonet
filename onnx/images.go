package onnx

import (
	"fmt"
	"math"
	"slices"

	"github.com/lnashier/gonet"
	"github.com/lnashier/gonet/internal/cpu"
	"github.com/lnashier/gonet/internal/onnxfile"
)

// The tensors of image operators have the shape images x channels x height x
// width. Sound and other data with one
// dimension has no height, so these operators add one of size 1.

// window describes how a small window moves over an image. The first value of
// each pair is for the height.
type window struct {
	size, step, spread [2]int // spread is the distance of the points of the window
	before, after      [2]int // empty points around the image
	auto               string // how to choose before and after, if not empty
	roundUp            bool   // whether the last window may reach over the end
	dimensions         int    // 1 or 2, or 0 if the file does not say
}

// maxWindow limits the settings of windows, so that calculations with them
// cannot overflow.
const maxWindow = 1<<15 - 1

func newWindow(n *onnxfile.Node) (window, error) {
	w := window{size: [2]int{1, 1}, step: [2]int{1, 1}, spread: [2]int{1, 1}, roundUp: n.Int("ceil_mode", 0) != 0}
	read := func(name string, least, times int, to ...*[2]int) error {
		a := n.Attributes[name]
		if a == nil {
			return nil
		}
		count := len(a.Ints) / times
		if count > 2 {
			return fmt.Errorf("%w: %s for %d dimensions", gonet.ErrUnsupported, name, count)
		}
		if count == 0 || len(a.Ints)%times != 0 || w.dimensions != 0 && count != w.dimensions {
			return fmt.Errorf("%s %v", name, a.Ints)
		}
		w.dimensions = count
		for i, v := range a.Ints {
			if v < least || v > maxWindow {
				return fmt.Errorf("%s %v", name, a.Ints)
			}
			to[i/count][2-count+i%count] = v
		}
		return nil
	}
	if err := read("kernel_shape", 1, 1, &w.size); err != nil {
		return w, err
	}
	if err := read("strides", 1, 1, &w.step); err != nil {
		return w, err
	}
	if err := read("dilations", 1, 1, &w.spread); err != nil {
		return w, err
	}
	if a := n.Attributes["auto_pad"]; a != nil && a.Text != "NOTSET" && a.Text != "" {
		if !slices.Contains([]string{"SAME_UPPER", "SAME_LOWER", "VALID"}, a.Text) {
			return w, fmt.Errorf("auto_pad %q", a.Text)
		}
		w.auto = a.Text
		return w, nil
	}
	return w, read("pads", 0, 2, &w.before, &w.after)
}

// fit returns the window with the empty points for an image of the given size,
// and the size of the result.
func (w window) fit(image [2]int) (window, [2]int, error) {
	var out [2]int
	for i, size := range image {
		reach := (w.size[i]-1)*w.spread[i] + 1
		if w.auto == "SAME_UPPER" || w.auto == "SAME_LOWER" {
			out[i] = (size + w.step[i] - 1) / w.step[i]
			empty := max(0, (out[i]-1)*w.step[i]+reach-size)
			w.before[i], w.after[i] = empty/2, empty-empty/2
			if w.auto == "SAME_LOWER" {
				w.before[i], w.after[i] = w.after[i], w.before[i]
			}
			continue
		}
		room := size + w.before[i] + w.after[i] - reach
		if room < 0 || size == 0 {
			return w, out, fmt.Errorf("%w: a window of %d for a size of %d", gonet.ErrShape, reach, size)
		}
		out[i] = room/w.step[i] + 1
		if w.roundUp && room%w.step[i] != 0 && out[i]*w.step[i] < size+w.before[i] {
			out[i]++ // unless the window would start after the image
		}
	}
	return w, out, nil
}

// inside returns for which positions of the window, from first to end-1, a point
// of it is inside the image. The point is number k in dimension i.
func (w window) inside(i, k, image, out int) (first, end int) {
	offset := k*w.spread[i] - w.before[i] // of the point at position 0
	if offset < 0 {
		first = (-offset + w.step[i] - 1) / w.step[i]
	}
	if offset < image {
		end = min(out, (image-1-offset)/w.step[i]+1)
	}
	return min(first, end), end
}

// imageOf returns the number of images and channels of a tensor, and the size of
// an image.
func (w window) imageOf(x *Tensor) (images, channels int, size [2]int, err error) {
	if err := want(x, floatKind); err != nil {
		return 0, 0, size, err
	}
	dimensions := len(x.shape) - 2
	if dimensions > 2 {
		return 0, 0, size, fmt.Errorf("%w: images with %d dimensions", gonet.ErrUnsupported, dimensions)
	}
	if dimensions < 1 || w.dimensions != 0 && w.dimensions != dimensions {
		return 0, 0, size, fmt.Errorf("%w: images of shape %v for a window with %d dimensions", gonet.ErrShape, x.shape, w.dimensions)
	}
	size = [2]int{1, x.shape[len(x.shape)-1]}
	if dimensions == 2 {
		size[0] = x.shape[2]
	}
	return x.shape[0], x.shape[1], size, nil
}

// likeImages returns the shape of a result with the dimensions of x.
func likeImages(x *Tensor, channels int, size [2]int) []int {
	return append([]int{x.shape[0], channels}, size[4-len(x.shape):]...)
}

// convolution moves filters over images. Each filter gives one channel of the
// result: the sum of the products of its weights and the points below them.
func convolution(n *onnxfile.Node, opset int) (operator, error) {
	fixed, err := newWindow(n)
	if err != nil {
		return nil, err
	}
	groups := n.Int("group", 1)
	if groups < 1 {
		return nil, fmt.Errorf("%d groups", groups)
	}
	return checked(2, 3, func(in []*Tensor) (*Tensor, error) {
		x, filters, offsets := in[0], in[1], optional(in, 2)
		images, channels, image, err := fixed.imageOf(x)
		if err != nil {
			return nil, err
		}
		count, depth, size, err := fixed.imageOf(filters)
		if err != nil {
			return nil, err
		}
		if len(filters.shape) != len(x.shape) || channels%groups != 0 || count%groups != 0 || depth != channels/groups {
			return nil, fmt.Errorf("%w: filters of shape %v for images of shape %v in %d groups", gonet.ErrShape, filters.shape, x.shape, groups)
		}
		w := fixed
		if n.Attributes["kernel_shape"] != nil && w.size != size || slices.Max(size[:]) > maxWindow || slices.Min(size[:]) < 1 {
			return nil, fmt.Errorf("%w: filters of shape %v for a window of %v", gonet.ErrShape, filters.shape, w.size)
		}
		w.size = size
		if offsets != nil {
			if err := want(offsets, floatKind); err != nil {
				return nil, err
			}
			if !slices.Equal(offsets.shape, []int{count}) {
				return nil, fmt.Errorf("%w: offsets of shape %v for %d filters", gonet.ErrShape, offsets.shape, count)
			}
		}
		w, outSize, err := w.fit(image)
		if err != nil {
			return nil, err
		}
		out, err := newTensor(floatKind, likeImages(x, count, outSize))
		if err != nil {
			return nil, err
		}
		if len(out.floats) == 0 {
			return out, nil
		}

		points, filterPoints := image[0]*image[1], size[0]*size[1]
		n, outPoints := images*count, outSize[0]*outSize[1]
		cpu.Parallel(cpu.Cores(n, saturated(len(out.floats), depth, filterPoints), minSimple), n, func(from, to int) {
			for i := from; i < to; i++ {
				dst := out.floats[i*outPoints:][:outPoints]
				if offsets != nil {
					for j := range dst {
						dst[j] = offsets.floats[i%count]
					}
				}
				filter := i % count
				first := i/count*channels + filter/(count/groups)*depth // the first channel that the filter sees
				for c := range depth {
					w.addProducts(dst, x.floats[(first+c)*points:][:points], filters.floats[(filter*depth+c)*filterPoints:][:filterPoints], outSize, image)
				}
			}
		})
		return out, nil
	}), nil
}

// saturated returns a product, or the largest number if it is larger than that.
func saturated(a int, factors ...int) int {
	for _, b := range factors {
		if b > 0 && a > math.MaxInt/b {
			return math.MaxInt
		}
		a *= b
	}
	return a
}

// addProducts adds the products of one channel with a filter to dst.
func (w window) addProducts(dst, x, filter []float32, out, image [2]int) {
	for i := range w.size[0] {
		firstRow, endRow := w.inside(0, i, image[0], out[0])
		for j := range w.size[1] {
			first, end := w.inside(1, j, image[1], out[1])
			if first == end {
				continue
			}
			v := filter[i*w.size[1]+j]
			for row := firstRow; row < endRow; row++ {
				from := x[(row*w.step[0]+i*w.spread[0]-w.before[0])*image[1]:][:image[1]]
				to := dst[row*out[1]:][:out[1]]
				at := first*w.step[1] + j*w.spread[1] - w.before[1]
				for k := first; k < end; k++ {
					to[k] += v * from[at]
					at += w.step[1]
				}
			}
		}
	}
}

// pool returns an operator that computes each value of the result from the
// points of one channel below the window. Channels are independent.
func pool(w window, f func(w window, dst, x []float32, out, image [2]int)) operator {
	return checked(1, 1, func(in []*Tensor) (*Tensor, error) {
		x := in[0]
		images, channels, image, err := w.imageOf(x)
		if err != nil {
			return nil, err
		}
		w, outSize, err := w.fit(image)
		if err != nil {
			return nil, err
		}
		shape := likeImages(x, channels, outSize)
		if _, err := sizeOf(shape); err != nil {
			return nil, err
		}
		out := newFloats(shape)
		if len(out.floats) == 0 {
			return out, nil
		}
		n, points, outPoints := images*channels, image[0]*image[1], outSize[0]*outSize[1]
		cpu.Parallel(cpu.Cores(n, saturated(len(out.floats), w.size[0], w.size[1]), minSimple), n, func(from, to int) {
			for i := from; i < to; i++ {
				f(w, out.floats[i*outPoints:][:outPoints], x.floats[i*points:][:points], outSize, image)
			}
		})
		return out, nil
	})
}

// eachWindow calls f for every window with each row of points in it that is
// inside the image.
func (w window) eachWindow(out, image [2]int, f func(at, row, first, count int)) {
	for i := range out[0] {
		start, rows := w.points(0, i, image[0])
		for j := range out[1] {
			first, count := w.points(1, j, image[1])
			for row := range rows {
				f(i*out[1]+j, start+row*w.spread[0], first, count)
			}
		}
	}
}

// points returns the first point inside the image of the window at the given
// position in dimension i, and how many there are.
func (w window) points(i, position, image int) (first, count int) {
	first = position*w.step[i] - w.before[i]
	points := w.size[i]
	if first < 0 {
		skip := (-first + w.spread[i] - 1) / w.spread[i]
		first, points = first+skip*w.spread[i], points-skip
	}
	if first >= image {
		return 0, 0
	}
	return first, max(0, min(points, (image-1-first)/w.spread[i]+1))
}

func maxPool(n *onnxfile.Node, opset int) (operator, error) {
	w, err := poolWindow(n)
	if err != nil {
		return nil, err
	}
	return pool(w, func(w window, dst, x []float32, out, image [2]int) {
		for i := range dst {
			dst[i] = float32(math.Inf(-1))
		}
		w.eachWindow(out, image, func(at, row, first, count int) {
			largest := dst[at]
			for k := range count {
				largest = max(largest, x[row*image[1]+first+k*w.spread[1]])
			}
			dst[at] = largest
		})
	}), nil
}

func averagePool(n *onnxfile.Node, opset int) (operator, error) {
	w, err := poolWindow(n)
	if err != nil {
		return nil, err
	}
	withEmpty := n.Int("count_include_pad", 0) != 0
	return pool(w, func(w window, dst, x []float32, out, image [2]int) {
		sums := make([]float64, len(dst))
		w.eachWindow(out, image, func(at, row, first, count int) {
			for k := range count {
				sums[at] += float64(x[row*image[1]+first+k*w.spread[1]])
			}
		})
		// The number of points that count, for each row and column of windows.
		var counts [2][]int
		for i := range counts {
			wide, size := w, image[i]
			if withEmpty {
				// Then the empty points are a part of the image.
				size += w.before[i] + w.after[i]
				wide.before[i] = 0
			}
			for position := range out[i] {
				_, count := wide.points(i, position, size)
				counts[i] = append(counts[i], count)
			}
		}
		for i, sum := range sums {
			dst[i] = float32(sum / float64(counts[0][i/out[1]]*counts[1][i%out[1]]))
		}
	}), nil
}

func poolWindow(n *onnxfile.Node) (window, error) {
	w, err := newWindow(n)
	if err == nil && n.Attributes["kernel_shape"] == nil {
		err = errAttribute
	}
	return w, err
}

// globalAveragePool returns the average of each channel.
func globalAveragePool(in []*Tensor) (*Tensor, error) {
	x := in[0]
	if err := want(x, floatKind); err != nil {
		return nil, err
	}
	if len(x.shape) < 3 || len(x.floats) == 0 {
		return nil, fmt.Errorf("%w: images of shape %v", gonet.ErrShape, x.shape)
	}
	shape := slices.Clone(x.shape)
	for i := 2; i < len(shape); i++ {
		shape[i] = 1
	}
	out := newFloats(shape)
	points := len(x.floats) / len(out.floats)
	n := len(out.floats)
	cpu.Parallel(cpu.Cores(n, len(x.floats), minSimple), n, func(from, to int) {
		for i := from; i < to; i++ {
			sum := 0.0
			for _, v := range x.floats[i*points:][:points] {
				sum += float64(v)
			}
			out.floats[i] = float32(sum / float64(points))
		}
	})
	return out, nil
}

func flatten(n *onnxfile.Node, opset int) (operator, error) {
	axis := n.Int("axis", 1)
	return checked(1, 1, func(in []*Tensor) (*Tensor, error) {
		x := in[0]
		a := len(x.shape)
		if axis != a { // the end is allowed too
			var err error
			if a, err = axisOf(int64(axis), len(x.shape)); err != nil {
				return nil, err
			}
		}
		return x.withShape([]int{product(x.shape[:a]), product(x.shape[a:])}), nil
	}), nil
}

// clip limits values to a range.
func clip(n *onnxfile.Node, opset int) (operator, error) {
	low, high := n.Float("min", math.Inf(-1)), n.Float("max", math.Inf(1))
	return checked(1, 3, func(in []*Tensor) (*Tensor, error) {
		x := in[0]
		// Since version 11, the limits are inputs.
		limits := [2]*Tensor{optional(in, 1), optional(in, 2)}
		for _, l := range limits {
			if l == nil {
				continue
			}
			if err := want(l, x.kind); err != nil {
				return nil, err
			}
			if l.len() != 1 {
				return nil, fmt.Errorf("%w: a limit of shape %v", gonet.ErrShape, l.shape)
			}
		}
		if x.kind != floatKind {
			low, high := int64(math.MinInt64), int64(math.MaxInt64)
			if limits[0] != nil {
				low = limits[0].ints[0]
			}
			if limits[1] != nil {
				high = limits[1].ints[0]
			}
			out := &Tensor{shape: x.shape, kind: x.kind, ints: make([]int64, len(x.ints))}
			for i, v := range x.ints {
				out.ints[i] = min(max(v, low), high)
			}
			return out, nil
		}
		low, high := float32(low), float32(high)
		if limits[0] != nil {
			low = limits[0].floats[0]
		}
		if limits[1] != nil {
			high = limits[1].floats[0]
		}
		out := reuse(x)
		n := len(x.floats)
		cpu.Parallel(cpu.Cores(n, n, minSimple), n, func(from, to int) {
			dst := out.floats[from:to]
			for i, v := range x.floats[from:to] {
				dst[i] = min(max(v, low), high)
			}
		})
		return out, nil
	}), nil
}

// batchNormalization moves and scales each channel by numbers from training.
func batchNormalization(n *onnxfile.Node, opset int) (operator, error) {
	if n.Int("training_mode", 0) != 0 || n.Int("spatial", 1) == 0 {
		return nil, fmt.Errorf("%w: training_mode or spatial", gonet.ErrUnsupported)
	}
	epsilon := n.Float("epsilon", 1e-5)
	return checked(5, 5, func(in []*Tensor) (*Tensor, error) {
		x := in[0]
		for _, t := range in {
			if err := want(t, floatKind); err != nil {
				return nil, err
			}
		}
		if len(x.shape) < 2 {
			return nil, fmt.Errorf("%w: images of shape %v", gonet.ErrShape, x.shape)
		}
		channels := x.shape[1]
		for _, t := range in[1:] {
			if !slices.Equal(t.shape, []int{channels}) {
				return nil, fmt.Errorf("%w: settings of shape %v for %d channels", gonet.ErrShape, t.shape, channels)
			}
		}
		scale, offset, mean, variance := in[1].floats, in[2].floats, in[3].floats, in[4].floats
		out := reuse(x)
		n, points := x.shape[0]*channels, product(x.shape[2:])
		cpu.Parallel(cpu.Cores(n, len(x.floats), minSimple), n, func(from, to int) {
			for i := from; i < to; i++ {
				c := i % channels
				factor := float64(scale[c]) / math.Sqrt(float64(variance[c])+epsilon)
				move := float32(float64(offset[c]) - float64(mean[c])*factor)
				dst := out.floats[i*points:][:points]
				for j, v := range x.floats[i*points:][:points] {
					dst[j] = v*float32(factor) + move
				}
			}
		})
		return out, nil
	}), nil
}
