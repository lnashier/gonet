package onnx

import (
	"fmt"
	"math"
	"slices"

	"github.com/lnashier/gonet"
	"github.com/lnashier/gonet/internal/cpu"
	"github.com/lnashier/gonet/internal/onnxfile"
)

// limitsOf returns the range that simplify merged into a convolution. The names
// are not those of ONNX.
func limitsOf(n *onnxfile.Node) (low, high float32) {
	return float32(n.Float(lowest, math.Inf(-1))), float32(n.Float(highest, math.Inf(1)))
}

const lowest, highest = "gonet.lowest", "gonet.highest"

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
	low, high := limitsOf(n)
	return checked(2, 3, func(in []*Tensor) (*Tensor, error) {
		x, filters, offsets := in[0], in[1], optional(in, 2)
		if err := want(x, floatKind); err != nil {
			return nil, err
		}
		if err := want(filters, floatKind); err != nil {
			return nil, err
		}
		c, shape, err := newConvolving(n, fixed, x, filters, groups)
		if err != nil {
			return nil, err
		}
		count := filters.shape[0]
		if offsets != nil {
			if err := want(offsets, floatKind); err != nil {
				return nil, err
			}
			if !slices.Equal(offsets.shape, []int{count}) {
				return nil, fmt.Errorf("%w: offsets of shape %v for %d filters", gonet.ErrShape, offsets.shape, count)
			}
		}
		out := newFloats(shape)
		if len(out.floats) == 0 {
			return out, nil
		}
		c.x, c.dst, c.low, c.high = x.floats, out.floats, low, high
		if offsets != nil {
			c.offsets = offsets.floats
		}
		if c.depth == 0 {
			// Without channels, only the offsets are left.
			for i := range c.images * count {
				c.start(i, 0, len(out.floats)/(c.images*count))
				c.finish(i, 0, len(out.floats)/(c.images*count))
			}
			return out, nil
		}
		if c.depth == 1 && filters.prepared == nil {
			w, image := c.window, c.image
			if saturated(image[0]+w.before[0]+w.after[0], image[1]+w.before[1]+w.after[1]+w.step[1]*(imageLanes+1)) > maxValues {
				return nil, fmt.Errorf("%w: too many empty points around images of shape %v", gonet.ErrShape, x.shape)
			}
			c.eachChannel(filters.floats)
			return out, nil
		}
		c.weights = filters.prepared
		if c.weights == nil {
			if c.weights, err = cutFilters(filters, groups); err != nil {
				return nil, err
			}
		}
		c.allChannels()
		return out, nil
	}), nil
}

// convolving has everything that one convolution needs.
type convolving struct {
	window
	image, out     [2]int
	images, groups int
	depth          int // the channels that each filter sees
	filters        int // for each group
	weights        *strips
	x, dst         []float32
	offsets        []float32
	low, high      float32
}

// newConvolving checks the shapes, and returns what follows from them, together
// with the shape of the result.
func newConvolving(n *onnxfile.Node, w window, x, filters *Tensor, groups int) (*convolving, []int, error) {
	images, channels, image, err := w.shapeOf(x)
	if err != nil {
		return nil, nil, err
	}
	count, depth, size, err := w.shapeOf(filters)
	if err != nil {
		return nil, nil, err
	}
	if len(filters.shape) != len(x.shape) || channels%groups != 0 || count%groups != 0 || depth != channels/groups {
		return nil, nil, fmt.Errorf("%w: filters of shape %v for images of shape %v in %d groups", gonet.ErrShape, filters.shape, x.shape, groups)
	}
	if n.Attributes["kernel_shape"] != nil && w.size != size || slices.Max(size[:]) > maxWindow || slices.Min(size[:]) < 1 {
		return nil, nil, fmt.Errorf("%w: filters of shape %v for a window of %v", gonet.ErrShape, filters.shape, w.size)
	}
	w.size = size
	w, out, err := w.fit(image)
	if err != nil {
		return nil, nil, err
	}
	shape := likeImages(x, count, out)
	if _, err := sizeOf(shape); err != nil {
		return nil, nil, err
	}
	return &convolving{window: w, image: image, out: out, images: images, groups: groups, depth: depth, filters: count / groups}, shape, nil
}

// start and finish are for some points of a channel of the result, before and
// after adding products to them.

func (c *convolving) start(channel, from, to int) {
	offset := float32(0)
	if c.offsets != nil {
		offset = c.offsets[channel%len(c.offsets)]
	}
	dst := c.channel(channel)[from:to]
	n := min(len(dst), 16)
	for i := range dst[:n] {
		dst[i] = offset
	}
	for ; n < len(dst); n *= 2 {
		copy(dst[n:], dst[:n]) // faster than one by one
	}
}

func (c *convolving) finish(channel, from, to int) {
	if c.low > float32(math.Inf(-1)) || c.high < float32(math.Inf(1)) {
		dst := c.channel(channel)[from:to]
		limitList(dst, dst, c.low, c.high)
	}
}

func (c *convolving) channel(i int) []float32 {
	size := c.out[0] * c.out[1]
	return c.dst[i*size:][:size]
}

// cutFilters cuts the weights of all filters into strips of tileRows filters,
// one group after the other. The depth is one channel after the other, and in it
// one row of the filter after the other.
func cutFilters(filters *Tensor, groups int) (*strips, error) {
	each := filters.shape[0] / groups
	depth := product(filters.shape[1:])
	n := roundUp(each, tileRows) / tileRows
	if saturated(n, tileRows, groups, depth) > maxValues {
		return nil, fmt.Errorf("%w: filters of shape %v in %d groups are too large", gonet.ErrShape, filters.shape, groups)
	}
	s := &strips{values: make([]float32, n*tileRows*groups*depth), depth: depth}
	size := depth * tileRows
	cpu.Parallel(cpu.Cores(n*groups, len(s.values), minWork), n*groups, func(from, to int) {
		for i := from; i < to; i++ {
			cutRows(s.values[i*size:][:size], filters.floats[i/n*each*depth:][:each*depth], depth, i%n, 0)
		}
	})
	return s, nil
}

// prepareFilters returns filters that are already cut into strips, or nil if
// that is not worth it.
func prepareFilters(t *Tensor, groups int) *Tensor {
	if t.kind != floatKind || !worthCutting(t, groups, tileRows) {
		return nil
	}
	s, err := cutFilters(t, groups)
	if err != nil {
		return nil
	}
	return &Tensor{shape: t.shape, prepared: s}
}

// worthCutting reports whether to cut filters into strips with the given number
// of rows. Some are used in another way, or would need much more memory.
func worthCutting(t *Tensor, groups, rows int) bool {
	return len(t.shape) >= 3 && groups >= 1 && t.len() > 0 && t.shape[1] != 1 && t.shape[0]%groups == 0 && t.shape[0]/groups >= rows
}

// stripsAtOnce is how many strips of points to compute before going on to the
// next ones.
const stripsAtOnce = 8

// joinRows makes one long row of an image if the rows do not matter, which is
// faster.
func (c *convolving) joinRows() {
	if c.size == [2]int{1, 1} && c.step == [2]int{1, 1} && c.before == [2]int{} && c.after == [2]int{} {
		c.image = [2]int{1, c.image[0] * c.image[1]}
		c.out = c.image
	}
}

// allChannels computes a convolution as a multiplication of two matrices. The
// first has a row for each filter, with its weights. The second has a column for
// each point of the result, with the points of the image below the filter.
func (c *convolving) allChannels() {
	c.joinRows()
	points, outPoints := c.image[0]*c.image[1], c.out[0]*c.out[1]
	depth := c.weights.depth
	stripsA := roundUp(c.filters, tileRows) / tileRows
	stripsB := roundUp(outPoints, tileColumns) / tileColumns
	if useVectors && points == 1 && outPoints == 1 && c.size == [2]int{1, 1} {
		c.onePoint(stripsA)
		return
	}

	// For a window with several points, first copy the channels.
	var l layout
	var copied []float32
	if len(c.x) > 0 && c.size != [2]int{1, 1} {
		l = c.newLayout(maxTileColumns)
		channels := len(c.x) / points
		// Unusual settings could need much more memory than the image.
		if size := saturated(l.size, channels); size <= 8*len(c.x)+1<<16 {
			memory := getBuffer(size)
			defer buffers.Put(memory)
			copied = *memory
			cpu.Parallel(cpu.Cores(channels, size, minSimple), channels, func(from, to int) {
				for i := from; i < to; i++ {
					l.copy(copied[i*l.size:][:l.size], c.x[i*points:][:points])
				}
			})
		}
	}

	// Each core takes some strips of points, for one group of one image.
	n := c.images * c.groups * stripsB
	cpu.Parallel(cpu.Cores(n, saturated(len(c.dst), depth), minWork), n, func(from, to int) {
		cut := getBuffer(stripsAtOnce*min(depth, blockDepth)*tileColumns + tileColumns)
		defer buffers.Put(cut)
		for from < to {
			group, first := from/stripsB, from%stripsB
			count := min(to-from, stripsB-first, stripsAtOnce)
			from += count
			start, end := first*tileColumns, min((first+count)*tileColumns, outPoints)
			x := c.x[group*c.depth*points:][:c.depth*points]
			weights := c.weights.values[group%c.groups*stripsA*depth*tileRows:][:stripsA*depth*tileRows]
			for i := range c.filters {
				c.start(group*c.filters+i, start, end)
			}

			for k := 0; k < depth; k += blockDepth {
				steps := min(blockDepth, depth-k)
				size := steps * tileColumns
				for j := range count {
					at := (first + j) * tileColumns
					if copied != nil {
						l.cut((*cut)[j*size:][:size+tileColumns], copied[group*c.depth*l.size:], at, min(tileColumns, outPoints-at), k, steps)
					} else {
						cutPoints(c, (*cut)[j*size:][:size], x, 0, at, min(tileColumns, outPoints-at), k)
					}
				}
				blockStrips := blockRows / tileRows
				for block := 0; block < stripsA; block += blockStrips {
					for j := range count {
						at := (first + j) * tileColumns
						for i := block; i < min(stripsA, block+blockStrips); i++ {
							addTile(c.dst[(group*c.filters+i*tileRows)*outPoints+at:], outPoints, weights[(i*depth+k)*tileRows:][:steps*tileRows],
								(*cut)[j*size:][:size], steps, min(tileRows, c.filters-i*tileRows), min(tileColumns, outPoints-at))
						}
					}
				}
			}
			for i := range c.filters {
				c.finish(group*c.filters+i, start, end)
			}
		}
	})
}

// cutPoints writes the strip for count points of the result, from the given one
// on, to dst. It starts at the given step of the depth. Points outside the image
// are empty.
func cutPoints[T float32 | uint8](c *convolving, dst, x []T, empty T, from, count, start int) {
	// A strip can go on in the next row of the result.
	type part struct{ row, column, at, count int }
	var parts [maxTileColumns]part
	n := 0
	for at := 0; at < count; n++ {
		p := part{(from + at) / c.out[1], (from + at) % c.out[1], at, 0}
		p.count = min(count-at, c.out[1]-p.column)
		at += p.count
		parts[n] = p
	}

	// Most strips are in one row, with all points inside the image and next to
	// each other. Then their position is the same in every channel.
	points, window := c.image[0]*c.image[1], c.size[0]*c.size[1]
	var known [64]int
	simple := n == 1 && count == tileColumns && c.step[1] == 1 && window <= len(known)
	for k := 0; simple && k < window; k++ {
		row := parts[0].row*c.step[0] + k/c.size[1]*c.spread[0] - c.before[0]
		column := parts[0].column + k%c.size[1]*c.spread[1] - c.before[1]
		known[k] = row*c.image[1] + column
		simple = row >= 0 && row < c.image[0] && column >= 0 && column+tileColumns <= c.image[1]
	}
	if simple {
		plane, k := x[start/window*points:], start%window
		for ; len(dst) >= tileColumns; dst = dst[tileColumns:] {
			copyColumns(dst, plane[known[k]:])
			if k++; k == window {
				k = 0
				plane = plane[min(points, len(plane)):]
			}
		}
		return
	}

	channel, i, j := start/window, start/c.size[1]%c.size[0], start%c.size[1]
	for ; len(dst) > 0; dst = dst[tileColumns:] {
		to := dst[:tileColumns]
		plane := x[channel*points:][:points]
		for _, p := range parts[:n] {
			row := p.row*c.step[0] + i*c.spread[0] - c.before[0]
			column := p.column*c.step[1] + j*c.spread[1] - c.before[1]
			if row < 0 || row >= c.image[0] {
				fill(to[p.at:][:p.count], empty)
				continue
			}
			line := plane[row*c.image[1]:][:c.image[1]]
			if c.step[1] == 1 && column >= 0 && column+p.count <= len(line) {
				if p.count == tileColumns {
					copyColumns(to, line[column:])
				} else {
					copy(to[p.at:][:p.count], line[column:])
				}
				continue
			}
			for k := range to[p.at:][:p.count] {
				v := empty
				if column >= 0 && column < len(line) {
					v = line[column]
				}
				to[p.at+k] = v
				column += c.step[1]
			}
		}
		fill(to[count:], empty)
		if j++; j == c.size[1] {
			j = 0
			if i++; i == c.size[0] {
				i = 0
				channel++
			}
		}
	}
}

// copyColumns copies tileColumns values. For so few, a fixed number is faster
// than copy.
func copyColumns[T float32 | uint8](dst, src []T) {
	if tileColumns == maxTileColumns {
		*(*[maxTileColumns]T)(dst) = [maxTileColumns]T(src)
	} else {
		*(*[maxTileColumns / 2]T)(dst) = [maxTileColumns / 2]T(src)
	}
}

func fill[T any](dst []T, v T) {
	for i := range dst {
		dst[i] = v
	}
}

// imageLanes is how many values the assembly loops for images take at once.
const imageLanes = 16

// onePoint is allChannels for images with one point and filters of the same
// size, as at the end of many models. Then a filter needs only one sum.
func (c *convolving) onePoint(stripsA int) {
	depth, n := c.depth, c.images*c.groups*stripsA
	cpu.Parallel(cpu.Cores(n, len(c.dst)*depth, minWork), n, func(from, to int) {
		for i := from; i < to; i++ {
			group, strip := i/stripsA, i%stripsA
			first := group*c.filters + strip*tileRows
			for f := first; f < min(first+tileRows, (group+1)*c.filters); f++ {
				c.start(f, 0, 1)
			}
			dst := c.dst[first:min(first+tileRows, (group+1)*c.filters)]
			weights := c.weights.values[(i%(c.groups*stripsA))*depth*tileRows:][:depth*tileRows]
			addLines(dst, weights, c.x[group*depth:][:depth])
			limitList(dst, dst, c.low, c.high)
		}
	})
}

// layout describes copies of channels with empty points around them, which need
// no checks at the edges. If the window moves several points at a time, every
// line is split into parts with the points that belong together. Each part has
// slack at its end, because the loops read a bit more.
type layout struct {
	*convolving
	part, line, size int   // how many values a part, a line and a channel have
	offsets          []int // for each point of the window, from the start of the window
}

func (c *convolving) newLayout(slack int) layout {
	step := c.step[1]
	l := layout{convolving: c, offsets: make([]int, c.size[0]*c.size[1])}
	l.part = (c.image[1]+c.before[1]+c.after[1]+step-1)/step + slack
	l.line = l.part * step
	l.size = saturated(l.line, c.image[0]+c.before[0]+c.after[0])
	for i := range l.offsets {
		column := i % c.size[1] * c.spread[1]
		l.offsets[i] = i/c.size[1]*c.spread[0]*l.line + column%step*l.part + column/step
	}
	return l
}

// copy writes a channel to dst, which has any content before.
func (l layout) copy(dst, x []float32) {
	step, before, width := l.step[1], l.before[1], l.image[1]
	clear(dst[:l.before[0]*l.line])
	clear(dst[(l.before[0]+l.image[0])*l.line:])
	for row := range l.image[0] {
		dst := dst[(row+l.before[0])*l.line:][:l.line]
		src := x[row*width:][:width]
		if step == 1 {
			// Usually only one or two points, for which clear is slower. The
			// slack can have any values.
			for i := range dst[:before] {
				dst[i] = 0
			}
			copy(dst[before:], src)
			after := dst[before+width:][:l.after[1]]
			for i := range after {
				after[i] = 0
			}
			continue
		}
		clear(dst)
		if step == 2 {
			splitPairs(dst[before%2*l.part+before/2:], dst[(before+1)%2*l.part+(before+1)/2:], src)
			continue
		}
		for first := range min(step, len(src)) {
			column := before + first
			to := dst[column%step*l.part+column/step:]
			for k, at := 0, first; at < len(src); k, at = k+1, at+step {
				to[k] = src[at]
			}
		}
	}
}

// splitPairs writes every other value of src to a, and the rest to b.
func splitPairs(a, b, src []float32) {
	n := len(src) / 2
	a, b = a[:len(src)-n], b[:n]
	i := 0
	if useVectors && n >= 8 {
		i = n / 8 * 8
		splitVector(&a[0], &b[0], &src[0], i)
	}
	for ; i < n; i++ {
		a[i], b[i] = src[2*i], src[2*i+1]
	}
	if len(a) > n {
		a[n] = src[2*n]
	}
}

// cut is cutPoints for channels that are already copied. It can write up to
// tileColumns values after the strip.
func (l layout) cut(dst, copied []float32, from, count, start, steps int) {
	window := len(l.offsets)
	channel, k := start/window, start%window
	row, column := from/l.out[1], from%l.out[1]
	first := row*l.step[0]*l.line + column
	single := column+count <= l.out[1] // most strips are in one row
	for ; steps > 0; steps-- {
		x := copied[channel*l.size+l.offsets[k]:]
		copyColumns(dst, x[first:])
		if !single {
			for at, line := l.out[1]-column, (row+1)*l.step[0]*l.line; at < count; at, line = at+l.out[1], line+l.step[0]*l.line {
				copyColumns(dst[at:], x[line:])
			}
		}
		dst = dst[tileColumns:]
		if k++; k == window {
			k = 0
			channel++
		}
	}
}

// eachChannel computes a convolution whose filters see one channel each.
func (c *convolving) eachChannel(weights []float32) {
	points, count := c.image[0]*c.image[1], c.size[0]*c.size[1]
	n := c.images * c.groups * c.filters
	l := c.newLayout(imageLanes)
	reach := slices.Max(l.offsets)
	cpu.Parallel(cpu.Cores(n, saturated(len(c.dst), count), minWork), n, func(from, to int) {
		copied := getBuffer(l.size)
		defer buffers.Put(copied)
		before := -1
		for i := from; i < to; i++ {
			if channel := i / c.filters; channel != before {
				before = channel
				l.copy(*copied, c.x[channel*points:][:points])
			}
			dst := c.channel(i)
			offset := float32(0)
			if c.offsets != nil {
				offset = c.offsets[i%len(c.offsets)]
			}
			filter := weights[i%(c.groups*c.filters)*count:][:count]
			row, width := 0, c.out[1]
			if size := roundUp(width, imageLanes); useVectors && size <= len(dst) {
				// Up to the last rows, there is room in dst to write more than
				// a row, which the next one replaces. These calls need no
				// checks of their own, which matters for small images.
				fits := (len(dst)-size)/width + 1
				_ = (*copied)[(fits-1)*c.step[0]*l.line+reach:][:size]
				for ; row+4 <= fits; row += 4 {
					sumRowsVector(&dst[row*width], &(*copied)[row*c.step[0]*l.line], size, width, c.step[0]*l.line, &l.offsets[0], &filter[0], count, offset)
				}
				for ; row < fits; row++ {
					sumProductsVector(&dst[row*width], &(*copied)[row*c.step[0]*l.line], size, &l.offsets[0], &filter[0], count, offset)
				}
			}
			for ; row < c.out[0]; row++ {
				sumProducts(dst[row*width:], width, (*copied)[row*c.step[0]*l.line:], l.offsets, filter, offset)
			}
			c.finish(i, 0, len(dst))
		}
	})
}

// sumProducts writes n values to dst: start plus the products of weights with
// values of x. For value i, those are at i plus each of the offsets. x must have
// imageLanes values more than needed. If dst is longer than n, up to imageLanes
// values after them can change.
func sumProducts(dst []float32, n int, x []float32, offsets []int, weights []float32, start float32) {
	weights = weights[:len(offsets)]
	if !useVectors {
		dst = dst[:n]
		fill(dst, start)
		for k, offset := range offsets {
			w := weights[k]
			for i, v := range x[offset:][:n] {
				dst[i] += w * v
			}
		}
		return
	}
	size := roundUp(n, imageLanes)
	_ = x[slices.Max(offsets):][:size]
	if size > len(dst) {
		size -= imageLanes
	}
	if size > 0 {
		sumProductsVector(&dst[0], &x[0], size, &offsets[0], &weights[0], len(offsets), start)
	}
	if size < n {
		var last [imageLanes]float32
		sumProductsVector(&last[0], &x[size], imageLanes, &offsets[0], &weights[0], len(offsets), start)
		copy(dst[size:n], last[:])
	}
}

// limitList writes the values of x, limited to a range, to dst, which may be x.
func limitList(dst, x []float32, low, high float32) {
	n := 0
	if useVectors {
		if n = len(x) / imageLanes * imageLanes; n > 0 {
			limitVector(&dst[0], &x[0], n, low, high)
		}
	}
	for i, v := range x[n:] {
		dst[n+i] = min(max(v, low), high)
	}
}

// limited returns x, limited to a range.
func limited(x *Tensor, low, high float32) *Tensor {
	out := reuse(x)
	n := len(x.floats)
	cpu.Parallel(cpu.Cores(n, n, minSimple), n, func(from, to int) { limitList(out.floats[from:to], x.floats[from:to], low, high) })
	return out
}

func relu(in []*Tensor) (*Tensor, error) {
	if err := want(in[0], floatKind); err != nil {
		return nil, err
	}
	return limited(in[0], 0, float32(math.Inf(1))), nil
}
