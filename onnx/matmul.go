package onnx

import (
	"fmt"
	"slices"
	"sync"

	"github.com/lnashier/gonet"
	"github.com/lnashier/gonet/internal/cpu"
)

// matMul multiplies matrices as ONNX and NumPy do: the last two dimensions are
// the matrices, and those before are batches, which are repeated if needed.
func matMul(a, b *Tensor) (*Tensor, error) {
	return multiplyMatrices(a, b, (*multiplication).run)
}

// multiplyMatrices is matMul with a function that does the work. It is not called
// if there is none.
func multiplyMatrices(a, b *Tensor, run func(p *multiplication)) (*Tensor, error) {
	for _, t := range []*Tensor{a, b} {
		if t.prepared == nil {
			if err := want(t, floatKind); err != nil {
				return nil, err
			}
		}
		if len(t.shape) == 0 {
			return nil, fmt.Errorf("%w: a single number", gonet.ErrShape)
		}
	}
	// A list counts as a matrix with one row, or on the right with one column.
	as, bs := a.shape, b.shape
	if len(as) == 1 {
		as = []int{1, as[0]}
	}
	if len(bs) == 1 {
		bs = []int{bs[0], 1}
	}
	p := multiplication{rows: as[len(as)-2], inner: as[len(as)-1], columns: bs[len(bs)-1], a: a.floats, b: b.floats, prepared: b.prepared}
	if bs[len(bs)-2] != p.inner {
		return nil, fmt.Errorf("%w: matrices of shape %v and %v", gonet.ErrShape, a.shape, b.shape)
	}
	batches, err := pair(as[:len(as)-2], bs[:len(bs)-2])
	if err != nil {
		return nil, err
	}
	out, err := newTensor(floatKind, append(slices.Clone(batches.shape), p.rows, p.columns))
	if err != nil {
		return nil, err
	}
	p.dst = out.floats
	if len(out.floats) > 0 && p.inner > 0 {
		if len(bs) == 2 {
			// All batches use the same b, so they are one matrix with many rows.
			p.rows = len(out.floats) / p.columns
			p.batches = []batch{{}}
		} else {
			batches.each(func(o, i, j int) { p.batches = append(p.batches, batch{o, i, j}) })
		}
		run(&p)
	}
	if len(a.shape) == 1 {
		out.shape = slices.Delete(out.shape, len(out.shape)-2, len(out.shape)-1)
	}
	if len(b.shape) == 1 {
		out.shape = out.shape[:len(out.shape)-1]
	}
	return out, nil
}

// The product is computed in tiles of tileRows x tileColumns values. For that,
// a is cut into strips of tileRows rows and b into strips of tileColumns
// columns, and their values are put in the order in which a tile needs them.
// Strips at the edges are filled up with zeros. A step of the depth is one
// column of a and one row of b.
//
// The same operations in the same order give each value of the result, however
// the work is divided. So it does not depend on the number of cores.
const (
	// blockRows is how many rows of a to combine with each strip of b. With
	// blockDepth, they fit into the second cache.
	blockRows = 240
	// blockDepth is how many steps to do for all tiles before going on. With it, a
	// strip of b has 12 to 32 KB, for the first cache. With AVX-512, 128 and 192
	// steps were not faster.
	blockDepth = 256
	// maxDepth limits the memory for strips, together with maxStrips.
	maxDepth = 16 * blockDepth

	// smallWork is the work, in multiplications, up to which a plain loop is
	// faster than strips.
	smallWork = 1 << 8
	// minWork is the least work that is worth another core.
	minWork = 1 << 18
)

// maxStrips is how many values to have in strips at the same time, unless a
// single batch needs more.
var maxStrips = 1 << 24

// rowOffsets and columnOffsets say where each line of a strip starts, for strips
// of a and b.
var rowOffsets, columnOffsets = lineOffsets(tileRows), lineOffsets(tileColumns)

func lineOffsets(width int) (offsets [blockDepth]int) {
	for i := range offsets {
		offsets[i] = i * width
	}
	return offsets
}

// strips holds a matrix, cut into strips. Each has depth steps.
type strips struct {
	values []float32
	depth  int

	// Instead of values, for weights with 8 bits.
	bytes       []uint8
	differences *differences

	// Instead of all of the above, for the instruction that multiplies bytes.
	dots *byteStrips
}

// multiplication adds the products of matrices a, with rows x inner values, and
// b, with inner x columns values, to dst.
type multiplication struct {
	rows, inner, columns int
	dst, a, b            []float32
	prepared             *strips // b, if it was cut before
	batches              []batch
}

// batch says which matrices belong together, by their position in dst, a and b.
type batch struct{ dst, a, b int }

func (p *multiplication) run() {
	work := p.rows * p.inner * p.columns
	if p.prepared == nil && work <= smallWork {
		n := len(p.batches)
		cpu.Parallel(cpu.Cores(n, n*work, minWork), n, func(from, to int) {
			for _, t := range p.batches[from:to] {
				multiplyPlain(p.dst[t.dst*p.rows*p.columns:][:p.rows*p.columns], p.a[t.a*p.rows*p.inner:][:p.rows*p.inner],
					p.b[t.b*p.inner*p.columns:][:p.inner*p.columns], p.columns)
			}
		})
		return
	}
	if useVectors && p.rows == 1 && p.prepared != nil && p.prepared.values != nil {
		n := roundUp(p.columns, tileColumns) / tileColumns
		cpu.Parallel(cpu.Cores(n, work, minWork), n, func(from, to int) {
			for i := from; i < to; i++ {
				strip := p.prepared.values[i*p.inner*tileColumns:][:p.inner*tileColumns]
				addLines(p.dst[i*tileColumns:min((i+1)*tileColumns, p.columns)], strip, p.a[:p.inner])
			}
		})
		return
	}
	// As many batches at once as fit into the memory for strips.
	for batches := range slices.Chunk(p.batches, p.batchesAtOnce(maxDepth)) {
		for start := 0; start < p.inner; start += maxDepth {
			p.multiply(batches, start, min(maxDepth, p.inner-start))
		}
	}
}

// batchesAtOnce returns how many batches fit into the memory for strips, for up
// to depth steps.
func (p *multiplication) batchesAtOnce(depth int) int {
	return max(1, maxStrips/(min(p.inner, depth)*(roundUp(p.rows, tileRows)+roundUp(p.columns, tileColumns))))
}

// multiply does the given steps for some batches.
func (p *multiplication) multiply(batches []batch, start, depth int) {
	stripsA, stripsB := roundUp(p.rows, tileRows)/tileRows, roundUp(p.columns, tileColumns)/tileColumns
	sizeA, sizeB := depth*tileRows, depth*tileColumns
	work := len(batches) * p.rows * depth * p.columns

	// First cut the matrices. That is little work per value, but it waits for
	// memory more.
	allA := getBuffer(len(batches) * stripsA * sizeA)
	defer buffers.Put(allA)
	var allB *[]float32
	n := len(batches) * stripsA
	if p.prepared == nil {
		allB = getBuffer(len(batches) * stripsB * sizeB)
		defer buffers.Put(allB)
		n += len(batches) * stripsB
	}
	cpu.Parallel(cpu.Cores(n, work, minWork), n, func(from, to int) {
		for i := from; i < to; i++ {
			if j := i - len(batches)*stripsA; j >= 0 {
				b := p.b[batches[j/stripsB].b*p.inner*p.columns:][:p.inner*p.columns]
				cutColumns((*allB)[j*sizeB:][:sizeB], b[start*p.columns:], p.columns, j%stripsB)
			} else {
				a := p.a[batches[i/stripsA].a*p.rows*p.inner:][:p.rows*p.inner]
				cutRows((*allA)[i*sizeA:][:sizeA], a, p.inner, i%stripsA, start)
			}
		}
	})

	// Then share the tiles between cores: blocks of strips of a, times some
	// strips of b.
	blockStrips := blockRows / tileRows
	blocks := (stripsA + blockStrips - 1) / blockStrips
	cores := cpu.Cores(len(batches)*blocks*stripsB, work, minWork)
	group := stripsB
	if cores > 1 {
		group = max(1, min(8, len(batches)*blocks*stripsB/(8*cores)))
	}
	groups := (stripsB + group - 1) / group
	n = len(batches) * blocks * groups
	cpu.Parallel(min(cores, n), n, func(from, to int) {
		for i := from; i < to; i++ {
			t, block, first := i/(blocks*groups), i/groups%blocks, i%groups*group
			a := strips{values: (*allA)[t*stripsA*sizeA:][:stripsA*sizeA], depth: depth}
			var b strips
			offset := 0
			if p.prepared != nil {
				b, offset = *p.prepared, start
			} else {
				b = strips{values: (*allB)[t*stripsB*sizeB:][:stripsB*sizeB], depth: depth}
			}
			dst := p.dst[batches[t].dst*p.rows*p.columns:][:p.rows*p.columns]
			p.tiles(dst, a, b, offset, block*blockStrips, min(stripsA, (block+1)*blockStrips), first, min(stripsB, first+group))
		}
	})
}

// tiles computes the tiles for some strips of a and b. The steps of b start at
// offset.
func (p *multiplication) tiles(dst []float32, a, b strips, offset, fromA, toA, fromB, toB int) {
	var wide *[]float32
	if b.bytes != nil {
		wide = getBuffer(blockDepth * tileColumns)
		defer buffers.Put(wide)
	}
	for start := 0; start < a.depth; start += blockDepth {
		depth := min(blockDepth, a.depth-start)
		for j := fromB; j < toB; j++ {
			at, size := (j*b.depth+offset+start)*tileColumns, depth*tileColumns
			var stripB []float32
			if b.bytes == nil {
				stripB = b.values[at:][:size]
			} else {
				stripB = (*wide)[:size]
				b.differences.convert(stripB, b.bytes[at:][:size])
			}
			columns := min(tileColumns, p.columns-j*tileColumns)
			for i := fromA; i < toA; i++ {
				stripA := a.values[(i*a.depth+start)*tileRows:][:depth*tileRows]
				rows := min(tileRows, p.rows-i*tileRows)
				addTile(dst[i*tileRows*p.columns+j*tileColumns:], p.columns, stripA, stripB, depth, rows, columns)
			}
		}
	}
}

// addTile is multiplyTile for a tile of which only some rows and columns belong
// to the result, as at the edges.
func addTile(dst []float32, stride int, a, b []float32, depth, rows, columns int) {
	if rows == tileRows && columns == tileColumns {
		multiplyTile(dst, stride, a, b, depth)
		return
	}
	if useVectors && depth > 0 {
		if 4*rows <= tileRows {
			addRows(dst, stride, a, b, depth, rows, columns)
			return
		}
		if 4*columns <= tileColumns {
			addColumns(dst, stride, a, b, depth, rows, columns)
			return
		}
	}
	var tile [maxTileRows * maxTileColumns]float32
	if useVectors && rows <= partRows && depth > 0 {
		a, b = a[:depth*tileRows], b[:depth*tileColumns]
		multiplyPartVector(&tile[0], tileColumns, &a[0], &b[0], depth)
	} else {
		multiplyTile(tile[:], tileColumns, a, b, depth)
	}
	for r := range rows {
		row := dst[r*stride:][:columns]
		for c, v := range tile[r*tileColumns:][:columns] {
			row[c] += v
		}
	}
}

// addRows and addColumns are addTile for few rows or columns. They compute one
// after the other, and not the whole tile.

func addRows(dst []float32, stride int, a, b []float32, depth, rows, columns int) {
	for r := range rows {
		var factors [blockDepth]float32
		for k := range depth {
			factors[k] = a[k*tileRows+r]
		}
		var sums [maxTileColumns + imageLanes]float32
		sumLines(&sums, b[:depth*tileColumns], factors[:depth])
		to := dst[r*stride:][:columns]
		for c, v := range sums[:columns] {
			to[c] += v
		}
	}
}

func addColumns(dst []float32, stride int, a, b []float32, depth, rows, columns int) {
	for c := range columns {
		var factors [blockDepth]float32
		for k := range depth {
			factors[k] = b[k*tileColumns+c]
		}
		var sums [maxTileColumns + imageLanes]float32
		sumLines(&sums, a[:depth*tileRows], factors[:depth])
		for r, v := range sums[:rows] {
			dst[r*stride+c] += v
		}
	}
}

// addLines adds the sum of all lines of a strip, multiplied by their factors, to
// dst, which can be shorter than a line.
func addLines(dst, strip, factors []float32) {
	width := len(strip) / len(factors)
	for start := 0; start < len(factors); start += blockDepth {
		depth := min(blockDepth, len(factors)-start)
		var sums [maxTileColumns + imageLanes]float32
		sumLines(&sums, strip[start*width:][:depth*width], factors[start:][:depth])
		for i, v := range sums[:len(dst)] {
			dst[i] += v
		}
	}
}

// sumLines multiplies each line of a strip by its factor, and adds them up.
func sumLines(sums *[maxTileColumns + imageLanes]float32, strip, factors []float32) {
	width := len(strip) / len(factors)
	n := roundUp(width, imageLanes)
	offsets := &rowOffsets
	if width == tileColumns {
		offsets = &columnOffsets
	}
	// The last lines have too few values after them to read n.
	safe := 0
	if len(strip) >= n {
		safe = (len(strip)-n)/width + 1
		sumProductsVector(&sums[0], &strip[0], n, &offsets[0], &factors[0], safe, 0)
	}
	for k := safe; k < len(factors); k++ {
		for i, v := range strip[k*width:][:width] {
			sums[i] += v * factors[k]
		}
	}
}

// cutRows writes strip i of a matrix with inner columns to dst, from the given
// step on.
func cutRows(dst, a []float32, inner, i, start int) {
	depth := len(dst) / tileRows
	for r := range tileRows {
		row := (i*tileRows + r) * inner
		if row >= len(a) {
			for k := range depth {
				dst[k*tileRows+r] = 0
			}
			continue
		}
		for k, v := range a[row+start:][:depth] {
			dst[k*tileRows+r] = v
		}
	}
}

// cutColumns writes strip i of a matrix with the given number of columns to dst.
func cutColumns(dst, b []float32, columns, i int) {
	first := i * tileColumns
	size := min(tileColumns, columns-first)
	for k := range len(dst) / tileColumns {
		to := dst[k*tileColumns:][:tileColumns]
		clear(to[copy(to, b[k*columns+first:][:size]):])
	}
}

// prepare returns a matrix that is already cut into strips, for the right side
// of matMul, or nil if that is not worth it. It does not have its values in the
// usual order any more.
func prepare(t *Tensor) *Tensor {
	// Narrow matrices would need much more memory.
	if t.kind != floatKind || len(t.shape) != 2 || t.shape[0] == 0 || t.shape[1] < tileColumns {
		return nil
	}
	inner, columns := t.shape[0], t.shape[1]
	n := roundUp(columns, tileColumns) / tileColumns
	size := inner * tileColumns
	s := &strips{values: make([]float32, n*size), depth: inner}
	cpu.Parallel(cpu.Cores(n, inner*columns, minWork), n, func(from, to int) {
		for i := from; i < to; i++ {
			cutColumns(s.values[i*size:][:size], t.floats, columns, i)
		}
	})
	return &Tensor{shape: t.shape, prepared: s}
}

// multiplyPlain adds the product of small matrices to dst.
func multiplyPlain(dst, a, b []float32, columns int) {
	inner := len(b) / columns
	for i := range len(dst) / columns {
		to := dst[i*columns:][:columns]
		for k, v := range a[i*inner:][:inner] {
			for j, w := range b[k*columns:][:columns] {
				to[j] += v * w
			}
		}
	}
}

func roundUp(n, to int) int { return (n + to - 1) / to * to }

// buffers keeps memory for strips.
var buffers sync.Pool

// getBuffer returns a buffer with any content.
func getBuffer(n int) *[]float32 {
	if b, ok := buffers.Get().(*[]float32); ok && cap(*b) >= n {
		*b = (*b)[:n]
		return b
	}
	b := make([]float32, n)
	return &b
}
