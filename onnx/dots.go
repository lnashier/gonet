package onnx

import (
	"encoding/binary"
	"fmt"
	"slices"

	"github.com/lnashier/gonet"
	"github.com/lnashier/gonet/internal/cpu"
	"github.com/lnashier/gonet/internal/onnxfile"
)

// Some processors have an instruction that multiplies four pairs of bytes and
// adds the products to a sum. That is several times as fast as converting the
// bytes to 32-bit numbers. This file multiplies matrices with it. As in
// matmul.go, the product is computed in tiles, of dotRows x dotColumns values,
// but a step of the depth is a group of four columns of a and four rows of b.
//
// The instruction takes numbers from -128 to 127. Those from 0 to 255 become so
// by subtracting 128, from their zeros too.

// maxDots is the largest depth for which no sum can be too large for 32 bits.
const maxDots = 1 << 15

// byteStrips holds a matrix of bytes, cut into strips.
type byteStrips struct {
	values []uint8 // for each strip, group, and row of a or column of b: four bytes
	sums   []int32 // for each row of a or column of b: the sum of its values
	zero   int32   // what stands for 0 in values
	groups int     // the depth of each strip, in groups of four
}

// dotAdjustment is what a tile needs besides the strips. For each value, the
// numbers of its row and column are added to the sum, and the result is
// multiplied by the scale of the column.
type dotAdjustment struct {
	rows    [dotRows]int32
	columns [dotColumns]int32
	scales  [dotColumns]float32
}

// flipOf returns the bits to change so that a byte is a number from -128 to
// 127, and how much that takes away from the number.
func (k kind) flipOf() (flip uint8, less int32) {
	if k == byteKind {
		return 0x80, 128
	}
	return 0, 0
}

// asBytes returns t with 8-bit integers. Some operators turn those into ordinary
// ones. The bytes can also hold zero.
func (t *Tensor) asBytes(zero int64) (*Tensor, error) {
	if t.isBytes() && t.kind.byteValue(uint8(zero)) == zero {
		return t, nil
	}
	values, err := t.integers()
	if err != nil {
		return nil, err
	}
	k := byteKind
	if zero < 0 || slices.ContainsFunc(values, func(v int64) bool { return v < 0 }) {
		k = signedKind
	}
	if k.byteValue(uint8(zero)) != zero {
		return nil, fmt.Errorf("%w: zero point %d", gonet.ErrValue, zero)
	}
	return (&Tensor{shape: t.shape, ints: values}).narrowed(k)
}

// prepareDots is prepareBytes for scaledMatMul, if the processor has the
// instruction.
func prepareDots(t *Tensor, zero int64) *Tensor {
	if !useDots || !t.isBytes() || len(t.shape) != 2 || t.shape[0] == 0 || t.shape[0] > maxDots || t.shape[1] < dotColumns || t.kind.byteValue(uint8(zero)) != zero {
		return nil
	}
	inner, columns := t.shape[0], t.shape[1]
	flip, less := t.kind.flipOf()
	s := &byteStrips{zero: int32(zero) - less, groups: roundUp(inner, 4) / 4, sums: make([]int32, roundUp(columns, dotColumns))}
	size := s.groups * 4 * dotColumns
	s.values = make([]uint8, len(s.sums)/dotColumns*size)
	for k := range inner {
		for j, v := range t.bytes[k*columns:][:columns] {
			v ^= flip
			s.values[j/dotColumns*size+(k/4*dotColumns+j%dotColumns)*4+k%4] = v
			s.sums[j] += int32(int8(v))
		}
	}
	return &Tensor{shape: t.shape, kind: t.kind, prepared: &strips{dots: s}}
}

// cutByteRows cuts rows of bytes with depth values each into strips. The sums
// are left out if they are not needed.
func cutByteRows(values []uint8, depth int, k kind, zero int64, withSums bool) (s *byteStrips, release func()) {
	flip, less := k.flipOf()
	rows := len(values) / depth
	n := roundUp(rows, dotRows) / dotRows
	s = &byteStrips{zero: int32(zero) - less, groups: roundUp(depth, 4) / 4, sums: make([]int32, n*dotRows)}
	size := s.groups * 4 * dotRows
	memory := newBytes([]int{n * size}, byteKind)
	s.values = memory.bytes
	cpu.Parallel(cpu.Cores(n, len(values), minWork), n, func(from, to int) {
		for i := from; i < to; i++ {
			strip := s.values[i*size:][:size]
			for r := range dotRows {
				if i*dotRows+r >= rows {
					for g := range s.groups {
						clear(strip[(g*dotRows+r)*4:][:4])
					}
					continue
				}
				row := values[(i*dotRows+r)*depth:][:depth]
				cutByteRow(strip[r*4:], row, flip)
			}
			if withSums {
				sumRows(s.sums[i*dotRows:][:dotRows], strip)
			}
		}
	})
	return s, memory.release
}

// cutByteRow writes the values of a row to every place of it in a strip.
func cutByteRow(dst, row []uint8, flip uint8) {
	flips := uint32(flip) * 0x01010101
	for len(row) >= 4 && len(dst) > 4*dotRows {
		binary.LittleEndian.PutUint32(dst, binary.LittleEndian.Uint32(row)^flips)
		row, dst = row[4:], dst[4*dotRows:]
	}
	if len(row) > 0 {
		last := dst[:4]
		clear(last)
		for i, v := range row {
			last[i] = v ^ flip
		}
	}
}

// sumRows writes the sum of each row of a strip to sums, and sumColumns of each
// column.
func sumRows(sums []int32, strip []uint8) {
	for i := 0; i < dotRows; i += 4 {
		sumFourVector(&sums[i], &strip[i*4], 4*dotRows, len(strip)/(4*dotRows))
	}
}

func sumColumns(sums []int32, strip []uint8) {
	for i := 0; i < dotColumns; i += 4 {
		sumFourVector(&sums[i], &strip[i*4], 4*dotColumns, len(strip)/(4*dotColumns))
	}
}

// adjust sets what tiles need for one strip of b, whose sums are given, except
// for the rows. The zeros are those of a and b.
func (t *dotAdjustment) adjust(sums []int32, zeroA, zeroB int32, depth int) {
	for i, v := range sums[:dotColumns] {
		t.columns[i] = int32(depth)*zeroA*zeroB - zeroA*v
	}
}

// writeTile computes the tile for strip i of a and one strip of b, and writes
// the given part of it to dst.
func (t *dotAdjustment) writeTile(dst []float32, stride int, a *byteStrips, i int, stripB []uint8, zeroB int32, rows, columns int) {
	for r, v := range a.sums[i*dotRows:][:dotRows] {
		t.rows[r] = -zeroB * v
	}
	stripA := a.values[i*a.groups*4*dotRows:][:a.groups*4*dotRows]
	stripB = stripB[:a.groups*4*dotColumns]
	if rows == dotRows && columns == dotColumns {
		dst = dst[:(dotRows-1)*stride+dotColumns]
		dotTileVector(&dst[0], stride, &stripA[0], &stripB[0], a.groups, t)
		return
	}
	var tile [dotRows * dotColumns]float32
	dotTileVector(&tile[0], dotColumns, &stripA[0], &stripB[0], a.groups, t)
	for r := range rows {
		copy(dst[r*stride:][:columns], tile[r*dotColumns:])
	}
}

// ones is a scale that changes nothing.
var ones = Floats([]float32{1})

// multiplyDots is scaledMatMul for weights from prepareDots.
func multiplyDots(in []*Tensor) (*Tensor, error) {
	zeros, err := zerosOf(optional(in, 2), 1)
	if err != nil {
		return nil, err
	}
	if len(in[0].shape) == 0 {
		return nil, fmt.Errorf("%w: a single number", gonet.ErrShape)
	}
	a, err := in[0].asBytes(zeros[0])
	if err != nil {
		return nil, err
	}
	b, scale := in[1].prepared.dots, in[4]
	if err := want(scale, floatKind); err != nil {
		return nil, err
	}
	last := len(a.shape) - 1
	inner, columns := in[1].shape[0], in[1].shape[1]
	if a.shape[last] != inner {
		return nil, fmt.Errorf("%w: matrices of shape %v and %v", gonet.ErrShape, a.shape, in[1].shape)
	}
	shape := append(slices.Clone(a.shape[:last]), columns)
	if _, err := sizeOf(shape); err != nil {
		return nil, err
	}
	out := newFloats(shape)
	if len(out.floats) == 0 {
		return scaled(out, scale)
	}

	// Scales for all values or for each column are part of the tiles.
	merged := len(scale.shape) <= len(shape) && (len(scale.floats) == 1 || len(scale.floats) == columns && scale.shape[len(scale.shape)-1] == columns)
	scales := scale.floats
	if !merged {
		scales = ones.floats
	}

	rows := len(out.floats) / columns
	cut, release := cutByteRows(a.bytes, inner, a.kind, zeros[0], b.zero != 0)
	defer release()
	stripsA, stripsB, size := len(cut.sums)/dotRows, len(b.sums)/dotColumns, b.groups*4*dotColumns
	const block = blockRows / dotRows
	blocks := (stripsA + block - 1) / block
	n := blocks * stripsB
	cpu.Parallel(cpu.Cores(n, saturated(rows, inner, columns)/4, minWork), n, func(from, to int) {
		var t dotAdjustment
		for i := from; i < to; i++ {
			first, j := i/stripsB*block, i%stripsB
			t.adjust(b.sums[j*dotColumns:], cut.zero, b.zero, inner)
			for c := range t.scales {
				t.scales[c] = scales[min(j*dotColumns+c, len(scales)-1)]
			}
			for k := range min(stripsA-first, block) {
				s := first + k
				t.writeTile(out.floats[s*dotRows*columns+j*dotColumns:], columns, cut, s, b.values[j*size:], b.zero,
					min(dotRows, rows-s*dotRows), min(dotColumns, columns-j*dotColumns))
			}
		}
	})
	if !merged {
		return scaled(out, scale)
	}
	return out, nil
}

// prepareDotFilters is prepareFilters for scaledConvolution, if the processor
// has the instruction.
func prepareDotFilters(t, zeroPoints *Tensor, groups int) *Tensor {
	if !useDots || !t.isBytes() || !worthCutting(t, groups, dotRows) {
		return nil
	}
	zeros, err := zerosOf(zeroPoints, t.shape[0])
	depth := product(t.shape[1:])
	if err != nil || len(zeros) != 1 || depth > maxDots || t.kind.byteValue(uint8(zeros[0])) != zeros[0] {
		return nil
	}
	// The strips of one group after those of the other.
	each := t.shape[0] / groups * depth
	var all *byteStrips
	for g := range groups {
		s, _ := cutByteRows(t.bytes[g*each:][:each], depth, t.kind, zeros[0], true)
		if all == nil {
			all = &byteStrips{zero: s.zero, groups: s.groups, sums: make([]int32, 0, groups*len(s.sums)), values: make([]uint8, 0, groups*len(s.values))}
		}
		all.sums, all.values = append(all.sums, s.sums...), append(all.values, s.values...)
	}
	return &Tensor{shape: t.shape, kind: t.kind, prepared: &strips{dots: all}}
}

// dotConvolution is scaledConvolution for filters from prepareDotFilters.
func dotConvolution(n *onnxfile.Node) (func(in []*Tensor) (*Tensor, error), error) {
	fixed, err := newWindow(n)
	if err != nil {
		return nil, err
	}
	groups := n.Int("group", 1)
	return func(in []*Tensor) (*Tensor, error) {
		zeros, err := zerosOf(optional(in, 2), 1)
		if err != nil {
			return nil, err
		}
		x, err := in[0].asBytes(zeros[0])
		if err != nil {
			return nil, err
		}
		c, shape, err := newConvolving(n, fixed, x, in[1], groups)
		if err != nil {
			return nil, err
		}
		out, scale := newFloats(shape), in[4]
		if err := want(scale, floatKind); err != nil {
			return nil, err
		}
		merged := len(scale.floats) == 1 && len(scale.shape) <= len(shape)
		factor := float32(1)
		if merged {
			factor = scale.floats[0]
		}
		if len(out.floats) > 0 {
			c.dst = out.floats
			c.allDots(x, zeros[0], in[1].prepared.dots, factor)
		}
		if !merged {
			return scaled(out, scale)
		}
		return out, nil
	}, nil
}

// allDots is allChannels for 8-bit integers.
func (c *convolving) allDots(x *Tensor, zero int64, weights *byteStrips, scale float32) {
	c.joinRows()
	points, outPoints := c.image[0]*c.image[1], c.out[0]*c.out[1]
	stripsA := roundUp(c.filters, dotRows) / dotRows
	stripsB := roundUp(outPoints, dotColumns) / dotColumns
	sizeA, sizeB := weights.groups*4*dotRows, weights.groups*4*dotColumns
	flip, less := x.kind.flipOf()

	n := c.images * c.groups * stripsB
	cpu.Parallel(cpu.Cores(n, saturated(len(c.dst), c.depth*c.size[0]*c.size[1])/4, minWork), n, func(from, to int) {
		const slack = 16 // interleaveVector reads a bit more
		memory := newBytes([]int{(stripsAtOnce+1)*sizeB + slack}, byteKind)
		defer memory.release()
		cut, plain := memory.bytes[:stripsAtOnce*sizeB], memory.bytes[stripsAtOnce*sizeB:]
		depth := c.depth * c.size[0] * c.size[1]
		for i := depth * dotColumns; i < len(plain); i++ {
			plain[i] = flip // becomes 0
		}
		var tiles [stripsAtOnce]dotAdjustment
		for from < to {
			group, first := from/stripsB, from%stripsB
			count := min(to-from, stripsB-first, stripsAtOnce)
			from += count
			image := x.bytes[group*c.depth*points:][:c.depth*points]
			for j := range count {
				at := (first + j) * dotColumns
				cutPoints(c, plain[:depth*dotColumns], image, uint8(zero), at, min(dotColumns, outPoints-at), 0)
				strip := cut[j*sizeB:][:sizeB]
				interleaveVector(&strip[0], &plain[0], weights.groups, flip)
				var sums [dotColumns]int32
				if weights.zero != 0 {
					sumColumns(sums[:], strip)
				}
				t := &tiles[j]
				// Here the weights are on the left.
				t.adjust(sums[:], weights.zero, int32(zero)-less, depth)
				for i := range t.scales {
					t.scales[i] = scale
				}
			}
			a := byteStrips{values: weights.values[group%c.groups*stripsA*sizeA:], sums: weights.sums[group%c.groups*stripsA*dotRows:], groups: weights.groups}
			for i := range stripsA {
				for j := range count {
					at := (first + j) * dotColumns
					tiles[j].writeTile(c.dst[(group*c.filters+i*dotRows)*outPoints+at:], outPoints, &a, i, cut[j*sizeB:], int32(zero)-less,
						min(dotRows, c.filters-i*dotRows), min(dotColumns, outPoints-at))
				}
			}
		}
	})
}
