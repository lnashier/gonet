package onnx

// multiplyTile adds the product of a strip of a and a strip of b to a tile of
// dst, with tileRows rows that are stride values apart. For each of depth steps,
// a holds one value for each row of the tile, and b one for each column.
//
// The assembly version multiplies and adds in one step, which rounds once and
// not twice. The Go version may or may not do so, depending on the processor.
func multiplyTile(dst []float32, stride int, a, b []float32, depth int) {
	dst = dst[:(tileRows-1)*stride+tileColumns]
	a, b = a[:depth*tileRows], b[:depth*tileColumns]
	if depth == 0 {
		return
	}
	if useVectors {
		multiplyTileVector(&dst[0], stride, &a[0], &b[0], depth)
		return
	}
	multiplyTileGo(dst, stride, a, b, depth)
}

// multiplyTileGo is the Go version of multiplyTile.
func multiplyTileGo(dst []float32, stride int, a, b []float32, depth int) {
	// Eight sums at a time fit into the registers of most processors.
	for i := 0; i < tileRows; i += 2 {
		for j := 0; j < tileColumns; j += 4 {
			var s0, s1, s2, s3, t0, t1, t2, t3 float32
			for k := range depth {
				x := a[k*tileRows+i:][:2:2]
				y := b[k*tileColumns+j:][:4:4]
				u, v := x[0], x[1]
				s0 += u * y[0]
				s1 += u * y[1]
				s2 += u * y[2]
				s3 += u * y[3]
				t0 += v * y[0]
				t1 += v * y[1]
				t2 += v * y[2]
				t3 += v * y[3]
			}
			to := dst[i*stride+j:][:4:4]
			to[0] += s0
			to[1] += s1
			to[2] += s2
			to[3] += s3
			to = dst[(i+1)*stride+j:][:4:4]
			to[0] += t0
			to[1] += t1
			to[2] += t2
			to[3] += t3
		}
	}
}
