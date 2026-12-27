package gonet

// The kernels are the innermost loops of training and prediction. Assembly
// versions for arm64 and amd64 use vector instructions; everywhere else, and
// with the build tag purego, the Go versions below run instead. Both give exactly
// the same results, which TestKernels checks.

// vectorRows is how many rows the assembly version of sumRows takes at once.
const vectorRows = 8

// sumRows writes the dot product of x with each row of weights to sums. Each
// row has as many values as x.
//
// Every dot product is the sum of four partial sums: of the products 0, 4, 8 and
// so on, then 1, 5, 9 and so on. This lets the CPU work on them in parallel. All
// versions must do it in this way, as the order changes the rounding.
func sumRows(sums, weights, x []float64) {
	n := len(x)
	if useVectors && n >= 4 {
		var parts [vectorRows][4]float64
		whole := n &^ 3
		for len(sums) >= vectorRows {
			rows := weights[:vectorRows*n]
			sumRowsVector(&parts, &rows[0], n, &x[0], whole)
			for i := range parts {
				p := &parts[i]
				for j, v := range x[whole:] {
					p[0] += rows[i*n+whole+j] * v
				}
				sums[i] = p[0] + p[1] + p[2] + p[3]
			}
			sums, weights = sums[vectorRows:], weights[vectorRows*n:]
		}
	}
	for len(sums) >= 2 {
		sums[0], sums[1] = dot2(weights[:n], weights[n:2*n], x)
		sums, weights = sums[2:], weights[2*n:]
	}
	if len(sums) == 1 {
		sums[0] = dot(weights[:n], x)
	}
}

// addFour adds four lists, each times its scale, to dst. All have the same
// length. It gives exactly the same result as adding one after another.
func addFour(dst []float64, scales *[4]float64, x0, x1, x2, x3 []float64) {
	n := len(dst)
	x0, x1, x2, x3 = x0[:n], x1[:n], x2[:n], x3[:n]
	start := 0
	if useVectors && n >= 4 {
		start = n &^ 3
		addFourVector(&dst[0], start, scales, &x0[0], &x1[0], &x2[0], &x3[0])
	}
	s0, s1, s2, s3 := scales[0], scales[1], scales[2], scales[3]
	for i := start; i < n; i++ {
		v := dst[i]
		v += s0 * x0[i]
		v += s1 * x1[i]
		v += s2 * x2[i]
		v += s3 * x3[i]
		dst[i] = v
	}
}
