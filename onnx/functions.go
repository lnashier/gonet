package onnx

import "math"

// functionConstants are the numbers that the assembly versions of expList and
// geluList need, in this order.
//
//lint:ignore U1000 only the assembly uses it
var functionConstants = [...]float32{
	1 / math.Ln2,
	0.693359375, -2.12194440e-4, // together ln 2, with more digits than one number has
	// (e^x - 1 - x) / x² for |x| up to ln(2)/2, starting with the highest power
	// of x. The error of e^x is below 2e-8 of its value, without rounding.
	0.0013926250826502091, 0.008363232883657165, 0.041666554213037985, 0.1666657666612008, 0.5,
	1,
	-88,  // below this, e^x becomes 0
	5.75, // above this, geluVector uses the same value
	// ln(erfc(x/√2)) / x for x from 0 to 5.75, starting with the highest power.
	// The error of GELU is below 4e-8, without rounding.
	-1.534600397504236e-08, 4.778846646582743e-07, -6.372141355373321e-06, 4.610641474348677e-05,
	-0.00017159173131910902, -4.163419422144894e-05, 0.004858118616629438, -0.03637108257626706,
	-0.31830360223063126, -0.797884742026907,
	0.5,
}

// padded calls f for the values of src in pieces that the assembly versions can
// take. It fills up the last one, so that every value is computed in the same
// way wherever it is.
func padded(dst, src []float32, f func(dst, src *float32, n int)) {
	n := len(src) / lanes * lanes
	if n > 0 {
		f(&dst[0], &src[0], n)
	}
	if n < len(src) {
		var last [lanes]float32
		for i := range last {
			last[i] = src[n] // any value of the list
		}
		copy(last[:], src[n:])
		f(&last[0], &last[0], lanes)
		copy(dst[n:len(src)], last[:])
	}
}

// geluList writes the GELU of each value to dst. The assembly version differs
// from the exact value by about as much as rounding does.
func geluList(dst, src []float32) {
	if useVectors {
		padded(dst, src, geluVector)
		return
	}
	for i, v := range src {
		x := float64(v)
		dst[i] = float32(x * math.Erfc(-x/math.Sqrt2) / 2)
	}
}

// sigmoidList writes 1 / (1 + e^-x) for each value to dst.
func sigmoidList(dst, src []float32) {
	if useVectors {
		padded(dst, src, sigmoidVector)
		return
	}
	for i, v := range src {
		dst[i] = float32(1 / (1 + math.Exp(-float64(v))))
	}
}

// mishList writes x * tanh(ln(1 + e^x)) for each value to dst.
func mishList(dst, src []float32) {
	if useVectors {
		padded(dst, src, mishVector)
		return
	}
	for i, v := range src {
		x := float64(v)
		dst[i] = float32(x * math.Tanh(max(x, 0)+math.Log1p(math.Exp(-math.Abs(x)))))
	}
}

// softmaxList writes the softmax of a list to dst.
func softmaxList(dst, src []float32) {
	largest := largestOf(src)
	if !useVectors {
		sum := 0.0
		for i, v := range src {
			e := math.Exp(float64(v - largest))
			dst[i] = float32(e)
			sum += e
		}
		for i, v := range dst[:len(src)] {
			dst[i] = float32(float64(v) / sum)
		}
		return
	}
	sum := float32(0)
	n := len(src) / lanes * lanes
	if n > 0 {
		sum = expVector(&dst[0], &src[0], n, largest)
	}
	if n < len(src) {
		var last [lanes]float32
		for i := range last {
			last[i] = float32(math.Inf(-1)) // adds 0 to the sum
		}
		copy(last[:], src[n:])
		sum += expVector(&last[0], &last[0], lanes, largest)
		copy(dst[n:len(src)], last[:])
	}
	scaleList(dst[:len(src)], dst[:len(src)], 0, 1/sum)
}

// listLanes is how many values the assembly versions for lists take at once.
const listLanes = 16

// wholeLanes returns how many of n values to give to them.
func wholeLanes(n int) int {
	if !useVectors {
		return 0
	}
	return n / listLanes * listLanes
}

// largestOf returns the largest value, or NaN if there is one.
func largestOf(x []float32) float32 {
	largest := float32(math.Inf(-1))
	if n := wholeLanes(len(x)); n > 0 {
		largest = maxVector(&x[0], n)
		x = x[n:]
	}
	for _, v := range x {
		largest = max(largest, v)
	}
	return largest
}

// normalizeList moves and scales the values so that their average is 0 and
// their variance 1, and writes them to dst, which may be x. It returns the
// average and the factor.
func normalizeList(dst, x []float32, epsilon float64) (mean, factor float64) {
	n := wholeLanes(len(x))
	sum := 0.0
	if n > 0 {
		sum = sumVector(&x[0], n)
	}
	for _, v := range x[n:] {
		sum += float64(v)
	}
	mean = sum / float64(len(x))

	squares := 0.0
	if n > 0 {
		squares = squaresVector(&x[0], n, mean)
	}
	for _, v := range x[n:] {
		d := float64(v) - mean
		squares += d * d
	}
	factor = 1 / math.Sqrt(squares/float64(len(x))+epsilon)
	scaleList(dst, x, float32(mean), float32(factor))
	return mean, factor
}

// scaleList writes (x-minus) * factor for each value to dst, which may be x.
func scaleList(dst, x []float32, minus, factor float32) {
	dst = dst[:len(x)]
	n := wholeLanes(len(x))
	if n > 0 {
		scaleVector(&dst[0], &x[0], n, minus, factor)
	}
	for i := n; i < len(x); i++ {
		dst[i] = (x[i] - minus) * factor
	}
}

// The following write the result for two lists of the same length to dst, which
// may be one of them.

func addLists(dst, a, b []float32) {
	dst, b = dst[:len(a)], b[:len(a)]
	n := wholeLanes(len(a))
	if n > 0 {
		addVector(&dst[0], &a[0], &b[0], n)
	}
	for i := n; i < len(a); i++ {
		dst[i] = a[i] + b[i]
	}
}

func subtractLists(dst, a, b []float32) {
	dst, b = dst[:len(a)], b[:len(a)]
	n := wholeLanes(len(a))
	if n > 0 {
		subtractVector(&dst[0], &a[0], &b[0], n)
	}
	for i := n; i < len(a); i++ {
		dst[i] = a[i] - b[i]
	}
}

func multiplyLists(dst, a, b []float32) {
	dst, b = dst[:len(a)], b[:len(a)]
	n := wholeLanes(len(a))
	if n > 0 {
		multiplyVector(&dst[0], &a[0], &b[0], n)
	}
	for i := n; i < len(a); i++ {
		dst[i] = a[i] * b[i]
	}
}

func divideLists(dst, a, b []float32) {
	dst, b = dst[:len(a)], b[:len(a)]
	n := wholeLanes(len(a))
	if n > 0 {
		divideVector(&dst[0], &a[0], &b[0], n)
	}
	for i := n; i < len(a); i++ {
		dst[i] = a[i] / b[i]
	}
}
