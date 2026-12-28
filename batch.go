package gonet

import "github.com/lnashier/gonet/internal/cpu"

// blockSize is the number of samples that a batch computes at a time. Larger
// batches are split, which limits the memory they need.
const blockSize = 256

// batch runs samples through a network and keeps the values that computing the
// gradient needs. Its memory is reused from block to block.
//
// The cores share the work so that each number is computed by one of them, in
// the same order as a single core would. The result is therefore the same for
// any number of cores.
type batch struct {
	nn      *Network
	loss    Loss
	samples []sample
	params  int         // weights and biases in the network
	deltas  [][]float64 // per layer, for each sample: derivative of the loss by each node's sum
	sums    [][]float64 // per layer, for each sample: before activation; nil where nothing needs them
	outputs [][]float64 // per layer, for each sample
}

type sample struct {
	input  []float64    // after scaling
	target []float64    // after scaling
	scaled [2][]float64 // memory for input and target; nil without scaling
	loss   float64
}

// newBatch returns a batch for up to size samples at a time, or blockSize if
// that is smaller.
func newBatch(nn *Network, loss Loss, size int) *batch {
	size = min(size, blockSize)
	b := &batch{
		nn:      nn,
		loss:    loss,
		samples: make([]sample, size),
		sums:    make([][]float64, len(nn.layers)),
		outputs: make([][]float64, len(nn.layers)),
		deltas:  make([][]float64, len(nn.layers)),
	}
	for i := range b.samples {
		s := &b.samples[i]
		if !nn.scaling.isZero() {
			s.scaled[0] = make([]float64, nn.inputs)
		}
		if !nn.targetScaling.isZero() {
			s.scaled[1] = make([]float64, len(nn.output().biases))
		}
	}
	for i, l := range nn.layers {
		b.params += len(l.weights) + len(l.biases)
		b.outputs[i] = make([]float64, size*len(l.biases))
		b.deltas[i] = make([]float64, size*len(l.biases))
		if i == len(nn.layers)-1 || l.activation.needsSums() {
			b.sums[i] = make([]float64, size*len(l.biases))
		}
	}
	return b
}

// row returns the values of sample k, where each sample has size values.
func row(values []float64, k, size int) []float64 {
	return values[k*size : (k+1)*size]
}

// output returns what layer i gave for sample k.
func (b *batch) output(i, k int) []float64 {
	return row(b.outputs[i], k, len(b.nn.layers[i].biases))
}

// sum returns the sums of layer i for sample k, or nil if nothing needs them.
func (b *batch) sum(i, k int) []float64 {
	if b.sums[i] == nil {
		return nil
	}
	return row(b.sums[i], k, len(b.nn.layers[i].biases))
}

func (b *batch) delta(i, k int) []float64 {
	return row(b.deltas[i], k, len(b.nn.layers[i].biases))
}

// layerInput returns the values that layer i got for sample k.
func (b *batch) layerInput(i, k int) []float64 {
	if i == 0 {
		return b.samples[k].input
	}
	return b.output(i-1, k)
}

// forward predicts one sample and stores it, with its loss, as sample k.
func (b *batch) forward(k int, input, target []float64) {
	s := &b.samples[k]
	if scaled := s.scaled[0]; scaled != nil {
		b.nn.scaling.apply(scaled, input)
		input = scaled
	}
	if scaled := s.scaled[1]; scaled != nil {
		b.nn.targetScaling.apply(scaled, target)
		target = scaled
	}
	s.input, s.target = input, target

	for i := range b.nn.layers {
		l, output := &b.nn.layers[i], b.output(i, k)
		l.sum(output, b.layerInput(i, k))
		copy(b.sum(i, k), output)
		l.activation.apply(output)
	}
	last := len(b.nn.layers) - 1
	s.loss = b.loss.measure(b.sum(last, k), b.output(last, k), target)
}

// backward computes the deltas of sample k, times scale, after forward.
func (b *batch) backward(k int, scale float64) {
	last := len(b.nn.layers) - 1
	delta := b.delta(last, k)
	b.loss.gradient(delta, b.sum(last, k), b.output(last, k), b.samples[k].target, b.nn.layers[last].activation)
	for j := range delta {
		delta[j] *= scale
	}
	for i := last; i > 0; i-- {
		before := b.delta(i-1, k)
		clear(before)
		addProducts(before, b.nn.layers[i].weights, b.delta(i, k))
		b.nn.layers[i-1].activation.chain(before, b.sum(i-1, k), b.output(i-1, k))
	}
}

// addGradient adds the gradient of the first n samples to grads, for the nodes
// of layer i in the range from, to.
func (b *batch) addGradient(i, from, to, n int, grads [][]float64) {
	const few = 16 // samples at a time, whose inputs fit in the CPU's cache
	size := len(b.nn.layers[i].biases)
	var (
		inputs [few][]float64
		deltas [few]float64
	)
	for first := 0; first < n; first += few {
		for j := from; j < to; j++ {
			used := 0
			for k := first; k < min(first+few, n); k++ {
				d := b.deltas[i][k*size+j]
				if d == 0 {
					continue // common with ReLU
				}
				grads[2*i+1][j] += d
				deltas[used], inputs[used] = d, b.layerInput(i, k)
				used++
			}
			if used > 0 {
				addAllScaled(row(grads[2*i], j, len(inputs[0])), deltas[:used], inputs[:used])
			}
		}
	}
}

// gradient adds the average gradient over the given samples of data to grads,
// which is laid out like params. It returns total plus their losses. Both use the
// samples' weights, relative to meanWeight, the average for all of data. A batch
// with more weight than others therefore has a larger gradient.
func (b *batch) gradient(data Dataset, meanWeight float64, order []int, grads [][]float64, total float64) float64 {
	scale := 1 / (float64(len(order)) * meanWeight)
	for rest := order; len(rest) > 0; {
		block := rest[:min(len(b.samples), len(rest))]
		rest = rest[len(block):]
		n := len(block)
		if c := cores(n, 2*n*b.params); c == 1 {
			b.forwardBackward(0, n, data, block, scale)
		} else {
			cpu.Parallel(c, n, func(from, to int) { b.forwardBackward(from, to, data, block, scale) })
		}
		for i, l := range b.nn.layers {
			nodes := len(l.biases)
			if c := cores(nodes, n*len(l.weights)); c == 1 {
				b.addGradient(i, 0, nodes, n, grads)
			} else {
				cpu.Parallel(c, nodes, func(from, to int) { b.addGradient(i, from, to, n, grads) })
			}
		}
		total = b.addLosses(total, n)
	}
	return total
}

// forwardBackward calls forward and backward for the samples in the range from,
// to of block, which holds their indexes in data.
func (b *batch) forwardBackward(from, to int, data Dataset, block []int, scale float64) {
	for k := from; k < to; k++ {
		i := block[k]
		b.forward(k, data.Inputs[i], data.Targets[i])
		if len(data.Weights) == 0 {
			b.backward(k, scale)
		} else {
			b.samples[k].loss *= data.Weights[i]
			b.backward(k, scale*data.Weights[i])
		}
	}
}

// averageLoss predicts every sample in data and returns the average loss, using
// their weights.
func (b *batch) averageLoss(data Dataset) float64 {
	total := 0.0
	for first := 0; first < len(data.Inputs); first += len(b.samples) {
		n := min(len(b.samples), len(data.Inputs)-first)
		cpu.Parallel(cores(n, n*b.params), n, func(from, to int) {
			for k := from; k < to; k++ {
				b.forward(k, data.Inputs[first+k], data.Targets[first+k])
				if len(data.Weights) > 0 {
					b.samples[k].loss *= data.Weights[first+k]
				}
			}
		})
		total = b.addLosses(total, n)
	}
	return total / (float64(len(data.Inputs)) * data.meanWeight())
}

func (b *batch) addLosses(total float64, n int) float64 {
	for k := range n {
		total += b.samples[k].loss
	}
	return total
}

// addProducts adds each row of weights times its delta to dst.
func addProducts(dst, weights, deltas []float64) {
	var (
		rows [4][]float64
		ds   [4]float64
		used int
	)
	for j, d := range deltas {
		if d == 0 {
			continue // common with ReLU
		}
		rows[used], ds[used] = row(weights, j, len(dst)), d
		if used++; used == len(rows) {
			addAllScaled(dst, ds[:], rows[:])
			used = 0
		}
	}
	addAllScaled(dst, ds[:used], rows[:used])
}

// addAllScaled adds each of xs times its scale to dst. Doing four at once saves
// reading and writing dst, and gives exactly the same result as one by one.
func addAllScaled(dst, scales []float64, xs [][]float64) {
	for len(xs) >= 4 {
		addFour(dst, (*[4]float64)(scales), xs[0], xs[1], xs[2], xs[3])
		scales, xs = scales[4:], xs[4:]
	}
	for i, x := range xs {
		addScaled(dst, scales[i], x)
	}
}

// params returns the network's weights and biases, layer by layer. The slices
// share memory with the network.
func (nn *Network) params() [][]float64 {
	params := make([][]float64, 0, 2*len(nn.layers))
	for _, l := range nn.layers {
		params = append(params, l.weights, l.biases)
	}
	return params
}

// zerosLike returns zeroed slices with the same lengths as params.
func zerosLike(params [][]float64) [][]float64 {
	zeros := make([][]float64, len(params))
	for i := range params {
		zeros[i] = make([]float64, len(params[i]))
	}
	return zeros
}

// copyParams copies src to dst, which must have the same lengths.
func copyParams(dst, src [][]float64) {
	for i := range src {
		copy(dst[i], src[i])
	}
}

// addScaled adds x times scale to dst, which must have the same length.
func addScaled(dst []float64, scale float64, x []float64) {
	dst = dst[:len(x)]
	for i, v := range x {
		dst[i] += scale * v
	}
}
