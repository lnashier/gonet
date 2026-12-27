package gonet

// pass runs samples through a network and keeps the values that computing the
// gradient needs. Its memory is reused from sample to sample.
type pass struct {
	nn      *Network
	input   []float64    // the current sample, after scaling
	target  []float64    // the current sample's target, after scaling
	scaled  [2][]float64 // memory for input and target; nil without scaling
	sums    []float64    // the output layer's values before activation
	outputs [][]float64  // per layer
	deltas  [][]float64  // per layer: derivative of the loss by each node's sum
}

func newPass(nn *Network) *pass {
	p := &pass{
		nn:      nn,
		sums:    make([]float64, len(nn.output().biases)),
		outputs: make([][]float64, len(nn.layers)),
		deltas:  make([][]float64, len(nn.layers)),
	}
	if !nn.scaling.isZero() {
		p.scaled[0] = make([]float64, nn.inputs)
	}
	if !nn.targetScaling.isZero() {
		p.scaled[1] = make([]float64, len(p.sums))
	}
	for i, l := range nn.layers {
		p.outputs[i] = make([]float64, len(l.biases))
		p.deltas[i] = make([]float64, len(l.biases))
	}
	return p
}

// forward predicts one sample and returns its loss.
func (p *pass) forward(input, target []float64, loss Loss) float64 {
	if scaled := p.scaled[0]; scaled != nil {
		p.nn.scaling.apply(scaled, input)
		input = scaled
	}
	if scaled := p.scaled[1]; scaled != nil {
		p.nn.targetScaling.apply(scaled, target)
		target = scaled
	}
	p.input, p.target = input, target

	last := len(p.nn.layers) - 1
	for i := range last {
		p.nn.layers[i].forward(p.outputs[i], input)
		input = p.outputs[i]
	}
	l, output := &p.nn.layers[last], p.outputs[last]
	l.sum(p.sums, input)
	copy(output, p.sums)
	l.activation.apply(output)
	return loss.measure(p.sums, output, target)
}

// averageLoss predicts every sample in data and returns the average loss.
func (p *pass) averageLoss(data Dataset, loss Loss) float64 {
	total := 0.0
	for i, input := range data.Inputs {
		total += p.forward(input, data.Targets[i], loss)
	}
	return total / float64(len(data.Inputs))
}

// backward adds the gradient of the loss, times scale, to grads. It is for the
// sample last given to forward. grads is laid out like params.
func (p *pass) backward(loss Loss, scale float64, grads [][]float64) {
	last := len(p.nn.layers) - 1
	loss.gradient(p.deltas[last], p.outputs[last], p.target, p.nn.layers[last].activation)
	for i := range p.deltas[last] {
		p.deltas[last][i] *= scale
	}

	for i := last; i >= 0; i-- {
		layerInput := p.input
		if i > 0 {
			layerInput = p.outputs[i-1]
			clear(p.deltas[i-1])
		}
		n := len(layerInput)
		weightGrads, biasGrads := grads[2*i], grads[2*i+1]
		for j, d := range p.deltas[i] {
			if d == 0 {
				continue // common with ReLU
			}
			biasGrads[j] += d
			addScaled(weightGrads[j*n:(j+1)*n], d, layerInput)
			if i > 0 {
				addScaled(p.deltas[i-1], d, p.nn.layers[i].weights[j*n:(j+1)*n])
			}
		}
		if i > 0 {
			p.nn.layers[i-1].activation.chain(p.deltas[i-1], layerInput)
		}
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
