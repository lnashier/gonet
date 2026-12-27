package gonet

import (
	"errors"
	"math"
	"math/rand/v2"
	"slices"
	"sync"
	"testing"
)

func mustNew(t testing.TB, cfg Config) *Network {
	t.Helper()
	nn, err := New(cfg)
	if err != nil {
		t.Fatal(err)
	}
	return nn
}

func mustPredict(t testing.TB, nn *Network, input ...float64) []float64 {
	t.Helper()
	output, err := nn.Predict(input)
	if err != nil {
		t.Fatal(err)
	}
	return output
}

func near(a, b []float64) bool {
	return slices.EqualFunc(a, b, func(x, y float64) bool { return math.Abs(x-y) < 1e-12 })
}

func TestNewRejectsInvalidConfig(t *testing.T) {
	out := Layer{Size: 1, Activation: Linear}
	tests := map[string]Config{
		"zero config":         {},
		"no inputs":           {Layers: []Layer{out}},
		"negative inputs":     {Inputs: -1, Layers: []Layer{out}},
		"no layers":           {Inputs: 2},
		"zero size":           {Inputs: 2, Layers: []Layer{{Activation: ReLU}, out}},
		"negative size":       {Inputs: 2, Layers: []Layer{{Size: -3, Activation: ReLU}, out}},
		"no activation":       {Inputs: 2, Layers: []Layer{{Size: 1}}},
		"unknown activation":  {Inputs: 2, Layers: []Layer{{Size: 1, Activation: "relu6"}}},
		"hidden softmax":      {Inputs: 2, Layers: []Layer{{Size: 3, Activation: Softmax}, out}},
		"too many inputs":     {Inputs: math.MaxInt, Layers: []Layer{out}},
		"layer too large":     {Inputs: 2, Layers: []Layer{{Size: math.MaxInt, Activation: ReLU}}},
		"too large in total":  {Inputs: 1, Layers: []Layer{{Size: maxParams / 4, Activation: ReLU}, {Size: 2, Activation: ReLU}, out}},
		"product too large":   {Inputs: 1 << 20, Layers: []Layer{{Size: 1 << 20, Activation: ReLU}}},
		"overflowing product": {Inputs: 1 << 26, Layers: []Layer{{Size: math.MaxInt/(1<<26) + 1, Activation: ReLU}}},
	}
	scaled := func(offsets, scales []float64) Config {
		return Config{Inputs: 2, Scaling: Scaling{Offsets: offsets, Scales: scales}, Layers: []Layer{out}}
	}
	nan, inf := math.NaN(), math.Inf(1)
	tests["scaling without scales"] = scaled([]float64{1, 2}, nil)
	tests["scaling without offsets"] = scaled(nil, []float64{1, 2})
	tests["scaling too short"] = scaled([]float64{1}, []float64{1})
	tests["scaling too long"] = scaled([]float64{1, 2, 3}, []float64{1, 2, 3})
	tests["zero scale"] = scaled([]float64{1, 2}, []float64{1, 0})
	tests["negative scale"] = scaled([]float64{1, 2}, []float64{1, -1})
	tests["NaN scale"] = scaled([]float64{1, 2}, []float64{nan, 1})
	tests["infinite scale"] = scaled([]float64{1, 2}, []float64{inf, 1})
	tests["NaN offset"] = scaled([]float64{1, nan}, []float64{1, 1})
	targetScaled := func(offsets, scales []float64, output Activation) Config {
		return Config{Inputs: 2, TargetScaling: Scaling{Offsets: offsets, Scales: scales}, Layers: []Layer{{1, output}}}
	}
	tests["target scaling too long"] = targetScaled([]float64{1, 2}, []float64{1, 2}, Linear)
	tests["zero target scale"] = targetScaled([]float64{1}, []float64{0}, Linear)
	tests["target scaling with sigmoid"] = targetScaled([]float64{1}, []float64{1}, Sigmoid)
	tests["target scaling with softmax"] = targetScaled([]float64{1}, []float64{1}, Softmax)
	for name, cfg := range tests {
		t.Run(name, func(t *testing.T) {
			nn, err := New(cfg)
			if !errors.Is(err, ErrConfig) {
				t.Errorf("err = %v, want ErrConfig", err)
			}
			if nn != nil {
				t.Error("got a network along with the error")
			}
		})
	}
}

func TestParamLimitIsInclusive(t *testing.T) {
	// validate only, so that the test does not allocate the network.
	cfg := Config{Inputs: 1, Layers: []Layer{{Size: maxParams / 2, Activation: Linear}}}
	if err := cfg.validate(); err != nil {
		t.Errorf("exactly maxParams: %v", err)
	}
	cfg.Layers[0].Size++
	if err := cfg.validate(); !errors.Is(err, ErrConfig) {
		t.Errorf("above maxParams: err = %v, want ErrConfig", err)
	}
}

func TestSeed(t *testing.T) {
	weights := func(seed uint64) []float64 {
		nn := mustNew(t, Config{Inputs: 3, Layers: []Layer{{4, Tanh}}, Seed: seed})
		return nn.layers[0].weights
	}
	if !slices.Equal(weights(7), weights(7)) {
		t.Error("same seed gave different weights")
	}
	if slices.Equal(weights(7), weights(8)) {
		t.Error("different seeds gave the same weights")
	}
	if slices.Equal(weights(0), weights(0)) {
		t.Error("seed 0 gave the same weights twice")
	}
}

func TestStartingWeights(t *testing.T) {
	const inputs, size = 100, 200
	for activation, limit := range map[Activation]float64{
		ReLU:    math.Sqrt(6.0 / inputs),
		Tanh:    math.Sqrt(6.0 / (inputs + size)),
		Softmax: math.Sqrt(6.0 / (inputs + size)),
	} {
		nn := mustNew(t, Config{Inputs: inputs, Layers: []Layer{{size, activation}}, Seed: 1})
		sum, largest := 0.0, 0.0
		for _, w := range nn.layers[0].weights {
			sum += w
			largest = max(largest, math.Abs(w))
		}
		if largest > limit || largest < 0.99*limit {
			t.Errorf("%s: largest weight = %v, want just below %v", activation, largest, limit)
		}
		if mean := sum / (inputs * size); math.Abs(mean) > 0.05*limit {
			t.Errorf("%s: mean weight = %v, want about 0", activation, mean)
		}
		for _, b := range nn.layers[0].biases {
			if b != 0 {
				t.Errorf("%s: bias = %v, want 0", activation, b)
			}
		}
	}
}

func TestPredict(t *testing.T) {
	// Worked by hand. The hidden sums are 1*1 + 2*-1 + 0.5 = -0.5 and
	// 3*1 + -1*-1 - 1 = 3; ReLU turns them into 0 and 3.
	nn := &Network{inputs: 2, layers: []layer{
		{activation: ReLU, weights: []float64{1, 2, 3, -1}, biases: []float64{0.5, -1}},
		{activation: Linear, weights: []float64{10, 2, 5, -1, 0, 0}, biases: []float64{1, 0, 7}},
	}}
	input := []float64{1, -1}
	if got, want := mustPredict(t, nn, input...), []float64{7, -3, 7}; !near(got, want) {
		t.Errorf("Predict = %v, want %v", got, want)
	}

	if _, err := nn.Predict(input); err != nil || !slices.Equal(input, []float64{1, -1}) {
		t.Errorf("Predict changed its input to %v (err %v)", input, err)
	}
}

func TestPredictBatch(t *testing.T) {
	nn := mustNew(t, Config{Inputs: 2, Layers: []Layer{{5, Tanh}, {3, Softmax}}, Seed: 1})
	inputs := [][]float64{{1, 2}, {-1, 0}, {0.5, 3}}
	outputs, err := nn.PredictBatch(inputs)
	if err != nil {
		t.Fatal(err)
	}
	if len(outputs) != len(inputs) {
		t.Fatalf("got %d outputs, want %d", len(outputs), len(inputs))
	}
	for i := range inputs {
		if want := mustPredict(t, nn, inputs[i]...); !slices.Equal(outputs[i], want) {
			t.Errorf("output %d = %v, want %v", i, outputs[i], want)
		}
	}

	if outputs, err := nn.PredictBatch(nil); err != nil || len(outputs) != 0 {
		t.Errorf("empty batch = %v, %v", outputs, err)
	}
}

func TestPredictRejectsInvalidInput(t *testing.T) {
	nn := mustNew(t, Config{Inputs: 2, Layers: []Layer{{1, Linear}}})
	tests := []struct {
		name  string
		input []float64
		want  error
	}{
		{"nil", nil, ErrShape},
		{"too short", []float64{1}, ErrShape},
		{"too long", []float64{1, 2, 3}, ErrShape},
		{"NaN", []float64{1, math.NaN()}, ErrValue},
		{"infinite", []float64{math.Inf(-1), 1}, ErrValue},
	}
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			if output, err := nn.Predict(tt.input); !errors.Is(err, tt.want) || output != nil {
				t.Errorf("Predict = %v, %v, want %v", output, err, tt.want)
			}
			if outputs, err := nn.PredictBatch([][]float64{{1, 2}, tt.input}); !errors.Is(err, tt.want) || outputs != nil {
				t.Errorf("PredictBatch = %v, %v, want %v", outputs, err, tt.want)
			}
		})
	}
}

// Large but finite inputs can overflow inside the network. That must be an
// error, and not an output or a loss that is NaN or infinite.
func TestOverflowIsReported(t *testing.T) {
	const huge = math.MaxFloat64
	for _, tt := range []struct {
		output Activation
		loss   Loss
		target []float64
	}{
		{Linear, MeanSquaredError, []float64{0, 0}},
		{Sigmoid, BinaryCrossEntropy, []float64{0, 0}},
		{Softmax, CrossEntropy, []float64{1, 0}},
	} {
		// The hidden sums are infinite, and the output sums infinity minus infinity.
		nn := mustNew(t, Config{Inputs: 2, Layers: []Layer{{2, Linear}, {2, tt.output}}})
		nn.layers[0].weights = []float64{1, 1, 1, 1}
		nn.layers[1].weights = []float64{1, -1, 1, -1}

		input := []float64{huge, huge}
		if output, err := nn.Predict(input); !errors.Is(err, ErrValue) || output != nil {
			t.Errorf("%s: Predict = %v, %v, want ErrValue", tt.output, output, err)
		}
		if outputs, err := nn.PredictBatch([][]float64{{1, 1}, input}); !errors.Is(err, ErrValue) || outputs != nil {
			t.Errorf("%s: PredictBatch = %v, %v, want ErrValue", tt.output, outputs, err)
		}
		data := Dataset{Inputs: [][]float64{{1, 1}, input}, Targets: [][]float64{tt.target, tt.target}}
		if loss, err := nn.Evaluate(data, tt.loss); !errors.Is(err, ErrValue) || loss != 0 {
			t.Errorf("%s: Evaluate = %v, %v, want ErrValue", tt.output, loss, err)
		}
	}

	// The output is finite here, but its squared error is not.
	nn := identity(1, Linear)
	if loss, err := nn.Evaluate(Dataset{Inputs: [][]float64{{1e200}}, Targets: [][]float64{{0}}}, MeanSquaredError); !errors.Is(err, ErrValue) || loss != 0 {
		t.Errorf("Evaluate = %v, %v, want ErrValue", loss, err)
	}
}

func TestClone(t *testing.T) {
	nn := mustNew(t, Config{Inputs: 2, Layers: []Layer{{3, Sigmoid}, {1, Linear}}, Seed: 1})
	c := nn.Clone()
	want := mustPredict(t, nn, 1, 2)
	if got := mustPredict(t, c, 1, 2); !slices.Equal(got, want) {
		t.Errorf("clone predicts %v, want %v", got, want)
	}
	for _, l := range c.layers {
		l.weights[0]++
		l.biases[0]++
	}
	if got := mustPredict(t, nn, 1, 2); !slices.Equal(got, want) {
		t.Error("changing the clone changed the original")
	}
}

// Run with -race.
func TestPredictConcurrently(t *testing.T) {
	nn := mustNew(t, Config{Inputs: 2, Layers: []Layer{{8, ReLU}, {2, Softmax}}, Seed: 1})
	want := mustPredict(t, nn, 1, 2)
	var wg sync.WaitGroup
	for range 8 {
		wg.Go(func() {
			for range 100 {
				if got, err := nn.Predict([]float64{1, 2}); err != nil || !slices.Equal(got, want) {
					t.Errorf("Predict = %v, %v, want %v", got, err, want)
					return
				}
			}
		})
	}
	wg.Wait()
}

func TestDot(t *testing.T) {
	for n := range 10 {
		a, b, want := make([]float64, n), make([]float64, n), 0.0
		for i := range n {
			a[i], b[i] = rand.Float64(), rand.Float64()
			want += a[i] * b[i]
		}
		if got := dot(a, b); math.Abs(got-want) > 1e-12 {
			t.Errorf("length %d: dot = %v, want %v", n, got, want)
		}
		c := make([]float64, n)
		for i := range c {
			c[i] = rand.Float64()
		}
		if x, y := dot2(a, c, b); x != dot(a, b) || y != dot(c, b) {
			t.Errorf("length %d: dot2 = %v, %v, want %v, %v", n, x, y, dot(a, b), dot(c, b))
		}
	}
}

func BenchmarkPredictBatch(b *testing.B) {
	nn := mustNew(b, Config{Inputs: 784, Layers: []Layer{{128, Sigmoid}, {10, Sigmoid}}, Seed: 1})
	inputs := make([][]float64, 1000)
	for i := range inputs {
		inputs[i] = make([]float64, 784)
	}
	for range b.N {
		if _, err := nn.PredictBatch(inputs); err != nil {
			b.Fatal(err)
		}
	}
}

func BenchmarkPredict(b *testing.B) {
	nn := mustNew(b, Config{Inputs: 784, Layers: []Layer{{128, Sigmoid}, {10, Sigmoid}}, Seed: 1})
	input := make([]float64, 784)
	for i := range input {
		input[i] = float64(i) / 784
	}
	b.ReportAllocs()
	for range b.N {
		if _, err := nn.Predict(input); err != nil {
			b.Fatal(err)
		}
	}
}
