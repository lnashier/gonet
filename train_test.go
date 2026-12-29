package gonet

import (
	"context"
	"errors"
	"math"
	"math/rand/v2"
	"slices"
	"testing"
	"time"
)

var xor = Dataset{
	Inputs:  [][]float64{{0, 0}, {0, 1}, {1, 0}, {1, 1}},
	Targets: [][]float64{{0}, {1}, {1}, {0}},
}

func fit(t testing.TB, nn *Network, data Dataset, cfg TrainConfig) Result {
	t.Helper()
	result, err := nn.Fit(context.Background(), data, cfg)
	if err != nil {
		t.Fatal(err)
	}
	return result
}

func evaluate(t testing.TB, nn *Network, data Dataset, loss Loss) float64 {
	t.Helper()
	v, err := nn.Evaluate(data, loss)
	if err != nil {
		t.Fatal(err)
	}
	return v
}

func TestOptimizers(t *testing.T) {
	// Two steps on one weight that starts at 1, with gradients 1 and 3.
	tests := []struct {
		name      string
		optimizer Optimizer
		want      []float64
	}{
		{"sgd", SGD{LearningRate: 0.1}, []float64{0.9, 0.6}},
		// The velocities are 1 and 0.5*1 + 3 = 3.5.
		{"momentum", SGD{LearningRate: 0.1, Momentum: 0.5}, []float64{0.9, 0.55}},
		// Averages after step 1 are 0.1 and 0.001; after step 2 they are 0.39
		// and 0.009999. The corrections divide by 0.19 and 0.001999.
		{"adam", Adam{LearningRate: 0.1, Epsilon: 1e-300}, []float64{0.9, 0.9 - 0.1*(0.39/0.19)/math.Sqrt(0.009999/0.001999)}},
		{"adam defaults", Adam{}, []float64{1 - 0.001/(1+1e-8), 1 - 0.001/(1+1e-8) - 0.001*(0.39/0.19)/(math.Sqrt(0.009999/0.001999)+1e-8)}},
	}
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			params := [][]float64{{1}}
			step := tt.optimizer.start(params)
			for i, g := range []float64{1, 3} {
				step([][]float64{{g}})
				if got := params[0][0]; math.Abs(got-tt.want[i]) > 1e-12 {
					t.Errorf("after step %d: %v, want %v", i+1, got, tt.want[i])
				}
			}
		})
	}
}

func TestWeightDecay(t *testing.T) {
	// Each step first takes 0.1 * 0.5 = 5% off the weight, and nothing off the
	// bias. Both have gradients 1 and 3, as in TestOptimizers.
	adamSecond := 0.1 * (0.39 / 0.19) / math.Sqrt(0.009999/0.001999)
	tests := []struct {
		name      string
		optimizer Optimizer
		step1     float64 // without weight decay
		step2     float64
	}{
		{"sgd", SGD{LearningRate: 0.1, WeightDecay: 0.5}, 0.1, 0.3},
		{"momentum", SGD{LearningRate: 0.1, Momentum: 0.5, WeightDecay: 0.5}, 0.1, 0.35},
		{"adam", Adam{LearningRate: 0.1, Epsilon: 1e-300, WeightDecay: 0.5}, 0.1, adamSecond},
	}
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			// Two layers, to check that both are treated the same.
			params := [][]float64{{2}, {1}, {2}, {1}}
			step := tt.optimizer.start(params)
			for _, g := range []float64{1, 3} {
				step([][]float64{{g}, {g}, {g}, {g}})
			}
			weight := (2*0.95-tt.step1)*0.95 - tt.step2
			bias := 1 - tt.step1 - tt.step2
			if got, want := slices.Concat(params...), []float64{weight, bias, weight, bias}; !near(got, want) {
				t.Errorf("weights and biases = %v, want %v", got, want)
			}
		})
	}
}

func TestWeightDecayMakesWeightsSmaller(t *testing.T) {
	size := func(decay float64) float64 {
		nn := mustNew(t, Config{Inputs: 2, Layers: []Layer{{8, Tanh}, {1, Sigmoid}}, Seed: 1})
		fit(t, nn, xor, TrainConfig{
			Loss: BinaryCrossEntropy, Optimizer: Adam{LearningRate: 0.05, WeightDecay: decay}, Epochs: 300, Seed: 1,
		})
		sum := 0.0
		for _, l := range nn.layers {
			for _, w := range l.weights {
				sum += w * w
			}
		}
		return sum
	}
	if with, without := size(0.5), size(0); with > without/2 {
		t.Errorf("sum of squared weights is %v with weight decay and %v without, want less than half", with, without)
	}
}

func TestFitBinary(t *testing.T) {
	for seed := uint64(1); seed <= 5; seed++ {
		nn := mustNew(t, Config{Inputs: 2, Layers: []Layer{{8, Tanh}, {1, Sigmoid}}, Seed: seed})
		fit(t, nn, xor, TrainConfig{Loss: BinaryCrossEntropy, Optimizer: Adam{LearningRate: 0.05}, Epochs: 500, Seed: seed})
		for i, input := range xor.Inputs {
			if got := mustPredict(t, nn, input...)[0]; math.Abs(got-xor.Targets[i][0]) > 0.1 {
				t.Errorf("seed %d: Predict(%v) = %v, want %v", seed, input, got, xor.Targets[i][0])
			}
		}
	}
}

func TestFitClasses(t *testing.T) {
	// Three groups of points around different centers.
	rng := rand.New(rand.NewPCG(1, 1))
	centers := [][]float64{{0, 2}, {2, -1}, {-2, -1}}
	var data Dataset
	for i := range 300 {
		c := centers[i%3]
		target := make([]float64, 3)
		target[i%3] = 1
		data.Inputs = append(data.Inputs, []float64{c[0] + 0.4*rng.NormFloat64(), c[1] + 0.4*rng.NormFloat64()})
		data.Targets = append(data.Targets, target)
	}
	nn := mustNew(t, Config{Inputs: 2, Layers: []Layer{{16, ReLU}, {3, Softmax}}, Seed: 1})
	fit(t, nn, data, TrainConfig{Loss: CrossEntropy, Optimizer: Adam{LearningRate: 0.01}, Epochs: 30, Seed: 1})
	if loss := evaluate(t, nn, data, CrossEntropy); loss > 0.05 {
		t.Errorf("loss = %v, want at most 0.05", loss)
	}
}

func TestFitRegression(t *testing.T) {
	// y = 3a - 2b + 5 is found exactly by a single linear node.
	rng := rand.New(rand.NewPCG(1, 1))
	var data Dataset
	for range 200 {
		a, b := rng.NormFloat64(), rng.NormFloat64()
		data.Inputs = append(data.Inputs, []float64{a, b})
		data.Targets = append(data.Targets, []float64{3*a - 2*b + 5})
	}
	for name, optimizer := range map[string]Optimizer{
		"sgd": SGD{LearningRate: 0.05}, "momentum": SGD{LearningRate: 0.01, Momentum: 0.9}, "adam": Adam{LearningRate: 0.05},
	} {
		t.Run(name, func(t *testing.T) {
			nn := mustNew(t, Config{Inputs: 2, Layers: []Layer{{1, Linear}}, Seed: 1})
			fit(t, nn, data, TrainConfig{Loss: MeanSquaredError, Optimizer: optimizer, Epochs: 200, Seed: 1})
			got := append(slices.Clone(nn.layers[0].weights), nn.layers[0].biases...)
			for i, want := range []float64{3, -2, 5} {
				if math.Abs(got[i]-want) > 1e-3 {
					t.Errorf("weights and bias = %v, want 3, -2 and 5", got)
					break
				}
			}
		})
	}
}

func TestFitAveragesOverBatch(t *testing.T) {
	// One weight and bias, both 0, and targets 1, 2 and 6. Batches of two:
	// the first gradient is the average of -2 and -4, so the output becomes
	// 0.3 at rate 0.1 with input 0. The second batch has one sample.
	nn := identity(1, Linear)
	nn.layers[0].weights[0] = 0
	data := Dataset{Inputs: [][]float64{{0}, {0}, {0}}, Targets: [][]float64{{1}, {2}, {6}}}
	var epoch Epoch
	fit(t, nn, data, TrainConfig{
		Loss: MeanSquaredError, Optimizer: SGD{LearningRate: 0.1}, Epochs: 1, BatchSize: 2, NoShuffle: true,
		OnEpoch: func(e Epoch) { epoch = e },
	})
	if got, want := nn.layers[0].biases[0], 0.3+0.1*2*(6-0.3); math.Abs(got-want) > 1e-12 {
		t.Errorf("bias = %v, want %v", got, want)
	}
	if want := (1 + 4 + (6-0.3)*(6-0.3)) / 3; math.Abs(epoch.TrainLoss-want) > 1e-12 {
		t.Errorf("TrainLoss = %v, want %v", epoch.TrainLoss, want)
	}
}

func TestFitReportsEpochs(t *testing.T) {
	nn := mustNew(t, Config{Inputs: 2, Layers: []Layer{{1, Sigmoid}}})
	var numbers []int
	result := fit(t, nn, xor, TrainConfig{
		Loss: BinaryCrossEntropy, Optimizer: Adam{}, Epochs: 3,
		OnEpoch: func(e Epoch) {
			numbers = append(numbers, e.Number)
			time.Sleep(20 * time.Millisecond) // the clock of Windows is too coarse for three epochs
		},
	})
	if !slices.Equal(numbers, []int{1, 2, 3}) || result.Epochs != 3 || result.BestEpoch != 3 || result.StoppedEarly || result.Duration <= 0 {
		t.Errorf("epochs = %v, result = %+v", numbers, result)
	}
}

func TestFitSeed(t *testing.T) {
	train := func(seed uint64, noShuffle bool) []float64 {
		nn := mustNew(t, Config{Inputs: 2, Layers: []Layer{{4, Tanh}, {1, Sigmoid}}, Seed: 1})
		fit(t, nn, xor, TrainConfig{
			Loss: BinaryCrossEntropy, Optimizer: SGD{LearningRate: 0.5},
			Epochs: 10, BatchSize: 1, Seed: seed, NoShuffle: noShuffle,
		})
		return slices.Concat(nn.params()...)
	}
	if !slices.Equal(train(1, false), train(1, false)) {
		t.Error("same seed gave different results")
	}
	if slices.Equal(train(1, false), train(2, false)) {
		t.Error("different seeds gave the same result")
	}
	if slices.Equal(train(0, false), train(0, false)) {
		t.Error("seed 0 gave the same result twice")
	}
	if !slices.Equal(train(1, true), train(2, true)) {
		t.Error("NoShuffle results depend on the seed")
	}
}

func TestFitCancel(t *testing.T) {
	cfg := TrainConfig{Loss: BinaryCrossEntropy, Optimizer: Adam{}, Epochs: 100, BatchSize: 1}
	nn := mustNew(t, Config{Inputs: 2, Layers: []Layer{{1, Sigmoid}}, Seed: 1})
	start := slices.Concat(nn.params()...)

	ctx, cancel := context.WithCancel(context.Background())
	cfg.OnEpoch = func(e Epoch) {
		if e.Number == 2 {
			cancel()
		}
	}
	result, err := nn.Fit(ctx, xor, cfg)
	if !errors.Is(err, context.Canceled) || result.Epochs != 2 {
		t.Errorf("Fit = %+v, %v, want 2 epochs and context.Canceled", result, err)
	}
	learned := slices.Concat(nn.params()...)
	if slices.Equal(learned, start) {
		t.Error("cancelling threw away what was learned")
	}

	if _, err := nn.Fit(ctx, xor, cfg); !errors.Is(err, context.Canceled) {
		t.Errorf("already cancelled: err = %v, want context.Canceled", err)
	}
	if !slices.Equal(slices.Concat(nn.params()...), learned) {
		t.Error("an already cancelled Fit changed the network")
	}
}

// countdown is a context that is done after Err was called n times.
type countdown struct {
	context.Context
	n int
}

func (c *countdown) Err() error {
	if c.n--; c.n < 0 {
		return context.Canceled
	}
	return nil
}

func TestFitCancelWithinEpoch(t *testing.T) {
	nn := identity(1, Linear)
	nn.layers[0].weights[0] = 0
	data := Dataset{Inputs: [][]float64{{0}, {0}, {0}}, Targets: [][]float64{{1}, {1}, {1}}}
	result, err := nn.Fit(&countdown{context.Background(), 1}, data, TrainConfig{
		Loss: MeanSquaredError, Optimizer: SGD{LearningRate: 0.1}, Epochs: 1, BatchSize: 1,
	})
	if !errors.Is(err, context.Canceled) || result.Epochs != 0 {
		t.Errorf("Fit = %+v, %v, want no epochs and context.Canceled", result, err)
	}
	if got := nn.layers[0].biases[0]; math.Abs(got-0.2) > 1e-12 {
		t.Errorf("bias = %v, want 0.2 from exactly one batch", got)
	}
}

// A step can make the weights infinite just before ctx is done. The network must
// stay usable then.
func TestFitCancelAfterDiverging(t *testing.T) {
	data := Dataset{Inputs: [][]float64{{1e10}, {1e10}}, Targets: [][]float64{{1}, {1}}}
	cfg := TrainConfig{Loss: MeanSquaredError, Optimizer: SGD{LearningRate: 1e300}, Epochs: 5, BatchSize: 1}
	for _, validation := range []*Dataset{nil, &data} {
		nn := identity(1, Linear)
		cfg.Validation = validation
		result, err := nn.Fit(&countdown{t.Context(), 1}, data, cfg)
		if !errors.Is(err, ErrDiverged) || result.Epochs != 0 {
			t.Errorf("Fit = %+v, %v, want ErrDiverged", result, err)
		}
		if got := slices.Concat(nn.params()...); !slices.Equal(got, []float64{1, 0}) {
			t.Errorf("weight and bias = %v, want the ones from before Fit", got)
		}
	}

	// After a good epoch, its weights are kept as with any other cancelled Fit.
	// The first epoch has a loss of 0, so it changes nothing.
	nn := identity(1, Linear)
	data = Dataset{Inputs: [][]float64{{0}, {1e10}}, Targets: [][]float64{{0}, {1e10}}}
	cfg.Validation, cfg.NoShuffle = &data, true
	cfg.OnEpoch = func(Epoch) { data.Targets[0][0] = 1e100 }
	result, err := nn.Fit(&countdown{t.Context(), 3}, data, cfg)
	if !errors.Is(err, context.Canceled) || result.BestEpoch != 1 {
		t.Errorf("Fit = %+v, %v, want context.Canceled and best epoch 1", result, err)
	}
	if got := slices.Concat(nn.params()...); !slices.Equal(got, []float64{1, 0}) {
		t.Errorf("weight and bias = %v, want those of the best epoch", got)
	}
}

func TestFitDiverges(t *testing.T) {
	data := Dataset{Inputs: [][]float64{{10}, {-10}}, Targets: [][]float64{{1}, {0}}}
	for name, cfg := range map[string]TrainConfig{
		"loss":         {Optimizer: SGD{LearningRate: 100}, Epochs: 1000},
		"last weights": {Optimizer: SGD{LearningRate: math.MaxFloat64}, Epochs: 1},
	} {
		t.Run(name, func(t *testing.T) {
			nn := mustNew(t, Config{Inputs: 1, Layers: []Layer{{3, Linear}, {1, Linear}}, Seed: 1})
			start := slices.Concat(nn.params()...)
			cfg.Loss = MeanSquaredError
			if _, err := nn.Fit(context.Background(), data, cfg); !errors.Is(err, ErrDiverged) {
				t.Fatalf("err = %v, want ErrDiverged", err)
			}
			if !slices.Equal(slices.Concat(nn.params()...), start) {
				t.Error("the weights from before Fit were not restored")
			}
		})
	}
}

func TestFitRejectsInvalidConfig(t *testing.T) {
	ok := TrainConfig{Loss: BinaryCrossEntropy, Optimizer: Adam{}, Epochs: 1}
	tests := map[string]func(*TrainConfig){
		"no loss":            func(c *TrainConfig) { c.Loss = "" },
		"no optimizer":       func(c *TrainConfig) { c.Optimizer = nil },
		"no epochs":          func(c *TrainConfig) { c.Epochs = 0 },
		"negative batch":     func(c *TrainConfig) { c.BatchSize = -1 },
		"no learning rate":   func(c *TrainConfig) { c.Optimizer = SGD{} },
		"infinite rate":      func(c *TrainConfig) { c.Optimizer = SGD{LearningRate: math.Inf(1)} },
		"momentum of 1":      func(c *TrainConfig) { c.Optimizer = SGD{LearningRate: 1, Momentum: 1} },
		"negative adam rate": func(c *TrainConfig) { c.Optimizer = Adam{LearningRate: -1} },
		"NaN adam rate":      func(c *TrainConfig) { c.Optimizer = Adam{LearningRate: math.NaN()} },
		"beta1 of 1":         func(c *TrainConfig) { c.Optimizer = Adam{Beta1: 1} },
		"negative beta2":     func(c *TrainConfig) { c.Optimizer = Adam{Beta2: -0.5} },
		"negative patience":  func(c *TrainConfig) { c.Patience = -1; c.Validation = &xor },
		"lone patience":      func(c *TrainConfig) { c.Patience = 3 },
		"negative decay":     func(c *TrainConfig) { c.Optimizer = Adam{WeightDecay: -1} },
		"infinite decay":     func(c *TrainConfig) { c.Optimizer = Adam{WeightDecay: math.Inf(1)} },
		"NaN decay":          func(c *TrainConfig) { c.Optimizer = SGD{LearningRate: 1, WeightDecay: math.NaN()} },
		"decay too large":    func(c *TrainConfig) { c.Optimizer = SGD{LearningRate: 0.5, WeightDecay: 2} },
		"adam decay default": func(c *TrainConfig) { c.Optimizer = Adam{WeightDecay: 1000} },
		"negative epsilon":   func(c *TrainConfig) { c.Optimizer = Adam{Epsilon: -1} },
	}
	nn := mustNew(t, Config{Inputs: 2, Layers: []Layer{{1, Sigmoid}}, Seed: 1})
	start := slices.Concat(nn.params()...)
	for name, change := range tests {
		t.Run(name, func(t *testing.T) {
			cfg := ok
			change(&cfg)
			if _, err := nn.Fit(context.Background(), xor, cfg); !errors.Is(err, ErrConfig) {
				t.Errorf("err = %v, want ErrConfig", err)
			}
		})
	}
	if !slices.Equal(slices.Concat(nn.params()...), start) {
		t.Error("a rejected Fit changed the network")
	}
}

func BenchmarkFitSample(b *testing.B) {
	nn := mustNew(b, Config{Inputs: 784, Layers: []Layer{{128, Sigmoid}, {10, Sigmoid}}, Seed: 1})
	data := Dataset{Inputs: make([][]float64, 320), Targets: make([][]float64, 320)}
	for i := range data.Inputs {
		data.Inputs[i], data.Targets[i] = make([]float64, 784), make([]float64, 10)
		data.Targets[i][i%10] = 1
		for j := range data.Inputs[i] {
			data.Inputs[i][j] = rand.Float64()
		}
	}
	b.ResetTimer()
	fit(b, nn, data, TrainConfig{Loss: BinaryCrossEntropy, Optimizer: Adam{}, Epochs: max(1, b.N/320)})
}

func BenchmarkFitSmall(b *testing.B) {
	for _, size := range []struct {
		name            string
		inputs, samples int
		hidden          []Layer
	}{
		{"xor", 2, 4, []Layer{{8, Tanh}}},
		{"table", 30, 32, []Layer{{32, ReLU}, {16, ReLU}}},
		{"wide-table", 100, 32, []Layer{{64, ReLU}, {32, ReLU}}},
	} {
		b.Run(size.name, func(b *testing.B) {
			nn := mustNew(b, Config{Inputs: size.inputs, Layers: append(size.hidden, Layer{1, Sigmoid}), Seed: 1})
			var data Dataset
			for i := range size.samples {
				input := make([]float64, size.inputs)
				for j := range input {
					input[j] = rand.NormFloat64()
				}
				data.Inputs = append(data.Inputs, input)
				data.Targets = append(data.Targets, []float64{float64(i % 2)})
			}
			b.ReportAllocs()
			b.ResetTimer()
			// Each epoch is one batch.
			fit(b, nn, data, TrainConfig{Loss: BinaryCrossEntropy, Optimizer: Adam{}, Epochs: b.N})
		})
	}
}

// A weight of 2 must be the same as having the sample twice, and only the
// ratios of weights may matter.
func TestWeights(t *testing.T) {
	weighted := Dataset{
		Inputs:  [][]float64{{1, 2}, {-1, 0.5}, {0.3, -2}},
		Targets: [][]float64{{1}, {0}, {1}},
		Weights: []float64{1, 2, 0},
	}
	scaled := weighted
	scaled.Weights = []float64{0.05, 0.1, 0}
	repeated := Dataset{
		Inputs:  [][]float64{{1, 2}, {-1, 0.5}, {-1, 0.5}},
		Targets: [][]float64{{1}, {0}, {0}},
	}
	run := func(data Dataset) []float64 {
		nn := mustNew(t, Config{Inputs: 2, Layers: []Layer{{3, Tanh}, {1, Sigmoid}}, Seed: 1})
		var results []float64
		fit(t, nn, data, TrainConfig{
			Loss: BinaryCrossEntropy, Optimizer: SGD{LearningRate: 0.5}, Epochs: 5, NoShuffle: true, Validation: &data,
			OnEpoch: func(e Epoch) { results = append(results, e.TrainLoss, e.ValidationLoss) },
		})
		return append(results, slices.Concat(nn.params()...)...)
	}
	want := run(repeated)
	if got := run(weighted); !near(got, want) {
		t.Errorf("weighted: got %v, want %v", got, want)
	}
	if got := run(scaled); !near(got, want) {
		t.Errorf("scaled: got %v, want %v", got, want)
	}
}

func TestWeightsWithBatches(t *testing.T) {
	// One bias that starts at 0, with targets 1 and 1 and weights 1 and 3, so the
	// average weight is 2. With batches of one sample, the gradients are
	// -2*1/2 = -1, then 2*(0.1-1)*3/2 = -2.7.
	nn := identity(1, Linear)
	data := Dataset{Inputs: [][]float64{{0}, {0}}, Targets: [][]float64{{1}, {1}}, Weights: []float64{1, 3}}
	var loss float64
	fit(t, nn, data, TrainConfig{
		Loss: MeanSquaredError, Optimizer: SGD{LearningRate: 0.1}, Epochs: 1, BatchSize: 1, NoShuffle: true,
		OnEpoch: func(e Epoch) { loss = e.TrainLoss },
	})
	if got, want := []float64{nn.layers[0].biases[0], loss}, []float64{0.37, (1*1 + 3*0.81) / 4}; !near(got, want) {
		t.Errorf("bias and loss = %v, want %v", got, want)
	}
}

func TestInvalidWeights(t *testing.T) {
	nn := identity(1, Linear)
	for name, tt := range map[string]struct {
		weights []float64
		want    error
	}{
		"too few":   {[]float64{1}, ErrShape},
		"negative":  {[]float64{1, -1}, ErrValue},
		"NaN":       {[]float64{1, math.NaN()}, ErrValue},
		"infinite":  {[]float64{1, math.Inf(1)}, ErrValue},
		"all zero":  {[]float64{0, 0}, ErrValue},
		"too large": {[]float64{math.MaxFloat64, math.MaxFloat64}, ErrValue},
	} {
		data := Dataset{Inputs: [][]float64{{1}, {2}}, Targets: [][]float64{{1}, {2}}, Weights: tt.weights}
		if _, err := nn.Evaluate(data, MeanSquaredError); !errors.Is(err, tt.want) {
			t.Errorf("%s: Evaluate: %v, want %v", name, err, tt.want)
		}
		_, err := nn.Fit(t.Context(), data, TrainConfig{Loss: MeanSquaredError, Optimizer: Adam{}, Epochs: 1})
		if !errors.Is(err, tt.want) {
			t.Errorf("%s: Fit: %v, want %v", name, err, tt.want)
		}
	}
}
