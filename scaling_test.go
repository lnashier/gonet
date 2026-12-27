package gonet

import (
	"errors"
	"math"
	"math/rand/v2"
	"slices"
	"testing"
)

func TestStandardize(t *testing.T) {
	// Column means are 5, 7 and 1e9; the squared distances to them average 4,
	// 0 and 1.
	inputs := [][]float64{{2, 7, 1e9 - 1}, {4, 7, 1e9 + 1}, {4, 7, 1e9 - 1}, {4, 7, 1e9 + 1},
		{5, 7, 1e9 - 1}, {5, 7, 1e9 + 1}, {7, 7, 1e9 - 1}, {9, 7, 1e9 + 1}}
	s, err := Standardize(inputs)
	if err != nil {
		t.Fatal(err)
	}
	if want := []float64{5, 7, 1e9}; !near(s.Offsets, want) {
		t.Errorf("Offsets = %v, want %v", s.Offsets, want)
	}
	if want := []float64{2, 1, 1}; !near(s.Scales, want) {
		t.Errorf("Scales = %v, want %v", s.Scales, want)
	}
	if !slices.Equal(inputs[0], []float64{2, 7, 1e9 - 1}) {
		t.Errorf("Standardize changed its input to %v", inputs[0])
	}
}

func TestStandardizeRejectsInvalidData(t *testing.T) {
	tests := []struct {
		name   string
		inputs [][]float64
		want   error
	}{
		{"nil", nil, ErrShape},
		{"no columns", [][]float64{{}, {}}, ErrShape},
		{"uneven", [][]float64{{1, 2}, {1}}, ErrShape},
		{"NaN", [][]float64{{1}, {math.NaN()}}, ErrValue},
		{"infinite", [][]float64{{1}, {math.Inf(1)}}, ErrValue},
		{"overflow", [][]float64{{math.MaxFloat64}, {-math.MaxFloat64}}, ErrValue},
	}
	for _, tt := range tests {
		if s, err := Standardize(tt.inputs); !errors.Is(err, tt.want) || !s.isZero() {
			t.Errorf("%s: Standardize = %v, %v, want %v", tt.name, s, err, tt.want)
		}
	}
}

// TestScalingEqualsScaledData checks that a network with scaling behaves
// exactly like one without it on data that was scaled beforehand.
func TestScalingEqualsScaledData(t *testing.T) {
	rng := rand.New(rand.NewPCG(1, 1))
	var raw Dataset
	for range 100 {
		age, income := 20+60*rng.Float64(), 1e5*rng.Float64()
		raw.Inputs = append(raw.Inputs, []float64{age, income})
		raw.Targets = append(raw.Targets, []float64{age/80 + income/1e5})
	}
	scaling, err := Standardize(raw.Inputs)
	if err != nil {
		t.Fatal(err)
	}
	scaled := Dataset{Targets: raw.Targets}
	for _, input := range raw.Inputs {
		s := make([]float64, 2)
		scaling.apply(s, input)
		scaled.Inputs = append(scaled.Inputs, s)
	}
	first := slices.Clone(raw.Inputs[0])

	cfg := Config{Inputs: 2, Layers: []Layer{{8, Tanh}, {1, Linear}}, Seed: 1}
	plain := mustNew(t, cfg)
	cfg.Scaling = scaling
	nn := mustNew(t, cfg)

	losses := func(nn *Network, data Dataset) (all []float64) {
		fit(t, nn, data, TrainConfig{
			Loss: MeanSquaredError, Optimizer: Adam{LearningRate: 0.01}, Epochs: 50, Seed: 1, Validation: &data,
			OnEpoch: func(e Epoch) { all = append(all, e.TrainLoss, e.ValidationLoss) },
		})
		return append(all, evaluate(t, nn, data, MeanSquaredError))
	}
	got, want := losses(nn, raw), losses(plain, scaled)
	if !slices.Equal(got, want) {
		t.Errorf("losses = %v, want %v", got, want)
	}
	if last := got[len(got)-1]; last > 0.01 {
		t.Errorf("loss = %v, want at most 0.01", last)
	}
	for i := range raw.Inputs {
		if got, want := mustPredict(t, nn, raw.Inputs[i]...), mustPredict(t, plain, scaled.Inputs[i]...); !slices.Equal(got, want) {
			t.Fatalf("Predict = %v, want %v", got, want)
		}
	}
	if !slices.Equal(raw.Inputs[0], first) {
		t.Error("the data was changed")
	}
	if got, want := mustPredict(t, nn.Clone(), first...), mustPredict(t, nn, first...); !slices.Equal(got, want) {
		t.Errorf("clone predicts %v, want %v", got, want)
	}
}

func TestScalingIsCopied(t *testing.T) {
	scaling := Scaling{Offsets: []float64{1}, Scales: []float64{2}}
	nn := mustNew(t, Config{Inputs: 1, Scaling: scaling, Layers: []Layer{{1, Linear}}, Seed: 1})
	want := mustPredict(t, nn, 5)
	scaling.Offsets[0], scaling.Scales[0] = 100, 0
	if got := mustPredict(t, nn, 5); !slices.Equal(got, want) {
		t.Error("changing the caller's Scaling changed the network")
	}
}

func TestInputTooLargeAfterScaling(t *testing.T) {
	nn := mustNew(t, Config{
		Inputs: 1, Layers: []Layer{{1, Linear}},
		Scaling: Scaling{Offsets: []float64{0}, Scales: []float64{1e-300}},
	})
	if _, err := nn.Predict([]float64{1e100}); !errors.Is(err, ErrValue) {
		t.Errorf("err = %v, want ErrValue", err)
	}
}

// houses returns made-up houses: the area and the number of rooms, and as
// targets the price and the age.
func houses(n int) Dataset {
	rng := rand.New(rand.NewPCG(1, 1))
	var data Dataset
	for range n {
		area, rooms := 50+150*rng.Float64(), 1+7*rng.Float64()
		data.Inputs = append(data.Inputs, []float64{area, rooms})
		data.Targets = append(data.Targets, []float64{200000 + 2500*area + 10000*rooms, 100 - 10*rooms})
	}
	return data
}

func standardize(t *testing.T, data [][]float64) Scaling {
	t.Helper()
	s, err := Standardize(data)
	if err != nil {
		t.Fatal(err)
	}
	return s
}

// TestTargetScalingEqualsScaledData checks that training with TargetScaling is
// exactly like training on targets that were scaled beforehand.
func TestTargetScalingEqualsScaledData(t *testing.T) {
	raw := houses(100)
	scaling := standardize(t, raw.Targets)
	scaled := Dataset{Inputs: raw.Inputs}
	for _, target := range raw.Targets {
		s := make([]float64, 2)
		scaling.apply(s, target)
		scaled.Targets = append(scaled.Targets, s)
	}
	first := slices.Clone(raw.Targets[0])

	cfg := Config{Inputs: 2, Scaling: standardize(t, raw.Inputs), Layers: []Layer{{8, Tanh}, {2, Linear}}, Seed: 1}
	plain := mustNew(t, cfg)
	cfg.TargetScaling = scaling
	nn := mustNew(t, cfg)

	losses := func(nn *Network, data Dataset) (all []float64) {
		fit(t, nn, data, TrainConfig{
			Loss: MeanSquaredError, Optimizer: Adam{LearningRate: 0.01}, Epochs: 10, Seed: 1, Validation: &data,
			OnEpoch: func(e Epoch) { all = append(all, e.TrainLoss, e.ValidationLoss) },
		})
		return append(all, evaluate(t, nn, data, MeanSquaredError))
	}
	if got, want := losses(nn, raw), losses(plain, scaled); !slices.Equal(got, want) {
		t.Errorf("losses = %v, want %v", got, want)
	}
	batch, err := nn.PredictBatch(raw.Inputs)
	if err != nil {
		t.Fatal(err)
	}
	for i, input := range raw.Inputs {
		want := mustPredict(t, plain, input...)
		for j := range want {
			want[j] = want[j]*scaling.Scales[j] + scaling.Offsets[j]
		}
		if got := mustPredict(t, nn.Clone(), input...); !slices.Equal(got, want) || !slices.Equal(batch[i], want) {
			t.Fatalf("Predict = %v, PredictBatch = %v, want %v", got, batch[i], want)
		}
	}
	if !slices.Equal(raw.Targets[0], first) {
		t.Error("the data was changed")
	}
}

func TestTargetScalingLearnsLargeTargets(t *testing.T) {
	data := houses(500)
	// worst returns the largest error of each output, after training.
	worst := func(targetScaling Scaling) []float64 {
		nn := mustNew(t, Config{
			Inputs: 2, Scaling: standardize(t, data.Inputs), TargetScaling: targetScaling,
			Layers: []Layer{{16, Tanh}, {2, Linear}}, Seed: 1,
		})
		fit(t, nn, data, TrainConfig{
			Loss: MeanSquaredError, Optimizer: Adam{LearningRate: 0.01}, Epochs: 100, Seed: 1,
		})
		errs := make([]float64, 2)
		for i, input := range data.Inputs {
			for j, y := range mustPredict(t, nn, input...) {
				errs[j] = max(errs[j], math.Abs(y-data.Targets[i][j]))
			}
		}
		return errs
	}
	// Prices range over about 445,000 and ages over 70.
	if errs := worst(standardize(t, data.Targets)); errs[0] > 10000 || errs[1] > 2 {
		t.Errorf("with scaling, the largest errors are %v, want at most 10000 and 2", errs)
	}
	if errs := worst(Scaling{}); errs[0] < 100000 {
		t.Errorf("without scaling, the largest errors are %v; the test proves little", errs)
	}
}

func TestLossOfAveragePrediction(t *testing.T) {
	data := houses(50)
	nn := mustNew(t, Config{Inputs: 2, TargetScaling: standardize(t, data.Targets), Layers: []Layer{{2, Linear}}})
	clear(nn.layers[0].weights)
	if got := evaluate(t, nn, data, MeanSquaredError); math.Abs(got-1) > 1e-12 {
		t.Errorf("loss of always predicting the average = %v, want 1", got)
	}
}

func TestTargetScalingOverflow(t *testing.T) {
	cfg := Config{Inputs: 1, Layers: []Layer{{1, Linear}}, Seed: 1}
	cfg.TargetScaling = Scaling{Offsets: []float64{0}, Scales: []float64{1e300}}
	nn := mustNew(t, cfg)
	if _, err := nn.Predict([]float64{1e100}); !errors.Is(err, ErrValue) {
		t.Errorf("Predict: err = %v, want ErrValue", err)
	}
	if _, err := nn.PredictBatch([][]float64{{0}, {1e100}}); !errors.Is(err, ErrValue) {
		t.Errorf("PredictBatch: err = %v, want ErrValue", err)
	}

	cfg.TargetScaling = Scaling{Offsets: []float64{0}, Scales: []float64{1e-300}}
	data := Dataset{Inputs: [][]float64{{0}}, Targets: [][]float64{{1e100}}}
	if _, err := mustNew(t, cfg).Evaluate(data, MeanSquaredError); !errors.Is(err, ErrValue) {
		t.Errorf("Evaluate: err = %v, want ErrValue", err)
	}
}
