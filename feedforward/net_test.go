package feedforward

import (
	"bytes"
	"encoding/gob"
	"math"
	"strings"
	"testing"

	"github.com/lnashier/gonet/fns"
)

func newNetwork(af, fd func(float64) float64, lr float64, shapes ...int) *Network {
	return New(Shapes(shapes), Activation(af), ActivationDerivative(fd), LearningRate(lr))
}

func newSigmoid(lr float64, shapes ...int) *Network {
	return newNetwork(fns.Sigmoid, fns.SigmoidDerivative, lr, shapes...)
}

func wantPanic(t *testing.T, contains string, f func()) {
	t.Helper()
	defer func() {
		t.Helper()
		msg, _ := recover().(string)
		if !strings.Contains(msg, contains) {
			t.Errorf("panic = %q, want it to contain %q", msg, contains)
		}
	}()
	f()
}

// TestGradients compares the step taken by backward with the numerical
// gradient of the squared error, for every weight and bias.
func TestGradients(t *testing.T) {
	tests := []struct {
		name   string
		af, fd func(float64) float64
	}{
		{"sigmoid", fns.Sigmoid, fns.SigmoidDerivative},
		{"tanh", fns.Tanh, fns.TanhDerivative},
		{"relu", fns.ReLU, fns.ReLUDerivative},
	}
	input, target := []float64{0.3, 0.7, 0.5}, []float64{1, 0}

	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			const lr, h = 1e-3, 1e-6
			nn := newNetwork(tt.af, tt.fd, lr, 3, 4, 4, 2)
			// Fixed positive parameters keep every ReLU node active.
			v := 0.1
			for _, layer := range nn.layers {
				for _, node := range layer.Nodes {
					for j := range node.Weights {
						node.Weights[j] = v
						v += 0.01
					}
					node.Bias = v
				}
			}

			loss := func() float64 {
				sum := 0.0
				for i, p := range nn.Predict(input) {
					sum += (p - target[i]) * (p - target[i]) / 2
				}
				return sum
			}

			var params []*float64
			for _, layer := range nn.layers {
				for _, node := range layer.Nodes {
					for j := range node.Weights {
						params = append(params, &node.Weights[j])
					}
					params = append(params, &node.Bias)
				}
			}

			before := make([]float64, len(params))
			numeric := make([]float64, len(params))
			for i, p := range params {
				before[i] = *p
				*p = before[i] + h
				up := loss()
				*p = before[i] - h
				down := loss()
				*p = before[i]
				numeric[i] = (up - down) / (2 * h)
			}

			nn.backward(input, target)

			for i, p := range params {
				got := (before[i] - *p) / lr
				if math.Abs(got-numeric[i]) > 1e-6*max(1, math.Abs(numeric[i])) {
					t.Errorf("param %d: gradient = %g, want %g", i, got, numeric[i])
				}
			}
		})
	}
}

func TestTrainLearnsBias(t *testing.T) {
	// With a zero input only the bias can move the output.
	nn := newSigmoid(0.5, 1, 1)
	nn.Train(20000, [][]float64{{0}}, [][]float64{{0.9}}, nil)
	if got := nn.Predict([]float64{0})[0]; math.Abs(got-0.9) > 1e-3 {
		t.Errorf("Predict = %f, want 0.9", got)
	}
}

func TestTrainStopsWhenCallbackReturnsFalse(t *testing.T) {
	nn := newSigmoid(0.1, 1, 1)
	calls := 0
	nn.Train(10, [][]float64{{0}}, [][]float64{{1}}, func(int) bool {
		calls++
		return calls < 3
	})
	if calls != 3 {
		t.Errorf("callback called %d times, want 3", calls)
	}
}

func TestInvalidUse(t *testing.T) {
	ok := [][]float64{{1, 1}}
	nn := newSigmoid(0.1, 2, 1)

	wantPanic(t, "Shapes needs", func() { New(Activation(fns.Sigmoid)) })
	wantPanic(t, "must be positive", func() { New(Shapes([]int{2, 0}), Activation(fns.Sigmoid)) })
	wantPanic(t, "Activation is required", func() { New(Shapes([]int{2, 1})) })
	wantPanic(t, "input has 1 values", func() { nn.Predict([]float64{1}) })
	wantPanic(t, "input has 3 values", func() { nn.Predict([]float64{1, 2, 3}) })
	wantPanic(t, "1 inputs but 0 targets", func() { nn.Train(1, ok, nil, nil) })
	wantPanic(t, "input 0 has 1 values", func() { nn.Train(1, [][]float64{{1}}, [][]float64{{1}}, nil) })
	wantPanic(t, "target 0 has 2 values", func() { nn.Train(1, ok, ok, nil) })
	wantPanic(t, "ActivationDerivative is required", func() {
		New(Shapes([]int{2, 1}), Activation(fns.Sigmoid)).Train(1, ok, [][]float64{{1}}, nil)
	})
}

func TestSaveLoad(t *testing.T) {
	nn := newSigmoid(0.1, 3, 4, 2)
	var buf bytes.Buffer
	if err := nn.Save(&buf); err != nil {
		t.Fatal(err)
	}
	loaded, err := Load(&buf, Activation(fns.Sigmoid))
	if err != nil {
		t.Fatal(err)
	}
	if loaded.String() != nn.String() {
		t.Errorf("String = %q, want %q", loaded.String(), nn.String())
	}
	input := []float64{0.1, 0.2, 0.3}
	got, want := loaded.Predict(input), nn.Predict(input)
	for i := range want {
		if got[i] != want[i] {
			t.Errorf("Predict = %v, want %v", got, want)
			break
		}
	}
}

func TestLoadErrors(t *testing.T) {
	node := func(n int) *Node { return &Node{Weights: make([]float64, n), Bias: 1} }
	tests := map[string][]*Layer{
		"no layers":        {},
		"no nodes":         {{}},
		"no weights":       {{Nodes: []*Node{node(0)}}},
		"uneven weights":   {{Nodes: []*Node{node(2), node(3)}}},
		"layers don't fit": {{Nodes: []*Node{node(2)}}, {Nodes: []*Node{node(2)}}},
	}
	for name, layers := range tests {
		t.Run(name, func(t *testing.T) {
			var buf bytes.Buffer
			if err := gob.NewEncoder(&buf).Encode(layers); err != nil {
				t.Fatal(err)
			}
			if _, err := Load(&buf, Activation(fns.Sigmoid)); err == nil {
				t.Error("Load succeeded, want an error")
			}
		})
	}

	if _, err := Load(strings.NewReader("not a model"), Activation(fns.Sigmoid)); err == nil {
		t.Error("Load of garbage succeeded, want an error")
	}

	var buf bytes.Buffer
	if err := newSigmoid(0.1, 2, 1).Save(&buf); err != nil {
		t.Fatal(err)
	}
	if _, err := Load(&buf); err == nil {
		t.Error("Load without an activation succeeded, want an error")
	}
}
