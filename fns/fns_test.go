package fns

import (
	"math"
	"testing"
)

func TestDerivatives(t *testing.T) {
	tests := []struct {
		name   string
		af, fd func(float64) float64
	}{
		{"sigmoid", Sigmoid, SigmoidDerivative},
		{"relu", ReLU, ReLUDerivative},
		{"tanh", Tanh, TanhDerivative},
	}
	for _, tt := range tests {
		for _, x := range []float64{-3, -0.5, 0.1, 1, 5} {
			const h = 1e-6
			want := (tt.af(x+h) - tt.af(x-h)) / (2 * h)
			// Derivatives take the activation's output.
			if got := tt.fd(tt.af(x)); math.Abs(got-want) > 1e-6 {
				t.Errorf("%s derivative at %v = %v, want %v", tt.name, x, got, want)
			}
		}
	}
}

func TestLogLoss(t *testing.T) {
	losses := map[string]func(p, t [][]float64) float64{"LogLoss": LogLoss, "BinaryLogLoss": BinaryLogLoss}
	for name, loss := range losses {
		for _, v := range []float64{0, 1} {
			if got := loss([][]float64{{v}}, [][]float64{{v}}); !(math.Abs(got) < 1e-9) {
				t.Errorf("%s of perfect prediction %v = %v, want 0", name, v, got)
			}
			if got := loss([][]float64{{1 - v}}, [][]float64{{v}}); math.IsInf(got, 0) || !(got > 10) {
				t.Errorf("%s of worst prediction for %v = %v, want large and finite", name, v, got)
			}
		}
		if got := loss([][]float64{{0.5}}, [][]float64{{1}}); math.Abs(got-math.Ln2) > 1e-9 {
			t.Errorf("%s of 0.5 = %v, want ln 2", name, got)
		}
	}
}
