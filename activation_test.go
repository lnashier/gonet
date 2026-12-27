package gonet

import (
	"math"
	"testing"
)

func TestActivations(t *testing.T) {
	e := math.E
	tests := []struct {
		activation Activation
		in, want   []float64
	}{
		{Linear, []float64{-2, 0, 3}, []float64{-2, 0, 3}},
		{ReLU, []float64{-2, 0, 3}, []float64{0, 0, 3}},
		{Sigmoid, []float64{-1000, 0, math.Log(3), 1000}, []float64{0, 0.5, 0.75, 1}},
		{Tanh, []float64{-1000, 0, 1, 1000}, []float64{-1, 0, (e*e - 1) / (e*e + 1), 1}},
		{LeakyReLU, []float64{-1000, -2, 0, 3}, []float64{-10, -0.02, 0, 3}},
		{ELU, []float64{-1000, -1, 0, 3}, []float64{-1, 1/e - 1, 0, 3}},
		{GELU, []float64{-1000, -1, 0, 1, 1000}, []float64{0, -0.15865525393145707, 0, 0.8413447460685429, 1000}},
		{SiLU, []float64{-1000, -math.Log(3), 0, math.Log(3), 1000}, []float64{0, -math.Log(3) / 4, 0, math.Log(3) * 0.75, 1000}},
		{Softmax, []float64{math.Log(1), math.Log(2), math.Log(5)}, []float64{0.125, 0.25, 0.625}},
		{Softmax, []float64{1000, 1000}, []float64{0.5, 0.5}},
		{Softmax, []float64{-1000, -1000}, []float64{0.5, 0.5}},
		{Softmax, []float64{-1000, 1000}, []float64{0, 1}},
	}
	for _, tt := range tests {
		got := append([]float64(nil), tt.in...)
		tt.activation.apply(got)
		if !near(got, tt.want) {
			t.Errorf("%s of %v = %v, want %v", tt.activation, tt.in, got, tt.want)
		}
	}
}
