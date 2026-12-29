package gonet

import (
	"errors"
	"math"
	"math/rand/v2"
	"reflect"
	"testing"
)

func TestConfusion(t *testing.T) {
	c, err := NewConfusion([]int{0, 0, 0, 1, 1, 2}, []int{0, 0, 1, 1, 0, 1}, 4)
	if err != nil {
		t.Fatal(err)
	}
	if want := (Confusion{{2, 1, 0, 0}, {1, 1, 0, 0}, {0, 1, 0, 0}, {0, 0, 0, 0}}); !reflect.DeepEqual(c, want) {
		t.Fatalf("got %v, want %v", c, want)
	}
	got := []float64{
		c.Accuracy(),
		c.Precision(0), c.Recall(0), c.F1(0),
		c.Precision(1), c.Recall(1), c.F1(1),
		c.Precision(2), c.Recall(2), c.F1(2), // never predicted
		c.Precision(3), c.Recall(3), c.F1(3), // does not occur
		Confusion{{0, 0}, {0, 0}}.Accuracy(),
	}
	want := []float64{0.5, 2.0 / 3, 2.0 / 3, 2.0 / 3, 1.0 / 3, 0.5, 0.4, 0, 0, 0, 0, 0, 0, 0}
	if !near(got, want) {
		t.Errorf("got %v, want %v", got, want)
	}
}

func TestBinaryConfusion(t *testing.T) {
	c, err := NewBinaryConfusion([]bool{true, true, true, false, false}, []float64{0.9, 0.5, 0.4, 0.6, 0.1}, 0.5)
	if err != nil {
		t.Fatal(err)
	}
	if want := (Confusion{{1, 1}, {1, 2}}); !reflect.DeepEqual(c, want) {
		t.Errorf("got %v, want %v", c, want)
	}
}

func TestRankingMetrics(t *testing.T) {
	for _, tt := range []struct {
		name            string
		scores          []float64
		actual          []bool
		precision, area float64
	}{
		{"perfect", []float64{0.1, 0.9, 0.8, 0.2}, []bool{false, true, true, false}, 1, 1},
		{"worst", []float64{0.9, 0.8, 0.1}, []bool{false, false, true}, 1.0 / 3, 0},
		// The true ones are first and third: (1/1 + 2/3) / 2.
		{"mixed", []float64{0.1, 0.4, 0.35, 0.8}, []bool{false, false, true, true}, (1 + 2.0/3) / 2, 0.75},
		{"all equal", []float64{0.5, 0.5, 0.5, 0.5}, []bool{true, false, false, false}, 0.25, 0.5},
		{"some equal", []float64{0.9, 0.5, 0.5}, []bool{true, false, true}, (1 + 2.0/3) / 2, 0.75},
	} {
		precision, err := AveragePrecision(tt.actual, tt.scores)
		if err != nil {
			t.Fatal(err)
		}
		area, err := ROCAUC(tt.actual, tt.scores)
		if err != nil {
			t.Fatal(err)
		}
		if !near([]float64{precision, area}, []float64{tt.precision, tt.area}) {
			t.Errorf("%s: got %v and %v, want %v and %v", tt.name, precision, area, tt.precision, tt.area)
		}
	}
}

// ROCAUC must equal its definition: the share of pairs in the right order.
func TestROCAUCCountsPairs(t *testing.T) {
	rng := rand.New(rand.NewPCG(1, 1))
	actual, scores := make([]bool, 200), make([]float64, 200)
	for i := range actual {
		actual[i], scores[i] = rng.IntN(4) == 0, float64(rng.IntN(20)) // many equal scores
	}
	right, pairs := 0.0, 0.0
	for i := range actual {
		for j := range actual {
			if actual[i] && !actual[j] {
				pairs++
				if scores[i] > scores[j] {
					right++
				} else if scores[i] == scores[j] {
					right += 0.5
				}
			}
		}
	}
	got, err := ROCAUC(actual, scores)
	if err != nil || !near([]float64{got}, []float64{right / pairs}) {
		t.Errorf("got %v, %v, want %v", got, err, right/pairs)
	}
}

func TestNumberMetrics(t *testing.T) {
	// By hand: the misses are 0.5, 0.5, 0 and 1. The mean is 2.875, and the squared
	// distances to it add up to 29.1875.
	actual, predicted := []float64{3, -0.5, 2, 7}, []float64{2.5, 0, 2, 8}
	if got, err := MAE(actual, predicted); err != nil || got != 0.5 {
		t.Errorf("MAE = %v, %v, want 0.5", got, err)
	}
	for _, tt := range []struct {
		name      string
		predicted []float64
		want      float64
	}{
		{"near", predicted, 1 - 1.5/29.1875},
		{"perfect", actual, 1},
		{"average", []float64{2.875, 2.875, 2.875, 2.875}, 0},
		{"worse", []float64{-3, 0.5, -2, -7}, 1 - (36+1+16+196)/29.1875},
	} {
		if got, err := R2(actual, tt.predicted); err != nil || math.Abs(got-tt.want) > 1e-12 {
			t.Errorf("%s: R2 = %v, %v, want %v", tt.name, got, err, tt.want)
		}
	}
	// Numbers that differ little compared to their size.
	if got, err := R2([]float64{1e9, 1e9 + 1, 1e9 + 2}, []float64{1e9, 1e9 + 1, 1e9 + 1}); err != nil || math.Abs(got-0.5) > 1e-9 {
		t.Errorf("large numbers: R2 = %v, %v, want 0.5", got, err)
	}
	one, two := []float64{1}, []float64{1, 2}
	for name, tt := range map[string]struct {
		actual, predicted []float64
		mae, r2           error
	}{
		"no numbers": {nil, nil, ErrShape, ErrShape},
		"lengths":    {two, one, ErrShape, ErrShape},
		"NaN":        {two, []float64{1, math.NaN()}, ErrValue, ErrValue},
		"infinite":   {[]float64{1, math.Inf(1)}, two, ErrValue, ErrValue},
		"one number": {one, one, nil, ErrValue},
		"all equal":  {[]float64{0.1, 0.1, 0.1}, []float64{0.1, 0.2, 0.3}, nil, ErrValue},
		"too large":  {[]float64{1e308, 0}, []float64{-1e308, 0}, ErrValue, ErrValue},
		"too close":  {[]float64{0, 1e-300}, two, nil, ErrValue},
	} {
		if _, err := MAE(tt.actual, tt.predicted); !errors.Is(err, tt.mae) {
			t.Errorf("%s: MAE: %v, want %v", name, err, tt.mae)
		}
		if _, err := R2(tt.actual, tt.predicted); !errors.Is(err, tt.r2) {
			t.Errorf("%s: R2: %v, want %v", name, err, tt.r2)
		}
	}
}

func TestMetricsRejectInvalidData(t *testing.T) {
	confusion := func(actual, predicted []int, classes int) error {
		c, err := NewConfusion(actual, predicted, classes)
		if c != nil && err != nil {
			t.Error("got a result with an error")
		}
		return err
	}
	binary := func(actual []bool, scores []float64, threshold float64) error {
		_, err := NewBinaryConfusion(actual, scores, threshold)
		return err
	}
	precision := func(actual []bool, scores ...float64) error {
		_, err := AveragePrecision(actual, scores)
		return err
	}
	area := func(actual []bool, scores ...float64) error {
		_, err := ROCAUC(actual, scores)
		return err
	}
	yes, no := []bool{true}, []bool{false}
	for name, tt := range map[string]struct{ err, want error }{
		"no classes":             {confusion(nil, nil, 0), ErrConfig},
		"confusion lengths":      {confusion([]int{0}, nil, 2), ErrShape},
		"actual too large":       {confusion([]int{2}, []int{0}, 2), ErrValue},
		"predicted negative":     {confusion([]int{0}, []int{-1}, 2), ErrValue},
		"binary lengths":         {binary(yes, nil, 0.5), ErrShape},
		"NaN threshold":          {binary(yes, []float64{1}, math.NaN()), ErrConfig},
		"NaN score":              {precision(yes, math.NaN()), ErrValue},
		"precision without true": {precision(no, 1), ErrValue},
		"precision without data": {precision(nil), ErrValue},
		"area lengths":           {area(yes), ErrShape},
		"area without true":      {area(no, 1), ErrValue},
		"area without false":     {area(yes, 1), ErrValue},
	} {
		if !errors.Is(tt.err, tt.want) {
			t.Errorf("%s: got %v, want %v", name, tt.err, tt.want)
		}
	}
}
