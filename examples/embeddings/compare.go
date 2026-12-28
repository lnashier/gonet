package main

import (
	"context"
	"encoding/binary"
	"encoding/json"
	"errors"
	"fmt"
	"math"
	"os"
	"path/filepath"
	"runtime"
	"slices"
	"time"

	"github.com/lnashier/gonet/onnx"
)

// maxDifference is how far a value may be from that of onnxruntime, relative to
// the largest one of the result. Rounding alone causes differences: onnxruntime
// differs as much from itself when its optimizations are off.
const maxDifference = 1e-4

// runCompare runs a model with the inputs that compare.py saved, compares the
// results, and measures the time.
func runCompare(ctx context.Context, args []string) error {
	if len(args) != 1 {
		return errors.New("which model? For example: go run . compare bin/minilm")
	}
	folder := args[0]
	data, err := os.ReadFile(filepath.Join(folder, "cases.json"))
	if err != nil {
		return fmt.Errorf("%w\nRun compare.py first", err)
	}
	var cases []struct {
		Shape  []int
		Inputs map[string][]int64
	}
	if err := json.Unmarshal(data, &cases); err != nil {
		return err
	}
	model, err := onnx.LoadFile(filepath.Join(folder, "model.onnx"))
	if err != nil {
		return err
	}

	worst := 0.0
	for i, c := range cases {
		inputs := map[string]onnx.Tensor{}
		for name, values := range c.Inputs {
			inputs[name] = onnx.Ints(values, c.Shape...)
		}
		outputs, err := model.Run(ctx, inputs)
		if err != nil {
			return err
		}
		for _, out := range model.Outputs() {
			want, err := os.ReadFile(filepath.Join(folder, fmt.Sprintf("expected-%d-%s.f32", i, out.Name)))
			if err != nil {
				return err
			}
			d, err := difference(outputs[out.Name].Floats(), want)
			if err != nil {
				return fmt.Errorf("%d texts of %d word parts, %s: %w", c.Shape[0], c.Shape[1], out.Name, err)
			}
			worst = max(worst, d)
		}

		if c.Shape[0] == 1 {
			median, err := timeOf(func() error { _, err := model.Run(ctx, inputs); return err })
			if err != nil {
				return err
			}
			fmt.Printf("%4d word parts, %d cores: %7.1f ms\n", c.Shape[1], runtime.GOMAXPROCS(0), median.Seconds()*1000)
		}
	}
	fmt.Printf("Largest difference from onnxruntime: %.1e of the largest value\n", worst)
	if worst > maxDifference {
		return fmt.Errorf("the results differ by more than %v", maxDifference)
	}
	return nil
}

// difference returns the largest difference, relative to the largest value.
func difference(got []float32, want []byte) (float64, error) {
	if len(want) != 4*len(got) {
		return 0, fmt.Errorf("%d values, want %d", len(got), len(want)/4)
	}
	off, largest := 0.0, 0.0
	for i, v := range got {
		w := float64(math.Float32frombits(binary.LittleEndian.Uint32(want[4*i:])))
		off = max(off, math.Abs(float64(v)-w)) // stays NaN once a value is
		largest = max(largest, math.Abs(w))
	}
	if !(largest > 0) || math.IsNaN(off) {
		return 0, errors.New("the results are not numbers, or all 0")
	}
	return off / largest, nil
}

// timeOf returns the median time of f, over at least 1.5 seconds.
func timeOf(f func() error) (time.Duration, error) {
	var times []time.Duration
	for end := time.Now().Add(1500 * time.Millisecond); time.Now().Before(end) || len(times) < 5; {
		start := time.Now()
		if err := f(); err != nil {
			return 0, err
		}
		times = append(times, time.Since(start))
	}
	slices.Sort(times)
	return times[len(times)/2], nil
}
