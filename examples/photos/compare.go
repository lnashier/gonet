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
// the largest one of the result.
const maxDifference = 1e-4

// runCompare runs a model with the images that compare.py saved, compares the
// results, and measures the time.
func runCompare(ctx context.Context, args []string) error {
	if len(args) != 1 {
		return errors.New("which model? For example: go run . compare bin/mobilenetv4")
	}
	folder := args[0]
	data, err := os.ReadFile(filepath.Join(folder, "cases.json"))
	if err != nil {
		return fmt.Errorf("%w\nRun compare.py first", err)
	}
	var shapes [][]int
	if err := json.Unmarshal(data, &shapes); err != nil {
		return err
	}
	model, err := onnx.LoadFile(filepath.Join(folder, "model.onnx"))
	if err != nil {
		return err
	}

	worst := 0.0
	for i, shape := range shapes {
		pixels, err := readFloats(filepath.Join(folder, fmt.Sprintf("input-%d.f32", i)))
		if err != nil {
			return err
		}
		input := map[string]onnx.Tensor{model.Inputs()[0].Name: onnx.Floats(pixels, shape...)}
		outputs, err := model.Run(ctx, input)
		if err != nil {
			return err
		}
		for _, out := range model.Outputs() {
			want, err := readFloats(filepath.Join(folder, fmt.Sprintf("expected-%d-%s.f32", i, out.Name)))
			if err != nil {
				return err
			}
			d, err := difference(outputs[out.Name].Floats(), want)
			if err != nil {
				return fmt.Errorf("images of shape %v, %s: %w", shape, out.Name, err)
			}
			worst = max(worst, d)
		}

		if i == 0 {
			median, err := timeOf(func() error { _, err := model.Run(ctx, input); return err })
			if err != nil {
				return err
			}
			fmt.Printf("%d cores: %7.1f ms\n", runtime.GOMAXPROCS(0), median.Seconds()*1000)
		}
	}
	fmt.Printf("Largest difference from onnxruntime: %.1e of the largest value\n", worst)
	if worst > maxDifference {
		return fmt.Errorf("the results differ by more than %v", maxDifference)
	}
	return nil
}

func readFloats(name string) ([]float32, error) {
	data, err := os.ReadFile(name)
	if err != nil {
		return nil, err
	}
	values := make([]float32, len(data)/4)
	for i := range values {
		values[i] = math.Float32frombits(binary.LittleEndian.Uint32(data[4*i:]))
	}
	return values, nil
}

// difference returns the largest difference, relative to the largest value.
func difference(got, want []float32) (float64, error) {
	if len(want) != len(got) {
		return 0, fmt.Errorf("%d values, want %d", len(got), len(want))
	}
	off, largest := 0.0, 0.0
	for i, v := range got {
		w := float64(want[i])
		off = max(off, math.Abs(float64(v)-w)) // stays NaN once a value is
		largest = max(largest, math.Abs(w))
	}
	if !(largest > 0) || math.IsNaN(off) {
		return 0, errors.New("the results are not numbers, or all 0")
	}
	return off / largest, nil
}

// timeOf returns the median time of f, over at least 2 seconds.
func timeOf(f func() error) (time.Duration, error) {
	var times []time.Duration
	for end := time.Now().Add(2 * time.Second); time.Now().Before(end) || len(times) < 5; {
		start := time.Now()
		if err := f(); err != nil {
			return 0, err
		}
		times = append(times, time.Since(start))
	}
	slices.Sort(times)
	return times[len(times)/2], nil
}
