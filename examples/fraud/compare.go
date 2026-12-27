package main

import (
	"encoding/binary"
	"fmt"
	"math"
	"math/rand/v2"
	"os"
	"path/filepath"
	"runtime"
	"slices"
	"sync"

	"github.com/lnashier/gonet"
)

// export writes the three parts of the data for compare.py, so that all models
// get the same rows and inputs. The files hold 64-bit numbers: for each
// transaction its inputs, then 1 for fraud or 0.
func export(data splits, folder string) error {
	if err := os.MkdirAll(folder, 0o755); err != nil {
		return err
	}
	for name, transactions := range map[string][]transaction{
		"training": data.training, "validation": data.validation, "test": data.test,
	} {
		var numbers []float64
		d := dataset(transactions)
		for i, input := range d.Inputs {
			numbers = append(append(numbers, input...), d.Targets[i]...)
		}
		if err := writeNumbers(filepath.Join(folder, name+".f64"), numbers); err != nil {
			return err
		}
	}
	return nil
}

func writeNumbers(name string, numbers []float64) error {
	content := make([]byte, 0, 8*len(numbers))
	for _, n := range numbers {
		content = binary.LittleEndian.AppendUint64(content, math.Float64bits(n))
	}
	return os.WriteFile(name, content, 0o644)
}

func readNumbers(name string) ([]float64, error) {
	content, err := os.ReadFile(name)
	if err != nil {
		return nil, err
	}
	if len(content)%8 != 0 {
		return nil, fmt.Errorf("%s: size is not a multiple of 8", name)
	}
	numbers := make([]float64, len(content)/8)
	for i := range numbers {
		numbers[i] = math.Float64frombits(binary.LittleEndian.Uint64(content[8*i:]))
	}
	return numbers, nil
}

// model is a kind of model, with the test scores of each time it was trained.
type model struct {
	name   string
	scores [][]float64
}

// compare measures gonet's networks and the models from compare.py on the test
// data.
func compare(data splits, folder string, seeds int) error {
	inputs, frauds := dataset(data.test).Inputs, labels(data.test)

	models := []model{{name: "gonet"}}
	for seed := 1; seed <= seeds; seed++ {
		nn, err := gonet.LoadFile(modelName(folder, seed))
		if err != nil {
			return err
		}
		scores, err := score(nn, inputs)
		if err != nil {
			return err
		}
		models[0].scores = append(models[0].scores, scores)
	}
	for _, name := range []string{"network", "logistic", "boosting"} {
		files, err := filepath.Glob(filepath.Join(folder, "scores-"+name+"-*.f64"))
		if err != nil {
			return err
		}
		if len(files) == 0 {
			return fmt.Errorf("no scores for %s in %s: run export, then compare.py", name, folder)
		}
		m := model{name: "scikit-learn " + name}
		for _, file := range files {
			scores, err := readNumbers(file)
			if err != nil {
				return err
			}
			if len(scores) != len(frauds) {
				return fmt.Errorf("%s: got %d scores, want %d", file, len(scores), len(frauds))
			}
			m.scores = append(m.scores, scores)
		}
		models = append(models, m)
	}

	fmt.Printf("\n%-24s %4s %18s %16s %18s\n", "", "runs", "average precision", "lowest-highest", fmt.Sprintf("frauds in top %d", topN))
	for _, m := range models {
		var precisions []float64
		found := 0
		for _, scores := range m.scores {
			precisions = append(precisions, averagePrecision(scores, frauds))
			found += caught(scores, frauds, topN)
		}
		fmt.Printf("%-24s %4d %18.3f %16s %18.1f\n", m.name, len(m.scores), mean(precisions),
			fmt.Sprintf("%.3f-%.3f", slices.Min(precisions), slices.Max(precisions)),
			float64(found)/float64(len(m.scores)))
	}

	fmt.Println("\nDifference in average precision, with a 95% interval:")
	for _, m := range models[1:] {
		low, high := differenceInterval(models[0].scores, m.scores, frauds, 2000)
		difference := meanPrecision(models[0].scores, frauds) - meanPrecision(m.scores, frauds)
		fmt.Printf("gonet minus %-24s %+.3f (%+.3f to %+.3f)\n", m.name, difference, low, high)
	}
	return nil
}

func mean(values []float64) float64 {
	sum := 0.0
	for _, v := range values {
		sum += v
	}
	return sum / float64(len(values))
}

func meanPrecision(runs [][]float64, frauds []bool) float64 {
	var precisions []float64
	for _, scores := range runs {
		precisions = append(precisions, averagePrecision(scores, frauds))
	}
	return mean(precisions)
}

// differenceInterval estimates how much the difference in average precision
// between two models depends on luck. It is a bootstrap: it repeats the
// comparison on test data and training runs that are drawn at random, with
// repetition, from the real ones. 95% of the differences are between low and
// high.
func differenceInterval(a, b [][]float64, frauds []bool, repeats int) (low, high float64) {
	orders := func(runs [][]float64) [][]int {
		all := make([][]int, len(runs))
		for i, scores := range runs {
			all[i] = byScore(scores)
		}
		return all
	}
	ordersA, ordersB := orders(a), orders(b)

	differences := make([]float64, repeats)
	var wg sync.WaitGroup
	workers := runtime.GOMAXPROCS(0)
	for worker := range workers {
		wg.Go(func() {
			counts := make([]int, len(frauds))
			for repeat := worker; repeat < repeats; repeat += workers {
				rng := rand.New(rand.NewPCG(1, uint64(repeat)))
				clear(counts)
				for range counts {
					counts[rng.IntN(len(counts))]++
				}
				drawn := func(runs [][]float64, orders [][]int) float64 {
					sum := 0.0
					for range runs {
						i := rng.IntN(len(runs))
						sum += countedAveragePrecision(runs[i], frauds, orders[i], counts)
					}
					return sum / float64(len(runs))
				}
				differences[repeat] = drawn(a, ordersA) - drawn(b, ordersB)
			}
		})
	}
	wg.Wait()
	slices.Sort(differences)
	return differences[repeats*25/1000], differences[repeats*975/1000]
}
