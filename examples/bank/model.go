package main

import (
	"cmp"
	"context"
	"fmt"
	"path/filepath"
	"slices"
	"time"

	"github.com/lnashier/gonet"
)

// options are the flags of the program.
type options struct {
	seeds            int
	duration, random bool
}

// modelName returns the file of the network with the given seed. 0 stands for
// the one that did best on the validation data.
func (o options) modelName(folder string, seed int) string {
	name := "bank"
	if o.duration {
		name += "-duration"
	}
	if o.random {
		name += "-random"
	}
	if seed == 0 {
		return filepath.Join(folder, name+"-best.json")
	}
	return filepath.Join(folder, fmt.Sprintf("%s-%02d.json", name, seed))
}

func newNetwork(encoder *gonet.Encoder, seed uint64) (*gonet.Network, error) {
	return gonet.New(gonet.Config{
		Encoder: encoder,
		Layers: []gonet.Layer{
			{Size: 32, Activation: gonet.ReLU},
			{Size: 1, Activation: gonet.Sigmoid},
		},
		Seed: seed,
	})
}

// train trains one network per seed, and saves them and the best one in folder.
// It does not look at the test data.
func train(ctx context.Context, data parts, folder string, o options) error {
	// The encoder must only see training data, like the network.
	encoder, err := gonet.NewEncoder(columnsWith(o.duration), records(data.training))
	if err != nil {
		return err
	}
	training, err := encode(encoder, data.training)
	if err != nil {
		return err
	}
	validation, err := encode(encoder, data.validation)
	if err != nil {
		return err
	}
	fmt.Printf("%d customers for training, with %d columns that become %d inputs\n",
		len(data.training), len(columnsWith(o.duration)), encoder.Size())

	var all []result
	var best *gonet.Network
	bestPrecision := 0.0
	for seed := 1; seed <= o.seeds; seed++ {
		nn, err := newNetwork(encoder, uint64(seed))
		if err != nil {
			return err
		}
		trained, err := nn.Fit(ctx, training, gonet.TrainConfig{
			Loss:       gonet.BinaryCrossEntropy,
			Optimizer:  gonet.Adam{LearningRate: 0.001},
			Epochs:     100,
			BatchSize:  256,
			Seed:       uint64(seed),
			Validation: &validation,
			Patience:   10,
		})
		if err != nil {
			return err
		}
		r, err := measure(nn, data.validation)
		if err != nil {
			return err
		}
		all = append(all, r)
		fmt.Printf("Seed %d: best of %d epochs is %d, %v; validation: %v\n",
			seed, trained.Epochs, trained.BestEpoch, trained.Duration.Round(time.Millisecond), r)
		if err := nn.SaveFile(o.modelName(folder, seed)); err != nil {
			return err
		}
		if best == nil || r.averagePrecision > bestPrecision {
			best, bestPrecision = nn, r.averagePrecision
		}
	}
	printMean(all)
	return best.SaveFile(o.modelName(folder, 0))
}

// test measures the saved networks on the test data.
func test(data parts, folder string, o options) error {
	fmt.Printf("%d customers, of whom %.0f in 100 bought\n", len(data.test), 100*buyers(data.test)/float64(len(data.test)))
	var all []result
	for seed := 1; seed <= o.seeds; seed++ {
		nn, err := gonet.LoadFile(o.modelName(folder, seed))
		if err != nil {
			return err
		}
		r, err := measure(nn, data.test)
		if err != nil {
			return err
		}
		all = append(all, r)
		fmt.Printf("Seed %d: %v\n", seed, r)
	}
	printMean(all)
	return nil
}

// result says how well a network finds the customers who buy.
type result struct {
	inHundred        float64 // how many of 100 buy, among the tenth with the highest scores
	averagePrecision float64
	area             float64
}

func (r result) String() string {
	return fmt.Sprintf("%.1f in 100 buy, average precision %.3f, ROC AUC %.3f", r.inHundred, r.averagePrecision, r.area)
}

func measure(nn *gonet.Network, customers []customer) (result, error) {
	outputs, err := nn.PredictRecords(records(customers))
	if err != nil {
		return result{}, err
	}
	scores, bought := make([]float64, len(outputs)), make([]bool, len(outputs))
	for i, output := range outputs {
		scores[i], bought[i] = output[0], customers[i].bought
	}
	r := result{inHundred: 100 * shareInTop(scores, bought, len(scores)/10)}
	if r.averagePrecision, err = gonet.AveragePrecision(bought, scores); err != nil {
		return result{}, err
	}
	r.area, err = gonet.ROCAUC(bought, scores)
	return r, err
}

// shareInTop returns the share of buyers among the n customers with the highest
// scores.
func shareInTop(scores []float64, bought []bool, n int) float64 {
	order := make([]int, len(scores))
	for i := range order {
		order[i] = i
	}
	slices.SortStableFunc(order, func(a, b int) int { return cmp.Compare(scores[b], scores[a]) })
	found := 0
	for _, i := range order[:n] {
		if bought[i] {
			found++
		}
	}
	return float64(found) / float64(n)
}

func printMean(all []result) {
	var mean result
	low, high := all[0].averagePrecision, all[0].averagePrecision
	for _, r := range all {
		mean.inHundred += r.inHundred / float64(len(all))
		mean.averagePrecision += r.averagePrecision / float64(len(all))
		mean.area += r.area / float64(len(all))
		low, high = min(low, r.averagePrecision), max(high, r.averagePrecision)
	}
	fmt.Printf("Mean: %v; average precision from %.3f to %.3f\n", mean, low, high)
}

func records(customers []customer) []gonet.Record {
	all := make([]gonet.Record, len(customers))
	for i, c := range customers {
		all[i] = c.record
	}
	return all
}

func encode(encoder *gonet.Encoder, customers []customer) (gonet.Dataset, error) {
	inputs, err := encoder.EncodeAll(records(customers))
	if err != nil {
		return gonet.Dataset{}, err
	}
	targets := make([][]float64, len(customers))
	for i, c := range customers {
		targets[i] = []float64{0}
		if c.bought {
			targets[i][0] = 1
		}
	}
	return gonet.Dataset{Inputs: inputs, Targets: targets}, nil
}

func buyers(customers []customer) float64 {
	n := 0
	for _, c := range customers {
		if c.bought {
			n++
		}
	}
	return float64(n)
}
