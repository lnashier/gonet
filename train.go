package gonet

import (
	"context"
	"fmt"
	"math"
	"math/rand/v2"
	"time"
)

const defaultBatchSize = 32

// TrainConfig describes how to train a network.
type TrainConfig struct {
	Loss      Loss        // required
	Optimizer Optimizer   // required
	Epochs    int         // passes over the data; required
	BatchSize int         // samples per weight update; 0 means 32
	NoShuffle bool        // keep the data in order, for example for debugging
	Seed      uint64      // for shuffling; 0 picks a random seed
	OnEpoch   func(Epoch) // called after each epoch, if set
}

func (cfg TrainConfig) check(output Activation) error {
	if err := cfg.Loss.check(output); err != nil {
		return err
	}
	if cfg.Optimizer == nil {
		return fmt.Errorf("%w: Optimizer is required", ErrConfig)
	}
	if err := cfg.Optimizer.check(); err != nil {
		return err
	}
	if cfg.Epochs <= 0 {
		return fmt.Errorf("%w: Epochs is %d, must be positive", ErrConfig, cfg.Epochs)
	}
	if cfg.BatchSize < 0 {
		return fmt.Errorf("%w: BatchSize is %d, must not be negative", ErrConfig, cfg.BatchSize)
	}
	return nil
}

// Epoch reports on one pass over the training data.
type Epoch struct {
	Number    int     // starts at 1
	TrainLoss float64 // average over the epoch, measured while the weights change
	Duration  time.Duration
}

// Result reports on a call to Fit.
type Result struct {
	Epochs   int // completed epochs
	Duration time.Duration
}

// Fit trains the network on data. Calling it again continues from the current
// weights. The network must not be used by anything else until Fit returns.
//
// When ctx is done, Fit stops after the current batch, keeps what the network
// has learned and returns ctx.Err(). If training diverges, it restores the
// weights from before the call and returns ErrDiverged; a lower learning rate
// usually helps.
func (nn *Network) Fit(ctx context.Context, data Dataset, cfg TrainConfig) (Result, error) {
	start := time.Now()
	if err := cfg.check(nn.output().activation); err != nil {
		return Result{}, fmt.Errorf("gonet: %w", err)
	}
	if err := nn.checkData(data, cfg.Loss); err != nil {
		return Result{}, fmt.Errorf("gonet: %w", err)
	}

	before := nn.Clone()
	t := newTrainer(nn, data, cfg)
	var result Result
	for number := 1; number <= cfg.Epochs; number++ {
		epochStart := time.Now()
		loss, err := t.epoch(ctx)
		if err != nil {
			result.Duration = time.Since(start)
			return result, err
		}
		if !finite(loss) || !nn.finite() {
			nn.layers = before.layers
			result.Duration = time.Since(start)
			return result, fmt.Errorf("gonet: %w in epoch %d", ErrDiverged, number)
		}
		result.Epochs = number
		if cfg.OnEpoch != nil {
			cfg.OnEpoch(Epoch{Number: number, TrainLoss: loss, Duration: time.Since(epochStart)})
		}
	}
	result.Duration = time.Since(start)
	return result, nil
}

// trainer holds what is kept between the epochs of one call to Fit.
type trainer struct {
	data      Dataset
	loss      Loss
	batchSize int
	order     []int      // the samples, in the order to visit them
	rng       *rand.Rand // nil to keep the order
	pass      *pass
	grads     [][]float64
	step      func(grads [][]float64)
}

func newTrainer(nn *Network, data Dataset, cfg TrainConfig) *trainer {
	params := nn.params()
	t := &trainer{
		data:      data,
		loss:      cfg.Loss,
		batchSize: cfg.BatchSize,
		order:     make([]int, len(data.Inputs)),
		pass:      newPass(nn),
		grads:     zerosLike(params),
		step:      cfg.Optimizer.start(params),
	}
	if t.batchSize == 0 {
		t.batchSize = defaultBatchSize
	}
	for i := range t.order {
		t.order[i] = i
	}
	if !cfg.NoShuffle {
		seed := cfg.Seed
		if seed == 0 {
			seed = rand.Uint64()
		}
		// New uses stream 0, so one seed can serve for both.
		t.rng = rand.New(rand.NewPCG(seed, 1))
	}
	return t
}

// epoch trains on every sample once and returns the average loss. It stops
// early when ctx is done, or when the loss is no longer finite.
func (t *trainer) epoch(ctx context.Context) (float64, error) {
	if t.rng != nil {
		t.rng.Shuffle(len(t.order), func(i, j int) {
			t.order[i], t.order[j] = t.order[j], t.order[i]
		})
	}
	total := 0.0
	for rest := t.order; len(rest) > 0; {
		if err := ctx.Err(); err != nil {
			return 0, err
		}
		batch := rest[:min(t.batchSize, len(rest))]
		rest = rest[len(batch):]

		for _, g := range t.grads {
			clear(g)
		}
		for _, i := range batch {
			input, target := t.data.Inputs[i], t.data.Targets[i]
			total += t.pass.forward(input, target, t.loss)
			t.pass.backward(input, target, t.loss, 1/float64(len(batch)), t.grads)
		}
		if !finite(total) {
			return total, nil
		}
		t.step(t.grads)
	}
	return total / float64(len(t.order)), nil
}

func (nn *Network) finite() bool {
	for _, p := range nn.params() {
		for _, v := range p {
			if !finite(v) {
				return false
			}
		}
	}
	return true
}

func finite(v float64) bool {
	return !math.IsNaN(v) && !math.IsInf(v, 0)
}
