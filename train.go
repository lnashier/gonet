package gonet

import (
	"context"
	"errors"
	"fmt"
	"math"
	"math/rand/v2"
	"time"
)

const defaultBatchSize = 32

// TrainConfig describes how Fit trains a network.
type TrainConfig struct {
	Loss      Loss      // required
	Optimizer Optimizer // required
	Epochs    int       // passes over the data; required
	BatchSize int       // samples per weight update; 0 means 32
	NoShuffle bool      // keep the data in order, for example for debugging
	Seed      uint64    // for shuffling; 0 picks a random seed

	// Validation is data to measure the network on after each epoch, but not
	// to train on. When set, Fit keeps the weights of the best epoch.
	Validation *Dataset
	// Patience stops training after this many epochs in a row without a lower
	// validation loss. 0 is off.
	Patience int

	// OnEpoch is called after each epoch, if set. Training waits for it to
	// return.
	OnEpoch func(Epoch)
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
	if cfg.Patience < 0 {
		return fmt.Errorf("%w: Patience is %d, must not be negative", ErrConfig, cfg.Patience)
	}
	if cfg.Patience > 0 && cfg.Validation == nil {
		return fmt.Errorf("%w: Patience requires Validation", ErrConfig)
	}
	return nil
}

// Epoch reports on one pass over the training data. See TrainConfig.OnEpoch.
type Epoch struct {
	Number         int     // starts at 1
	TrainLoss      float64 // average over the epoch, measured while the weights change
	ValidationLoss float64 // NaN without validation data
	Duration       time.Duration
}

// Result reports on a call to Fit.
type Result struct {
	Epochs       int  // completed epochs
	BestEpoch    int  // the epoch whose weights were kept; the last one without validation data
	StoppedEarly bool // Patience ran out
	Duration     time.Duration
}

// Fit trains the network on data. It uses several CPU cores if there is enough
// work; the number of cores does not change the result. No other goroutine may
// use the network until Fit returns.
//
// With validation data, the network keeps the weights of the epoch that had the
// lowest validation loss.
//
// Calling Fit again continues from the current weights, but the optimizer starts
// over. The new weights are kept even if the ones from before the call had a
// lower validation loss.
//
// When ctx is done, Fit stops after the current batch and returns ctx.Err().
// The network keeps the weights of the best epoch, or the current weights if
// there is no validation data or no epoch was completed.
//
// If training diverges, Fit restores the weights from before the call and
// returns ErrDiverged. Lowering the learning rate usually helps.
func (nn *Network) Fit(ctx context.Context, data Dataset, cfg TrainConfig) (Result, error) {
	start := time.Now()
	if err := cfg.check(nn.output().activation); err != nil {
		return Result{}, fmt.Errorf("gonet: %w", err)
	}
	if err := nn.checkData(data, cfg.Loss); err != nil {
		return Result{}, fmt.Errorf("gonet: %w", err)
	}

	if cfg.Validation != nil {
		if err := nn.checkData(*cfg.Validation, cfg.Loss); err != nil {
			return Result{}, fmt.Errorf("gonet: validation: %w", err)
		}
	}

	params := nn.params()
	before := zerosLike(params)
	copyParams(before, params)

	result, err := nn.fit(ctx, data, cfg)
	if errors.Is(err, ErrDiverged) {
		copyParams(params, before)
	}
	result.Duration = time.Since(start)
	return result, err
}

func (nn *Network) fit(ctx context.Context, data Dataset, cfg TrainConfig) (Result, error) {
	var (
		result   Result
		t        = newTrainer(nn, data, cfg)
		params   = nn.params()
		best     [][]float64 // the weights of result.BestEpoch
		bestLoss = math.Inf(1)
	)
	if cfg.Validation != nil {
		best = zerosLike(params)
		defer func() {
			if result.BestEpoch > 0 {
				copyParams(params, best)
			}
		}()
	}

	for number := 1; number <= cfg.Epochs; number++ {
		start := time.Now()
		trainLoss, err := t.epoch(ctx)
		if err != nil {
			// The last step before ctx was done may have made the weights
			// infinite. That does not matter if a best epoch replaces them.
			if (best == nil || result.BestEpoch == 0) && !nn.finite() {
				return Result{Epochs: result.Epochs}, fmt.Errorf("gonet: %w in epoch %d", ErrDiverged, number)
			}
			return result, err
		}
		validationLoss := math.NaN()
		if cfg.Validation != nil {
			validationLoss = t.validation.averageLoss(*cfg.Validation)
		}
		if !finite(trainLoss) || !nn.finite() || cfg.Validation != nil && !finite(validationLoss) {
			return Result{Epochs: result.Epochs}, fmt.Errorf("gonet: %w in epoch %d", ErrDiverged, number)
		}

		result.Epochs = number
		if cfg.Validation == nil {
			result.BestEpoch = number
		} else if validationLoss < bestLoss {
			result.BestEpoch, bestLoss = number, validationLoss
			copyParams(best, params)
		}
		if cfg.OnEpoch != nil {
			cfg.OnEpoch(Epoch{
				Number:         number,
				TrainLoss:      trainLoss,
				ValidationLoss: validationLoss,
				Duration:       time.Since(start),
			})
		}
		if cfg.Patience > 0 && number-result.BestEpoch >= cfg.Patience {
			result.StoppedEarly = true
			break
		}
	}
	return result, nil
}

// trainer holds what is kept between the epochs of one call to Fit.
type trainer struct {
	data       Dataset
	meanWeight float64 // of the samples in data
	batchSize  int
	order      []int      // the samples, in the order to visit them
	rng        *rand.Rand // nil to keep the order
	batch      *batch
	validation *batch // nil without validation data
	grads      [][]float64
	step       func(grads [][]float64)
}

func newTrainer(nn *Network, data Dataset, cfg TrainConfig) *trainer {
	params := nn.params()
	t := &trainer{
		data:       data,
		meanWeight: data.meanWeight(),
		batchSize:  cfg.BatchSize,
		order:      make([]int, len(data.Inputs)),
		grads:      zerosLike(params),
		step:       cfg.Optimizer.start(params),
	}
	if t.batchSize == 0 {
		t.batchSize = defaultBatchSize
	}
	t.batch = newBatch(nn, cfg.Loss, min(t.batchSize, len(t.order)))
	if cfg.Validation != nil {
		t.validation = newBatch(nn, cfg.Loss, len(cfg.Validation.Inputs))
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
		total = t.batch.gradient(t.data, t.meanWeight, batch, t.grads, total)
		if !finite(total) {
			return total, nil
		}
		t.step(t.grads)
	}
	return total / (float64(len(t.order)) * t.meanWeight), nil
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
