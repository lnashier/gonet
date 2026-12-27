package help

import (
	"context"
	"fmt"
	"github.com/lnashier/gonet"
	"github.com/lnashier/gonet/fns"
	"github.com/lnashier/gonet/stats"
	"sync"
	"sync/atomic"
	"time"
)

// Train trains the network, printing progress along the way. If ctx is done
// before all epochs have run, it stops after the current epoch and returns
// ctx.Err(); the network keeps what it has learned so far.
func Train(ctx context.Context, nn gonet.Network, epochs int, inputs, targets [][]float64, opt ...TrainingOpt) error {
	opts := defaultTrainingOpts
	opts.apply(opt)

	if err := ctx.Err(); err != nil {
		return err
	}

	var currentEpoch atomic.Int64 // epoch being trained

	if opts.echoStatsEvery > 0 {
		var wg sync.WaitGroup
		done := make(chan struct{})
		wg.Add(1)
		go func() {
			defer wg.Done()
			ticker := time.NewTicker(opts.echoStatsEvery)
			defer ticker.Stop()
			for {
				select {
				case <-done:
					return
				case <-ticker.C:
					printEpochStats(nn.EpochStats(int(currentEpoch.Load())))
				}
			}
		}()
		defer wg.Wait()
		defer close(done)
	}

	reportEvery := max(epochs/10, 1)
	var stopErr error

	nn.Train(epochs, inputs, targets, func(epoch int) bool {
		currentEpoch.Store(int64(epoch + 1))

		if epoch%reportEvery == 0 {
			printEpochStats(nn.EpochStats(epoch))

			predictions := make([][]float64, len(inputs))
			for i, input := range inputs {
				predictions[i] = nn.Predict(input)
			}

			fmt.Printf("Epoch %04d, Loss: %f\n", epoch, opts.lossFunc(predictions, targets))
		}

		if epoch+1 < epochs {
			stopErr = ctx.Err()
		}
		return stopErr == nil
	})

	fmt.Println("Training Duration", nn.TrainingDuration())

	return stopErr
}

func printEpochStats(epoch stats.Epoch) {
	if epoch.Inputs == 0 {
		return
	}
	end := epoch.End
	if end.IsZero() {
		end = time.Now()
	}
	fmt.Printf("Epoch:(%d) Inputs:(%d) Duration:(%v)\n", epoch.ID, epoch.Inputs, end.Sub(epoch.Start))
}

type TrainingOpt func(*trainingOpts)

type trainingOpts struct {
	echoStatsEvery time.Duration
	lossFunc       func(predictions, targets [][]float64) float64
}

var defaultTrainingOpts = trainingOpts{
	echoStatsEvery: 5 * time.Second,
	lossFunc:       fns.MeanSquaredError, // Default loss function MSE
}

func (s *trainingOpts) apply(opts []TrainingOpt) {
	for _, o := range opts {
		o(s)
	}
}

// EchoStatsEvery sets how often progress within an epoch is printed.
// Zero or less turns it off.
func EchoStatsEvery(v time.Duration) TrainingOpt {
	return func(s *trainingOpts) {
		s.echoStatsEvery = v
	}
}

// LossFunc sets the loss function used to report progress. It does not change
// what the network optimizes, which is always squared error.
func LossFunc(v func(predictions, targets [][]float64) float64) TrainingOpt {
	return func(s *trainingOpts) {
		s.lossFunc = v
	}
}
