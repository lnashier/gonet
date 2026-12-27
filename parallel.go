package gonet

import (
	"runtime"
	"sync"
	"sync/atomic"
)

// minWork is the least work, in multiplications, that is worth a goroutine. It
// was measured with BenchmarkFitSmall: at half this value, networks for small
// tables train more slowly on several cores than on one.
const minWork = 1 << 16

// cores returns how many CPU cores to use for n independent parts that take work
// multiplications together. If it is 1, calling the function directly instead of
// through parallel saves an allocation, which matters for very small networks.
func cores(n, work int) int {
	if work < 2*minWork {
		return 1
	}
	return max(1, min(runtime.GOMAXPROCS(0), n, work/minWork))
}

// parallel calls f for parts of the range from 0 to n that together cover all
// of it, on the given number of CPU cores. The calls must not depend on each
// other, so that the result is the same for any number of cores.
func parallel(workers, n int, f func(from, to int)) {
	if workers == 1 {
		f(0, n)
		return
	}
	// Several parts per worker keep all of them busy until the end, even if
	// some cores are slower.
	size := max(1, n/(4*workers))
	var next atomic.Int64
	run := func() {
		for {
			to := int(next.Add(int64(size)))
			if from := to - size; from >= n {
				return
			} else {
				f(from, min(to, n))
			}
		}
	}
	var others sync.WaitGroup
	for range workers - 1 {
		others.Go(run)
	}
	run()
	others.Wait()
}
