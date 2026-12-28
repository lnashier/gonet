// Package cpu shares work between processor cores and says which instructions
// the processor has.
package cpu

import (
	"runtime"
	"sync"
	"sync/atomic"
)

// Cores returns how many cores to use for n independent parts that take work
// operations together, if each core should have at least least of them. If it is
// 1, calling the function directly instead of through Parallel saves an
// allocation, which matters for very small networks.
func Cores(n, work, least int) int {
	if work < 2*least {
		return 1
	}
	return max(1, min(runtime.GOMAXPROCS(0), n, work/least))
}

// Parallel calls f for parts of the range from 0 to n that together cover all
// of it, on the given number of cores. The calls must not depend on each other,
// so that the result is the same for any number of cores.
func Parallel(cores, n int, f func(from, to int)) {
	if cores == 1 {
		f(0, n)
		return
	}
	// Several parts per core keep all of them busy until the end, even if some
	// are slower.
	size := max(1, n/(4*cores))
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
	for range cores - 1 {
		others.Go(run)
	}
	run()
	others.Wait()
}
