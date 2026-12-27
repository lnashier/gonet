package gonet

import (
	"runtime"
	"sync"
	"sync/atomic"
)

// minWork is the least work, in multiplications, that is worth a goroutine.
const minWork = 1 << 15

// parallel calls f for parts of the range from 0 to n that together cover all
// of it, on several CPU cores if there is enough work. The calls must not
// depend on each other, so that the result is the same for any number of cores.
func parallel(n, work int, f func(from, to int)) {
	workers := min(runtime.GOMAXPROCS(0), n, work/minWork)
	if workers <= 1 {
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
