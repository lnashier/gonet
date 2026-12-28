package gonet

import "github.com/lnashier/gonet/internal/cpu"

// minWork is the least work, in multiplications, that is worth a goroutine. It
// was measured with BenchmarkFitSmall: at half this value, networks for small
// tables train more slowly on several cores than on one.
const minWork = 1 << 16

// cores returns how many CPU cores to use for n independent parts that take work
// multiplications together.
func cores(n, work int) int { return cpu.Cores(n, work, minWork) }
