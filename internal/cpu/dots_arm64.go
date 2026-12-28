package cpu

import (
	"encoding/binary"
	"os"
	"runtime"
)

// HasDotProducts reports whether the processor can multiply four pairs of bytes
// and add up the products in one step. If it cannot find out, it returns false.
func HasDotProducts() bool {
	switch runtime.GOOS {
	case "darwin":
		return true // every Mac with this kind of processor
	case "linux", "android":
		// The kernel describes the processor with pairs of numbers.
		const features, dotProducts = 16, 1 << 20
		data, _ := os.ReadFile("/proc/self/auxv")
		for ; len(data) >= 16; data = data[16:] {
			if binary.LittleEndian.Uint64(data) == features {
				return binary.LittleEndian.Uint64(data[8:])&dotProducts != 0
			}
		}
	}
	return false
}
