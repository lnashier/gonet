//go:build !(arm64 || amd64) || purego

package gonet

const useVectors = false

func sumRowsVector(*[vectorRows][4]float64, *float64, int, *float64, int) { panic("not available") }

func addFourVector(*float64, int, *[4]float64, *float64, *float64, *float64, *float64) {
	panic("not available")
}
