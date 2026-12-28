//go:build !arm64 || purego

package onnx

const dotRows, dotColumns = 8, 12

const useDots = false

func dotTileVector(*float32, int, *uint8, *uint8, int, *dotAdjustment) { panic("not available") }

func sumFourVector(*int32, *uint8, int, int) { panic("not available") }

func interleaveVector(dst, src *uint8, groups int, flip uint8) { panic("not available") }

const useQuantize = false

func quantizeVector(*uint8, *float32, int, float32, int32, uint8) { panic("not available") }

func rangeVector(*float32, int) (low, high float32) { panic("not available") }
