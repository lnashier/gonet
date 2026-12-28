//go:build !purego

package gonet

import "github.com/lnashier/gonet/internal/cpu"

var useVectors = cpu.AVX2
