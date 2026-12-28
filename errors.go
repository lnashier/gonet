package gonet

import (
	"errors"

	"github.com/lnashier/gonet/internal/onnxfile"
)

// Errors returned by this package wrap one of these, except for errors from
// contexts, readers, writers and the file system. Check for them with errors.Is.
var (
	// ErrConfig means that settings are invalid or do not work together.
	ErrConfig = errors.New("invalid configuration")
	// ErrShape means that data has the wrong number of values or samples, or a
	// record has an unknown column.
	ErrShape = errors.New("data has the wrong shape")
	// ErrValue means that data contains a value that cannot be used, such as NaN.
	ErrValue = errors.New("invalid value in data")
	// ErrModel means that a file with a model or its words is damaged, or from a
	// newer version of this package.
	ErrModel = errors.New("invalid model file")
	// ErrUnsupported means that a file from another tool, such as an ONNX model,
	// is valid, but contains something that gonet does not have.
	ErrUnsupported = onnxfile.ErrUnsupported
	// ErrDiverged means that the loss or the weights grew without limit during
	// training. A lower learning rate usually helps.
	ErrDiverged = errors.New("training diverged")
)
