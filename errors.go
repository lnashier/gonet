package gonet

import "errors"

// Errors returned by this package wrap one of these; check with errors.Is.
var (
	ErrConfig   = errors.New("invalid configuration")
	ErrShape    = errors.New("data does not match network shape")
	ErrValue    = errors.New("invalid value in data") // such as NaN
	ErrModel    = errors.New("invalid model file")
	ErrDiverged = errors.New("training diverged")
)
