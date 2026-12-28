// Command photos says what is in a photo, with an image model that runs in Go.
// It also compares models with onnxruntime.
package main

import (
	"context"
	"errors"
	"fmt"
	"os"
	"os/signal"
)

func main() {
	ctx, stop := signal.NotifyContext(context.Background(), os.Interrupt)
	defer stop()
	if err := run(ctx, os.Args[1:]); err != nil {
		fmt.Fprintln(os.Stderr, "Error:", err)
		os.Exit(1)
	}
}

func run(ctx context.Context, args []string) error {
	if len(args) == 0 {
		return errors.New("which command? One of: download, recognize, compare")
	}
	switch args[0] {
	case "download":
		return runDownload(args[1:])
	case "recognize":
		return runRecognize(ctx, args[1:])
	case "compare":
		return runCompare(ctx, args[1:])
	}
	return fmt.Errorf("unknown command %q", args[0])
}
