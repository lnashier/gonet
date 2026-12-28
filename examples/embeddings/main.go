// Command embeddings searches texts by meaning, with a language model that runs
// in Go. It also compares models with onnxruntime.
package main

import (
	"errors"
	"fmt"
	"os"
)

func main() {
	if err := run(os.Args[1:]); err != nil {
		fmt.Fprintln(os.Stderr, "Error:", err)
		os.Exit(1)
	}
}

func run(args []string) error {
	if len(args) == 0 {
		return errors.New("which command? One of: download, search, compare")
	}
	switch args[0] {
	case "download":
		return runDownload(args[1:])
	case "search":
		return runSearch(args[1:])
	case "compare":
		return runCompare(args[1:])
	}
	return fmt.Errorf("unknown command %q", args[0])
}
