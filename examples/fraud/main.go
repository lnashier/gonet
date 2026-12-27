// Command fraud trains networks to recognize fraudulent credit card
// transactions, and measures how well they do on newer ones. It also compares
// them with the scikit-learn models in compare.py, and serves a trained network
// over HTTP.
package main

import (
	"context"
	"errors"
	"flag"
	"fmt"
	"io/fs"
	"net"
	"os"
	"os/signal"
)

const (
	datasetURL = "https://openml.org/data/v1/download/1673544/creditcard.arff"
	datasetMD5 = "178bcf9bb1f31a3dfe12d0e577884add"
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
		return errors.New("which command? One of: train, test, export, compare, serve")
	}
	if args[0] == "serve" {
		return runServe(ctx, args[1:])
	}
	flags := flag.NewFlagSet(args[0], flag.ContinueOnError)
	data := flags.String("data", "bin/creditcard.arff", "the dataset")
	models := flags.String("models", "bin", "folder for trained models, exported data and scores")
	decay := flags.Float64("decay", 0, "weight decay for training")
	seeds := flags.Int("seeds", 1, "number of networks, each with its own seed")

	var command func(splits) error
	switch args[0] {
	case "train":
		command = func(s splits) error { return train(ctx, s, *models, *seeds, *decay) }
	case "test":
		command = func(s splits) error { return test(s, *models, *seeds) }
	case "export":
		command = func(s splits) error { return export(s, *models) }
	case "compare":
		command = func(s splits) error { return compare(s, *models, *seeds) }
	default:
		return fmt.Errorf("unknown command %q, want train, test, export, compare or serve", args[0])
	}
	if err := flags.Parse(args[1:]); errors.Is(err, flag.ErrHelp) {
		return nil
	} else if err != nil {
		return err
	}
	if *seeds < 1 {
		return fmt.Errorf("-seeds is %d, must be positive", *seeds)
	}

	s, err := load(*data, datasetMD5)
	if errors.Is(err, fs.ErrNotExist) {
		return fmt.Errorf("%w\nDownload it (151 MB) from %s", err, datasetURL)
	}
	if err != nil {
		return err
	}
	return command(s)
}

func runServe(ctx context.Context, args []string) error {
	flags := flag.NewFlagSet("serve", flag.ContinueOnError)
	address := flags.String("address", "localhost:8080", "where to listen")
	model := flags.String("model", modelName("bin", 1), "the trained model")
	if err := flags.Parse(args); errors.Is(err, flag.ErrHelp) {
		return nil
	} else if err != nil {
		return err
	}
	listener, err := net.Listen("tcp", *address)
	if err != nil {
		return err
	}
	defer listener.Close()
	return serve(ctx, listener, *model)
}
