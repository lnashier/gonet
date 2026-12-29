// Command bank trains networks to predict which customers will buy a savings
// product when the bank calls them. It shows how to use records with categories
// and missing values.
package main

import (
	"context"
	"encoding/json"
	"errors"
	"flag"
	"fmt"
	"io/fs"
	"os"
	"os/signal"

	"github.com/lnashier/gonet"
)

const dataset = "bin/bank.csv"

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
		return errors.New("which command? One of: download, train, test, export, score")
	}
	flags := flag.NewFlagSet(args[0], flag.ContinueOnError)
	var o options
	flags.IntVar(&o.seeds, "seeds", 1, "number of networks, each with its own seed")
	flags.BoolVar(&o.duration, "duration", false, "also use the length of the call, which nobody knows before it")
	flags.BoolVar(&o.random, "random", false, "split at random instead of by time")
	if err := flags.Parse(args[1:]); errors.Is(err, flag.ErrHelp) {
		return nil
	} else if err != nil {
		return err
	}
	if o.seeds < 1 {
		return fmt.Errorf("-seeds is %d, must be positive", o.seeds)
	}

	switch args[0] {
	case "download":
		return download(dataset)
	case "score":
		if flags.NArg() != 1 {
			return errors.New(`score needs one customer, such as '{"job": "student", "age": 24}'`)
		}
		return printScore(o.modelName("bin", 0), flags.Arg(0))
	case "train", "test", "export":
	default:
		return fmt.Errorf("unknown command %q, want download, train, test, export or score", args[0])
	}
	customers, err := readFile(dataset, o.duration)
	if errors.Is(err, fs.ErrNotExist) {
		return fmt.Errorf("%w\nDownload it (4 MB) with: go run . download", err)
	}
	if err != nil {
		return err
	}
	parts, err := split(customers, o.random)
	if err != nil {
		return err
	}
	switch args[0] {
	case "train":
		return train(ctx, parts, "bin", o)
	case "test":
		return test(parts, "bin", o)
	default:
		return export(parts, "bin", o)
	}
}

// printScore reads a customer from JSON and prints their score. Columns can be
// left out.
func printScore(model, customer string) error {
	nn, err := gonet.LoadFile(model)
	if err != nil {
		return err
	}
	var record gonet.Record
	if err := json.Unmarshal([]byte(customer), &record); err != nil {
		return err
	}
	output, err := nn.PredictRecord(record)
	if err != nil {
		return err
	}
	fmt.Printf("Score: %.3f\n", output[0])
	return nil
}
