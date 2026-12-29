// Command phone turns the text of a recipe into cooking steps, like the example
// in the folder above, but with a model that is small enough for phones.
package main

import (
	"context"
	"errors"
	"flag"
	"fmt"
	"io"
	"io/fs"
	"os"
	"os/signal"
	"time"

	"github.com/lnashier/gonet"
	"recipes/cooking"
	"recipes/corpus"
	"recipes/tiny"
)

const (
	folder    = "bin"
	modelName = "bin/tiny.model"
)

func main() {
	ctx, stop := signal.NotifyContext(context.Background(), os.Interrupt)
	defer stop()
	if err := run(ctx, os.Args[1:], os.Stdin, os.Stdout); err != nil {
		if errors.Is(err, fs.ErrNotExist) {
			err = fmt.Errorf("%w\nRun these first: go run ./phone download, then go run ./phone train", err)
		}
		fmt.Fprintln(os.Stderr, "Error:", err)
		os.Exit(1)
	}
}

func run(ctx context.Context, args []string, in io.Reader, out io.Writer) error {
	if len(args) == 0 {
		return errors.New("which command? One of: download, train, test, steps")
	}
	flags := flag.NewFlagSet(args[0], flag.ContinueOnError)
	seed := flags.Uint64("seed", 1, "for train and test: decides which recipes are for training, and the starting weights")
	asJSON := flags.Bool("json", false, "for steps: print JSON")
	name := flags.String("model", modelName, "the file of the model")
	if err := flags.Parse(args[1:]); errors.Is(err, flag.ErrHelp) {
		return nil
	} else if err != nil {
		return err
	}

	switch args[0] {
	case "download":
		return corpus.Download(ctx, folder)
	case "train", "test":
		recipes, err := corpus.Read(folder)
		if err != nil {
			return err
		}
		training, validation, testing, err := gonet.Split(recipes, 0.15, 0.2, *seed)
		if err != nil {
			return err
		}
		if args[0] == "train" {
			return train(ctx, out, training, validation, *seed, *name)
		}
		m, err := open(*name)
		if err != nil {
			return err
		}
		return cooking.Test(ctx, out, m.Label, testing)
	case "steps":
		text, err := cooking.ReadRecipe(in, flags.Args())
		if err != nil {
			return err
		}
		m, err := open(*name)
		if err != nil {
			return err
		}
		steps, err := cooking.Steps(ctx, m.Label, text)
		if err != nil {
			return err
		}
		if *asJSON {
			return cooking.WriteJSON(out, steps)
		}
		cooking.PrintSteps(out, steps)
		return nil
	}
	return fmt.Errorf("unknown command %q, want download, train, test or steps", args[0])
}

func train(ctx context.Context, out io.Writer, training, validation []cooking.Recipe, seed uint64, name string) error {
	m, result, err := tiny.Train(ctx, training, validation, seed)
	if err != nil {
		return err
	}
	file := m.File()
	fmt.Fprintf(out, "Trained on %d recipes in %v; best of %d epochs is %d\n%s has %d KB\n",
		len(training), result.Duration.Round(100*time.Millisecond), result.Epochs, result.BestEpoch, name, len(file)/1000)
	return os.WriteFile(name, file, 0o644)
}

func open(name string) (*tiny.Model, error) {
	file, err := os.ReadFile(name)
	if err != nil {
		return nil, err
	}
	return tiny.Open(file)
}
