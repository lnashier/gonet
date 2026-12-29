// Command recipes turns the text of a recipe into cooking steps. It trains a
// network that says which words are actions, foods, tools or times, and uses it
// to take the text apart.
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

	"github.com/lnashier/gonet"
	"recipes/cooking"
	"recipes/corpus"
)

const (
	folder    = "bin"
	modelName = "bin/labels.json"
)

func main() {
	ctx, stop := signal.NotifyContext(context.Background(), os.Interrupt)
	defer stop()
	if err := run(ctx, os.Args[1:], os.Stdin, os.Stdout); err != nil {
		if errors.Is(err, fs.ErrNotExist) {
			err = fmt.Errorf("%w\nRun these first: go run . download, then go run . train", err)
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
	if err := flags.Parse(args[1:]); errors.Is(err, flag.ErrHelp) {
		return nil
	} else if err != nil {
		return err
	}

	switch args[0] {
	case "download":
		return download(ctx, folder)
	case "train", "test":
		vectors, err := loadLanguage(folder)
		if err != nil {
			return err
		}
		recipes, err := corpus.Read(folder)
		if err != nil {
			return err
		}
		if err := addVectors(ctx, recipes, vectors); err != nil {
			return err
		}
		training, validation, testing, err := gonet.Split(recipes, 0.15, 0.2, *seed)
		if err != nil {
			return err
		}
		if args[0] == "train" {
			return train(ctx, out, training, validation, *seed, modelName)
		}
		l, err := loadLabeler(modelName, vectors)
		if err != nil {
			return err
		}
		return cooking.Test(ctx, out, l.label, testing)
	case "steps":
		text, err := cooking.ReadRecipe(in, flags.Args())
		if err != nil {
			return err
		}
		vectors, err := loadLanguage(folder)
		if err != nil {
			return err
		}
		l, err := loadLabeler(modelName, vectors)
		if err != nil {
			return err
		}
		steps, err := cooking.Steps(ctx, l.label, text)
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
