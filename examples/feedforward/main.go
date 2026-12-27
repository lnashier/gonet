package main

import (
	"context"
	"errors"
	"fmt"
	"os"

	"feedforward/mnist"
	"feedforward/or"
	"feedforward/sine"
	"feedforward/xor"
	"feedforward/xor3"
	"feedforward/xorclassification"

	"github.com/lnashier/goarc"
	goarccli "github.com/lnashier/goarc/cli"
)

func main() {
	goarc.Up(goarccli.NewService(
		goarccli.ServiceName("Examples"),
		goarccli.App(func(svc *goarccli.Service) error {
			svc.Register("build", func(ctx context.Context, args []string) error {
				if err := build(ctx, args); err != nil {
					fmt.Fprintln(os.Stderr, "Error:", err)
					return err
				}
				return nil
			})
			return nil
		}),
	))
}

func build(ctx context.Context, args []string) error {
	if len(args) == 0 {
		return errors.New("which model? One of: or, xor, xor3, xorclassification, sine, mnist")
	}
	switch args[0] {
	case "or":
		return or.Build(ctx)
	case "xor":
		return xor.Build(ctx, args[1:])
	case "xor3":
		return xor3.Build(ctx)
	case "xorclassification":
		return xorclassification.Build(ctx, args[1:])
	case "sine":
		return sine.Build(ctx, args[1:])
	case "mnist":
		return mnist.Build(ctx, args[1:])
	}
	return fmt.Errorf("model not found: %s", args[0])
}
