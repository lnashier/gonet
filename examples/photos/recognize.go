package main

import (
	"context"
	"encoding/json"
	"errors"
	"flag"
	"fmt"
	"image"
	"math"
	"os"
	"path/filepath"
	"slices"
	"strconv"
	"time"

	"github.com/lnashier/gonet/onnx"
	"github.com/lnashier/gonet/pixels"
)

// recognizer says what is in a photo. The model knows 1,000 things, such as
// kinds of animals, vehicles and food.
type recognizer struct {
	settings pixels.Settings // how the model takes photos
	model    *onnx.Model
	names    map[string]string // by number
}

func loadRecognizer(folder string) (*recognizer, error) {
	data, err := os.ReadFile(filepath.Join(folder, "config.json"))
	if err != nil {
		return nil, err
	}
	var config struct {
		Names map[string]string `json:"id2label"`
	}
	if err := json.Unmarshal(data, &config); err != nil {
		return nil, err
	}
	settings, err := pixels.LoadFile(filepath.Join(folder, "preprocessor_config.json"))
	if err != nil {
		return nil, err
	}
	model, err := onnx.LoadFile(filepath.Join(folder, "model.onnx"))
	if err != nil {
		return nil, err
	}
	return &recognizer{settings, model, config.Names}, nil
}

type guess struct {
	name        string
	probability float64
}

// recognize returns all things that the model knows, the most likely first.
func (r *recognizer) recognize(ctx context.Context, photo image.Image) ([]guess, error) {
	batch, err := r.settings.Prepare(photo)
	if err != nil {
		return nil, err
	}
	outputs, err := r.model.Run(ctx, map[string]onnx.Tensor{
		r.model.Inputs()[0].Name: onnx.Floats(batch.Values, batch.Shape...),
	})
	if err != nil {
		return nil, err
	}
	scores := outputs[r.model.Outputs()[0].Name].Floats()

	// Softmax turns the scores into probabilities.
	largest, sum := float64(slices.Max(scores)), 0.0
	guesses := make([]guess, len(scores))
	for i, v := range scores {
		guesses[i] = guess{r.names[strconv.Itoa(i)], math.Exp(float64(v) - largest)}
		sum += guesses[i].probability
	}
	for i := range guesses {
		guesses[i].probability /= sum
	}
	slices.SortStableFunc(guesses, func(a, b guess) int {
		switch {
		case a.probability > b.probability:
			return -1
		case a.probability < b.probability:
			return 1
		}
		return 0
	})
	return guesses, nil
}

func runRecognize(ctx context.Context, args []string) error {
	flags := flag.NewFlagSet("recognize", flag.ContinueOnError)
	folder := flags.String("model", "bin/mobilenetv4", "the folder of the model")
	count := flags.Int("n", 3, "how many guesses to show")
	if err := flags.Parse(args); err != nil {
		return err
	}
	if flags.NArg() == 0 {
		return errors.New("which photo? For example: go run . recognize photo.jpg")
	}
	r, err := loadRecognizer(*folder)
	if err != nil {
		return fmt.Errorf("%w\nDownload the model first: go run . download", err)
	}
	for _, name := range flags.Args() {
		photo, err := pixels.DecodeFile(name)
		if err != nil {
			return err
		}
		start := time.Now()
		guesses, err := r.recognize(ctx, photo)
		if err != nil {
			return fmt.Errorf("%s: %w", name, err)
		}
		fmt.Printf("%s, in %v:\n", name, time.Since(start).Round(time.Millisecond))
		for _, g := range guesses[:min(max(*count, 0), len(guesses))] {
			fmt.Printf("%5.1f%%  %s\n", 100*g.probability, g.name)
		}
	}
	return nil
}
