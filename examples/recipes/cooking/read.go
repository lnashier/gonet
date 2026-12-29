package cooking

import (
	"encoding/json"
	"errors"
	"io"
	"os"
	"strings"
)

// maxText limits a recipe to 1 MB.
const maxText = 1 << 20

// ReadRecipe reads the text of a recipe from the named file, or from in without a
// name.
func ReadRecipe(in io.Reader, names []string) (string, error) {
	if len(names) > 1 {
		return "", errors.New("steps takes one file, or the text on its input")
	}
	if len(names) == 1 {
		f, err := os.Open(names[0])
		if err != nil {
			return "", err
		}
		defer f.Close()
		in = f
	}
	text, err := io.ReadAll(io.LimitReader(in, maxText+1))
	if err != nil {
		return "", err
	}
	if len(text) > maxText {
		return "", errors.New("the recipe is larger than 1 MB")
	}
	if strings.TrimSpace(string(text)) == "" {
		return "", errors.New("the recipe is empty")
	}
	return string(text), nil
}

// WriteJSON writes steps as JSON.
func WriteJSON(out io.Writer, steps []Step) error {
	e := json.NewEncoder(out)
	e.SetIndent("", "  ")
	return e.Encode(steps)
}
