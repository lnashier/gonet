package corpus

import (
	"errors"
	"io/fs"
	"strings"
	"testing"

	"recipes/internal/madeup"
)

func TestRead(t *testing.T) {
	folder := t.TempDir()
	if _, err := Read(folder); !errors.Is(err, fs.ErrNotExist) {
		t.Errorf("missing corpus: got %v, want ErrNotExist", err)
	}
	madeup.Write(t, folder)
	recipes, err := Read(folder)
	if err != nil {
		t.Fatal(err)
	}
	if len(recipes) != 80 || len(recipes[0].Sentences) != 5 || len(recipes[0].Sentences[0]) != 10 {
		t.Errorf("got %d recipes, the first is %v", len(recipes), recipes[0])
	}
	for _, content := range []string{"", "1 1 1 Bake VV0 Xx-B\n"} {
		if _, err := readList(strings.NewReader(content)); err == nil {
			t.Errorf("%q: got no error", content)
		}
	}
}
