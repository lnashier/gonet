package corpus

import (
	"context"
	"crypto/sha256"
	"encoding/hex"
	"errors"
	"fmt"
	"io"
	"net/http"
	"os"
	"path/filepath"
)

const corpusURL = "https://raw.githubusercontent.com/yamakata/recipe_dataset/6ce54d6cde1d272eb33f218491ab7296c9e776a0/"

// Download downloads the corpus, at a fixed revision. The README says who may use it.
func Download(ctx context.Context, folder string) error {
	for _, f := range []struct{ name, sum string }{
		{"r-100.zip", "5c770f56e9cbda9e020f87d759fff26af4bb99d5a9e907ade5064d069616d3fa"},
		{"r-200.zip", "b766ef3f1cb7ade75f4a89bd138d026706af16d110a1f07c1ae293206caf45d1"},
	} {
		if err := Fetch(ctx, corpusURL+f.name, filepath.Join(folder, f.name), f.sum); err != nil {
			return err
		}
	}
	return nil
}

// Fetch downloads a file, unless it is there already, and checks its SHA-256. It
// creates missing folders.
func Fetch(ctx context.Context, url, name, sum string) error {
	if have, err := sumOf(name); err == nil && have == sum {
		return nil
	}
	if err := os.MkdirAll(filepath.Dir(name), 0o755); err != nil {
		return err
	}
	request, err := http.NewRequestWithContext(ctx, http.MethodGet, url, nil)
	if err != nil {
		return err
	}
	response, err := http.DefaultClient.Do(request)
	if err != nil {
		return err
	}
	defer response.Body.Close()
	if response.StatusCode != http.StatusOK {
		return fmt.Errorf("%s: %s", url, response.Status)
	}
	part := name + ".part"
	defer os.Remove(part)
	f, err := os.Create(part)
	if err != nil {
		return err
	}
	_, err = io.Copy(f, response.Body)
	if err := errors.Join(err, f.Close()); err != nil {
		return err
	}
	if have, err := sumOf(part); err != nil {
		return err
	} else if have != sum {
		return fmt.Errorf("%s: the content is not as expected", url)
	}
	return os.Rename(part, name)
}

func sumOf(name string) (string, error) {
	f, err := os.Open(name)
	if err != nil {
		return "", err
	}
	defer f.Close()
	h := sha256.New()
	if _, err := io.Copy(h, f); err != nil {
		return "", err
	}
	return hex.EncodeToString(h.Sum(nil)), nil
}
