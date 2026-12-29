package main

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

const (
	corpusURL = "https://raw.githubusercontent.com/yamakata/recipe_dataset/6ce54d6cde1d272eb33f218491ab7296c9e776a0/"
	modelURL  = "https://huggingface.co/sentence-transformers/all-MiniLM-L6-v2/resolve/1110a243fdf4706b3f48f1d95db1a4f5529b4d41/"
)

// files are what the example needs, at fixed revisions, with their SHA-256.
var files = []struct{ url, name, sum string }{
	{corpusURL + "r-100.zip", "r-100.zip", "5c770f56e9cbda9e020f87d759fff26af4bb99d5a9e907ade5064d069616d3fa"},
	{corpusURL + "r-200.zip", "r-200.zip", "b766ef3f1cb7ade75f4a89bd138d026706af16d110a1f07c1ae293206caf45d1"},
	{modelURL + "tokenizer.json", "tokenizer.json", "be50c3628f2bf5bb5e3a7f17b1f74611b2561a3a27eeab05e5aa30f411572037"},
	{modelURL + "onnx/model.onnx", "model.onnx", "6fd5d72fe4589f189f8ebc006442dbb529bb7ce38f8082112682524616046452"},
}

func download(ctx context.Context, folder string) error {
	if err := os.MkdirAll(folder, 0o755); err != nil {
		return err
	}
	for _, f := range files {
		fmt.Println(f.name)
		if err := fetch(ctx, f.url, filepath.Join(folder, f.name), f.sum); err != nil {
			return err
		}
	}
	return nil
}

// fetch downloads a file, unless it is there already, and checks its content.
func fetch(ctx context.Context, url, name, sum string) error {
	if have, err := sumOf(name); err == nil && have == sum {
		return nil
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
