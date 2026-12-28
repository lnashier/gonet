package main

import (
	"crypto/sha256"
	"encoding/hex"
	"errors"
	"fmt"
	"io"
	"net/http"
	"os"
	"path/filepath"
	"slices"
)

// download is a model on Hugging Face, at a fixed revision.
type download struct {
	name, repository, file string
	megabytes              int
	sum                    string // SHA-256
}

const (
	vocabulary    = "vocab.txt" // the same for all of them
	vocabularySum = "07eced375cec144d27c900241f3e339478dec958f92fddbc551f295c992038a3"
)

var downloads = []download{
	{"minilm", "sentence-transformers/all-MiniLM-L6-v2/resolve/1110a243fdf4706b3f48f1d95db1a4f5529b4d41", "onnx/model.onnx", 90,
		"6fd5d72fe4589f189f8ebc006442dbb529bb7ce38f8082112682524616046452"},
	{"bge", "BAAI/bge-small-en-v1.5/resolve/5c38ec7c405ec4b44b94cc5a9bb96e735b38267a", "onnx/model.onnx", 133,
		"828e1496d7fabb79cfa4dcd84fa38625c0d3d21da474a00f08db0f559940cf35"},
	{"distilbert", "distilbert/distilbert-base-uncased-finetuned-sst-2-english/resolve/714eb0fa89d2f80546fda750413ed43d93601a13", "onnx/model.onnx", 268,
		"252cf7048af94a1599019fef35961b2bd3d6db13df0b0a4b032b92baeae31939"},
	{"bert", "google-bert/bert-base-uncased/resolve/86b5e0934494bd15c9632b12f734a8a67f723594", "model.onnx", 532,
		"44d7a2896d341c51fb1eba89aea3a590e6af0ce33e25481136f7eeecb62e5f7f"},
}

func runDownload(args []string) error {
	if len(args) == 0 {
		return errors.New("which model? One of: minilm, bge, distilbert, bert")
	}
	for _, name := range args {
		i := slices.IndexFunc(downloads, func(d download) bool { return d.name == name })
		if i < 0 {
			return fmt.Errorf("unknown model %q", name)
		}
		d := downloads[i]
		folder := filepath.Join("bin", d.name)
		if err := os.MkdirAll(folder, 0o755); err != nil {
			return err
		}
		fmt.Printf("%s, %d MB, to %s\n", d.name, d.megabytes, folder)
		base := "https://huggingface.co/" + d.repository + "/"
		if err := fetch(base+d.file, filepath.Join(folder, "model.onnx"), d.sum); err != nil {
			return err
		}
		if err := fetch(base+vocabulary, filepath.Join(folder, vocabulary), vocabularySum); err != nil {
			return err
		}
	}
	return nil
}

// fetch downloads a file, unless it is there already, and checks its content.
func fetch(url, name, sum string) error {
	if have, err := sumOf(name); err == nil && have == sum {
		return nil
	}
	response, err := http.Get(url)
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
	have, err := sumOf(part)
	if err != nil {
		return err
	}
	if have != sum {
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
