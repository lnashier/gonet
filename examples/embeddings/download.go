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
	name, repository string
	megabytes        int
	model, tokenizer file
}

type file struct{ path, sum string } // with the SHA-256

var downloads = []download{
	{"minilm", "sentence-transformers/all-MiniLM-L6-v2/resolve/1110a243fdf4706b3f48f1d95db1a4f5529b4d41", 90,
		file{"onnx/model.onnx", "6fd5d72fe4589f189f8ebc006442dbb529bb7ce38f8082112682524616046452"},
		file{"tokenizer.json", "be50c3628f2bf5bb5e3a7f17b1f74611b2561a3a27eeab05e5aa30f411572037"}},
	{"bge", "BAAI/bge-small-en-v1.5/resolve/5c38ec7c405ec4b44b94cc5a9bb96e735b38267a", 133,
		file{"onnx/model.onnx", "828e1496d7fabb79cfa4dcd84fa38625c0d3d21da474a00f08db0f559940cf35"},
		file{"tokenizer.json", "d241a60d5e8f04cc1b2b3e9ef7a4921b27bf526d9f6050ab90f9267a1f9e5c66"}},
	{"distilbert", "distilbert/distilbert-base-uncased-finetuned-sst-2-english/resolve/714eb0fa89d2f80546fda750413ed43d93601a13", 268,
		file{"onnx/model.onnx", "252cf7048af94a1599019fef35961b2bd3d6db13df0b0a4b032b92baeae31939"},
		file{"onnx/tokenizer.json", "d241a60d5e8f04cc1b2b3e9ef7a4921b27bf526d9f6050ab90f9267a1f9e5c66"}},
	{"bert", "google-bert/bert-base-uncased/resolve/86b5e0934494bd15c9632b12f734a8a67f723594", 532,
		file{"model.onnx", "44d7a2896d341c51fb1eba89aea3a590e6af0ce33e25481136f7eeecb62e5f7f"},
		file{"tokenizer.json", "ce64fce797c24f68df90b40a3f74f579b336a493db14bd583fd520ea0d8c9a98"}},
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
		for _, f := range []file{d.model, d.tokenizer} {
			if err := fetch(base+f.path, filepath.Join(folder, filepath.Base(f.path)), f.sum); err != nil {
				return err
			}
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
