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

type file struct{ name, path, sum string } // with the SHA-256

type download struct {
	name, repository string // on Hugging Face, at a fixed revision
	megabytes        int
	files            []file
}

func model(path, sum string) []file { return []file{{"model.onnx", path, sum}} }

var downloads = []download{
	{"mobilenetv4", "onnx-community/mobilenetv4_conv_small.e2400_r224_in1k/resolve/3ba07f12712fa58fd6b3d661f9909c9e332c5005", 15, []file{
		{"model.onnx", "onnx/model.onnx", "ca5b8dbf490f54e83c5d72f787821565447ea94347935f6b834cf0a4af0e8d37"},
		{"preprocessor_config.json", "preprocessor_config.json", "21bb2bccbd790ded22ca9ac77758578bae4d90d8fc578a612097bd38e9d40b2f"},
		{"config.json", "config.json", "ae99506e66f8e19bc73809e5b4c3ae31fc7c2bca53752dc7cb89c1e47831a335"},
	}},
	{"efficientnet", "onnxmodelzoo/efficientnet-lite4-11/resolve/71b3b982b19034d26f84e5a13eff7b08793cd631", 52,
		model("efficientnet-lite4-11.onnx", "d111689907c06eea7c82e4833ddef758da6453b9d4cf60b7e99ca05c7cbd9c12")},
	{"resnet50", "Xenova/resnet-50/resolve/a16f29143f08c4e5c5a4a89f6f185d8edac4b6af", 102,
		model("onnx/model.onnx", "7e6fd9fa712c93139c2dab22fe109232d9fb760e3ddea117110f72de9d4f665a")},
	{"yolos", "Xenova/yolos-tiny/resolve/4c9a10a995f309a4183e74e0f5e9963418e7462d", 26,
		model("onnx/model.onnx", "0dbdd37573fb6b6ed836aa980ab729c81b659deec900799f37b6a09a57762e88")},
	{"dinov2", "Xenova/dinov2-small/resolve/c2bb04a51fab207c420665f1946016107bffc701", 88,
		model("onnx/model.onnx", "83141175ec78b4ff9a2bb58a4c7c264ba0054d1c2e122e5a8114b79a8d4179ea")},
	{"vit", "Xenova/vit-base-patch16-224/resolve/66fef688e8dbe77dd9d5aa256353f9ad8b0ef799", 347,
		model("onnx/model.onnx", "4bafe23c7e2650856449a792eafcc1d3bab4a2f41bcf58c9f3eac99d98719fcc")},
}

// runDownload downloads models, or the one for recognizing photos if none is
// named.
func runDownload(args []string) error {
	if len(args) == 0 {
		args = []string{"mobilenetv4"}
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
		for _, f := range d.files {
			if err := fetch("https://huggingface.co/"+d.repository+"/"+f.path, filepath.Join(folder, f.name), f.sum); err != nil {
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
