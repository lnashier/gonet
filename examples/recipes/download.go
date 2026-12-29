package main

import (
	"context"
	"path/filepath"

	"recipes/corpus"
)

const modelURL = "https://huggingface.co/sentence-transformers/all-MiniLM-L6-v2/resolve/1110a243fdf4706b3f48f1d95db1a4f5529b4d41/"

// download fetches the corpus and the language model, at a fixed revision.
func download(ctx context.Context, folder string) error {
	if err := corpus.Download(ctx, folder); err != nil {
		return err
	}
	for _, f := range []struct{ path, sum string }{
		{"tokenizer.json", "be50c3628f2bf5bb5e3a7f17b1f74611b2561a3a27eeab05e5aa30f411572037"},
		{"onnx/model.onnx", "6fd5d72fe4589f189f8ebc006442dbb529bb7ce38f8082112682524616046452"},
	} {
		if err := corpus.Fetch(ctx, modelURL+f.path, filepath.Join(folder, filepath.Base(f.path)), f.sum); err != nil {
			return err
		}
	}
	return nil
}
