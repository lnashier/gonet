# Turning text into numbers for language models

Status: built, as described here.

## Goal

The `onnx` package runs language models, but they take numbers, not text. A text must first be split into the word parts
that the model knows, and each part replaced by its number. Today, users copy a small version for English from [our
example](../examples/embeddings/wordpiece.go). We want this in the SDK: correct for every language that a model
supports, with no dependencies.

If the conversion differs from the one in training, a model still answers, but worse, and without any error. So the
results must be the same as those of the original, `tokenizers` by Hugging Face.

## Which models it covers

There are several ways to split text. We read the settings of 15 popular models:

| Method        | Models                                                                                                       |
|---------------|--------------------------------------------------------------------------------------------------------------|
| **WordPiece** | all-MiniLM-L6-v2, all-mpnet-base-v2, bge-small, gte-small, mxbai-embed-large, nomic-embed-text-v1.5, ms-marco-MiniLM, DistilBERT, and bert-base: uncased, cased and multilingual |
| Unigram       | multilingual-e5-small                                                                                        |
| BPE           | RoBERTa, ModernBERT, CLIP                                                                                    |

WordPiece covers 11 of the 15, including all four models that we tested, so we build only that. The others return
`ErrUnsupported` with the name of the method, and could follow later behind the same API.

## API

A new package, `gonet/wordpiece`:

```go
words, err := wordpiece.LoadFile("tokenizer.json") // comes with the model
if err != nil {
	return err
}
batch, err := words.Encode(256, "How do I reset my password?", "Where is my parcel?")
if err != nil {
	return err
}
outputs, err := model.Run(ctx, map[string]onnx.Tensor{
	"input_ids":      onnx.Ints(batch.IDs, batch.Shape...),
	"attention_mask": onnx.Ints(batch.Mask, batch.Shape...),
	"token_type_ids": onnx.Ints(batch.Types, batch.Shape...),
})
```

```go
// Load and LoadFile read a tokenizer.json file.
func Load(r io.Reader) (*Tokenizer, error)
func LoadFile(name string) (*Tokenizer, error)

// Encode converts texts into one batch. It cuts texts after limit word parts,
// and fills up shorter ones to the longest.
func (t *Tokenizer) Encode(limit int, texts ...string) (Batch, error)

// EncodePairs does the same for pairs, such as a question and a possible answer.
func (t *Tokenizer) EncodePairs(limit int, pairs ...[2]string) (Batch, error)

// Part returns the word part with a number, for models that label words.
func (t *Tokenizer) Part(id int64) string

type Batch struct {
	IDs, Mask, Types []int64
	Shape            []int  // texts, and word parts of each
	Cut              []bool // whether each text was longer than the limit
}
```

- **The limit is required,** because the files are not reliable. For all-MiniLM-L6-v2, `tokenizer.json` says 128, a
  second file says 512, and we use 256 in the example. `Cut` shows when text was lost.
- **Any number of goroutines** can use one `Tokenizer`.
- **Errors** are those of `gonet`. Any text can be converted, also one that is not valid UTF-8.

## How it works

1. **Clean up:** remove control characters, put spaces around Chinese characters, and depending on the model, make
   letters lower case and remove accents.
2. **Split** at spaces and punctuation.
3. **Look up** the longest known part from the left, again and again. A word that cannot be built from known parts
   becomes "unknown".
4. **Add markers** for the start and end of a text, as the file says. They differ between models: MPNet has others than
   BERT.

**Accents are the only hard part.** Go's standard library cannot take "é" apart into "e" and its accent; that is in
`golang.org/x/text`, which would be our first dependency. We only need part of it: about 2,040 characters that contain
an accent or similar mark, and a short formula for Korean. We generate this table once and keep it as a Go file, which
takes 15 KB.

## One deliberate difference

If a text contains `[SEP]` or another marker, the original treats it as a real one. A user of your service could change
how the model reads a text that way. We treat it as ordinary characters.

## Not part of this

- **Unigram and BPE,** for the models listed above.
- **The position of each part in the text,** which programs that mark names in a text need. It can be added later
  without changing the rest.
- **Turning outputs into one vector per text,** as our search example does. It takes about ten lines and depends on the
  model.

## How we test

- **Against the original:** the same numbers for text in many languages, unusual Unicode and random characters, with
  four models: uncased, cased, multilingual and MPNet. This needs a temporary Python setup, and about 4 MB of
  `tokenizer.json` files that stay out of git.
- **In the repository:** a small list of words with expected results, and a fuzz test that no text causes a crash.
- **Speed:** a short text should take less than 50 µs, about 1% of the time of the smallest model.

**Results:** for all four models, 188,000 texts and 3,000 pairs give the same numbers as `tokenizers`
1.0.1. The texts include every character that Unicode defines. The exceptions are texts with markers, as intended, and
about 440 rare marks and invisible characters, mostly newer additions to Unicode. A short text takes 2 µs on an Apple M1 Max.

## Build order

1. Load the file, convert English text, build batches.
2. All of Unicode: the table for accents, Korean and Chinese.
3. Pairs, comparison with the original, documentation. The search example then uses the package.

## Decisions

1. **A package of its own.** `gonet/wordpiece` has no connection to ONNX, and programs that don't need it
   don't include it.
2. **Markers are ordinary text,** for the safety of services.
