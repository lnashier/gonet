package wordpiece_test

import (
	"fmt"
	"log"
	"slices"
	"strings"

	"github.com/lnashier/gonet/wordpiece"
)

// A tokenizer.json file with few words. Those of real models have about 30,000.
const smallFile = `{
	"normalizer": {"type": "BertNormalizer", "clean_text": true, "handle_chinese_chars": true, "lowercase": true},
	"pre_tokenizer": {"type": "BertPreTokenizer"},
	"post_processor": {"type": "BertProcessing", "cls": ["[CLS]", 2], "sep": ["[SEP]", 3]},
	"model": {"type": "WordPiece", "unk_token": "[UNK]", "vocab": {
		"[PAD]": 0, "[UNK]": 1, "[CLS]": 2, "[SEP]": 3, "where": 4, "is": 5, "my": 6, "parcel": 7, "##s": 8, "?": 9, "here": 10
	}}
}`

func Example() {
	words, err := wordpiece.Load(strings.NewReader(smallFile)) // or wordpiece.LoadFile("tokenizer.json")
	if err != nil {
		log.Fatal(err)
	}
	batch, err := words.Encode(16, "Where is my parcel?", "Parcels!")
	if err != nil {
		log.Fatal(err)
	}
	fmt.Println("shape:", batch.Shape)
	for text := range slices.Chunk(batch.IDs, batch.Shape[1]) {
		var parts []string
		for _, id := range text {
			parts = append(parts, words.Part(id))
		}
		fmt.Println(text, parts)
	}
	// Output:
	// shape: [2 7]
	// [2 4 5 6 7 9 3] [[CLS] where is my parcel ? [SEP]]
	// [2 7 8 1 3 0 0] [[CLS] parcel ##s [UNK] [SEP] [PAD] [PAD]]
}

func ExampleTokenizer_EncodePairs() {
	words, err := wordpiece.Load(strings.NewReader(smallFile))
	if err != nil {
		log.Fatal(err)
	}
	batch, err := words.EncodePairs(16, [2]string{"Where is my parcel?", "Here"})
	if err != nil {
		log.Fatal(err)
	}
	fmt.Println(batch.IDs)
	fmt.Println(batch.Types) // 1 for the second text
	// Output:
	// [2 4 5 6 7 9 3 10 3]
	// [0 0 0 0 0 0 0 1 1]
}
