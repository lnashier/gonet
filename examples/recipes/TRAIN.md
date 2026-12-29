# How we train the recipe networks

This guide shows how to train a network with gonet for a task that does not look like a table of numbers: finding the
actions, foods and times in the text of a recipe. We do it twice:

- **[With a language model](README.md)** that has read a lot of English, and a gonet network on top of it.
- **[For phones](phone/README.md)**, with a gonet network alone. Its file has 75 KB.

You need to know Go, but nothing about neural networks. To run the commands, download the data first, as the two guides
above describe.

1. [Turn the problem into choices](#1-turn-the-problem-into-choices)
2. [Prepare the data](#2-prepare-the-data)
3. [Turn words into numbers](#3-turn-words-into-numbers)
4. [Create the network](#4-create-the-network)
5. [Train it](#5-train-it)
6. [Use it](#6-use-it)
7. [Save it](#7-save-it)
8. [Measure it](#8-measure-it)
9. [Try it yourself](#9-try-it-yourself)

## 1. Turn the problem into choices

A gonet network takes a list of numbers, always of the same length, and returns another one. It cannot read a text, and it
cannot write one. But it can choose, so we ask one simple question for each word: **what is this word?**

```
Fry   gently  in  2    tablespoons  of  olive  oil  for  5    minutes  until  soft  .
Ac-B  O       O   Q-B  Q-I          O   F-B    F-I  O    D-B  D-I      O      Sf-B  O
```

`Ac` is an action, `Q` an amount, `F` a food, `D` a time and `Sf` a state of food. `B` marks the beginning of a phrase, `I`
the words inside of it, and `O` all words outside. There are ten kinds of phrases, so the network chooses between 21
labels.

Everything after that is [ordinary Go code](cooking/steps.go): it cuts a sentence before "then bake", for example. We could
have trained a network for that too, but rules are easier to test, and they cannot invent anything.

**Use a network only for the part that you cannot write down as rules.**

### A first network

This complete program learns to tell "chopping" from "chopped". It uses the same steps as the real ones:

```go
package main

import (
	"context"
	"fmt"
	"hash/fnv"
	"log"

	"github.com/lnashier/gonet"
)

const size = 200

// numbers switches on a few of 200 inputs, chosen by the beginning and the end
// of the word.
func numbers(word string) []float64 {
	input := make([]float64, size)
	for _, piece := range []string{word, "^" + word[:2], word[len(word)-2:] + "$"} {
		h := fnv.New32a()
		h.Write([]byte(piece))
		input[h.Sum32()%size] = 1
	}
	return input
}

func main() {
	classes := []string{"doing", "done"} // chopping, chopped
	words := [][]string{
		{"chopping", "baking", "stirring", "frying", "mixing", "peeling"},
		{"chopped", "baked", "stirred", "fried", "mixed", "peeled"},
	}
	var data gonet.Dataset
	for class, list := range words {
		for _, word := range list {
			data.Inputs = append(data.Inputs, numbers(word))
			data.Targets = append(data.Targets, gonet.OneHot(class, len(classes)))
		}
	}
	nn, err := gonet.New(gonet.Config{
		Inputs: size,
		Layers: []gonet.Layer{{Size: 8, Activation: gonet.ReLU}, {Size: len(classes), Activation: gonet.Softmax}},
		Seed:   1,
	})
	if err != nil {
		log.Fatal(err)
	}
	if _, err := nn.Fit(context.Background(), data, gonet.TrainConfig{
		Loss: gonet.CrossEntropy, Optimizer: gonet.Adam{LearningRate: 0.01}, Epochs: 100, Seed: 1,
	}); err != nil {
		log.Fatal(err)
	}
	for _, word := range []string{"grating", "grated"} { // not in the training data
		output, err := nn.Predict(numbers(word))
		if err != nil {
			log.Fatal(err)
		}
		best := gonet.Argmax(output)
		fmt.Printf("%s: %s, %.0f%% sure\n", word, classes[best], 100*output[best])
	}
}
```

```
grating: doing, 94% sure
grated: done, 100% sure
```

It has never seen "grating" or "grated". Nobody told it to look at the ending either: it found out that this helps. The
recipe networks do the same with 21 labels and 25,000 words.

## 2. Prepare the data

The [corpus](README.md#the-data) has 300 recipes in which people labeled 38,000 words. [corpus.go](corpus/corpus.go) reads
them into `cooking.Recipe`, and one line divides them:

```go
training, validation, testing, err := gonet.Split(recipes, 0.15, 0.2, seed)
```

| Part       | Recipes | What for                                                    |
|------------|---------|-------------------------------------------------------------|
| training   | 195     | the network learns from them                                |
| validation | 45      | to decide when to stop, and which settings are best         |
| testing    | 60      | to measure the result once, at the end                      |

**Split recipes, not words.** Words of one recipe are alike. If some were in training and others in testing, the network
could remember the recipe, and the results would look better than they are.

## 3. Turn words into numbers

This step decides more about the result than any other. The two versions differ mainly here.

### Spelling, in both versions

Words that look alike often have the same role: "chopped", "sliced" and "diced" all end in "ed". So we cut each word into
pieces: the whole word, its first one to three letters and its last one to three. For "beaten":

```
w:beaten   ^b  ^be  ^bea   n$  en$  ten$
```

A hash turns each piece into a position in a list, and we write a 1 there. All other positions stay 0. So there is no
dictionary to store, and unknown words work as well. Different pieces can get the same position; with a long list, that
happens rarely. Three more positions say whether the word has capital letters or digits, or is a punctuation mark. The
phone version also treats all digits alike, because 180 and 200 have the same role.

The network also gets the spelling of the words next to it. Otherwise it could not tell "**brown** the onions" from "until
**brown**".

### The language model, in the first version

all-MiniLM-L6-v2 has learned from a very large amount of text which words are used alike. It turns each word into 384
numbers that depend on the whole text around it. The package `gonet/onnx` runs it:

```go
outputs, err := model.Run(ctx, map[string]onnx.Tensor{
	"input_ids":      onnx.Ints(batch.IDs, batch.Shape...),
	"attention_mask": onnx.Ints(batch.Mask, batch.Shape...),
	"token_type_ids": onnx.Ints(batch.Types, batch.Shape...),
})
```

`batch` comes from the package `gonet/wordpiece`, which cuts text into the parts that the model knows. A long word can have
several parts, so [language.go](language.go) takes their average.

**We do not train the language model.** gonet cannot do that, and we do not need it. We compute its numbers once for all
recipes, and add them to the input of our own network. This is a common way to use a large model with little data.

### The label before, in the phone version

After "2" as an amount, "tablespoons" probably belongs to it. So the phone version also gets the label of the word before,
as 21 numbers of which one is 1.

In training, this is the correct label from the corpus. Later, it is the label that the network chose itself, which can be
wrong. This works well as long as most labels are right.

### Together

|                                 | With a language model   | For phones                |
|---------------------------------|-------------------------|---------------------------|
| Spelling of one word            | 201 numbers             | 1,601 numbers             |
| Words                           | itself, 2 on each side  | itself, 1 on each side    |
| From the language model         | 384                     | –                         |
| Label of the word before        | –                       | 21                        |
| **Inputs of the network**       | **1,389**               | **4,824**                 |
| Code                            | [network.go](network.go) | [features.go](tiny/features.go) |

One number of each word is for places outside of the sentence, before the first word and after the last.

## 4. Create the network

This is the network for phones:

```go
nn, err := gonet.New(gonet.Config{
	Inputs: 4824,
	Layers: []gonet.Layer{
		{Size: 16, Activation: gonet.ReLU},
		{Size: 21, Activation: gonet.Softmax},
	},
	Seed: seed,
})
```

- **The first layer** has 16 nodes. Each one adds up all inputs, multiplied by its own weights. In training, each becomes a
  detector for something that helps, as the ending did above. `ReLU` turns negative sums into 0, so that a node can stay
  silent.
- **The last layer** has one node for each label. `Softmax` turns them into shares that add up to 1, such as 0.9 for "food".
- **The seed** decides the random starting weights. The same seed gives the same network again.

The network has 78,000 weights. The version with the language model has 128 nodes in the first layer, and 181,000 weights.

**Start small.** More nodes can learn finer differences, but also remember the training data by heart.

## 5. Train it

A `gonet.Dataset` has an input and a target for each word. The target is what the last layer should return: 1 for the
correct label, and 0 for the others.

```go
d.Inputs = append(d.Inputs, input)
d.Targets = append(d.Targets, gonet.OneHot(label, 21))
```

Both versions train with the same settings:

```go
result, err := nn.Fit(ctx, training, gonet.TrainConfig{
	Loss:       gonet.CrossEntropy,
	Optimizer:  gonet.Adam{LearningRate: 0.001, WeightDecay: 0.01},
	Epochs:     30,
	BatchSize:  64,
	Seed:       seed,
	Validation: &validation,
	Patience:   3,
})
```

`Fit` shows the network 64 words, compares its answers with the targets, changes all weights a little, and goes on with the
next 64. Once it has seen all words, an epoch is over.

| Setting                | What it does                                                                               |
|------------------------|--------------------------------------------------------------------------------------------|
| `CrossEntropy`         | measures how wrong an answer is; use it with `Softmax` to choose one of several classes    |
| `LearningRate`         | how far to change the weights each time: too high and it jumps around, too low and it crawls |
| `WeightDecay`          | pulls all weights towards 0, so that the network does not rely on rare details             |
| `Validation`           | words to measure the network on after each epoch, but not to learn from                    |
| `Patience`             | stops after 3 epochs without progress on these words                                       |

`Fit` keeps the weights of the best epoch, not of the last one:

```
$ go run ./phone train
Trained on 195 recipes in 2.9s; best of 11 epochs is 8
```

You can watch it with `OnEpoch`. Lower is better:

| Epoch                       | 1    | 2    | 4    | 6    | **8**    | 10   | 11   |
|-----------------------------|------|------|------|------|----------|------|------|
| Loss on training recipes    | 1.14 | 0.43 | 0.23 | 0.16 | 0.13     | 0.10 | 0.09 |
| Loss on validation recipes  | 0.55 | 0.36 | 0.28 | 0.26 | **0.25** | 0.26 | 0.26 |

After epoch 8, the network still got better on its training recipes, but no longer on others. This is called overfitting,
and `Validation` with `Patience` is the simplest protection from it.

**Memory:** `Dataset` holds every number, also the zeros. The phone version needs about 1 GB for that in training, but
only about 1 MB later.

## 6. Use it

`Predict` returns the 21 shares for one word, and `Argmax` the position of the largest:

```go
output, err := nn.Predict(input)
if err != nil {
	return err
}
label := cooking.LabelNames[gonet.Argmax(output)]
```

- **The version with the language model** labels each word on its own. So it can use `PredictBatch` for a whole sentence.
- **The phone version** goes from left to right, because each word needs the label of the one before. It also skips labels
  that make no sense, such as the inside of a food after a time. See `Label` in [model.go](tiny/model.go).

**The shares tell you more than the label.** If the network is not sure whether a word is an action, we mark the step with
"not sure". A program could show such steps to a person.

**Prepare inputs in the same way as in training.** Both versions use one function for both. If they differ, there is no
error, only bad answers.

## 7. Save it

With the language model, one line is enough, and `gonet.LoadFile` reads the file again:

```go
err := nn.SaveFile("bin/labels.json")
```

This file has all digits of every weight, as text. For phones, [file.go](tiny/file.go) makes it smaller:

1. It rounds each weight to one of 255 steps, which fits into one byte. The steps depend on the largest weight of the node.
2. It compresses the result.

To open the file, it does the opposite, and gives the network to `gonet.Load`. This is code of the example, not of gonet.
Together with choosing the labels one after the other, it costs about 0.005 of the score below.

`Train` returns a network that has been through this, so that we measure what the phone gets.

## 8. Measure it

```shell
go run ./phone test
go run . test
```

**Do not only count correct words.** Half of all words are `O`, so a program that always answers `O` gets 49% right and is
useless. We count phrases instead. "Olive oil" is right only if both words are found, and nothing else. The score, F1, is 1
if all phrases are found and no wrong ones.

**Do not trust a single run.** Another split of the recipes or another seed changes the score by up to 0.04. So we compare
averages of five:

| Network                                                                            | Weights | F1   |
|------------------------------------------------------------------------------------|---------|------|
| always `O`                                                                         | 0       | 0    |
| 128 nodes, spelling with 200 numbers, 2 neighbors                                  | 131,000 | 0.79 |
| **the same, with the language model** (first version)                              | 181,000 | 0.83 |
| 32 nodes, and the label before instead of the language model                       | 34,000  | 0.81 |
| 16 nodes, 1 neighbor, spelling with 400 numbers                                    | 20,000  | 0.83 |
| **the same, spelling with 1,600 numbers** (for phones)                             | 78,000  | 0.85 |
| the same, with the language model                                                  | 84,000  | 0.86 |

What we learned from it:

- **Better inputs beat a larger network.** 16 nodes with a good spelling do better than 128 with a poor one.
- **Try the simple way first.** We started with the language model, and later found that we hardly need it.
- **A language model still helps with words that are rare in the training data.** It knew what "beaten" means, while the
  phone version had seen it before a food in a handful of sentences only. With recipes from other websites, this could
  matter more. We have not measured that.

**Look at the results, too.** We also read the steps of 30 recipes. No score would have told us that "sift the flour and
cocoa" was cut in two.

## 9. Try it yourself

- **Change a setting** in [tiny/model.go](tiny/model.go) or [tiny/features.go](tiny/features.go), such as the 16 nodes or the
  1,600 numbers. Then train and test again with `-seed` 1 to 5, and compare the averages. Choose by the validation recipes,
  and use the test recipes only at the end.
- **Use your own recipes.** `tiny.Train` takes a list of `cooking.Recipe`. For each word, set `Text` and `Label`. Labels must
  be among `cooking.LabelNames`.
- **Use other labels.** For invoices or support requests, change `LabelNames` and write your own code for what happens with
  the labels. The features and the training can stay the same.

How much data do you need? We have 25,000 labeled words for training. Common kinds such as actions, with thousands of
examples, get 0.91. Amounts, with a few hundred, get 0.69. So label more of what matters to you.

**If it does not learn:**

| What you see                                    | What to check                                                            |
|-------------------------------------------------|--------------------------------------------------------------------------|
| bad scores on training and test recipes         | the inputs: could a person choose the label from what the network sees? |
| good on training recipes, bad on others         | more data, fewer nodes, more `WeightDecay`                               |
| `ErrDiverged`                                   | a lower `LearningRate`                                                   |
| good in the test, bad in your program           | whether both prepare the inputs in the same way                          |

## Which part does what

| Task                                  | Where                                                                          |
|---------------------------------------|--------------------------------------------------------------------------------|
| Divide the recipes                    | `gonet.Split`                                                                  |
| Run the language model                | `onnx.LoadFile`, `Model.Run` and `wordpiece.LoadFile`                          |
| Turn words into numbers               | the example: [network.go](network.go), [tiny/features.go](tiny/features.go)    |
| Create and train the network          | `gonet.New`, `gonet.OneHot`, `Network.Fit`                                     |
| Choose labels                         | `Network.Predict`, `Network.PredictBatch`, `gonet.Argmax`                      |
| Save and load                         | `Network.SaveFile`, `gonet.LoadFile`; for phones also [tiny/file.go](tiny/file.go) |
| Score, and turn labels into steps     | the example: [cooking/labels.go](cooking/labels.go), [cooking/steps.go](cooking/steps.go) |

The [README of gonet](../../README.md) explains these functions for other kinds of data.
