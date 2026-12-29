# From recipe text to cooking steps

This example takes the text of a recipe apart, into short steps that you can follow one by one. A gonet network says which
words are actions, foods, tools, times and amounts, and ordinary Go code turns that into steps.

There is also [a version for phones](phone/README.md): 75 KB instead of 94 MB, without a language model, and slightly more
accurate. This one shows how to combine a language model with a network of your own.

[TRAIN.md](TRAIN.md) explains step by step how we train both.

## Run it

```shell
cd examples/recipes
go run . download
go run . train
go run . steps recipe.txt
```

This downloads 91 MB to `bin/`, which git ignores: the language model all-MiniLM-L6-v2, and 300 recipes with labeled
words. Read [who may use the recipes](#the-data) first. Training takes less than 10 seconds on an Apple M1 Max.

`recipe.txt` has sentences such as "Fold the sifted flour into the beaten eggs, then bake for 25-30 minutes until golden".
They become:

```
1. Preheat the oven to 180 °C.
2. Sift the flour. (implied)
3. Beat the eggs. (implied)
4. Fold the sifted flour into the beaten eggs.
5. Bake for 25-30 minutes until golden.
6. Peel and chop the onions.
7. Fry gently in 2 tablespoons of olive oil over medium heat until soft.
8. Once the onions are soft, stir in the garlic.
9. Season with salt.
10. Set aside.
   Note: They should not be brown.
11. Spread over the tart.
12. Let it cool before serving.
```

- **Implied** steps are only mentioned in the recipe, as in "the sifted flour".
- **Notes** are sentences without an action.
- **(not sure)** marks steps for which the network was in doubt about which words are actions.

`-json` prints each step with its actions, foods, tools, times, temperature, and the sentence that it comes from. Without a
file, `steps` reads the text from its input.

## Results

**Labels.** We trained on 195 recipes and tested on 60 others. These are averages of five random splits. F1 is 1 if exactly
the right phrases are found, with the right start and end:

| Phrases                         | F1   | Lowest–highest |
|---------------------------------|------|----------------|
| actions                         | 0.89 | 0.88–0.91      |
| times                           | 0.89 | 0.84–0.93      |
| foods                           | 0.86 | 0.84–0.88      |
| tools                           | 0.82 | 0.81–0.87      |
| amounts                         | 0.66 | 0.63–0.70      |
| states of food, such as golden  | 0.63 | 0.58–0.67      |
| **all**                         | 0.83 | 0.81–0.85      |

**Steps.** We read the steps of 30 test recipes that we had not looked at while writing the rules. Of 363 steps, 7 were
wrong, mostly because a sentence was cut in the wrong place, and 4 of these were marked as "not sure". We have fixed 2 of
the 7 since. About ten more had two actions that we would have separated.

These numbers are for recipes from one website, with only the instructions and one reader. Expect more mistakes with
other texts.

## How it works

1. **[text.go](cooking/text.go)** finds the instructions, and splits them into sentences and words.
2. **[language.go](language.go)** runs all-MiniLM-L6-v2 with `gonet/onnx`. It gives each word 384 numbers that depend on
   the words around it.
3. **[network.go](network.go)** has the network. For each word, it sees these numbers, and the spelling of the word and of two
   neighbors on each side. It has one hidden layer with 128 nodes, and chooses one of 21 labels.
4. **[steps.go](cooking/steps.go)** cuts sentences between two actions, for example at "then". It keeps together what belongs
   together: "peel and chop the onions", "grease or line the tin", and "once the onions are soft, add the garlic".

**No amount, time or temperature is invented,** because every step is a piece of the text. Only implied steps have a verb of
our own, from a list of 22. A test checks with 20,000 random sentences that no word is lost, whatever the labels are.

## Limits

- **It does not know what a step needs.** The steps are in the order of the text, although some could be done at the same
  time. We [measured](../../docs/recipes-design.md#what-we-measured) that a network finds the right links only in 62 to 77% of
  cases, which is not enough yet.
- **It skips the list of ingredients,** if there is a heading such as "Method" after it. So steps only have the amounts that
  the instructions repeat.
- **English only.**
- **Check the steps before a machine follows them.** Mistakes such as a missing "do not" would matter there.

## The data

The [English Recipe Flow Graph Corpus](https://github.com/yamakata/recipe_dataset) is by Yoko Yamakata, Shinsuke Mori and
John Carroll (LREC 2020). The recipes come from the website Allrecipes. The authors offer it
[for research use](https://www.yyl.itc.u-tokyo.ac.jp/resources.html), and name no license. So we do not include it or a
trained network here, and you should ask the authors before you use either in a product.

all-MiniLM-L6-v2 has the Apache 2.0 license. It is not part of gonet.
