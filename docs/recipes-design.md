# From recipe text to cooking steps

Status: steps 1 and 2 are built, in [examples/recipes](../examples/recipes/README.md), with the results. Three things
differ from the plan: a step can have several actions, as in "peel and chop the onions"; `Needs` waits for step 4; and the
sentences are pieces of the text instead of patterns, so that nothing gets lost.

## Goal

A program takes the text of a recipe and returns short steps that someone, or a kitchen device, can follow one by one. Each
step has one action, its ingredients and amounts, its tool, time and temperature, and the steps it depends on.

> Preheat the oven to 180 °C. Fold the sifted flour into the beaten eggs, then bake for 25 minutes.

| Step | Instruction                          | Needs   |
|------|--------------------------------------|---------|
| 1    | Preheat the oven to 180 °C.          |         |
| 2    | Sift the flour.                      |         |
| 3    | Beat the eggs.                       |         |
| 4    | Fold the flour into the eggs.        | 2, 3    |
| 5    | Bake for 25 minutes in the oven.     | 1, 4    |

## Approach

We find what the recipe says, and do not let a model write freely. So amounts, times and temperatures always come from
the text. The networks can miss or confuse something, but they cannot invent an ingredient.

| Part                                                               | Done by                                      |
|--------------------------------------------------------------------|----------------------------------------------|
| 1. Split the text into sentences and words                         | Go code                                      |
| 2. Turn each word into numbers that depend on its sentence         | all-MiniLM-L6-v2, in `gonet/onnx`            |
| 3. Label the words: action, food, tool, time, amount, state        | a gonet network                              |
| 4. Link them: what each action uses, and which action comes next   | a gonet network that scores pairs            |
| 5. Order the steps, and write them                                 | Go code with sentence patterns               |

**The order of the text stays the order of the steps,** unless a sentence says otherwise, such as "the sifted flour".
Links only say what a step needs. A wrong link then gives a wrong hint, but does not mix up the whole recipe.

## What we measured

We trained prototypes of parts 3 and 4 on the
[English Recipe Flow Graph Corpus](https://github.com/yamakata/recipe_dataset): 300 recipes with 38,000 words, in which
people labeled words and links. The networks learned from 195 recipes, 45 were for validation, and we tested on the other
60. These are averages of five random splits, with the lowest and highest:

| Question                                                 | Simple rule | gonet network        |
|----------------------------------------------------------|-------------|----------------------|
| Are the label and both ends of a phrase right? (F1)      |             | 0.83 (0.81–0.85)     |
| Does a phrase link to the right one?                     | 0.63        | 0.77 (0.73–0.79)     |
| The same for actions only: which one comes next?         | 0.47        | 0.62 (0.56–0.65)     |

The rule links each action to the next one, and everything else to the action before it in the same sentence.

- **Labels** are best for actions and times (0.89), foods (0.86) and tools (0.81). Amounts (0.67) and states such as
  "golden" (0.64) are worse; the corpus has few amounts, because it leaves out the list of ingredients.
- **MiniLM helps with labels:** 0.81 instead of 0.78 on one split. For links, it made no difference. Later, we found that
  more inputs for the spelling help more: [the version for phones](../examples/recipes/phone/README.md) gets 0.85 without
  MiniLM, and 0.86 with it.
- **Training** takes 3 to 9 seconds for each network on an Apple M1 Max.
- **We measured links on correct labels.** With labels from the network, they will be worse.

**What this means:** labels are good enough to be useful. Links are not good enough to trust alone: a recipe has about 15
links between actions, so almost every recipe would have some wrong. A first version should show labels and steps in the
order of the text, and mark links that the network is unsure about.

## Data

| Dataset                                                                                   | What it has                              | License                                |
|-------------------------------------------------------------------------------------------|------------------------------------------|----------------------------------------|
| [English Recipe Flow Graph Corpus](https://github.com/yamakata/recipe_dataset)            | 300 recipes with labels and links        | none named; "available for research use" |
| [TASTEset](https://github.com/taisti/TASTEset)                                            | lists of ingredients with labels         | MIT                                    |
| [New York Times ingredients](https://github.com/nytimes/ingredient-phrase-tagger)         | more than 100,000 labeled ingredient lines | Apache 2.0                           |

Only the first one has labeled instructions and links. The authors say on
[their website](https://www.yyl.itc.u-tokyo.ac.jp/resources.html) that it is for research use. Without a license, we can measure with it,
but must not put it or networks trained on it into this repository, and nobody should use them in a product. There are two
ways out:

1. **Ask the authors** for a license that allows it.
2. **Label our own recipes.** Recipes that we write ourselves, or old cookbooks without copyright, have no such problem. The
   network proposes labels, and a person corrects them. We would start with 100 recipes, and measure whether more help.

The other two are for the list of ingredients, where most amounts are.

## Output

```go
type Step struct {
	Number      int
	Action      string   // "fold"
	Foods       []Amount // what it uses, with amounts if the recipe has them
	Tool        string
	Time        string // as in the text, such as "25 minutes"
	Temperature string
	Until       string // such as "golden"
	Needs       []int  // numbers of earlier steps
	Text        string // "Fold the flour into the eggs."
	Source      string // the sentence it comes from
	Unsure      bool   // the networks were not confident
}
```

`Source` lets people check every step. The program also returns warnings, for example for an ingredient that no step uses.

## Goals

| Measured on recipes that the networks never saw                        | First version | Later |
|------------------------------------------------------------------------|---------------|-------|
| labels, F1                                                             | 0.83          | 0.90  |
| links to the right phrase, with labels from the network                | measure it    | 0.80  |
| steps that a person calls correct and complete                         | measure it    | 90%   |
| amounts, times and temperatures that are not in the text               | none          | none  |

The third one counts most. We will check the steps of 50 recipes by hand, and publish the result either way.

## Steps

1. **Labels:** `examples/recipes` marks actions, foods, tools, times and amounts in a text. Tests use a few recipes that we
   write ourselves.
2. **Steps in the order of the text,** with sentence patterns and `Source`. The first check by hand.
3. **Ingredient lists,** to add amounts to the steps.
4. **Links and `Needs`,** once enough recipes are labeled.

It stays an example. gonet itself needs no changes for it.

## Letting a model write

We also tested a model that writes text: flan-t5-small, with 77 million weights, in a copy of `gonet/onnx`.

- **It runs, after small additions.** Seven simple operators were missing: `Abs`, `Greater`, `Less`, `LessOrEqual`, `Min`,
  `Neg` and `Range`. With them, it wrote exactly the same text as `onnxruntime` for four inputs.
- **It is fast enough:** 54 word parts, about a paragraph, take 0.33 s on one core of an M1 Max, against 0.23 s with
  `onnxruntime`.
- **It is not useful as it is.** Asked for the steps of a recipe, it copied the text in one case. In another, it only answered
  "list of short steps". In a third, it left out the sugar and the cooling, and poured the flour instead of folding it.

To be useful, it would have to be trained on thousands of recipes with good steps. That needs Python, since gonet cannot
train transformers. We found no such dataset yet. `gonet/wordpiece` also cannot split text for this model, which uses
Unigram.

So we recommend the approach above. Later, a trained model could rewrite single steps in nicer words, with a check that all
amounts and times are still there.
