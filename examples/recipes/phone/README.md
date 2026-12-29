# Cooking steps on a phone

This is the [recipe example](../README.md) with a model that fits on phones: **75 KB instead of 94 MB**. It finds the same
kinds of words slightly better, needs no language model, and takes about a millisecond for a short recipe.

## Run it

```shell
cd examples/recipes
go run ./phone download
go run ./phone train
go run ./phone steps recipe.txt
```

This downloads 0.5 MB: 300 recipes with labeled words. Read [who may use them](../README.md#the-data) first. Training takes
about 3 seconds on an Apple M1 Max, and about 1 GB of memory. The model is in `bin/tiny.model`.

[TRAIN.md](../TRAIN.md) explains step by step how the training works.

## Results

|                                                    | With a language model | For phones |
|----------------------------------------------------|-----------------------|------------|
| Files of the models                                | 94 MB                 | **75 KB**  |
| Label score (F1), average of five random splits    | 0.83                  | **0.85**   |
| – actions                                          | 0.89                  | 0.91       |
| – foods                                            | 0.86                  | 0.87       |
| – times                                            | 0.89                  | 0.90       |
| – tools                                            | 0.82                  | 0.84       |
| – amounts                                          | 0.66                  | 0.69       |
| – states of food, such as golden                   | 0.63                  | 0.67       |
| Wrong steps, in the same 30 test recipes           | 7 of 363              | 7 of 363   |

With this model, one more instruction ended up as a note instead of a step.

On one core of an Apple M1 Max:

- **Time:** 25 to 40 ms to open the model, then 1 ms for `recipe.txt` and 3 ms for a recipe with 190 words.
- **Memory:** the model takes about 1 MB, and the whole program 16 MB.
- **Size of the code:** an Android program with this package has 3.3 MB, of which Go itself needs 1.8 MB.

**We have not run it on a phone yet.** We compiled it for Android, but expect a phone to take longer than an M1 Max.

## Why it can be so small

We first expected to lose accuracy without the language model. Three changes made up for it:

| Model                                                                  | Weights | F1   |
|------------------------------------------------------------------------|---------|------|
| the network of the other example, without the language model           | 131,000 | 0.79 |
| 32 nodes instead of 128, and the label of the word before as an input  | 34,000  | 0.81 |
| 16 nodes, one neighbor on each side, and 400 numbers for the spelling  | 20,000  | 0.83 |
| **the same with 1,600 numbers for the spelling**                       | 78,000  | 0.85 |

- **The spelling matters most.** Each word switches on a few of these numbers. With only 200 of them, different words often
  shared one.
- **The label of the word before** helps with phrases such as "2 tablespoons".
- **A language model still helps, but little:** with it, the last network gets 0.86.
- **One byte for each weight** instead of eight. Together with a simpler way to choose the labels, one after the other,
  this lowers the score by about 0.005.

We chose the settings on the validation recipes. All scores are averages of five splits.

## Use it in an app

The package [`tiny`](../tiny) only needs gonet and the standard library. Two functions are enough:

```go
model, err := tiny.Open(file) // the content of tiny.model
if err != nil {
	return err
}
steps, err := model.Steps(text) // JSON, a list of cooking.Step
```

They only use bytes and text, so that tools such as [gomobile](https://pkg.go.dev/golang.org/x/mobile/cmd/gomobile) can
make a library for Swift or Kotlin from the package. Such tools need cgo and the tools of Apple or Android, but gonet does
not. Everything runs on the phone, so recipes never leave it.

Do not publish an app with a model that was trained on these recipes before you have
[asked their authors](../README.md#the-data).
