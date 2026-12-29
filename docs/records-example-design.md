# An example with real records

Status: built, in [examples/bank](../examples/bank/README.md), with the results. Two things differ from the plan: the
month is not used, because the training data only has calls from May to November, and `score` prints a score instead of a
probability, because customers bought much more often later.

## Goal

Real projects start with categories and missing values. Our only example with real tabular data, [fraud](../examples/fraud),
has neither, because its authors replaced the columns by anonymous numbers. We want an example that people can copy for
their own customers, orders or machines, and that tests `Encoder` on data we did not make up.

## The data

We looked at public datasets with categories, missing values, a clear license and a real question:

| Dataset                          | Rows    | Missing values | License       | Verdict                                                     |
|----------------------------------|---------|----------------|---------------|-------------------------------------------------------------|
| **Bank Marketing** (UCI)         | 45,211  | yes            | CC BY 4.0     | **our choice**                                              |
| Adult (UCI)                      | 48,842  | yes            | CC BY 4.0     | predicts income partly from race and sex; a poor example    |
| Diabetes 130-US Hospitals (UCI)  | 101,766 | yes            | CC BY 4.0     | medical decisions need more care than an example can give   |
| Automobile (UCI)                 | 205     | yes            | CC BY 4.0     | too small to say anything reliable                          |
| House sales in King County       | 21,613  | not checked    | CC0           | predicts a price, but has mostly numbers                    |
| Ames Housing                     | 2,930   | yes            | unclear       | the pages we found name no exact license                    |

[Bank Marketing](https://archive.ics.uci.edu/dataset/222/bank+marketing) comes from S. Moro, P. Rita and P. Cortez. A
Portuguese bank called its customers between 2008 and 2010 to sell a savings product. **The question:** whom should the bank
call first?

| Columns                                                        | How we use them                                             |
|----------------------------------------------------------------|-------------------------------------------------------------|
| job, marital status, education, type of phone                  | categories, some of them missing                            |
| loans, housing loan, past default                              | yes or no, as categories                                    |
| result of the last campaign                                    | category, missing for people who were never called before    |
| age, balance, number of calls                                  | numbers                                                     |
| days since the last campaign                                   | number, missing for people who were never called before      |
| month                                                          | category, if it helps on the validation data                |
| **length of the call**                                         | **left out**                                                |

**The length of the call is a trap.** It predicts the result very well, but nobody knows it before the call. The authors
warn about it, and analyses use it anyway. The example will show how much better the numbers look with it, and
explain why they are worthless.

## What it does

The folder is `examples/bank`, a module of its own with the standard library and gonet only:

```shell
go run . download            # to bin/, which git ignores, with a checksum
go run . train               # trains, and shows results on the validation data
go run . test                # shows results on the test data
go run . score '{"job": "student", "age": 24, "balance": 900}'
```

`score` takes a JSON object with some columns left out, and answers with a probability. It is where users see that
one saved file holds the encoder and the network.

## How we measure

- **Split by time.** The authors say that the rows are in the order of the calls. The oldest 60% are for training, the next
  20% for validation and the newest 20% for the test, as in real use.
- **The financial crisis falls into these years,** so the newest customers may behave differently. We will publish how much
  worse the test gets than the validation. If the split by time leaves nothing to learn, we will say so, and show a random
  split next to it.
- **The result in plain words:** if the bank can call only one in ten customers, how many of the buyers does it reach?
  Calling at random reaches 10%. Next to it, we show `AveragePrecision` and `ROCAUC`.
- **Comparison** with logistic regression and gradient boosting from scikit-learn, on the same split and with ten
  seeds. On tables like this one, boosting often wins. We will publish the result either way, as for fraud.

## Steps

1. The first two steps of [the design for records](records-design.md): more types, and `PredictRecords`.
2. Reading, splitting and training, with tests on a few made-up rows, so that CI needs no download.
3. The comparison with scikit-learn, in a temporary Python environment.
4. The guide, and links to it from the README and the fraud example.

The dataset stays out of git. Its license asks us to name the authors, which the guide will do.
