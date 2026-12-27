# Fraud scoring example: plan

Status: implemented; see [the results](../examples/fraud/README.md)

## Goal

Find out whether gonet holds up on real tabular data, compared with scikit-learn, and show the whole path: train a
model, save it, and score transactions in a Go service. We publish the result whichever way it goes.

It comes after [input scaling](v0.3-scaling-design.md), which it needs.

## Dataset

The credit card dataset by Worldline and the Machine Learning Group of ULB
([OpenML 1597](https://www.openml.org/d/1597)):

- 284,807 transactions from two days in September 2013, of which 492 are fraud (0.17%).
- 30 inputs: `Time`, `Amount`, and 28 anonymized values, `V1` to `V28`. No missing values.
- It can be downloaded without an account, and OpenML publishes an MD5 checksum to verify it.

The dataset is not copied into this repository. OpenML lists its licence only as "Public", so the example links to it
and gives the citation its authors ask for.

**Limits.** The inputs were already processed by the authors, so the example cannot show encoding of categories. Two days
are too short to show how fraud changes over time.

| Alternative | Why not |
|---|---|
| IEEE-CIS fraud (Kaggle) | Closer to reality, but needs an account, has many categories and missing values. A good second example once gonet has encoding. |
| PaySim | Simulated, so it says little about real data. |

## Method

**Split by time,** as in real use: train on the first 60%, use the next 20% for validation, and test on the last 20%.
Exact duplicate rows are removed first, so that the same transaction is not in two parts. A random split gives better
looking numbers, but mixes the future into the training data.

**Inputs.** `log1p(Amount)` and `V1` to `V28`, standardized on the training part. `Time` is left out: it counts seconds
since the first transaction, so test values are always outside the range seen in training.

**Models**

| Model | Purpose |
|---|---|
| gonet, 29–32–16–1, ReLU, Adam, early stopping | what we are testing |
| scikit-learn `MLPClassifier`, same layers and settings | like for like: is gonet's training correct? |
| scikit-learn `LogisticRegression` | is a network worth it at all? |
| scikit-learn `HistGradientBoostingClassifier` | what people would normally use; it may well win |

All models get the same rows and inputs. `MLPClassifier` picks its own random validation rows when stopping early, so the
script runs it one epoch at a time and applies gonet's stopping rule. Settings are chosen on the validation part only.
The test part is used once, at the end.

**Measures**

- **Average precision** is the main one. It summarizes how many of the highest-scored transactions are really fraud.
- **Frauds caught among the 100 highest scores,** which is what a review team would notice.
- **Time** to train, and to score one transaction.
- Not accuracy: a model that never reports fraud is right 99.8% of the time.

The test part has only around a hundred frauds or fewer, so differences can be luck. Each network is trained with 10
seeds, and the results give the mean and the range, plus a bootstrap interval for the difference between gonet and
`MLPClassifier`.

## What counts as success

- gonet's average precision is on par with `MLPClassifier`: the interval for the difference includes 0, or favours gonet.
  If gonet is clearly worse, we look for the bug before anything else.
- Scoring one transaction in Go takes less than 10 microseconds.
- Gradient boosting winning is not a failure. The README then says so.

## What gets built

```
examples/fraud/
  README.md         how to run it, results, limits
  go.mod            depends on gonet only
  main.go           commands: train, test, serve
  data.go           reads the dataset, removes duplicates, splits
  metrics.go        average precision and frauds in the top 100
  compare.py        the scikit-learn models
  requirements.txt  pinned versions
```

`serve` loads the model and answers `POST /score` with a fraud probability. It shows predicting from many goroutines
and turning gonet's errors into HTTP 400.

Python is needed only to repeat the comparison, not to run the example. Both programs write their test scores to a file,
and one of them computes the measures for all models, so they cannot differ in how they measure.

## Decisions to approve

1. **This dataset,** despite its limits.
2. **Split by time** rather than at random, even though published results often look better.
3. **Include gradient boosting,** even if it beats gonet.
4. **Include the small HTTP service.**

## Build order

1. Reading the data, splitting and measures, with tests on small made-up files.
2. Training and testing with gonet.
3. `compare.py` and the results table.
4. `serve`, and the README.

Average precision is written inside the example first. If it works out, it moves into the library as part of the metrics
planned for v0.3.
