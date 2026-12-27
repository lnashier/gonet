# Fraud scoring example

This example trains networks to recognize fraudulent credit card transactions. We use it to check that gonet holds up on
real data: it compares the results with scikit-learn, and serves a trained network over HTTP.

## Results

We measure average precision: how well a model ranks frauds ahead of normal transactions. 1 is perfect, and random
scores get about 0.001 here. The test data is the newest 20%: 56,746 transactions with 74 frauds.

| Model                          | Runs | Average precision | Lowest–highest | Frauds in top 100 |
|--------------------------------|------|-------------------|----------------|-------------------|
| scikit-learn network           | 10   | 0.812             | 0.782–0.822    | 60.3              |
| **gonet**                      | 10   | 0.804             | 0.797–0.815    | 60.0              |
| scikit-learn gradient boosting | 1    | 0.786             | 0.786          | 58                |
| scikit-learn logistic regression | 1  | 0.781             | 0.781          | 58                |

**The models are too close to rank.** With only 74 frauds, finding a few more or fewer makes a difference. These are the
differences with 95% intervals, all of which include 0:

| gonet minus                      | Difference | 95% interval     |
|----------------------------------|------------|------------------|
| scikit-learn network             | −0.008     | −0.024 to +0.004 |
| scikit-learn gradient boosting   | +0.018     | −0.011 to +0.050 |
| scikit-learn logistic regression | +0.023     | −0.010 to +0.064 |

**Weight decay** made no difference on the test data, although it looked promising on the validation data. We added it to gonet after the
results above, and chose a value of 1 on the validation data, from 0, 0.3, 1, 2, 4 and 10:

| gonet, 10 runs                 | Validation data | Test data | Lowest–highest on test data |
|--------------------------------|-----------------|-----------|-----------------------------|
| without weight decay (above)   | 0.750           | 0.804     | 0.797–0.815                 |
| with weight decay 1            | 0.781           | 0.800     | 0.778–0.811                 |

This is why we keep the test data apart: with only 57 frauds in the validation data, a setting can fit those well and
do no better on new ones. The second row used the test data for a second time, so it is slightly less reliable than the
first. scikit-learn's network has a similar option, which we did not use.

**Class weights** made the ranking worse. Only 0.2% of the transactions are fraud, so with `gonet.BalancedWeights` each
fraud counts as much as about 500 normal transactions, and the network follows a few of them too closely. We compared
this on the validation data only, with 10 networks each, and did not use it:

| Weights                          | Average precision, validation data | Lowest–highest |
|----------------------------------|------------------------------------|----------------|
| none                             | 0.750                              | 0.726–0.764    |
| fourth root of balanced weights  | 0.758                              | 0.737–0.774    |
| square root of balanced weights  | 0.739                              | 0.576–0.782    |
| balanced weights                 | 0.554                              | 0.258–0.712    |

**Speed,** on an Apple M1 Max:

|                                | Training | Scoring one transaction |
|--------------------------------|----------|-------------------------|
| gonet                          | 2 s      | 0.6 µs                  |
| scikit-learn network           | 2 s      | 85 µs                   |
| scikit-learn logistic regression | 0.1 s  | 85 µs                   |
| scikit-learn gradient boosting | 2 s      | 5,000 µs                |

gonet trains on several CPU cores here; with one it takes 5 s. It scores single transactions much faster, because each
call to scikit-learn has a fixed cost. When you score many at once, that cost is spread and the gap is far smaller.

## Run it

```shell
cd examples/fraud
```

1. Download the [credit card dataset](https://www.openml.org/d/1597) (151 MB). It is not part of this repository, and
   git ignores the `bin` folder. The example checks that the file is the right one.

   ```shell
   mkdir -p bin
   curl -L -o bin/creditcard.arff https://openml.org/data/v1/download/1673544/creditcard.arff
   ```

2. Train ten networks, which takes about half a minute, and measure them on the test data:

   ```shell
   go run . train -seeds 10
   go run . test -seeds 10
   ```

   Add `-decay 1` to `train` for the networks with weight decay. That takes about a minute.

3. Serve the first one:

   ```shell
   go run . serve
   ```

## Score a transaction

Send the amount and the dataset's columns `V1` to `V28`. This made-up transaction looks like fraud:

```shell
curl localhost:8080/score -d '{"amount": 1, "v": [-3,3,-6,5,-2,-1.5,-4,1,-3,-6,4,-7,0,-8,0,-5,-8,-3,1,0.5,0.7,0,0,0,0,0,0.8,0.3]}'
```

```json
{"fraud_probability":0.9284239262993905}
```

Invalid requests get status 400 and a reason, such as `v has 3 numbers, want 28`.

The service is in [serve.go](serve.go). It uses one network for all requests at the same time, and gets the scaling of
the inputs from the model file. It has no authentication or encryption, so it only listens on this computer unless you
change `-address`.

## How it works

- **Split by time.** The oldest 60% is for training, the next 20% for validation, and the newest 20% for testing, as in
  real use. A random split mixes the future into the training data, so its results cannot be compared with these.
- **Duplicates.** 1,081 rows that are exact copies are removed first.
- **Inputs.** The logarithm of the amount, and `V1` to `V28`, all standardized. The time is not used.
- **Settings.** We chose them on the validation data only, for all models.

## Limits

- The data covers two days in 2013, so it says nothing about how fraud changes.
- Its columns were anonymized by the authors. Real projects start with categories and missing values; see
  [how gonet handles them](../../README.md#records-with-categories-and-missing-values).
- gonet's small gap to scikit-learn's network comes from the random starting weights. With the same kind of starting
  weights, both did equally well on the validation data.

## Repeat the comparison

This needs Python. It takes about three minutes.

```shell
go run . export
python3 -m venv bin/venv
bin/venv/bin/pip install -r requirements.txt
bin/venv/bin/python compare.py
go run . compare -seeds 10
rm -r bin/venv
```

## Source of the data

Andrea Dal Pozzolo, Olivier Caelen, Reid A. Johnson and Gianluca Bontempi. Calibrating Probability with Undersampling
for Unbalanced Classification. In Symposium on Computational Intelligence and Data Mining (CIDM), IEEE, 2015.
