# Whom to call first

A Portuguese bank called its customers between 2008 and 2010 to sell a savings product. This example trains networks
that say whom to call first. It shows how to use records with categories and missing values, and two mistakes that make
results look better than they are.

## Run it

```shell
cd examples/bank
go run . download
go run . train -seeds 10
go run . test -seeds 10
```

The [dataset](https://archive.ics.uci.edu/dataset/222/bank+marketing) has 45,211 customers and takes 4 MB in `bin/`,
which git ignores. Training ten networks takes about 5 seconds on an Apple M1 Max.

Then score a customer with the network that did best on the validation data. Columns that you do not know can be left
out:

```shell
go run . score '{"job": "retired", "age": 66, "contact": "cellular", "pdays": 92, "previous": 2, "poutcome": "success"}'
```

```
Score: 0.331
```

**Use scores to rank customers,** not as chances. The network learned when 5 in 100 customers bought, but later many
more did.

## Results

The test data is the newest 20%: 9,043 customers. **The question:** if the bank calls only the tenth with the highest
scores, how many of 100 calls sell something?

| Way to choose                    | Runs | Sales in 100 calls | Average precision | ROC AUC |
|----------------------------------|------|--------------------|-------------------|---------|
| at random                        |      | 32                 | 0.32              | 0.50    |
| scikit-learn logistic regression | 1    | 43                 | 0.36              | 0.54    |
| **gonet**                        | 10   | 49                 | 0.41              | 0.60    |
| scikit-learn gradient boosting   | 1    | 49                 | 0.42              | 0.62    |

- **It helps:** 49 sales instead of 32. gonet and gradient boosting do about equally well.
- **The runs differ a lot.** Depending on the seed, gonet got 40 to 54 sales, so train several networks, and choose by the
  validation data.
- **We used our first settings** for gonet, without trying others. For scikit-learn, we chose the best of 7 settings for
  logistic regression and of 18 for boosting, on the validation data.

**Why it is hard:** the bank changed whom it called, and the financial crisis fell into these years.

| Part       | Customers | Bought | Called in an earlier campaign |
|------------|-----------|--------|-------------------------------|
| training   | 27,126    | 5%     | 3%                            |
| validation | 9,042     | 12%    | 34%                           |
| test       | 9,043     | 32%    | 49%                           |

The network could learn from only 3% of its customers what the result of an earlier campaign means. In real use, we would
train again regularly with the newest calls.

## Two mistakes

These are test results of ten networks each. In the last three rows, we made the mistakes on purpose:

| Split       | Length of the call | At random | Sales in 100 calls | Average precision | ROC AUC  |
|-------------|--------------------|-----------|--------------------|-------------------|----------|
| **by time** | **not used**       | **32**    | **49**             | **0.41**          | **0.60** |
| random      | not used           | 12        | 45                 | 0.39              | 0.77     |
| by time     | used               | 32        | 62                 | 0.51              | 0.70     |
| random      | used               | 12        | 58                 | 0.56              | 0.90     |

- **A random split** mixes later calls into the training data. The network then seems to sell almost four times as often
  as random calls. On customers who are really new, it sells 1.5 times as often.
- **The length of the call** predicts the sale very well, because people who buy talk longer. But nobody knows it before
  the call. The authors of the dataset warn about it.

Together, they turn a ROC AUC of 0.60 into 0.90. Try them with `-random` and `-duration`, for `train` and `test`.

## How it works

- **Records:** [data.go](data.go) turns each row into a `gonet.Record`, and lists the 13 columns with their types. The
  `Encoder` makes 38 inputs of them. It learns from the training data only.
- **Missing values:** every dataset marks them in its own way. This one has the text `NaN`, and −1 for the days since an
  earlier campaign that never was. We turn both into `nil`. Otherwise, −1 would count as a very recent campaign, and
  `NaN` as a kind of job.
- **The month and day** of the call are left out. The training data only has calls from May to November, so the network
  could not learn anything about the other months.
- **The network** has one hidden layer of 32 nodes. Its file also holds the encoder, so `score` needs nothing else.

## Limits

- The data is from one bank and more than 15 years old. Do not use these networks for real decisions.
- It has personal data such as age and marital status. Before you use such columns for offers to real people, check
  whether you may, and whether it is fair.

## Repeat the comparison

This needs Python and about 210 MB for its packages. It takes about a minute:

```shell
go run . export
python3 -m venv bin/venv
bin/venv/bin/pip install -r requirements.txt
bin/venv/bin/python compare.py
rm -r bin/venv
```

## Source of the data

S. Moro, P. Rita and P. Cortez. Bank Marketing. UCI Machine Learning Repository, 2014.
[doi.org/10.24432/C5K306](https://doi.org/10.24432/C5K306). License:
[CC BY 4.0](https://creativecommons.org/licenses/by/4.0/).
