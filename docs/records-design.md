# Records, splitting data and measuring numbers

Status: built.

## Goal

A program that uses gonet on its own records should need little code around it. Four gaps stand out:

1. `Encoder` rejects common Go types, such as pointers and whole numbers that are codes.
2. `PredictRecord` takes one record. For many, users encode and predict in two steps.
3. We tell users to split their data into three parts, but leave the code to them.
4. Our metrics measure yes/no decisions and classes, but not predicted numbers such as prices.

Everything here is an addition. Programs and saved models work as before, and there are no new dependencies.

## 1. More types for `Encoder`

Before, all of these returned `ErrValue`, except where the table says "worked before":

| Value                                        | In a `Number` column  | In a `Category` column                 |
|----------------------------------------------|-----------------------|----------------------------------------|
| `*float64`, `*string` and other pointers     | what it points to     | what it points to                      |
| a `nil` pointer                              | missing               | missing                                |
| own types, such as `type Plan string`        | by the type below     | by the type below                      |
| `json.Number`                                | the number            | the whole number, as text              |
| integers, such as `8001`                     | worked before         | the text `"8001"`                      |
| floats without a fraction, such as `8001.0`  | worked before         | the text `"8001"`                      |
| other floats, such as `1.5`                  | worked before         | still an error                         |
| `true` and `false`                           | worked before (1, 0)  | the texts `"true"` and `"false"`       |

- **Why floats can be categories:** Go decodes every number in a JSON object as `float64`. A network that was trained with
  the integer 8001 would otherwise reject the same code in a request. Floats above 2^53 are an error, because they
  cannot hold every whole number.
- **Categories stay text.** The integer 8001 and the text `"8001"` are the same category, so model files do not change.
- **Codes with leading zeros must stay text.** The postal code `"01234"` is not the integer 1234, and once it is a
  number, the zero is lost. The documentation says so.
- **Speed:** the types that worked before are checked first. In a small test, looking up an own type or a pointer took 2 to 3
  ns, and turning an integer into text 13 ns. Encoding a record with four columns takes about 230 ns.

**What we leave out:**

- **Text in a `Number` column,** such as `"42"`. It is often a sign of a wrong column, and programs that read CSV files know
  best how their numbers are written.
- **`sql.NullString` and similar types.** Supporting them made a small program 170 KB larger, 7%, even without a database.
  `database/sql` can also fill pointers, which work.
- **Dates.** A date can mean an age, a weekday or a season, so the program has to choose.

**The risk:** if someone marks an amount in whole cents as a `Category` by mistake, they get an error before, and now a
network with thousands of inputs. `Encoder.Size` shows this, and the README points to it.

## 2. `PredictRecords`

```go
// PredictRecords returns the network's output for each record, using several
// CPU cores if there is enough work. If any record is invalid, it returns an
// error that names it and no outputs.
func (nn *Network) PredictRecords(records []Record) ([][]float64, error)
```

It encodes and predicts in one pass on all cores. With 100,000 records, four columns and 32 hidden nodes, on
an Apple M1 Max with ten cores:

| Way                                | Time  |
|------------------------------------|-------|
| `PredictRecord` for each record    | 79 ms |
| `EncodeAll`, then `PredictBatch`   | 34 ms |
| `PredictRecords`                   | 12 ms |

The results are the same as with `PredictRecord`.

## 3. `Split`

```go
// Split shuffles a copy of samples and divides it into three parts. The shares
// of validation and test are between 0 and 1; the rest is for training. The
// same seed and number of samples always give the same split.
func Split[T any](samples []T, validation, test float64, seed uint64) (training, validating, testing []T, err error)
```

```go
type customer struct {
	record gonet.Record
	left   float64 // what to predict
}

training, validation, test, err := gonet.Split(customers, 0.2, 0.2, 1)
```

- **It takes any type,** so records and targets can stay together. `NewEncoder` then gets the training part only.
- **The seed is required,** and 0 returns `ErrConfig`. Elsewhere in gonet, 0 picks a random seed. Here that would be a trap:
  a model that was saved yesterday would be tested today on samples that it was trained on.
- **Errors:** `ErrConfig` if a share is negative or nothing is left for training, and `ErrShape` if a part with a share above
  0 would be empty.

**When not to use it,** as the documentation says:

- **Data with dates:** sort by date and cut the list, as [the fraud example](../examples/fraud) does. That takes two lines,
  so it needs no function.
- **Several rows about one customer:** they must stay in the same part. Split the customers, not the rows.
- **Very rare classes:** the parts can get different shares. With 50 rare samples in 1,000, a test part of 20% got between 5
  and 16 of them in 95% of 20,000 random splits. Keeping the shares equal can come later.

Of the four additions, this one saves the least code. Its value is that it is right by default: a copy, a fixed seed, and no
empty parts.

## 4. `MAE` and `R2`

```go
// MAE returns the mean absolute error: how far predictions are from the actual
// values on average, in the same unit.
func MAE(actual, predicted []float64) (float64, error)

// R2 returns the share of the variation in the actual values that the
// predictions explain. 1 is perfect, 0 is as good as always predicting the
// average, and worse predictions are negative. It returns ErrValue if all
// actual values are the same, as the result is then undefined.
func R2(actual, predicted []float64) (float64, error)
```

- **Names:** short, like `ROCAUC`. `MeanAbsoluteError` would be the natural name of a loss, next to `MeanSquaredError`,
  and we may add that loss later.
- **One output at a time.** An average over a price and an age means nothing, so networks with several outputs are measured
  once for each.
- **Errors** are those of the other metrics: `ErrShape` for different lengths, and `ErrValue` for NaN and infinite values.
  Without samples, both return `ErrShape`.
- **In real units.** `Evaluate` measures the loss on scaled targets. These take what `Predict` returns, such as euros.

## Steps

Each step has its own tests, documentation and a line in the changelog:

1. `Encoder` types, with a test that trains on integers and predicts from decoded JSON.
2. `PredictRecords`, compared with `PredictRecord` for one and many cores.
3. `MAE` and `R2`, compared with values from scikit-learn that we compute once and write into the test.
4. `Split`.

After that comes [an example with real records](records-example-design.md), which uses the first two.
