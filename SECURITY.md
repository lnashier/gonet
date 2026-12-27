# Security

## Report a problem

Please do not open a public issue for a security problem. Report it privately through
[GitHub](https://github.com/lnashier/gonet/security/advisories/new) and include the steps to reproduce it.

We fix security problems in the newest version only.

## Use gonet safely

- **Model files:** `Load` and `ImportONNX` check a file and return an error if it is invalid, but read all of it into
  memory first. If
  a file comes from someone you don't trust, limit its size, for example with `io.LimitReader`. A valid model can still
  give harmful predictions, so load only models whose origin you know.
- **Input data:** `Predict` and `PredictRecord` return an error for invalid values, so you can pass them data from
  outside. Limit the size of requests in your service.
- **Model files can reveal training data.** An encoder stores the names of all categories it has seen. Do not use columns
  such as names or email addresses.
