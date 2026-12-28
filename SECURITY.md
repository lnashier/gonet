# Security

## Report a problem

Please do not open a public issue for a security problem. Report it privately through
[GitHub](https://github.com/lnashier/gonet/security/advisories/new) and include the steps to reproduce it.

We fix security problems in the newest version only.

## Use gonet safely

- **Model files:** `Load` and `ImportONNX` check a file and return an error if it is invalid, but read all of it into
  memory first. If a file comes from someone you don't trust, limit its size, for example with `io.LimitReader`. A valid
  model can still give harmful predictions, so load only models whose origin you know.
- **ONNX models in package `onnx`** are small programs. A damaged file gives an error, but a model made to cause harm can use
  up memory and time when it runs. Load only models from sources you trust. `Run` stops when its context is done, but only
  after the current step.
- **Input data:** `Predict` and `PredictRecord` return an error for invalid values, so you can pass them data from
  outside. Limit the size of requests in your service.
- **Texts and images:** `wordpiece` accepts any text, and treats markers such as `[SEP]` as ordinary characters, so users
  cannot change how a model reads a text. The limit for `Encode` keeps long texts from taking long in the model. `Decode`
  in package `pixels` refuses images with more than 100 million points, before it reads them.
- **Model files can reveal training data.** An encoder stores the names of all categories it has seen. Do not use columns
  such as names or email addresses.
