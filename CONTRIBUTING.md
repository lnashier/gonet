# Contributing to gonet

Thank you for helping! Bug reports, questions, documentation fixes and code are all welcome.

## Report a problem

Open an [issue](https://github.com/lnashier/gonet/issues) with the version of gonet, the version of Go, and a small
program that shows the problem. For security problems, follow [SECURITY.md](SECURITY.md) instead.

## Propose a change

Small fixes can go straight to a pull request. For anything that adds or changes public functions, types or the model
file format, please open an issue first, so that we can agree on the approach before you spend time on it.

We keep gonet small. A change fits well if it:

- helps people use small networks on tabular data inside Go programs;
- needs no dependencies and no cgo;
- cannot be done as easily outside the library.

## Make a change

1. Add a test that fails without your change.
2. If training or prediction gets faster or slower, include benchmark results from before and after.
3. Update the documentation comments and the README if behavior changes, and add a line to
   [CHANGELOG.md](CHANGELOG.md).
4. Run the checks, which CI runs as well:

   ```shell
   gofmt -l .
   go vet ./...
   go test -race ./...
   ```

   CI runs the tests on Linux, macOS and Windows. It also runs `staticcheck`, `govulncheck`, and each fuzz test for 20
   seconds.

   The examples are separate modules, so run `go vet ./...` and `go test ./...` in `examples/fraud`,
   `examples/bank`, `examples/embeddings`, `examples/photos`, `examples/recipes` and `examples/feedforward` too.

To measure speed:

```shell
go test -run '^$' -bench . -benchmem . ./onnx ./wordpiece
```

To compare models with `onnxruntime` on x86-64 and ARM64 servers, start the workflow "Compare with onnxruntime" on the
Actions page. Its script `.github/scripts/compare.sh` also runs on your computer.

## Rules we rely on

- **Same seed, same network.** The number of CPU cores must not change any result, not even by rounding.
  `TestCoresDoNotChangeResults` checks this.
- **Assembly gives the same results as Go in package `gonet`.** Each loop in `kernels_*.s` has a version in ordinary Go,
  and `TestKernels` compares them to the last bit. In package `onnx`, they may differ by rounding, because the assembly
  multiplies and adds in one step. Run the tests with `-tags purego` as well.
- **ONNX operators follow `onnxruntime`.** They pass the official test cases in `onnx/testdata`, whose README lists the
  exceptions. Add the cases for a new operator there, and a comparison with a simple version that is easy to check.
- **Old model files stay readable.** Never change the files in `testdata/`. A change that older versions of gonet would
  misread needs a new version of the file format, with its own sample file and test.
- **No large files.** Models and datasets do not go in git. Examples download them to `bin`, which git ignores, and CI
  rejects files above 256 KB.
- **Errors instead of surprises.** Invalid settings or data return an error that wraps one of the variables in
  `errors.go`.

## Writing style

Documentation comments follow the [Go conventions](https://go.dev/doc/comment): full sentences that start with the name
they describe. In guides we write "we" for the project and "you" for the reader, and prefer plain words. If we publish a
result, we also say how we measured it and what it does not show.

By contributing, you agree that your contribution is licensed under the [Apache License 2.0](LICENSE).
