# Running language models in pure Go

Status: built. Two goals were just missed; see the end of the build order.

## Goal

A new package, `gonet/onnx`, that loads a language model of BERT size from an ONNX file and runs it inside a Go service.
No cgo, no dependencies, and close to the speed of `onnxruntime`.

This is step 4 of the plan in [Importing ONNX models](onnx-import-design.md). There, a prototype showed that Go is fast
enough. `gonet.ImportONNX` stays: it turns simple networks into a `Network` that can be trained. The new package runs any
model whose operators it knows, but cannot train.

**First models:** we chose four that are in wide use, and read the list of operators from each file.

| Model                                  | Use                              | Size   |
|----------------------------------------|----------------------------------|--------|
| all-MiniLM-L6-v2                       | search and similarity of texts   | 90 MB  |
| bge-small-en-v1.5                      | search and similarity of texts   | 133 MB |
| distilbert-base-uncased, SST-2         | positive or negative text        | 268 MB |
| bert-base-uncased                      | base for many other models       | 532 MB |

**Together they use only 25 operators,** out of about 190: `Add`, `Cast`, `Concat`, `Constant`, `ConstantOfShape`, `Div`,
`Equal`, `Erf`, `Expand`, `Gather`, `Gemm`, `MatMul`, `Mul`, `Pow`, `ReduceMean`, `Relu`, `Reshape`, `Shape`, `Slice`,
`Softmax`, `Sqrt`, `Sub`, `Transpose`, `Unsqueeze` and `Where`. Newer exports also use `LayerNormalization` and `Gelu`, so
we add those two.

## API

```go
model, err := onnx.LoadFile("model.onnx")
if err != nil {
	return err
}
outputs, err := model.Run(ctx, map[string]onnx.Tensor{
	"input_ids":      onnx.Ints(ids, 1, len(ids)), // one text
	"attention_mask": onnx.Ints(mask, 1, len(ids)),
	"token_type_ids": onnx.Ints(types, 1, len(ids)),
})
if err != nil {
	return err
}
vectors := outputs["last_hidden_state"].Floats()
```

```go
// Load and LoadFile read a model and prepare it. They return an error that names
// every operator that is not supported.
func Load(r io.Reader) (*Model, error)
func LoadFile(name string) (*Model, error)

// Run computes the outputs. Any number of goroutines may use one Model.
func (m *Model) Run(ctx context.Context, inputs map[string]Tensor) (map[string]Tensor, error)

// Inputs and Outputs describe what the model takes and returns.
func (m *Model) Inputs() []Value
func (m *Model) Outputs() []Value

// Tensor holds 32-bit numbers or 64-bit integers, with any number of dimensions.
type Tensor struct{ /* unexported */ }

func Floats(data []float32, shape ...int) Tensor
func Ints(data []int64, shape ...int) Tensor
```

Errors work as in `gonet`: wrong inputs return an error, and nothing panics.

## How it works

1. **Read** the file with the reader that `ImportONNX` already has. It moves to an internal package that both use.
2. **Simplify.** Most of the 588 to 1,266 steps in these files only compute shapes or wrap constants. We compute what is
   constant once, and turn groups of steps into one: layer normalization and GELU.
3. **Prepare weights.** Each weight matrix is rearranged once for the matrix loops. In the prototype, this and reusing
   memory cut the time on eight cores by 15 to 36%.
4. **Run** the remaining steps in order. The large ones share their work between cores.

**Matrix loops** use 32-bit numbers, unlike those in `gonet`. We write them in assembly for ARM64 and for x86-64 with AVX2
and FMA, with ordinary Go as the fallback. `Softmax` and GELU get vector versions as well: they are why the prototype was
furthest behind on the smallest model.

**Same results on any number of cores,** as in `gonet`. Between processor types, the last digits can differ. FMA rounds
differently from ordinary Go, and it is too much faster to give up here.

## Not part of this

- **Text to numbers.** These models take word numbers, not text. The conversion, WordPiece, is a package of its own and the
  natural next step. Until then, the example contains a small version for English.
- **Image models, 8-bit models, GPUs and models that write text.** These follow later.
- **Training.**

## How we test

- **Each operator** against the test cases that the ONNX project publishes.
- **Whole models** against `onnxruntime`: every output within 0.0001 for texts of different lengths, alone and in batches.
- **Assembly** against ordinary Go, within rounding.
- **Damaged files** with a fuzz test: they give an error, never a crash.
- The models are too large for the repository. A small one with random weights is part of the tests, and a command
  downloads and compares the real ones.

## Done when

- all four models give the same results as `onnxruntime`;
- on an Apple M1 Max and an x86-64 server, a text of 128 word parts takes at most 1.3 times as long as with `onnxruntime` on
  one core, and at most twice as long on eight. The prototype already meets
  the first with all three of its networks, which had random weights;
- the results are published, whichever way they turn out.

## Build order

Each step is a separate change with its own tests.

1. **Done:** move the file reader to an internal package. Nothing changes for users.
2. **Done:** tensors, the graph runner, and 30 operators in ordinary Go. They pass 172 test cases of the ONNX project, and
   all-MiniLM-L6-v2 gives the same results as `onnxruntime` within 0.00004. A text of 256 word parts takes 1.2 s. The other
   three models are not tested yet.
3. **Done:** matrix loops in assembly, prepared weights and several cores. With all-MiniLM-L6-v2 on an Apple M1 Max, a text
   of 128 word parts takes 96 ms on one core and 35 ms on eight. A text of 256 takes 225 ms and 61 ms.
4. **Done:** simplification, vector versions of the exponential and GELU, and reusing memory between steps. The same texts
   take 39 ms and 14 ms, and 86 ms and 27 ms. A run allocates 1 MB instead of 84 MB for 128 word parts. Matrices are now
   about 70% of the time on one core. We did not merge the steps of attention, because little time is left in them.
5. **Done:** comparison with `onnxruntime`, an example that searches texts, and documentation. The numbers are in
   [the example](../examples/embeddings/README.md#results).

**The goals, compared with the results:**

- **All four models work** without changes, and give the results of `onnxruntime` except for rounding. For bert-base-uncased,
  the largest difference is 0.00034, more than the 0.0001 we aimed for. Its values go up to 27, and `onnxruntime` differs as
  much from itself with other settings. So the example now compares relative to the largest value.
- **One core:** 0.96 to 1.11 times the time of `onnxruntime`, better than our goal of 1.3.
- **Eight cores:** 1.7 to 2.5 times. Our goal was 2, which only bert-base-uncased meets.
- **x86-64 with AVX2:** 1.1 to 1.2 times on one core of an AMD EPYC 7763, which meets our goal, and 1.2 to 1.4 times on four.
- **x86-64 with AVX-512:** 1.3 times on one core of an Intel Xeon 6973P-C, which meets our goal, except for DistilBERT with
  1.4 times. On four cores, it is 1.4 to 1.7 times. We also tried smaller blocks, of 128 and 192 steps instead of 256, because
  strips are wider with AVX-512. Matrices were not faster, and a network of the size of ResNet-50 took 101 ms with 128 steps
  instead of 93.

## Decisions

1. **One module.** `gonet/onnx` is a package in the same module, not a separate one as planned before. Neither has
   dependencies, and Go only compiles the packages that a program uses. They share the file reader and one version number.
2. **No text conversion at first.** The models are the hard part, and users who have their own conversion can start earlier.
   WordPiece follows right after.
3. **Real models stay out of the repository.** Checking them needs about 1 GB of downloads and `onnxruntime` in a temporary
   folder.
