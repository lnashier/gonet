# Text search example

This example finds texts by meaning, not by shared words. A small language model turns each text into a list of numbers,
and texts with a similar meaning get similar numbers. The model runs in Go, with gonet's packages
`wordpiece` and `onnx`.

We also use the example to compare the package with `onnxruntime`, the most widely used program for such models.

Run all commands from this folder:

```shell
cd examples/embeddings
```

## Search

Download the model all-MiniLM-L6-v2 first. It takes 90 MB in `bin/`, which is not tracked by git:

```shell
go run . download minilm
go run . search "I can't log in"
```

```
0.58  Reset your password from the sign-in page.
0.38  Delete your account and all your data.
0.35  Contact our support team by phone or chat.
```

The best match has no word in common with the question. The number says how similar two texts are: 1 for the same meaning,
and about 0 for unrelated ones.

To search your own texts, put one on each line of a file and add `-texts file.txt` before the question. `-n 5` shows five
matches.

**For your own service,** copy `search.go`, and note:

- Compute the numbers of your texts once and keep them. Only the question needs the model then.
- The model reads the first 256 word parts of a text, which is about 200 words, and was trained on English.

## Results

Times are for one text of 128 word parts, in milliseconds, on an Apple M1 Max. We measured with `onnxruntime` 1.32.0 on
December 27, 2026:

| Model                             | Size   | gonet, 1 core | onnxruntime, 1 core | gonet, 8 cores | onnxruntime, 8 cores |
|-----------------------------------|--------|---------------|---------------------|----------------|----------------------|
| `minilm`: all-MiniLM-L6-v2        | 90 MB  | 39            | 37                  | 16             | 7                    |
| `bge`: bge-small-en-v1.5          | 133 MB | 79            | 82                  | 28             | 13                   |
| `distilbert`: DistilBERT, SST-2   | 268 MB | 140           | 126                 | 40             | 20                   |
| `bert`: bert-base-uncased         | 532 MB | 337           | 329                 | 77             | 46                   |

- **On one core, gonet is about as fast:** between 4% faster and 11% slower. For very short and very long texts, it takes up
  to 1.5 times as long.
- **On eight cores, it takes 1.7 to 2.5 times as long.** The work comes in hundreds of short pieces, and Go needs time to
  wake up the other cores for each. We tried to keep them awake in between. A single text got slightly faster, but
  with 16 requests at once, a service handled less than half as many.
- **The results are the same,** except for rounding: the largest difference is 0.005% of the largest value.
  `onnxruntime` differs by about as much from itself when its optimizations are off.

**On servers,** we measured with the workflow "Compare with onnxruntime" on December 28, 2026. GitHub's servers are shared, so
these times vary. Each cell has the milliseconds of gonet and of `onnxruntime`, and how many times as long gonet takes:

| Model        | EPYC, 1 core    | EPYC, 4 cores   | Xeon, 1 core    | Xeon, 4 cores  | Neoverse, 1 core | Neoverse, 4 cores |
|--------------|-----------------|-----------------|-----------------|----------------|------------------|-------------------|
| `minilm`     | 41 / 35 (1.2)   | 26 / 19 (1.4)   | 26 / 18 (1.5)   | 21 / 11 (1.9)  | 71 / 67 (1.1)    | 28 / 18 (1.5)     |
| `bge`        | 82 / 69 (1.2)   | 52 / 37 (1.4)   | 53 / 36 (1.5)   | 42 / 21 (2.0)  | 142 / 132 (1.1)  | 55 / 36 (1.5)     |
| `distilbert` | 158 / 128 (1.2) | 92 / 66 (1.4)   | 100 / 68 (1.5)  | 61 / 35 (1.7)  | 262 / 240 (1.1)  | 88 / 63 (1.4)     |
| `bert`       | 367 / 321 (1.1) | 195 / 161 (1.2) | 240 / 190 (1.3) | 136 / 88 (1.5) | 639 / 602 (1.1)  | 195 / 156 (1.3)   |

- **AMD EPYC 7763:** x86-64 with AVX2, the instructions for 8 numbers at once.
- **Intel Xeon 6975P-C:** x86-64 with AVX-512, for 16 numbers at once. We measured it before our latest changes, which should
  make gonet a bit faster there too.
- **Neoverse N2:** ARM64.

On one core, gonet takes 1.1 to 1.2 times as long with AVX2 and on ARM64, and 1.3 to 1.5 times with AVX-512. On four cores,
it takes 1.2 to 1.5 times as long, and up to twice as long with AVX-512.

A service with many requests uses all cores anyway. With 16 requests at once, eight cores handled 340 to 410 texts of 64
word parts per second with all-MiniLM-L6-v2, against 120 one after the other.

## Compare them yourself

This needs Python 3.12 or newer, and about 150 MB for the packages:

```shell
go run . download minilm
python3 -m venv bin/venv
bin/venv/bin/pip install -r requirements.txt
bin/venv/bin/python compare.py bin/minilm 1
GOMAXPROCS=1 go run . compare bin/minilm
```

The number after the model is how many cores to use. `compare.py` saves the results of `onnxruntime`, and
`go run . compare` fails if those of gonet differ by more than 0.01% of the largest value. The other models are `bge`,
`distilbert` and `bert`. Close other programs first, because they change the times.

## Licenses of the models

all-MiniLM-L6-v2, DistilBERT and bert-base-uncased have the Apache 2.0 license, and bge-small-en-v1.5 has the MIT license.
They are not part of gonet.
