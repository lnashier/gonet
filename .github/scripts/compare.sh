#!/usr/bin/env bash
# Compares gonet with onnxruntime on this computer, and prints a table in
# Markdown. Call it from the root of the repository, with the names of models:
#
#   .github/scripts/compare.sh minilm mobilenetv4
#
# It needs Python with the packages in examples/embeddings/requirements.txt. Set
# PYTHON if it is not python3, and CORES for the second number of cores.
set -euo pipefail

python=${PYTHON:-python3}
cores=${CORES:-$(getconf _NPROCESSORS_ONLN)}
root=$PWD

echo "| Model | Cores | gonet, ms | onnxruntime, ms | Ratio | Largest difference |"
echo "|-------|-------|-----------|-----------------|-------|--------------------|"
for model in "$@"; do
  case $model in
    minilm | bge | distilbert | bert) example=embeddings pattern='^ 128 word parts' ;;
    mobilenetv4 | efficientnet | resnet50 | yolos | dinov2 | vit) example=photos pattern='cores:' ;;
    *) echo "unknown model $model" >&2; exit 1 ;;
  esac
  cd "$root/examples/$example"
  go build -o bin/example .
  ./bin/example download "$model" >&2
  # Prints the time in the line of the usual size.
  time_of() { grep "$pattern" | sed -E 's/.*: +([0-9.]+) ms/\1/'; }
  for n in 1 "$cores"; do
    theirs= ours= difference=
    # Other programs can disturb a run, so take the faster one of two.
    for _ in 1 2; do
      t=$("$python" compare.py "bin/$model" "$n" | time_of)
      theirs=$(printf '%s\n' $theirs "$t" | sort -g | head -1)
      output=$(GOMAXPROCS=$n ./bin/example compare "bin/$model")
      t=$(time_of <<< "$output")
      ours=$(printf '%s\n' $ours "$t" | sort -g | head -1)
      difference=$(sed -nE 's/^Largest difference from onnxruntime: ([^ ]+) .*/\1/p' <<< "$output")
    done
    ratio=$(awk -v a="$ours" -v b="$theirs" 'BEGIN { printf "%.2f", a / b }')
    echo "| $model | $n | $ours | $theirs | $ratio | $difference |"
  done
done
