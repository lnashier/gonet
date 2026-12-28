# Test data

`operators.tar.gz` holds test cases for each operator that this package supports. They come from the
[ONNX project](https://github.com/onnx/onnx) (`onnx.backend.test`) and are under the Apache License 2.0. Those for image
operators, such as convolution and pooling, are from version 1.22.0, and the others from 1.24.0. Large cases, and those for
types that we do not support, are left out.

Two cases for `Resize` are left out because we follow `onnxruntime` instead, which skips them too:
`resize_downsample_scales_linear_align_corners` and `resize_downsample_scales_cubic_align_corners`.
