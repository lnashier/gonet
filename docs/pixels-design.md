# Turning images into numbers for models

Status: the first version is in `gonet/pixels`.

## Goal

The `onnx` package runs image models, but they take numbers, not photos. A photo must first get the size and the range of
colors that the model was trained with. Today, users copy this from [our example](../examples/photos), which has the
settings of one model. If something differs from the training, a model still answers, but worse, and without any error.

## What models need

Models on Hugging Face come with a file `preprocessor_config.json`. We read it for 20 popular models:

| Size                                                   | Models                                                                       |
|--------------------------------------------------------|------------------------------------------------------------------------------|
| **Shorter side to a size, then cut out the middle**    | ResNet-18 and -50, ConvNeXt, MobileNetV2 and V4, DINOv2, CLIP                 |
| **Exactly to a size,** which can distort the photo     | ViT, DeiT, Swin, BEiT, SigLIP and others                                     |
| Within limits, so that every photo has another size    | DETR, YOLOS                                                                  |
| Exactly to a size, by picking the closest point        | EfficientNet                                                                 |

The first two cover 17 of the 20 files, so we build those. The others return `ErrUnsupported`.

## API

```go
settings, err := pixels.LoadFile("preprocessor_config.json") // comes with the model
if err != nil {
	return err
}
photo, err := pixels.DecodeFile("photo.jpg")
if err != nil {
	return err
}
batch, err := settings.Prepare(photo)
if err != nil {
	return err
}
outputs, err := model.Run(ctx, map[string]onnx.Tensor{
	"pixel_values": onnx.Floats(batch.Values, batch.Shape...),
})
```

```go
// Settings say how a model takes images. Models without a file can fill them in.
type Settings struct {
	Width, Height int        // the size that the model takes
	ShorterSide   int        // the size before cutting out the middle, or 0 to change both sides to the size
	Method        Method     // Bilinear or Bicubic
	Factor        float64    // what to multiply colors from 0 to 255 by; 0 means 1/255
	Mean, Spread  [3]float64 // then subtracted, and divided by; a spread of 0 means 1
	ColorsLast    bool       // whether the colors are the last dimension, as in models from TensorFlow
}

func Load(r io.Reader) (Settings, error)
func LoadFile(name string) (Settings, error)
func (s Settings) Prepare(images ...image.Image) (Batch, error)

// Decode reads a JPEG, PNG or GIF file, and turns photos from phones upright.
func Decode(r io.Reader) (image.Image, error)
func DecodeFile(name string) (image.Image, error)
```

- **Any `image.Image` works,** so users can read other formats with a package of their choice.
- **Photos from phones** are often stored on their side, with a note on how to turn them. Go's standard library ignores
  that note, and `Decode` follows it.
- **Large images:** a small file can claim to have billions of points. `Decode` checks the size first, and refuses more
  than 100 million points.

## The same as in training

Most models were trained with photos that the library Pillow made smaller. `Prepare` gives exactly the same bytes for both
methods. Two things can still differ a little:

- **JPEG files:** Go and Pillow decode them with slightly different rounding.
- **Transparent images:** we put white behind them. Pillow shows whatever color is stored in transparent points, which is
  often black.

**Results:** for 80 random sizes with both methods, every byte is the same as with Pillow 13.0.0. For the files of nine
models, the numbers are the same but for rounding in the last digit. All eight directions of photos are right. A photo of
640 x 480 points takes 5 ms on an Apple M1 Max, and one of 4,000 x 3,000 points 147 ms, without reading the file.

Pillow 13 changes the height before the width if the height shrinks much more, and we do the same. A few colors differ
slightly from versions that always start with the width.

## Not part of this

- **Photos of different sizes for DETR and YOLOS,** and turning their boxes back into positions in the photo.
- **Changing photos for training.**

## Decisions

1. **The name is `gonet/pixels`.** `gonet/images` would be close to Go's own `image`.
2. **`Decode` stays,** with the turning and the limit of 100 million points. Users can still decode by themselves.
3. **White goes behind transparent images,** although Pillow does it differently.
