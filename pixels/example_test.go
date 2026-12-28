package pixels_test

import (
	"fmt"
	"image"
	"image/color"
	"log"
	"strings"

	"github.com/lnashier/gonet/pixels"
)

func Example() {
	// The settings that come with a model; or pixels.LoadFile("preprocessor_config.json").
	settings, err := pixels.Load(strings.NewReader(`{
		"do_center_crop": true, "crop_size": {"height": 224, "width": 224}, "size": {"shortest_edge": 256},
		"resample": 3, "image_mean": [0.5, 0.5, 0.5], "image_std": [0.5, 0.5, 0.5]
	}`))
	if err != nil {
		log.Fatal(err)
	}
	photo := image.NewRGBA(image.Rect(0, 0, 640, 480)) // or pixels.DecodeFile("photo.jpg")
	photo.Set(0, 0, color.White)

	batch, err := settings.Prepare(photo)
	if err != nil {
		log.Fatal(err)
	}
	fmt.Println(batch.Shape, len(batch.Values))
	// Output: [1 3 224 224] 150528
}
