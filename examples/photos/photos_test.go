package main

import (
	"image"
	"image/color"
	"math"
	"slices"
	"testing"
)

// TestResize compares with the results of Pillow 13.0.0, which must be the same.
func TestResize(t *testing.T) {
	p := photo{7, 5, []uint8{
		168, 229, 184, 171, 238, 171, 20, 206, 245, 153, 204, 5, 37, 53, 213, 206, 192, 173, 6, 120, 63,
		96, 236, 131, 118, 4, 87, 161, 124, 71, 42, 73, 237, 16, 194, 250, 10, 103, 206, 13, 143, 2,
		38, 71, 133, 118, 36, 98, 196, 35, 57, 146, 50, 179, 145, 104, 206, 53, 141, 33, 181, 39, 151,
		11, 180, 138, 66, 0, 165, 98, 123, 12, 144, 184, 24, 38, 129, 1, 202, 255, 85, 54, 228, 48,
		127, 169, 1, 167, 109, 247, 16, 192, 78, 220, 8, 60, 189, 181, 64, 72, 8, 185, 88, 111, 191,
	}}
	smaller := []uint8{
		145, 193, 152, 100, 156, 144, 67, 130, 197, 56, 137, 110,
		68, 74, 118, 151, 55, 87, 92, 128, 157, 97, 133, 84,
		93, 125, 131, 105, 119, 78, 152, 128, 47, 98, 144, 137,
	}
	if got := p.resize(4, 3); got.width != 4 || got.height != 3 || !slices.Equal(got.colors, smaller) {
		t.Errorf("smaller: got %v, want %v", got, smaller)
	}

	part := photo{3, 2, slices.Concat(p.colors[:9], p.colors[21:30])}
	larger := []uint8{
		173, 226, 188, 181, 240, 180, 174, 253, 177, 68, 228, 227, 0, 209, 255,
		131, 241, 160, 139, 192, 146, 145, 121, 129, 110, 145, 147, 87, 169, 161,
		89, 255, 131, 97, 143, 112, 115, 0, 81, 152, 62, 66, 174, 128, 58,
	}
	if got := part.resize(5, 3); !slices.Equal(got.colors, larger) {
		t.Errorf("larger: got %v, want %v", got.colors, larger)
	}
}

func TestForModel(t *testing.T) {
	for _, size := range [][2]int{{300, 500}, {500, 300}, {40, 41}} {
		// The left half is red, and the right one blue and half transparent.
		picture := image.NewNRGBA(image.Rect(10, 20, 10+size[0], 20+size[1]))
		for y := range size[1] {
			for x := range size[0] {
				c := color.NRGBA{255, 0, 0, 255}
				if x >= size[0]/2 {
					c = color.NRGBA{0, 0, 255, 0}
				}
				picture.SetNRGBA(10+x, 20+y, c)
			}
		}
		values := newPhoto(picture).forModel()
		if len(values) != 3*224*224 {
			t.Fatalf("%d values", len(values))
		}
		at := func(c, x, y int) float64 { return float64(values[(c*224+y)*224+x]) }
		for _, v := range []struct{ got, want float64 }{
			{at(0, 5, 100), (1 - 0.485) / 0.229}, {at(1, 5, 100), -0.456 / 0.224}, {at(2, 5, 100), -0.406 / 0.225},
			{at(1, 218, 100), (1 - 0.456) / 0.224}, // white behind the transparent part
		} {
			if math.Abs(v.got-v.want) > 1e-5 {
				t.Errorf("size %v: got %v, want %v", size, v.got, v.want)
			}
		}
	}
}

func TestDifference(t *testing.T) {
	if d, err := difference([]float32{1, 1.5}, []float32{1, 2}); err != nil || d != 0.25 {
		t.Errorf("got %v, %v, want 0.25", d, err)
	}
	nan := float32(math.NaN())
	for _, c := range [][2][]float32{{{1}, {1, 2}}, {{nan, 1}, {1, 1}}, {{0}, {0}}} {
		if _, err := difference(c[0], c[1]); err == nil {
			t.Errorf("no error for %v", c)
		}
	}
}
