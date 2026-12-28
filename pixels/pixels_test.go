package pixels

import (
	"bytes"
	"encoding/binary"
	"errors"
	"fmt"
	"hash/crc32"
	"image"
	"image/color"
	"image/draw"
	"image/jpeg"
	"image/png"
	"io/fs"
	"math"
	"path/filepath"
	"reflect"
	"slices"
	"strings"
	"testing"
	"testing/iotest"

	"github.com/lnashier/gonet"
)

// noise is an image of 7 x 5 points, for comparisons with Pillow.
var noise = photo{7, 5, []uint8{
	168, 229, 184, 171, 238, 171, 20, 206, 245, 153, 204, 5, 37, 53, 213, 206, 192, 173, 6, 120, 63,
	96, 236, 131, 118, 4, 87, 161, 124, 71, 42, 73, 237, 16, 194, 250, 10, 103, 206, 13, 143, 2,
	38, 71, 133, 118, 36, 98, 196, 35, 57, 146, 50, 179, 145, 104, 206, 53, 141, 33, 181, 39, 151,
	11, 180, 138, 66, 0, 165, 98, 123, 12, 144, 184, 24, 38, 129, 1, 202, 255, 85, 54, 228, 48,
	127, 169, 1, 167, 109, 247, 16, 192, 78, 220, 8, 60, 189, 181, 64, 72, 8, 185, 88, 111, 191,
}}

// part returns the left upper corner of a photo.
func (p photo) part(width, height int) photo {
	out := photo{width: width, height: height}
	for y := range height {
		out.colors = append(out.colors, p.colors[3*y*p.width:][:3*width]...)
	}
	return out
}

// TestResize compares with the results of Pillow 13.0.0, which must be the same.
func TestResize(t *testing.T) {
	for _, c := range []struct {
		from          photo
		width, height int
		method        Method
		want          []uint8
	}{
		{noise, 7, 5, Bicubic, noise.colors},
		{noise, 4, 3, Bicubic, []uint8{
			145, 193, 152, 100, 156, 144, 67, 130, 197, 56, 137, 110,
			68, 74, 118, 151, 55, 87, 92, 128, 157, 97, 133, 84,
			93, 125, 131, 105, 119, 78, 152, 128, 47, 98, 144, 137,
		}},
		{noise, 4, 3, Bilinear, []uint8{
			139, 189, 150, 101, 158, 145, 68, 131, 186, 58, 139, 110,
			77, 81, 120, 142, 66, 92, 98, 123, 149, 98, 128, 93,
			96, 125, 125, 103, 120, 81, 142, 129, 60, 99, 141, 131,
		}},
		{noise.part(3, 2), 5, 3, Bicubic, []uint8{
			173, 226, 188, 181, 240, 180, 174, 253, 177, 68, 228, 227, 0, 209, 255,
			131, 241, 160, 139, 192, 146, 145, 121, 129, 110, 145, 147, 87, 169, 161,
			89, 255, 131, 97, 143, 112, 115, 0, 81, 152, 62, 66, 174, 128, 58,
		}},
		// Wider and lower, where Pillow changes the height first.
		{noise.part(2, 5), 3, 2, Bicubic, []uint8{
			102, 202, 156, 119, 142, 135, 135, 82, 114, 51, 157, 82, 84, 95, 132, 116, 32, 181,
		}},
	} {
		if got := c.from.resize(c.width, c.height, c.method); got.width != c.width || got.height != c.height || !slices.Equal(got.colors, c.want) {
			t.Errorf("%d x %d to %d x %d, %v: got %v, want %v", c.from.width, c.from.height, c.width, c.height, c.method, got.colors, c.want)
		}
	}
}

// halves returns an image that is red on the left, and on the right blue and
// transparent. It does not start at 0, 0.
func halves(width, height int) image.Image {
	m := image.NewNRGBA(image.Rect(10, 20, 10+width, 20+height))
	draw.Draw(m, image.Rect(10, 20, 10+width/2, 20+height), image.NewUniform(color.NRGBA{255, 0, 0, 255}), image.Point{}, draw.Src)
	draw.Draw(m, image.Rect(10+width/2, 20, 10+width, 20+height), image.NewUniform(color.NRGBA{0, 0, 255, 0}), image.Point{}, draw.Src)
	return m
}

func TestPrepare(t *testing.T) {
	s := Settings{Width: 24, Height: 20, ShorterSide: 30, Method: Bicubic, Mean: [3]float64{0.5, 0.25, 0}, Spread: [3]float64{0.5, 0.25}}
	red, white := [3]float32{1, -1, 0}, [3]float32{1, 3, 1}
	for _, last := range []bool{false, true} {
		s.ColorsLast = last
		b, err := s.Prepare(halves(60, 90), halves(90, 60), halves(3, 3))
		if err != nil {
			t.Fatal(err)
		}
		shape := []int{3, 3, 20, 24}
		if last {
			shape = []int{3, 20, 24, 3}
		}
		if !slices.Equal(b.Shape, shape) || len(b.Values) != 3*3*20*24 {
			t.Fatalf("shape %v with %d values, want %v", b.Shape, len(b.Values), shape)
		}
		for i := range 2 {
			for x, want := range map[int][3]float32{1: red, 22: white} {
				for c := range 3 {
					at := ((i*3+c)*20+7)*24 + x
					if last {
						at = ((i*20+7)*24+x)*3 + c
					}
					if got := b.Values[at]; got != want[c] {
						t.Errorf("image %d, column %d, color %d: got %v, want %v", i, x, c, got, want[c])
					}
				}
			}
		}
	}

	// A factor of 1 keeps the colors.
	b, err := Settings{Width: 2, Height: 1, Factor: 1}.Prepare(part{image.NewUniform(color.RGBA{255, 7, 0, 255}), image.Rect(0, 0, 100, 7)})
	if err != nil {
		t.Fatal(err)
	}
	if want := []float32{255, 255, 7, 7, 0, 0}; !slices.Equal(b.Values, want) {
		t.Errorf("got %v, want %v", b.Values, want)
	}
}

func TestPrepareErrors(t *testing.T) {
	good := Settings{Width: 4, Height: 4}
	narrow := image.NewUniform(color.White)
	for name, c := range map[string]struct {
		settings Settings
		images   []image.Image
		want     error
	}{
		"no size":            {Settings{}, []image.Image{halves(4, 4)}, gonet.ErrConfig},
		"huge size":          {Settings{Width: 4, Height: 1 << 20}, []image.Image{halves(4, 4)}, gonet.ErrConfig},
		"short shorter side": {Settings{Width: 4, Height: 6, ShorterSide: 5}, []image.Image{halves(4, 4)}, gonet.ErrConfig},
		"unknown method":     {Settings{Width: 4, Height: 4, Method: 7}, []image.Image{halves(4, 4)}, gonet.ErrConfig},
		"NaN":                {Settings{Width: 4, Height: 4, Mean: [3]float64{math.NaN()}}, []image.Image{halves(4, 4)}, gonet.ErrConfig},
		"no images":          {good, nil, gonet.ErrShape},
		"nil image":          {good, []image.Image{halves(4, 4), nil}, gonet.ErrShape},
		"empty image":        {good, []image.Image{image.NewGray(image.Rect(0, 0, 0, 5))}, gonet.ErrShape},
		"too narrow":         {Settings{Width: 224, Height: 224, ShorterSide: 256}, []image.Image{part{narrow, image.Rect(0, 0, 1, 10000)}}, gonet.ErrShape},
		"too low":            {Settings{Width: 16000, Height: 2}, []image.Image{part{narrow, image.Rect(0, 0, 1, 10000)}}, gonet.ErrShape},
	} {
		if b, err := c.settings.Prepare(c.images...); !errors.Is(err, c.want) || b.Values != nil {
			t.Errorf("%s: got %v, want %v", name, err, c.want)
		}
	}
}

// part is an image with other bounds.
type part struct {
	image.Image
	bounds image.Rectangle
}

func (p part) Bounds() image.Rectangle { return p.bounds }

// TestLoad reads files as those of real models are.
func TestLoad(t *testing.T) {
	const rest = `"image_mean": [0.485, 0.456, 0.406], "image_std": [0.229, 0.224, 0.225]`
	mean, spread := [3]float64{0.485, 0.456, 0.406}, [3]float64{0.229, 0.224, 0.225}
	for name, c := range map[string]struct {
		file string
		want Settings
	}{
		"DINOv2":    {`{"do_center_crop": true, "crop_size": {"height": 224, "width": 200}, "size": {"shortest_edge": 256}, "resample": 3, "rescale_factor": 0.00392156862745098, ` + rest + `}`, Settings{200, 224, 256, Bicubic, 1.0 / 255, mean, spread, false}},
		"CLIP":      {`{"do_center_crop": true, "crop_size": 224, "size": 224, "resample": 3, ` + rest + `}`, Settings{224, 224, 224, Bicubic, 1.0 / 255, mean, spread, false}},
		"ResNet-50": {`{"crop_pct": 0.875, "size": 224, "resample": 3, ` + rest + `}`, Settings{224, 224, 256, Bicubic, 1.0 / 255, mean, spread, false}},
		"ConvNeXt":  {`{"crop_pct": 0.875, "size": {"shortest_edge": 384}, "resample": 3, ` + rest + `}`, Settings{384, 384, 0, Bicubic, 1.0 / 255, mean, spread, false}},
		"ViT":       {`{"size": {"height": 224, "width": 224}, "resample": 2, ` + rest + `}`, Settings{224, 224, 0, Bilinear, 1.0 / 255, mean, spread, false}},
		"old ViT":   {`{"size": 224, ` + rest + `}`, Settings{224, 224, 0, Bilinear, 1.0 / 255, mean, spread, false}},
		"plain":     {`{"size": 224, "do_rescale": false, "do_normalize": false, "do_center_crop": false}`, Settings{Width: 224, Height: 224, Factor: 1}},
	} {
		got, err := Load(strings.NewReader(c.file))
		if err != nil || !reflect.DeepEqual(got, c.want) {
			t.Errorf("%s: got %+v, %v, want %+v", name, got, err, c.want)
		}
	}
	for file, want := range map[string]error{
		`{"size": {"shortest_edge": 800, "longest_edge": 1333}, ` + rest + `}`: gonet.ErrUnsupported,
		`{"size": {"shortest_edge": 224}, ` + rest + `}`:                       gonet.ErrUnsupported,
		`{"size": 224, "do_pad": true, ` + rest + `}`:                          gonet.ErrUnsupported,
		`{"size": 224, "do_resize": false, ` + rest + `}`:                      gonet.ErrUnsupported,
		`{"size": 224, "rescale_offset": true, ` + rest + `}`:                  gonet.ErrUnsupported,
		`{"size": 224, "resample": 0, ` + rest + `}`:                           gonet.ErrUnsupported,
		`{"size": 224, "do_center_crop": true, ` + rest + `}`:                  gonet.ErrUnsupported,
		`{"size": 224, "crop_pct": 0.875, ` + rest + `}`:                       gonet.ErrUnsupported,
		`{"size": 224, "crop_pct": -1, "resample": 3, ` + rest + `}`:           gonet.ErrModel,
		`{"size": 224}`:                   gonet.ErrModel,
		`{"size": "large", ` + rest + `}`: gonet.ErrModel,
		`{"size": -224, ` + rest + `}`:    gonet.ErrModel,
		`{` + rest + `}`:                  gonet.ErrModel,
		`hello`:                           gonet.ErrModel,
	} {
		if _, err := Load(strings.NewReader(file)); !errors.Is(err, want) {
			t.Errorf("%s: got %v, want %v", file, err, want)
		}
	}
	if _, err := Load(iotest.ErrReader(errors.ErrUnsupported)); !errors.Is(err, errors.ErrUnsupported) {
		t.Errorf("got %v, want the error of the reader", err)
	}
	for _, f := range []func(string) error{func(n string) error { _, err := LoadFile(n); return err }, func(n string) error { _, err := DecodeFile(n); return err }} {
		if err := f(filepath.Join(t.TempDir(), "missing")); !errors.Is(err, fs.ErrNotExist) {
			t.Errorf("got %v, want ErrNotExist", err)
		}
	}
}

// withDirection returns a JPEG file with an Exif part, as cameras write it.
func withDirection(t testing.TB, m image.Image, order binary.AppendByteOrder, direction uint16) []byte {
	t.Helper()
	var file bytes.Buffer
	if err := jpeg.Encode(&file, m, &jpeg.Options{Quality: 100}); err != nil {
		t.Fatal(err)
	}
	exif := []byte("Exif\x00\x00II*\x00")
	if order == binary.AppendByteOrder(binary.BigEndian) {
		exif = []byte("Exif\x00\x00MM\x00*")
	}
	exif = order.AppendUint32(exif, 8)
	exif = order.AppendUint16(exif, 2)
	exif = append(order.AppendUint32(order.AppendUint16(order.AppendUint16(exif, 0x100), 4), 1), 0, 0, 0, 9) // another entry
	exif = order.AppendUint32(order.AppendUint16(order.AppendUint16(exif, 0x112), 3), 1)
	exif = append(order.AppendUint16(exif, direction), 0, 0, 0, 0, 0, 0)
	out := append([]byte{0xff, 0xd8, 0xff, 0xe1}, binary.BigEndian.AppendUint16(nil, uint16(len(exif)+2))...)
	return slices.Concat(out, exif, file.Bytes()[2:])
}

// TestDirections turns a photo with one white corner. Exif numbers the
// directions by where the first row and column belong.
func TestDirections(t *testing.T) {
	stored := image.NewGray(image.Rect(0, 0, 32, 16))
	draw.Draw(stored, image.Rect(0, 0, 8, 8), image.White, image.Point{}, draw.Src)
	const left, right, top, bottom = 0, 1, 0, 1
	for direction, want := range map[uint16][2]int{
		0: {left, top}, 1: {left, top}, 2: {right, top}, 3: {right, bottom}, 4: {left, bottom}, 5: {left, top}, 6: {right, top}, 7: {right, bottom}, 8: {left, bottom}, 9: {left, top},
	} {
		for _, order := range []binary.AppendByteOrder{binary.LittleEndian, binary.BigEndian} {
			m, err := Decode(bytes.NewReader(withDirection(t, stored, order, direction)))
			if err != nil {
				t.Fatal(err)
			}
			size := image.Pt(32, 16)
			if direction >= 5 && direction <= 8 {
				size = image.Pt(16, 32)
			}
			if m.Bounds() != (image.Rectangle{Max: size}) {
				t.Fatalf("direction %d: bounds %v, want %v", direction, m.Bounds(), size)
			}
			p := newPhoto(m)
			for corner := range 4 {
				x, y := 2+(corner%2)*(size.X-5), 2+corner/2*(size.Y-5)
				white := corner%2 == want[0] && corner/2 == want[1]
				r, _, _, _ := m.At(x, y).RGBA()
				if (r > 0x8000) != white || (p.colors[3*(y*p.width+x)] > 128) != white {
					t.Errorf("direction %d, corner %d: wrong color", direction, corner)
				}
			}
		}
	}
	// Direction 5 swaps rows and columns: the first row becomes the first column.
	stored = image.NewGray(image.Rect(0, 0, 32, 16))
	draw.Draw(stored, image.Rect(8, 0, 32, 8), image.White, image.Point{}, draw.Src)
	m, err := Decode(bytes.NewReader(withDirection(t, stored, binary.BigEndian, 5)))
	if err != nil {
		t.Fatal(err)
	}
	if r, _, _, _ := m.At(2, 28).RGBA(); r < 0x8000 {
		t.Error("direction 5 does not swap rows and columns")
	}
}

func TestDecode(t *testing.T) {
	var file bytes.Buffer
	if err := png.Encode(&file, halves(9, 4)); err != nil {
		t.Fatal(err)
	}
	m, err := Decode(iotest.OneByteReader(bytes.NewReader(file.Bytes())))
	if err != nil || m.Bounds().Dx() != 9 || m.Bounds().Dy() != 4 {
		t.Errorf("PNG: got %v", err)
	}
	// The same file, but it says that it has 100,000 x 100,000 points.
	huge := slices.Clone(file.Bytes())
	binary.BigEndian.PutUint32(huge[16:], 100_000)
	binary.BigEndian.PutUint32(huge[20:], 100_000)
	binary.BigEndian.PutUint32(huge[29:], crc(huge[12:29]))
	if _, err := Decode(bytes.NewReader(huge)); !errors.Is(err, gonet.ErrShape) {
		t.Errorf("huge image: got %v, want ErrShape", err)
	}
	if _, err := Decode(strings.NewReader("hello")); !errors.Is(err, image.ErrFormat) {
		t.Errorf("text: got %v, want ErrFormat", err)
	}
	if _, err := Decode(bytes.NewReader(file.Bytes()[:40])); err == nil {
		t.Error("no error for half a file")
	}
}

func FuzzDecode(f *testing.F) {
	small := image.NewGray(image.Rect(0, 0, 8, 8))
	f.Add(withDirection(f, small, binary.LittleEndian, 6))
	f.Add(withDirection(f, small, binary.BigEndian, 3))
	f.Fuzz(func(t *testing.T, data []byte) {
		if d := directionOf(data); d < 1 || d > 8 {
			t.Fatalf("direction %d", d)
		}
		if c, _, err := image.DecodeConfig(bytes.NewReader(data)); err != nil || c.Width*c.Height > 1<<16 {
			return
		}
		m, err := Decode(bytes.NewReader(data))
		if err != nil {
			return
		}
		if _, err := (Settings{Width: 5, Height: 4, ShorterSide: 6}).Prepare(m); err != nil && !errors.Is(err, gonet.ErrShape) {
			t.Fatal(err)
		}
	})
}

func FuzzLoad(f *testing.F) {
	f.Add([]byte(`{"do_center_crop": true, "crop_size": 5, "size": {"shortest_edge": 6}, "resample": 3, "image_mean": [0, 0, 0], "image_std": [1, 1, 1]}`))
	f.Fuzz(func(t *testing.T, data []byte) {
		s, err := Load(bytes.NewReader(data))
		if err != nil || max(s.Width, s.Height, s.ShorterSide) > 500 {
			return
		}
		if _, err := s.Prepare(halves(5, 6)); err != nil {
			t.Fatal(err)
		}
	})
}

func BenchmarkPrepare(b *testing.B) {
	s := Settings{Width: 224, Height: 224, ShorterSide: 256, Method: Bicubic}
	for _, size := range []image.Point{{640, 480}, {4000, 3000}} {
		m := image.NewYCbCr(image.Rectangle{Max: size}, image.YCbCrSubsampleRatio420) // as in JPEG files
		for name, m := range map[string]image.Image{"upright": m, "turned": turned{m, 6}} {
			b.Run(fmt.Sprintf("%dx%d/%s", size.X, size.Y, name), func(b *testing.B) {
				for b.Loop() {
					if _, err := s.Prepare(m); err != nil {
						b.Fatal(err)
					}
				}
			})
		}
	}
}

func crc(data []byte) uint32 { return crc32.ChecksumIEEE(data) }
