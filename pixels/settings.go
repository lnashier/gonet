// Package pixels turns images into the numbers that image models take. Load the
// preprocessor_config.json file that comes with a model with [LoadFile], or fill
// in [Settings], and convert images with [Settings.Prepare].
//
// Images get the same size and colors as in training with the library Pillow, to
// the last bit. Transparent parts become white.
//
// Errors are those of package gonet; check them with errors.Is.
package pixels

import (
	"cmp"
	"encoding/json"
	"errors"
	"fmt"
	"io"
	"math"
	"os"

	"github.com/lnashier/gonet"
)

// Settings say how a model takes images. The zero value of a field that has a
// default means that default.
type Settings struct {
	// Width and Height are the size that the model takes.
	Width, Height int
	// ShorterSide is the size of the shorter side of an image before its middle
	// is cut out. With 0, both sides change to Width and Height, which can
	// distort the image.
	ShorterSide int
	// Method is how to change the size.
	Method Method
	// Factor is what the colors, from 0 to 255, are multiplied by. The default is
	// 1/255.
	Factor float64
	// Mean is then subtracted from red, green and blue, and the result divided by
	// Spread. The default for Spread is 1.
	Mean, Spread [3]float64
	// ColorsLast makes the colors the last dimension of the result, as many
	// models from TensorFlow have it, and not the second.
	ColorsLast bool
}

// Method is a way to change the size of an image.
type Method int

const (
	Bilinear Method = iota
	Bicubic
)

func (m Method) String() string {
	switch m {
	case Bilinear:
		return "bilinear"
	case Bicubic:
		return "bicubic"
	}
	return fmt.Sprintf("Method(%d)", int(m))
}

// maxSize limits the sizes in settings.
const maxSize = 1 << 14

func (s Settings) check() error {
	for _, v := range []int{s.Width, s.Height} {
		if v < 1 || v > maxSize {
			return fmt.Errorf("%w: a size of %d x %d", gonet.ErrConfig, s.Width, s.Height)
		}
	}
	if s.ShorterSide != 0 && (s.ShorterSide < max(s.Width, s.Height) || s.ShorterSide > maxSize) {
		return fmt.Errorf("%w: a shorter side of %d for a size of %d x %d", gonet.ErrConfig, s.ShorterSide, s.Width, s.Height)
	}
	if s.Method != Bilinear && s.Method != Bicubic {
		return fmt.Errorf("%w: %v", gonet.ErrConfig, s.Method)
	}
	for _, v := range [...]float64{s.Factor, s.Mean[0], s.Mean[1], s.Mean[2], s.Spread[0], s.Spread[1], s.Spread[2]} {
		if math.IsNaN(v) || math.IsInf(v, 0) {
			return fmt.Errorf("%w: a factor, mean or spread of %v", gonet.ErrConfig, v)
		}
	}
	return nil
}

// Load reads a preprocessor_config.json file. It returns gonet.ErrModel if the
// file is invalid, and gonet.ErrUnsupported if the model needs something that
// this package does not have.
func Load(r io.Reader) (Settings, error) {
	data, err := io.ReadAll(r)
	if err != nil {
		return Settings{}, fmt.Errorf("pixels: load: %w", err)
	}
	s, err := read(data)
	if err != nil {
		if !errors.Is(err, gonet.ErrUnsupported) {
			err = fmt.Errorf("%w: %w", gonet.ErrModel, err)
		}
		return Settings{}, fmt.Errorf("pixels: load: %w", err)
	}
	return s, nil
}

// LoadFile reads a preprocessor_config.json file. See Load.
func LoadFile(name string) (Settings, error) {
	f, err := os.Open(name)
	if err != nil {
		return Settings{}, fmt.Errorf("pixels: load: %w", err)
	}
	defer f.Close()
	s, err := Load(f)
	if err != nil {
		return Settings{}, fmt.Errorf("%s: %w", name, err)
	}
	return s, nil
}

// size is a size in a file: one number for both sides, or an object.
type size struct {
	One      int
	Height   int `json:"height"`
	Width    int `json:"width"`
	Shortest int `json:"shortest_edge"`
	Longest  int `json:"longest_edge"`
}

func (s *size) UnmarshalJSON(data []byte) error {
	if json.Unmarshal(data, &s.One) == nil {
		return nil
	}
	type plain size // without this method
	return json.Unmarshal(data, (*plain)(s))
}

func read(data []byte) (Settings, error) {
	var f struct {
		Resize    *bool     `json:"do_resize"`
		Crop      *bool     `json:"do_center_crop"`
		Rescale   *bool     `json:"do_rescale"`
		Normalize *bool     `json:"do_normalize"`
		Pad       bool      `json:"do_pad"`
		Offset    bool      `json:"rescale_offset"`
		Size      *size     `json:"size"`
		CropSize  *size     `json:"crop_size"`
		CropPart  float64   `json:"crop_pct"`
		Method    *int      `json:"resample"`
		Factor    float64   `json:"rescale_factor"`
		Mean      []float64 `json:"image_mean"`
		Spread    []float64 `json:"image_std"`
	}
	if err := json.Unmarshal(data, &f); err != nil {
		return Settings{}, err
	}
	yes := func(v *bool) bool { return v == nil || *v }
	unsupported := func(what string, value any) (Settings, error) {
		return Settings{}, fmt.Errorf("%w: %s %v", gonet.ErrUnsupported, what, value)
	}
	if f.Size == nil {
		return Settings{}, errors.New("no size")
	}
	switch {
	case !yes(f.Resize):
		return unsupported("do_resize", false)
	case f.Pad:
		return unsupported("do_pad", true)
	case f.Offset:
		return unsupported("rescale_offset", true)
	case f.Size.Longest != 0:
		return unsupported("longest_edge", f.Size.Longest)
	}

	s := Settings{Width: f.Size.Width, Height: f.Size.Height}
	shorter := cmp.Or(f.Size.Shortest, f.Size.One)
	switch {
	case f.Crop != nil && *f.Crop:
		if f.CropSize == nil || shorter == 0 {
			return unsupported("do_center_crop without", "crop_size or shortest_edge")
		}
		s.Width, s.Height = cmp.Or(f.CropSize.Width, f.CropSize.One), cmp.Or(f.CropSize.Height, f.CropSize.One)
		s.ShorterSide = shorter
	case f.CropPart != 0 && shorter != 0:
		// Here the size is the one after cutting out the middle. Large ones are
		// not cut.
		s.Width, s.Height = shorter, shorter
		if shorter < 384 {
			if !(f.CropPart > 0 && f.CropPart <= 1) {
				return Settings{}, fmt.Errorf("crop_pct %v", f.CropPart)
			}
			s.ShorterSide = int(float64(shorter) / f.CropPart)
		}
	case f.Size.One != 0:
		s.Width, s.Height = f.Size.One, f.Size.One
	case shorter != 0:
		return unsupported("shortest_edge without cutting:", shorter)
	}

	switch {
	case f.Method == nil && s.ShorterSide == 0:
		s.Method = Bilinear // what models without this setting use
	case f.Method == nil:
		return unsupported("a file without", "resample")
	case *f.Method == 2:
		s.Method = Bilinear
	case *f.Method == 3:
		s.Method = Bicubic
	default:
		return unsupported("resample", *f.Method)
	}

	s.Factor = cmp.Or(f.Factor, 1.0/255)
	if !yes(f.Rescale) {
		s.Factor = 1
	}
	if yes(f.Normalize) {
		if len(f.Mean) != 3 || len(f.Spread) != 3 {
			return Settings{}, fmt.Errorf("image_mean %v and image_std %v, want 3 values each", f.Mean, f.Spread)
		}
		s.Mean, s.Spread = [3]float64(f.Mean), [3]float64(f.Spread)
	}
	return s, s.check()
}
