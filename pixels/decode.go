package pixels

import (
	"bufio"
	"bytes"
	"encoding/binary"
	"fmt"
	"image"
	"image/color"
	_ "image/gif" // the formats that image.Decode can read
	_ "image/jpeg"
	_ "image/png"
	"io"
	"os"

	"github.com/lnashier/gonet"
)

// maxPoints is the most points of an image that Decode reads. They need up to 4
// bytes each, or 8 in rare files.
const maxPoints = 100_000_000

// Decode reads a JPEG, PNG or GIF image, and others for which the program
// imports a package that registers itself with [image.RegisterFormat]. If a JPEG
// file says that the photo must be turned, as those from phones often do, Decode
// turns it.
//
// It returns gonet.ErrShape for images with more than 100 million points, before
// it reads them. So a small file cannot use up all memory.
func Decode(r io.Reader) (image.Image, error) {
	// What is read to learn the size and direction is read again to decode.
	var start bytes.Buffer
	config, format, err := image.DecodeConfig(io.TeeReader(r, &start))
	if err != nil {
		return nil, fmt.Errorf("pixels: decode: %w", err)
	}
	if config.Width < 1 || config.Height < 1 || config.Width > maxPoints/config.Height {
		return nil, fmt.Errorf("pixels: decode: %w: an image of %d x %d points", gonet.ErrShape, config.Width, config.Height)
	}
	direction := 1
	if format == "jpeg" {
		direction = directionOf(start.Bytes())
	}
	picture, _, err := image.Decode(bufio.NewReader(io.MultiReader(&start, r)))
	if err != nil {
		return nil, fmt.Errorf("pixels: decode: %w", err)
	}
	if direction == 1 {
		return picture, nil
	}
	return turned{picture, direction}, nil
}

// DecodeFile reads an image from a file. See Decode.
func DecodeFile(name string) (image.Image, error) {
	f, err := os.Open(name)
	if err != nil {
		return nil, fmt.Errorf("pixels: decode: %w", err)
	}
	defer f.Close()
	picture, err := Decode(f)
	if err != nil {
		return nil, fmt.Errorf("%s: %w", name, err)
	}
	return picture, nil
}

// directionOf returns the direction that a JPEG file has in its Exif part, from
// 1 to 8, where 1 is upright. That is also the result if there is none.
func directionOf(file []byte) int {
	if len(file) < 2 {
		return 1
	}
	file = file[2:] // the start of every JPEG file
	for len(file) >= 4 && file[0] == 0xff {
		size := int(binary.BigEndian.Uint16(file[2:]))
		if size < 2 || len(file) < 2+size {
			return 1
		}
		if part, ok := bytes.CutPrefix(file[4:2+size], []byte("Exif\x00\x00")); ok && file[1] == 0xe1 {
			return exifDirection(part)
		}
		if file[1] == 0xda { // the image itself
			return 1
		}
		file = file[2+size:]
	}
	return 1
}

// exifDirection reads the direction from the first list of an Exif part, which
// has the format of a TIFF file.
func exifDirection(part []byte) int {
	var order binary.ByteOrder = binary.LittleEndian
	switch {
	case bytes.HasPrefix(part, []byte("II*\x00")):
	case bytes.HasPrefix(part, []byte("MM\x00*")):
		order = binary.BigEndian
	default:
		return 1
	}
	if len(part) < 8 {
		return 1
	}
	at := uint64(order.Uint32(part[4:]))
	if at+2 > uint64(len(part)) {
		return 1
	}
	list := part[at+2:]
	for range order.Uint16(part[at:]) {
		if len(list) < 12 {
			return 1
		}
		const direction, short = 0x112, 3
		if order.Uint16(list) == direction && order.Uint16(list[2:]) == short {
			if v := int(order.Uint16(list[8:])); v >= 1 && v <= 8 {
				return v
			}
			return 1
		}
		list = list[12:]
	}
	return 1
}

// turned is an image that is turned or mirrored, by the numbers of Exif.
type turned struct {
	image.Image
	direction int
}

func (t turned) Bounds() image.Rectangle {
	b := t.Image.Bounds()
	if t.direction >= 5 {
		return image.Rect(0, 0, b.Dy(), b.Dx())
	}
	return image.Rect(0, 0, b.Dx(), b.Dy())
}

func (t turned) At(x, y int) color.Color {
	b := t.Image.Bounds()
	x, y = stored(t.direction, x, y, b.Dx(), b.Dy())
	return t.Image.At(b.Min.X+x, b.Min.Y+y)
}

// stored returns where a point of a turned image is in the file, where it has
// the given size.
func stored(direction, x, y, width, height int) (int, int) {
	right, bottom := width-1, height-1
	switch direction {
	case 2: // mirrored
		x = right - x
	case 3: // upside down
		x, y = right-x, bottom-y
	case 4: // upside down and mirrored
		y = bottom - y
	case 5: // on its side, and mirrored
		x, y = y, x
	case 6: // on its left side
		x, y = y, bottom-x
	case 7: // on its other side, and mirrored
		x, y = right-y, bottom-x
	case 8: // on its right side
		x, y = right-y, x
	}
	return x, y
}
