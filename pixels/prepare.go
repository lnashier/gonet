package pixels

import (
	"fmt"
	"image"
	"image/draw"
	"math"

	"github.com/lnashier/gonet"
)

// Batch has the input of a model for one or more images, one after the other.
type Batch struct {
	Values []float32
	Shape  []int // images, colors, height and width; or with ColorsLast, images, height, width and colors
}

// Prepare converts images into one batch. It returns gonet.ErrConfig if the
// settings are invalid, and gonet.ErrShape without images or for an empty one.
func (s Settings) Prepare(images ...image.Image) (Batch, error) {
	if err := s.check(); err != nil {
		return Batch{}, fmt.Errorf("pixels: %w", err)
	}
	if len(images) == 0 {
		return Batch{}, fmt.Errorf("pixels: %w: no images", gonet.ErrShape)
	}

	// The number for each color, from 0 to 255.
	factor := s.Factor
	if factor == 0 {
		factor = 1.0 / 255
	}
	var numbers [3][256]float32
	for c := range numbers {
		spread := s.Spread[c]
		if spread == 0 {
			spread = 1
		}
		for v := range numbers[c] {
			numbers[c][v] = float32((float64(v)*factor - s.Mean[c]) / spread)
		}
	}

	points := s.Width * s.Height
	b := Batch{Values: make([]float32, 3*points*len(images)), Shape: []int{len(images), 3, s.Height, s.Width}}
	next, plane := 1, points // from one point to the next, and from one color to the next
	if s.ColorsLast {
		b.Shape = []int{len(images), s.Height, s.Width, 3}
		next, plane = 3, 1
	}
	for i, picture := range images {
		if picture == nil || picture.Bounds().Empty() {
			return Batch{}, fmt.Errorf("pixels: %w: image %d is empty", gonet.ErrShape, i)
		}
		p, left, top, err := s.fit(newPhoto(picture))
		if err != nil {
			return Batch{}, fmt.Errorf("pixels: image %d: %w", i, err)
		}
		values := b.Values[3*points*i:][:3*points]
		for y := range s.Height {
			row := p.colors[3*((top+y)*p.width+left):][:3*s.Width]
			for c := range 3 {
				at := y*s.Width*next + c*plane
				for x := c; x < len(row); x += 3 {
					values[at] = numbers[c][row[x]]
					at += next
				}
			}
		}
	}
	return b, nil
}

// fit changes the size of a photo, and returns where the part for the model
// starts.
func (s Settings) fit(p photo) (_ photo, left, top int, err error) {
	width, height := s.Width, s.Height
	if s.ShorterSide != 0 {
		shorter := min(p.width, p.height)
		width, height = s.ShorterSide*p.width/shorter, s.ShorterSide*p.height/shorter
	}
	// A very long and narrow image could need far more memory than it has.
	if width > maxPoints/max(height, p.height) {
		return p, 0, 0, fmt.Errorf("%w: %d x %d points is too narrow", gonet.ErrShape, p.width, p.height)
	}
	return p.resize(width, height, s.Method), (width - s.Width) / 2, (height - s.Height) / 2, nil
}

// photo has the colors of an image, 3 bytes for each point, one row after the
// other.
type photo struct {
	width, height int
	colors        []uint8
}

func newPhoto(picture image.Image) photo {
	if t, ok := picture.(turned); ok {
		// Turning the colors is much faster than asking for each point.
		from := newPhoto(t.Image)
		size := t.Bounds()
		p := photo{size.Dx(), size.Dy(), make([]uint8, len(from.colors))}
		for y := range p.height {
			for x := range p.width {
				a, b := stored(t.direction, x, y, from.width, from.height)
				copy(p.colors[3*(y*p.width+x):][:3], from.colors[3*(b*from.width+a):])
			}
		}
		return p
	}
	b := picture.Bounds()
	p := photo{b.Dx(), b.Dy(), make([]uint8, 3*b.Dx()*b.Dy())}
	// Row by row, which needs less memory. Transparent parts become white.
	row := image.NewRGBA(image.Rect(0, 0, p.width, 1))
	for y := range p.height {
		draw.Draw(row, row.Rect, image.White, image.Point{}, draw.Src)
		draw.Draw(row, row.Rect, picture, image.Pt(b.Min.X, b.Min.Y+y), draw.Over)
		to := p.colors[3*y*p.width:][:3*p.width]
		for x := range p.width {
			copy(to[3*x:3*x+3], row.Pix[4*x:])
		}
	}
	return p
}

// resize changes the size of a photo as Pillow 13 does: first the width, and then
// the height. Only if the height shrinks by more than twice as many points as the
// width, it is the other way around, which is less work. The order matters,
// because the colors are rounded in between.
func (p photo) resize(width, height int, m Method) photo {
	if less := p.height - height; less > 0 && less > 2*(p.width-width) {
		return p.resizeHeight(height, m).resizeWidth(width, m)
	}
	return p.resizeWidth(width, m).resizeHeight(height, m)
}

func (p photo) resizeWidth(width int, m Method) photo {
	if width == p.width {
		return p
	}
	out := photo{width, p.height, make([]uint8, 3*width*p.height)}
	all := weigh(p.width, width, m)
	for y := range p.height {
		from, to := p.colors[3*y*p.width:][:3*p.width], out.colors[3*y*width:][:3*width]
		for i, w := range all {
			var r, g, b int32 = half, half, half
			src := from[3*w.first:][:3*len(w.values)]
			for k, v := range w.values {
				r += v * int32(src[3*k])
				g += v * int32(src[3*k+1])
				b += v * int32(src[3*k+2])
			}
			to[3*i], to[3*i+1], to[3*i+2] = clamp(r), clamp(g), clamp(b)
		}
	}
	return out
}

func (p photo) resizeHeight(height int, m Method) photo {
	if height == p.height {
		return p
	}
	out := photo{p.width, height, make([]uint8, 3*p.width*height)}
	sums := make([]int32, 3*p.width)
	for i, w := range weigh(p.height, height, m) {
		for j := range sums {
			sums[j] = half
		}
		for k, v := range w.values {
			for j, c := range p.colors[3*(w.first+k)*p.width:][:len(sums)] {
				sums[j] += v * int32(c)
			}
		}
		to := out.colors[3*i*p.width:][:len(sums)]
		for j, sum := range sums {
			to[j] = clamp(sum)
		}
	}
	return out
}

// weights says how much some old points count for a new one, as multiples of
// 1/2^weightBits. Sums of 32 bits are enough: the weights of a point add up to
// 1, and to at most 1.4 without their signs.
type weights struct {
	first  int
	values []int32
}

const (
	weightBits = 22
	half       = 1 << (weightBits - 1) // for rounding
)

func clamp(sum int32) uint8 { return uint8(min(max(sum>>weightBits, 0), 255)) }

// weigh returns the weights for each new point of a row or column. If an image
// gets smaller, more old points count, so that no details are skipped.
func weigh(from, to int, m Method) []weights {
	curve, reach := triangle, 1.0
	if m == Bicubic {
		curve, reach = cubic, 2.0
	}
	scale := float64(from) / float64(to)
	wide := max(scale, 1)
	all := make([]weights, to)
	for i := range all {
		center := (float64(i) + 0.5) * scale
		first := max(int(center-reach*wide+0.5), 0)
		end := min(int(center+reach*wide+0.5), from)
		exact, sum := make([]float64, end-first), 0.0
		for k := range exact {
			exact[k] = curve((float64(first+k) - center + 0.5) * (1 / wide))
			sum += exact[k]
		}
		w := weights{first, make([]int32, len(exact))}
		for k, v := range exact {
			w.values[k] = int32(math.Round(v * (1 / sum) * (1 << weightBits)))
		}
		all[i] = w
	}
	return all
}

// triangle and cubic are 1 at a distance of 0, and 0 from 1 or 2 on.

func triangle(x float64) float64 { return max(0, 1-math.Abs(x)) }

func cubic(x float64) float64 {
	const a = -0.5
	x = math.Abs(x)
	switch {
	case x < 1:
		return ((a+2)*x-(a+3))*x*x + 1
	case x < 2:
		return (((x-5)*x+8)*x - 4) * a
	}
	return 0
}
