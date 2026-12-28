package main

import (
	"image"
	"image/color"
	"image/draw"
	_ "image/gif" // the formats that image.Decode can read
	_ "image/jpeg"
	_ "image/png"
	"math"
	"os"
)

// photo has the colors of an image, 3 bytes for each point, one row after the
// other.
type photo struct {
	width, height int
	colors        []uint8
}

func readPhoto(name string) (photo, error) {
	f, err := os.Open(name)
	if err != nil {
		return photo{}, err
	}
	defer f.Close()
	picture, _, err := image.Decode(f)
	if err != nil {
		return photo{}, err
	}
	return newPhoto(picture), nil
}

func newPhoto(picture image.Image) photo {
	b := picture.Bounds()
	p := photo{b.Dx(), b.Dy(), make([]uint8, 0, 3*b.Dx()*b.Dy())}
	// Transparent parts become white.
	plain := image.NewRGBA(image.Rect(0, 0, p.width, p.height))
	draw.Draw(plain, plain.Bounds(), image.NewUniform(color.White), image.Point{}, draw.Src)
	draw.Draw(plain, plain.Bounds(), picture, b.Min, draw.Over)
	for i := 0; i < len(plain.Pix); i += 4 {
		p.colors = append(p.colors, plain.Pix[i:i+3]...)
	}
	return p
}

// resize changes the size of a photo with the bicubic method. It gives exactly
// the same bytes as the library Pillow, which most models were trained with.
func (p photo) resize(width, height int) photo {
	if width != p.width {
		out := photo{width, p.height, make([]uint8, 3*width*p.height)}
		for i, w := range weigh(p.width, width) {
			for y := range p.height {
				w.sum(out.colors[3*(y*width+i):], p.colors[3*y*p.width:], 3)
			}
		}
		p = out
	}
	if height != p.height {
		out := photo{p.width, height, make([]uint8, 3*p.width*height)}
		for i, w := range weigh(p.height, height) {
			for x := range p.width {
				w.sum(out.colors[3*(i*p.width+x):], p.colors[3*x:], 3*p.width)
			}
		}
		p = out
	}
	return p
}

// weights says how much some old points count for a new one.
type weights struct {
	first  int
	values []int // as multiples of 1/2^weightBits
}

const weightBits = 22

// weigh returns the weights for each new point of a row or column. When a photo
// gets smaller, more old points count, so that no details are skipped.
func weigh(from, to int) []weights {
	scale := float64(from) / float64(to)
	wide := max(scale, 1)
	all := make([]weights, to)
	for i := range all {
		center := (float64(i) + 0.5) * scale
		first := max(int(center-2*wide+0.5), 0)
		end := min(int(center+2*wide+0.5), from)
		exact, sum := make([]float64, end-first), 0.0
		for k := range exact {
			exact[k] = cubic((float64(first+k) - center + 0.5) * (1 / wide))
			sum += exact[k]
		}
		w := weights{first, make([]int, len(exact))}
		for k, v := range exact {
			w.values[k] = int(math.Round(v / sum * (1 << weightBits)))
		}
		all[i] = w
	}
	return all
}

// cubic is the bicubic curve: 1 at distance 0, and 0 from distance 2 on.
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

// sum writes the weighted sum of points that are step bytes apart, for each of
// the three colors.
func (w weights) sum(dst, src []uint8, step int) {
	for c := range 3 {
		sum := 1 << (weightBits - 1) // for rounding
		for k, v := range w.values {
			sum += v * int(src[(w.first+k)*step+c])
		}
		dst[c] = uint8(min(max(sum>>weightBits, 0), 255))
	}
}

// forModel returns the colors as the model takes them: the middle of the photo
// in 224 x 224 points, with all red values first, then green, then blue.
func (p photo) forModel() []float32 {
	const short, size = 256, 224
	if p.width < p.height {
		p = p.resize(short, short*p.height/p.width)
	} else {
		p = p.resize(short*p.width/p.height, short)
	}
	// Averages and spreads of the photos that the model was trained with.
	average, spread := [3]float32{0.485, 0.456, 0.406}, [3]float32{0.229, 0.224, 0.225}
	left, top := (p.width-size)/2, (p.height-size)/2
	values := make([]float32, 3*size*size)
	for y := range size {
		for x := range size {
			for c := range 3 {
				v := float32(p.colors[3*((top+y)*p.width+left+x)+c]) / 255
				values[(c*size+y)*size+x] = (v - average[c]) / spread[c]
			}
		}
	}
	return values
}
