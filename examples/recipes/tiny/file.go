package tiny

import (
	"bytes"
	"compress/gzip"
	"encoding/json"
	"errors"
	"fmt"
	"io"
	"math"

	"github.com/lnashier/gonet"
)

// network is the file that gonet saves, as far as this package needs it.
type network struct {
	Format  string  `json:"format"`
	Version int     `json:"version"`
	Inputs  int     `json:"inputs"`
	Layers  []layer `json:"layers"`
}

type layer struct {
	Size       int       `json:"size"`
	Activation string    `json:"activation"`
	Weights    []float64 `json:"weights"`
	Biases     []float64 `json:"biases"`
}

// small is the content of our own file, before compression. It has one byte for
// each weight instead of about 20.
type small struct {
	Inputs int          `json:"inputs"`
	Layers []smallLayer `json:"layers"`
}

type smallLayer struct {
	Activation string    `json:"activation"`
	Biases     []float32 `json:"biases"`
	Scales     []float32 `json:"scales"`  // for each node, what a weight of 1 stands for
	Weights    []byte    `json:"weights"` // from -127 to 127, plus 128
}

// shrink writes a network with rounded weights.
func shrink(nn *gonet.Network) ([]byte, error) {
	var saved bytes.Buffer
	if err := nn.Save(&saved); err != nil {
		return nil, err
	}
	var n network
	if err := json.Unmarshal(saved.Bytes(), &n); err != nil {
		return nil, err
	}
	s := small{Inputs: n.Inputs}
	inputs := n.Inputs
	for _, l := range n.Layers {
		r := smallLayer{Activation: l.Activation, Weights: make([]byte, len(l.Weights))}
		for node := range l.Size {
			weights := l.Weights[node*inputs:][:inputs]
			largest := 0.0
			for _, w := range weights {
				largest = max(largest, math.Abs(w))
			}
			scale := float32(largest / 127)
			for i, w := range weights {
				value := 0.0
				if scale > 0 {
					value = math.Round(w / float64(scale))
				}
				r.Weights[node*inputs+i] = byte(max(-127, min(127, value)) + 128)
			}
			r.Scales = append(r.Scales, scale)
			r.Biases = append(r.Biases, float32(l.Biases[node]))
		}
		s.Layers = append(s.Layers, r)
		inputs = l.Size
	}

	var file bytes.Buffer
	z, err := gzip.NewWriterLevel(&file, gzip.BestCompression)
	if err != nil {
		return nil, err
	}
	if err := errors.Join(json.NewEncoder(z).Encode(s), z.Close()); err != nil {
		return nil, err
	}
	return file.Bytes(), nil
}

// maxFile limits the size of a file after decompression.
const maxFile = 10 << 20

// expand reads a network that shrink wrote.
func expand(file []byte) (*gonet.Network, error) {
	z, err := gzip.NewReader(bytes.NewReader(file))
	if err != nil {
		return nil, fmt.Errorf("%w: %w", gonet.ErrModel, err)
	}
	data, err := io.ReadAll(io.LimitReader(z, maxFile))
	if err != nil {
		return nil, fmt.Errorf("%w: %w", gonet.ErrModel, err)
	}
	var s small
	if err := json.Unmarshal(data, &s); err != nil {
		return nil, fmt.Errorf("%w: %w", gonet.ErrModel, err)
	}
	if s.Inputs != inputs || len(s.Layers) == 0 || len(s.Layers[len(s.Layers)-1].Biases) != outputs {
		return nil, fmt.Errorf("%w: the network is for another version of this example", gonet.ErrModel)
	}
	n := network{Format: "gonet", Version: 1, Inputs: s.Inputs}
	inputs := s.Inputs
	for i, l := range s.Layers {
		size := len(l.Biases)
		if len(l.Scales) != size || len(l.Weights) != size*inputs {
			return nil, fmt.Errorf("%w: layer %d has the wrong size", gonet.ErrModel, i)
		}
		r := layer{Size: size, Activation: l.Activation, Weights: make([]float64, len(l.Weights))}
		for j, w := range l.Weights {
			r.Weights[j] = float64(l.Scales[j/inputs]) * (float64(w) - 128)
		}
		for _, b := range l.Biases {
			r.Biases = append(r.Biases, float64(b))
		}
		n.Layers = append(n.Layers, r)
		inputs = size
	}
	saved, err := json.Marshal(n)
	if err != nil {
		return nil, err
	}
	return gonet.Load(bytes.NewReader(saved))
}
