package gonet

import (
	"bytes"
	"encoding/json"
	"errors"
	"fmt"
	"io"
	"io/fs"
	"math/rand/v2"
	"os"
	"path/filepath"
)

const (
	modelFormat  = "gonet"
	modelVersion = 2 // the newest that Load can read
)

// modelFile is the content of a model file. Version 2 added scaling, and is
// used only for networks that have it, so that older versions of this package
// can read the others. A change that they would misread needs a new version.
type modelFile struct {
	Format        string        `json:"format"`
	Version       int           `json:"version"`
	Inputs        int           `json:"inputs"`
	Scaling       *modelScaling `json:"scaling,omitempty"`
	TargetScaling *modelScaling `json:"target_scaling,omitempty"`
	Layers        []modelLayer  `json:"layers"`
}

type modelScaling struct {
	Offsets numbers `json:"offsets"`
	Scales  numbers `json:"scales"`
}

type modelLayer struct {
	Size       int        `json:"size"`
	Activation Activation `json:"activation"`
	Weights    numbers    `json:"weights"` // one node after another
	Biases     numbers    `json:"biases"`
}

// newModelScaling returns nil for a zero scaling, to leave it out of the file.
func newModelScaling(s Scaling) *modelScaling {
	if s.isZero() {
		return nil
	}
	return &modelScaling{Offsets: s.Offsets, Scales: s.Scales}
}

// scaling is the reverse of newModelScaling. A scaling that is in the file
// must not be empty.
func (m *modelScaling) scaling() (Scaling, error) {
	if m == nil {
		return Scaling{}, nil
	}
	s := Scaling{Offsets: m.Offsets, Scales: m.Scales}
	if s.isZero() {
		return Scaling{}, errors.New("empty scaling")
	}
	return s, nil
}

// numbers is a list of numbers that rejects null, which JSON encoders in other
// languages write for NaN and encoding/json reads as 0.
type numbers []float64

func (n *numbers) UnmarshalJSON(data []byte) error {
	if bytes.Contains(data, []byte("null")) {
		return errors.New("null is not a number")
	}
	return json.Unmarshal(data, (*[]float64)(n))
}

// Save writes the network to w as JSON.
func (nn *Network) Save(w io.Writer) error {
	m := modelFile{
		Format:        modelFormat,
		Version:       1,
		Inputs:        nn.inputs,
		Scaling:       newModelScaling(nn.scaling),
		TargetScaling: newModelScaling(nn.targetScaling),
	}
	if m.Scaling != nil || m.TargetScaling != nil {
		m.Version = 2
	}
	for _, l := range nn.layers {
		m.Layers = append(m.Layers, modelLayer{
			Size:       len(l.biases),
			Activation: l.activation,
			Weights:    l.weights,
			Biases:     l.biases,
		})
	}
	if err := json.NewEncoder(w).Encode(m); err != nil {
		return fmt.Errorf("gonet: save: %w", err)
	}
	return nil
}

// Load reads a network written by Save. It reads r to the end.
func Load(r io.Reader) (*Network, error) {
	data, err := io.ReadAll(r)
	if err != nil {
		return nil, fmt.Errorf("gonet: load: %w", err)
	}
	nn, err := parseModel(data)
	if err != nil {
		return nil, fmt.Errorf("gonet: %w: %w", ErrModel, err)
	}
	return nn, nil
}

func parseModel(data []byte) (*Network, error) {
	// The header comes first, so that a newer file is reported as such and not
	// as having unknown fields.
	var header struct {
		Format  string `json:"format"`
		Version int    `json:"version"`
	}
	if err := json.Unmarshal(data, &header); err != nil {
		return nil, err
	}
	if header.Format != modelFormat {
		return nil, fmt.Errorf("format is %q, want %q", header.Format, modelFormat)
	}
	if header.Version > modelVersion {
		return nil, fmt.Errorf("version %d is newer than this package supports (%d)", header.Version, modelVersion)
	}
	if header.Version < 1 {
		return nil, fmt.Errorf("unknown version %d", header.Version)
	}

	var m modelFile
	dec := json.NewDecoder(bytes.NewReader(data))
	dec.DisallowUnknownFields()
	if err := dec.Decode(&m); err != nil {
		return nil, err
	}

	if hasScaling := m.Scaling != nil || m.TargetScaling != nil; hasScaling != (m.Version >= 2) {
		return nil, fmt.Errorf("version %d with scaling: %t", m.Version, hasScaling)
	}
	cfg := Config{Inputs: m.Inputs}
	var err error
	if cfg.Scaling, err = m.Scaling.scaling(); err != nil {
		return nil, err
	}
	if cfg.TargetScaling, err = m.TargetScaling.scaling(); err != nil {
		return nil, err
	}
	for _, l := range m.Layers {
		cfg.Layers = append(cfg.Layers, Layer{Size: l.Size, Activation: l.Activation})
	}
	if err := cfg.validate(); err != nil {
		return nil, err
	}

	nn := &Network{inputs: m.Inputs, scaling: cfg.Scaling, targetScaling: cfg.TargetScaling}
	inputs := m.Inputs
	for i, l := range m.Layers {
		if want := l.Size * inputs; len(l.Weights) != want {
			return nil, fmt.Errorf("layer %d: got %d weights, want %d", i, len(l.Weights), want)
		}
		if len(l.Biases) != l.Size {
			return nil, fmt.Errorf("layer %d: got %d biases, want %d", i, len(l.Biases), l.Size)
		}
		nn.layers = append(nn.layers, layer{activation: l.Activation, weights: l.Weights, biases: l.Biases})
		inputs = l.Size
	}
	return nn, nil
}

// SaveFile writes the network to the named file, creating missing folders. An
// existing file is replaced only once the new one is complete, so a failed
// save does not damage it.
func (nn *Network) SaveFile(name string) error {
	if err := nn.saveFile(name); err != nil {
		return fmt.Errorf("gonet: save %s: %w", name, err)
	}
	return nil
}

func (nn *Network) saveFile(name string) (err error) {
	if err := os.MkdirAll(filepath.Dir(name), 0o755); err != nil {
		return err
	}
	// Replace the file a symbolic link points to, not the link.
	if target, err := filepath.EvalSymlinks(name); err == nil {
		name = target
	}

	tmp := fmt.Sprintf("%s.%016x.tmp", name, rand.Uint64())
	f, err := os.OpenFile(tmp, os.O_WRONLY|os.O_CREATE|os.O_EXCL, 0o666)
	if err != nil {
		return err
	}
	defer func() {
		if err != nil {
			f.Close() // does nothing if already closed
			os.Remove(tmp)
		}
	}()

	info, err := os.Stat(name)
	if err == nil {
		err = f.Chmod(info.Mode().Perm())
	} else if errors.Is(err, fs.ErrNotExist) {
		err = nil
	}
	if err != nil {
		return err
	}
	if err := nn.Save(f); err != nil {
		return err
	}
	if err := f.Sync(); err != nil {
		return err
	}
	if err := f.Close(); err != nil {
		return err
	}
	return os.Rename(tmp, name)
}

// LoadFile reads a network from a file written by SaveFile.
func LoadFile(name string) (*Network, error) {
	f, err := os.Open(name)
	if err != nil {
		return nil, fmt.Errorf("gonet: load: %w", err)
	}
	defer f.Close()
	nn, err := Load(f)
	if err != nil {
		return nil, fmt.Errorf("%s: %w", name, err)
	}
	return nn, nil
}
