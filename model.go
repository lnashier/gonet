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
	modelVersion = 1
)

// modelFile is version 1 of the model file. A change that older versions of
// this package would misread needs a new version.
type modelFile struct {
	Format  string       `json:"format"`
	Version int          `json:"version"`
	Inputs  int          `json:"inputs"`
	Layers  []modelLayer `json:"layers"`
}

type modelLayer struct {
	Size       int        `json:"size"`
	Activation Activation `json:"activation"`
	Weights    numbers    `json:"weights"` // one node after another
	Biases     numbers    `json:"biases"`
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
	m := modelFile{Format: modelFormat, Version: modelVersion, Inputs: nn.inputs}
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

	cfg := Config{Inputs: m.Inputs}
	for _, l := range m.Layers {
		cfg.Layers = append(cfg.Layers, Layer{Size: l.Size, Activation: l.Activation})
	}
	if err := cfg.validate(); err != nil {
		return nil, err
	}

	nn := &Network{inputs: m.Inputs}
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
