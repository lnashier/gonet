// Package onnx runs ONNX models in pure Go, such as language and image models
// that were trained with PyTorch. It can only predict. To train a simple network
// from an ONNX file further, use [gonet.ImportONNX].
//
// Load a model with [LoadFile] and use it with [Model.Run]. The package supports
// the operators that BERT, ResNet and similar models need. Errors are those of
// package gonet; check them with errors.Is.
package onnx

import (
	"context"
	"errors"
	"fmt"
	"io"
	"os"
	"slices"
	"strings"

	"github.com/lnashier/gonet"
	"github.com/lnashier/gonet/internal/onnxfile"
)

// Model is a model that is ready to run. Any number of goroutines may use it at
// the same time.
type Model struct {
	inputs  []Value
	outputs []Value

	steps     []step
	values    int             // how many different values the steps have
	constants map[int]*Tensor // by the number of the value
	inputAt   []int           // the number of the value for each input
	outputAt  []int

	byteInputs map[int]kind // the inputs with 8-bit integers
}

// Value describes an input or output of a model.
type Value struct {
	Name  string
	Shape []int // -1 where the size may vary; nil if it is not known
	Ints  bool  // holds integers, and not floating-point numbers
}

// step is an operator with the numbers of the values that it takes and returns.
type step struct {
	name    string // for errors
	run     operator
	inputs  []int // -1 for one that is left out
	outputs []int
	last    []int // values that no later step needs
}

// operator computes the outputs of a step. An input that is left out is nil. It
// must not change its inputs, but may return them. For the exception, see reuse.
type operator func(inputs []*Tensor) ([]*Tensor, error)

// Load reads an ONNX model and prepares it. It returns gonet.ErrModel if the file
// is invalid, and gonet.ErrUnsupported with the names of all operators that this
// package does not have. It reads r to the end, so limit the size of files that
// you do not trust.
func Load(r io.Reader) (*Model, error) {
	data, err := io.ReadAll(r)
	if err != nil {
		return nil, fmt.Errorf("onnx: load: %w", err)
	}
	return load(data)
}

func load(data []byte) (*Model, error) {
	m, err := newModel(data)
	if err != nil {
		if !errors.Is(err, gonet.ErrUnsupported) {
			err = fmt.Errorf("%w: %w", gonet.ErrModel, err)
		}
		return nil, fmt.Errorf("onnx: load: %w", err)
	}
	return m, nil
}

// LoadFile reads an ONNX model from a file. See Load. For large models, it needs
// less memory than Load, because it knows the size of the file.
func LoadFile(name string) (*Model, error) {
	data, err := os.ReadFile(name)
	if err != nil {
		return nil, fmt.Errorf("onnx: load: %w", err)
	}
	m, err := load(data)
	if err != nil {
		return nil, fmt.Errorf("%s: %w", name, err)
	}
	return m, nil
}

func newModel(data []byte) (*Model, error) {
	file, err := onnxfile.Parse(data)
	if err != nil {
		return nil, err
	}
	return fromGraph(file)
}

// fromGraph turns the contents of a file, which it changes, into a model.
func fromGraph(file *onnxfile.Model) (*Model, error) {
	if len(file.Outputs) == 0 {
		return nil, errors.New("no outputs")
	}
	if err := checkOperators(file); err != nil {
		return nil, err
	}

	simplify(file)

	m := &Model{constants: map[int]*Tensor{}, byteInputs: map[int]kind{}}
	foldLeft := 1 << 16 // values that fold may compute
	for _, c := range file.Constants {
		if size, err := c.Size(); err == nil {
			foldLeft += 2 * size
		}
	}
	numbers := map[string]int{}
	define := func(name string) int {
		numbers[name] = m.values
		m.values++
		return numbers[name]
	}
	// find returns the number of a value that must be defined already.
	find := func(name string) (int, error) {
		if i, ok := numbers[name]; ok {
			return i, nil
		}
		c := file.Constants[name]
		if c == nil {
			return 0, fmt.Errorf("%q is used before it is defined", name)
		}
		t, err := fromFile(c)
		if err != nil {
			return 0, fmt.Errorf("constant %q: %w", name, err)
		}
		i := define(name)
		m.constants[i] = t
		return i, nil
	}

	for _, in := range file.Inputs {
		m.inputs = append(m.inputs, newValue(in))
		if k, ok := byteKindOf(in.Kind); ok {
			m.byteInputs[len(m.inputs)-1] = k
		}
		m.inputAt = append(m.inputAt, define(in.Name))
	}
	p := preparing{Model: m, done: map[weights]int{}, groups: map[int]int{}, users: map[string]int{}}
	for _, n := range file.Nodes {
		for _, name := range n.Inputs {
			p.users[name]++
		}
	}
	for _, out := range file.Outputs {
		p.users[out.Name]++
	}
	for _, n := range file.Nodes {
		run, err := operators[n.Operator](n, file.Opset)
		if err != nil {
			return nil, fmt.Errorf("%s: %w", n, err)
		}
		if !readsBytes[n.Operator] {
			run = withoutBytes(run)
		}
		s := step{name: n.String(), run: run}
		for _, name := range n.Inputs {
			i := -1
			if name != "" {
				if i, err = find(name); err != nil {
					return nil, fmt.Errorf("%s: %w", n, err)
				}
			}
			s.inputs = append(s.inputs, i)
		}
		for _, name := range n.Outputs {
			i := -1
			if name != "" {
				i = define(name)
			}
			s.outputs = append(s.outputs, i)
		}
		if results := m.fold(n, s, &foldLeft); results != nil {
			for j, i := range s.outputs {
				if i >= 0 {
					results[j].buffer = nil
					m.constants[i] = results[j]
				}
			}
			continue
		}
		p.prepare(n, &s)
		m.steps = append(m.steps, s)
	}
	for _, out := range file.Outputs {
		i, err := find(out.Name)
		if err != nil {
			return nil, fmt.Errorf("output: %w", err)
		}
		m.outputs = append(m.outputs, newValue(out))
		m.outputAt = append(m.outputAt, i)
	}
	m.dropUnused()
	m.findLastUses()
	return m, nil
}

// weights says which constant to prepare, and how.
type weights struct {
	value     int
	transpose bool
	groups    int   // for the filters of a convolution, or 0
	zero      int64 // for 8-bit integers
	scaled    bool  // whether an operator that simplify merged takes them
}

// preparing replaces the weights of matrix multiplications and convolutions by
// prepared ones, while a model is loaded.
type preparing struct {
	*Model
	done   map[weights]int // the numbers of the prepared ones
	groups map[int]int     // for which groups filters are prepared; the first ones win
	users  map[string]int  // how often a value is needed
}

func (p *preparing) prepare(n *onnxfile.Node, s *step) {
	if len(s.inputs) < 2 {
		return
	}
	w := weights{value: s.inputs[1], scaled: n.Operator == scaledMul || n.Operator == scaledConv}
	switch n.Operator {
	case "MatMul":
	case "Gemm":
		w.transpose = n.Int("transB", 0) != 0
	case "Conv", "ConvInteger", scaledConv:
		w.groups = n.Int("group", 1)
		if n.Operator != "Conv" && len(s.inputs) > 3 {
			w.zero = int64(s.inputs[3]) // which zeros; the same filters can have others elsewhere
		}
		if other, ok := p.groups[w.value]; ok && other != w.groups {
			return
		}
		p.groups[w.value] = w.groups
	case "MatMulInteger", scaledMul:
		if len(s.inputs) > 3 && s.inputs[3] >= 0 {
			points := p.constants[s.inputs[3]]
			if points == nil {
				return
			}
			zeros, err := zerosOf(points, points.len())
			if err != nil || len(zeros) != 1 {
				return // with several, there is no fast way
			}
			w.zero = zeros[0]
		}
	default:
		return
	}
	t := p.constants[w.value]
	if t == nil {
		return
	}
	at, ok := p.done[w]
	if !ok {
		if w.transpose && len(t.shape) == 2 {
			t = permute(t, []int{1, 0})
		}
		switch n.Operator {
		case "ConvInteger", scaledConv:
			if w.scaled {
				if fast := p.dotFilters(t, s, w.groups); fast != nil {
					t = fast
					break
				}
			}
			t = p.centerFilters(t, s)
			if t == nil {
				return
			}
			if fast := prepareFilters(t, w.groups); fast != nil {
				t = fast
			}
		case "Conv":
			t = prepareFilters(t, w.groups)
		case scaledMul:
			if fast := prepareDots(t, w.zero); fast != nil {
				t = fast
			} else {
				t = prepareBytes(t, w.zero)
			}
		case "MatMulInteger":
			t = prepareBytes(t, w.zero)
		default:
			t = prepare(t)
		}
		if t == nil {
			return
		}
		at = p.values
		p.values++
		p.constants[at], p.done[w] = t, at
	}
	s.inputs[1] = at
	if p.users[n.Inputs[1]] == 1 {
		// Free the memory now, before reading the next ones.
		delete(p.constants, w.value)
	}
}

// dotFilters returns filters for dotConvolution, or nil if that is not possible.
func (p *preparing) dotFilters(filters *Tensor, s *step, groups int) *Tensor {
	var zeros *Tensor
	if len(s.inputs) > 3 && s.inputs[3] >= 0 {
		if zeros = p.constants[s.inputs[3]]; zeros == nil {
			return nil
		}
	}
	return prepareDotFilters(filters, zeros, groups)
}

// centerFilters returns the filters of a ConvInteger minus their zeros, or nil if
// it must wait until the model runs.
func (p *preparing) centerFilters(filters *Tensor, s *step) *Tensor {
	var zeros *Tensor
	if len(s.inputs) > 3 && s.inputs[3] >= 0 {
		if zeros = p.constants[s.inputs[3]]; zeros == nil {
			return nil
		}
	}
	t, err := centeredFilters(filters, zeros)
	if err != nil {
		return nil // Run reports it
	}
	t.buffer = nil
	return t
}

// dropUnused forgets the constants that no step needs any more.
func (m *Model) dropUnused() {
	used := map[int]bool{}
	for _, s := range m.steps {
		for _, i := range s.inputs {
			used[i] = true
		}
	}
	for _, i := range m.outputAt {
		used[i] = true
	}
	for i := range m.constants {
		if !used[i] {
			delete(m.constants, i)
		}
	}
}

// checkOperators returns an error that names every operator that is missing.
func checkOperators(file *onnxfile.Model) error {
	var missing []string
	for _, n := range file.Nodes {
		name := n.Operator
		if !n.Standard() {
			name = n.Domain + "." + name
		} else if operators[name] != nil {
			continue
		}
		if !slices.Contains(missing, name) {
			missing = append(missing, name)
		}
	}
	if missing == nil {
		return nil
	}
	slices.Sort(missing)
	return fmt.Errorf("%w: operators %s", gonet.ErrUnsupported, strings.Join(missing, ", "))
}

func newValue(v onnxfile.Value) Value {
	k, err := kindOf(v.Kind)
	return Value{Name: v.Name, Shape: v.Dims, Ints: err == nil && k != floatKind}
}

// findLastUses notes after which step each value can be forgotten.
func (m *Model) findLastUses() {
	keep := map[int]bool{-1: true}
	for i := range m.constants {
		keep[i] = true
	}
	for _, i := range m.outputAt {
		keep[i] = true
	}
	for s := len(m.steps) - 1; s >= 0; s-- {
		for _, i := range slices.Concat(m.steps[s].inputs, m.steps[s].outputs) {
			if !keep[i] {
				keep[i] = true
				m.steps[s].last = append(m.steps[s].last, i)
			}
		}
	}
}

// Inputs describes what Run needs.
func (m *Model) Inputs() []Value { return cloneValues(m.inputs) }

// Outputs describes what Run returns.
func (m *Model) Outputs() []Value { return cloneValues(m.outputs) }

func cloneValues(values []Value) []Value {
	values = slices.Clone(values)
	for i := range values {
		values[i].Shape = slices.Clone(values[i].Shape)
	}
	return values
}

// Run computes the model's outputs. It needs all inputs, by name, and returns
// all outputs. It returns gonet.ErrShape if the inputs do not fit the model, and
// gonet.ErrValue if a value in them does not, such as an unknown word number.
//
// It also returns gonet.ErrValue if an input or a result contains NaN. Infinity
// is allowed, because some models use it to ignore values.
//
// When ctx is done, Run stops after the current step of the model and returns
// ctx.Err(). Large models have hundreds of steps.
func (m *Model) Run(ctx context.Context, inputs map[string]Tensor) (map[string]Tensor, error) {
	for _, in := range m.inputs {
		if err := inputs[in.Name].checkNaN(); err != nil {
			return nil, fmt.Errorf("onnx: input %q: %w", in.Name, err)
		}
	}
	outputs, err := m.run(ctx, inputs)
	if err != nil {
		return nil, err
	}
	for _, out := range m.outputs {
		if err := outputs[out.Name].checkNaN(); err != nil {
			return nil, fmt.Errorf("onnx: output %q: %w", out.Name, err)
		}
	}
	return outputs, nil
}

// run is Run without the checks for NaN.
func (m *Model) run(ctx context.Context, inputs map[string]Tensor) (map[string]Tensor, error) {
	values := make([]*Tensor, m.values)
	for i, t := range m.constants {
		values[i] = t
	}
	for i, in := range m.inputs {
		t, ok := inputs[in.Name]
		if !ok {
			return nil, fmt.Errorf("onnx: %w: input %q is missing", gonet.ErrShape, in.Name)
		}
		if err := in.accepts(t); err != nil {
			return nil, fmt.Errorf("onnx: input %q: %w", in.Name, err)
		}
		t.buffer = nil
		values[m.inputAt[i]] = &t
		if k, ok := m.byteInputs[i]; ok {
			var err error
			if values[m.inputAt[i]], err = t.narrowed(k); err != nil {
				return nil, fmt.Errorf("onnx: input %q: %w", in.Name, err)
			}
		}
	}
	if len(inputs) > len(m.inputs) {
		for name := range inputs {
			if !slices.ContainsFunc(m.inputs, func(v Value) bool { return v.Name == name }) {
				return nil, fmt.Errorf("onnx: %w: the model has no input %q", gonet.ErrShape, name)
			}
		}
	}

	var args []*Tensor
	for _, s := range m.steps {
		if err := ctx.Err(); err != nil {
			return nil, err
		}
		args = args[:0]
		for _, i := range s.inputs {
			if i < 0 {
				args = append(args, nil)
			} else {
				args = append(args, values[i])
			}
		}
		for _, i := range s.last {
			// Nothing else needs the value, and the step takes it only once.
			if t := values[i]; t != nil && t.buffer != nil {
				t.buffer.free = t.buffer.uses == 1 && !s.repeats(i)
			}
		}
		results, err := s.run(args)
		if err != nil {
			return nil, fmt.Errorf("onnx: %s: %w", s.name, err)
		}
		for j, i := range s.outputs {
			if i < 0 {
				continue
			}
			if j >= len(results) {
				return nil, fmt.Errorf("onnx: %s: %w: output %d", s.name, gonet.ErrUnsupported, j)
			}
			values[i] = results[j]
			results[j].buffer.add()
		}
		for _, i := range s.last {
			if t := values[i]; t.buffer != nil {
				t.buffer.free = false
				t.buffer.remove()
			}
			values[i] = nil
		}
	}

	outputs := make(map[string]Tensor, len(m.outputs))
	for i, out := range m.outputs {
		t := *values[m.outputAt[i]].widened()
		t.buffer = nil
		outputs[out.Name] = t
	}
	return outputs, nil
}

// repeats reports whether the step takes a value more than once.
func (s step) repeats(value int) bool {
	count := 0
	for _, i := range s.inputs {
		if i == value {
			count++
		}
	}
	return count > 1
}

// accepts returns an error if t does not have the kind and shape of the input.
func (v Value) accepts(t Tensor) error {
	if err := t.check(); err != nil {
		return err
	}
	if (t.kind != floatKind) != v.Ints {
		return fmt.Errorf("%w: got a tensor of type %s", gonet.ErrShape, t.kind)
	}
	if v.Shape == nil {
		return nil
	}
	ok := len(t.shape) == len(v.Shape)
	for i := 0; ok && i < len(t.shape); i++ {
		ok = v.Shape[i] < 0 || t.shape[i] == v.Shape[i]
	}
	if !ok {
		return fmt.Errorf("%w: got shape %v, want %v", gonet.ErrShape, t.shape, v.Shape)
	}
	return nil
}
