package gonet

import (
	"encoding/json"
	"errors"
	"fmt"
	"math"
	"reflect"
	"slices"
	"strconv"
	"unicode/utf8"
)

// Record is one sample before encoding, such as a decoded JSON object: a value
// for each column, by name.
//
// A Number column takes integers, floats, and bools, which count as 0 or 1. A
// Category column takes strings, compared exactly. It also takes integers, bools
// and floats that are whole numbers, and turns them into text: 8001, 8001.0 and
// "8001" are the same category. Codes that can start with a zero, such as postal
// codes, must be strings, because a number loses the zero.
//
// Both take json.Number, types that are based on the ones above, and pointers to
// all of these. A value is missing if it is nil, a nil pointer, NaN, an empty
// string or not in the record.
type Record map[string]any

// ColumnType is the kind of values in a column.
type ColumnType string

const (
	Number   ColumnType = "number"   // the size matters, such as an age
	Category ColumnType = "category" // a name or a code, such as a country; adds an input for each
)

// Column describes one value of each Record.
type Column struct {
	Name string
	Type ColumnType

	// MinCount is for a Category column: categories that occur less often in
	// the training data are treated as unknown. This keeps the network small
	// when there are many. 0 and 1 keep all.
	MinCount int
}

// Encoder turns records into network inputs. It is made by NewEncoder, never
// changes, and can be used by any number of goroutines.
//
// A number becomes one value, standardized as by Standardize; a missing one
// becomes 0, the average. A category becomes one value per category, which is
// 1 for the record's own category and 0 for the others. An unknown category
// gives all zeros. If a column had missing values in the training data, one
// more value tells if it is missing; otherwise a missing value looks like the
// average number or an unknown category.
type Encoder struct {
	columns []encodedColumn
	names   map[string]bool
	size    int
}

type encodedColumn struct {
	name    string
	kind    ColumnType
	missing bool // has a value that tells if it is missing

	offset, scale float64 // for numbers

	categories []string       // sorted
	indexes    map[string]int // of categories
}

// NewEncoder learns from records how to encode columns: the average and spread
// of numbers, which categories there are, and where values can be missing. Use
// only training data, as for Standardize.
func NewEncoder(columns []Column, records []Record) (*Encoder, error) {
	e, err := newEncoder(columns, records)
	if err != nil {
		return nil, fmt.Errorf("gonet: encoder: %w", err)
	}
	return e, nil
}

func newEncoder(columns []Column, records []Record) (*Encoder, error) {
	if len(records) == 0 {
		return nil, fmt.Errorf("%w: no records", ErrShape)
	}
	learned := make([]encodedColumn, len(columns))
	for i, column := range columns {
		c := encodedColumn{name: column.Name, kind: column.Type}
		if column.MinCount < 0 || column.MinCount > 0 && column.Type != Category {
			return nil, fmt.Errorf("%w: column %q: MinCount is %d, must not be negative and is only for categories",
				ErrConfig, column.Name, column.MinCount)
		}
		if err := c.learn(records, column.MinCount); err != nil {
			return nil, err
		}
		learned[i] = c
	}
	e, err := encoderOf(learned)
	if err != nil {
		return nil, err
	}
	for i, r := range records {
		if err := e.checkNames(r); err != nil {
			return nil, fmt.Errorf("record %d: %w", i, err)
		}
	}
	return e, nil
}

func (c *encodedColumn) learn(records []Record, minCount int) error {
	var numbers [][]float64
	counts := map[string]int{}
	for i, r := range records {
		number, category, missing, err := c.read(r)
		if err != nil {
			return fmt.Errorf("record %d: %w", i, err)
		}
		switch {
		case missing:
			c.missing = true
		case c.kind == Category:
			counts[category]++
		default:
			numbers = append(numbers, []float64{number})
		}
	}
	if len(numbers) == 0 && len(counts) == 0 {
		return fmt.Errorf("%w: column %q has no values", ErrValue, c.name)
	}
	if c.kind == Category {
		for category, count := range counts {
			if count >= minCount {
				c.categories = append(c.categories, category)
			}
		}
		slices.Sort(c.categories)
		if len(c.categories) == 0 {
			return fmt.Errorf("%w: column %q: no category occurs %d times", ErrConfig, c.name, minCount)
		}
		return nil
	}
	s, err := Standardize(numbers)
	if err != nil {
		return fmt.Errorf("%w: column %q has too large a range", ErrValue, c.name)
	}
	c.offset, c.scale = s.Offsets[0], s.Scales[0]
	return nil
}

// encoderOf checks learned columns, from NewEncoder or a model file, and
// completes them.
func encoderOf(columns []encodedColumn) (*Encoder, error) {
	if len(columns) == 0 {
		return nil, fmt.Errorf("%w: no columns", ErrConfig)
	}
	e := &Encoder{columns: columns, names: map[string]bool{}}
	for i := range columns {
		c := &columns[i]
		if c.name == "" || !utf8.ValidString(c.name) {
			return nil, fmt.Errorf("%w: column %d: invalid name %q", ErrConfig, i, c.name)
		}
		if e.names[c.name] {
			return nil, fmt.Errorf("%w: two columns are named %q", ErrConfig, c.name)
		}
		e.names[c.name] = true
		if err := c.complete(); err != nil {
			return nil, fmt.Errorf("%w: column %q: %w", ErrConfig, c.name, err)
		}
		e.size += c.size()
	}
	return e, nil
}

func (c *encodedColumn) complete() error {
	switch c.kind {
	case Number:
		if !finite(c.offset) || !finite(c.scale) || c.scale <= 0 {
			return fmt.Errorf("invalid offset %v or scale %v", c.offset, c.scale)
		}
	case Category:
		if len(c.categories) == 0 {
			return errors.New("no categories")
		}
		c.indexes = make(map[string]int, len(c.categories))
		for i, category := range c.categories {
			// JSON cannot hold invalid UTF-8, so a saved model would differ.
			if category == "" || !utf8.ValidString(category) {
				return fmt.Errorf("invalid category %q", category)
			}
			if _, ok := c.indexes[category]; ok {
				return fmt.Errorf("category %q occurs twice", category)
			}
			c.indexes[category] = i
		}
	default:
		return fmt.Errorf("unknown type %q", c.kind)
	}
	return nil
}

func (c *encodedColumn) size() int {
	size := 1
	if c.kind == Category {
		size = len(c.categories)
	}
	if c.missing {
		size++
	}
	return size
}

// read returns the column's value in r, as a number or a category.
func (c *encodedColumn) read(r Record) (number float64, category string, missing bool, err error) {
	value := r[c.name]
	if value == nil || value == "" {
		return 0, "", true, nil
	}
	ok := false
	if c.kind == Category {
		category, ok = value.(string)
	} else {
		number, ok = toNumber(value)
	}
	if !ok {
		number, category, missing, err = c.convert(value)
		if err != nil {
			return 0, "", false, fmt.Errorf("%w: column %q %w", ErrValue, c.name, err)
		}
	}
	if math.IsInf(number, 0) {
		return 0, "", false, fmt.Errorf("%w: column %q is %v", ErrValue, c.name, number)
	}
	return number, category, missing || math.IsNaN(number), nil
}

// convert is read for the types that are less common: pointers, own types,
// json.Number, and numbers as categories. The error continues a sentence about
// the column.
func (c *encodedColumn) convert(value any) (number float64, category string, missing bool, err error) {
	v := reflect.ValueOf(value)
	if v.Kind() == reflect.Pointer {
		if v.IsNil() {
			return 0, "", true, nil
		}
		v = v.Elem()
	}
	fromJSON := v.Type() == reflect.TypeFor[json.Number]()
	if v.Kind() == reflect.String && v.Len() == 0 {
		return 0, "", true, nil
	}

	if c.kind != Category {
		switch {
		case fromJSON:
			if number, err = strconv.ParseFloat(v.String(), 64); err != nil {
				return 0, "", false, fmt.Errorf("is %q, not a number that fits into a float64", v.String())
			}
			return number, "", false, nil
		case v.CanInt():
			return float64(v.Int()), "", false, nil
		case v.CanUint() && v.Kind() != reflect.Uintptr:
			return float64(v.Uint()), "", false, nil
		case v.CanFloat():
			return v.Float(), "", false, nil
		case v.Kind() == reflect.Bool:
			if v.Bool() {
				number = 1
			}
			return number, "", false, nil
		}
		return 0, "", false, fmt.Errorf("is a %T, which does not suit type %q", value, c.kind)
	}

	whole := 1 << 53 // up to here, a float64 can hold every whole number
	switch {
	case fromJSON:
		// Different texts can mean the same number, such as 8001 and 8001.0.
		if n, err := strconv.ParseInt(v.String(), 10, 64); err == nil {
			return 0, strconv.FormatInt(n, 10), false, nil
		}
		if number, err = strconv.ParseFloat(v.String(), 64); err != nil {
			return 0, "", false, fmt.Errorf("is %q, not a number that fits into a float64", v.String())
		}
	case v.Kind() == reflect.String:
		return 0, v.String(), false, nil
	case v.CanInt():
		return 0, strconv.FormatInt(v.Int(), 10), false, nil
	case v.CanUint() && v.Kind() != reflect.Uintptr:
		return 0, strconv.FormatUint(v.Uint(), 10), false, nil
	case v.Kind() == reflect.Bool:
		return 0, strconv.FormatBool(v.Bool()), false, nil
	case v.CanFloat():
		number = v.Float()
		if v.Kind() == reflect.Float32 {
			whole = 1 << 24
		}
	default:
		return 0, "", false, fmt.Errorf("is a %T, which does not suit type %q", value, c.kind)
	}
	if math.IsNaN(number) {
		return 0, "", true, nil
	}
	if number != math.Trunc(number) || math.Abs(number) > float64(whole) {
		return 0, "", false, fmt.Errorf("is %v; as a category, a float must be a whole number up to %d", number, whole)
	}
	return 0, strconv.FormatInt(int64(number), 10), false, nil
}

func toNumber(value any) (float64, bool) {
	switch v := value.(type) {
	case float64:
		return v, true
	case float32:
		return float64(v), true
	case int:
		return float64(v), true
	case int8:
		return float64(v), true
	case int16:
		return float64(v), true
	case int32:
		return float64(v), true
	case int64:
		return float64(v), true
	case uint:
		return float64(v), true
	case uint8:
		return float64(v), true
	case uint16:
		return float64(v), true
	case uint32:
		return float64(v), true
	case uint64:
		return float64(v), true
	case bool:
		if v {
			return 1, true
		}
		return 0, true
	}
	return 0, false
}

// Size returns the number of values that Encode returns.
func (e *Encoder) Size() int { return e.size }

// Encode returns the network input for a record. It returns ErrShape if the record
// has a name that is not a column, because that is often a typing mistake.
func (e *Encoder) Encode(r Record) ([]float64, error) {
	input, err := e.encode(r)
	if err != nil {
		return nil, fmt.Errorf("gonet: encode: %w", err)
	}
	return input, nil
}

// EncodeAll returns the network input for each record, for use in a Dataset.
func (e *Encoder) EncodeAll(records []Record) ([][]float64, error) {
	inputs := make([][]float64, len(records))
	for i, r := range records {
		input, err := e.encode(r)
		if err != nil {
			return nil, fmt.Errorf("gonet: encode: record %d: %w", i, err)
		}
		inputs[i] = input
	}
	return inputs, nil
}

func (e *Encoder) encode(r Record) ([]float64, error) {
	input := make([]float64, e.size)
	if err := e.encodeTo(input, r); err != nil {
		return nil, err
	}
	return input, nil
}

// encodeTo writes the network input for a record to rest, which has e.size
// values.
func (e *Encoder) encodeTo(rest []float64, r Record) error {
	if err := e.checkNames(r); err != nil {
		return err
	}
	clear(rest)
	for i := range e.columns {
		c := &e.columns[i]
		values := rest[:c.size()]
		rest = rest[len(values):]

		number, category, missing, err := c.read(r)
		if err != nil {
			return err
		}
		switch {
		case missing:
			if c.missing {
				values[len(values)-1] = 1
			}
		case c.kind == Category:
			if index, ok := c.indexes[category]; ok {
				values[index] = 1
			}
		default:
			values[0] = (number - c.offset) / c.scale
			if !finite(values[0]) {
				return fmt.Errorf("%w: column %q is %v, too large after scaling", ErrValue, c.name, number)
			}
		}
	}
	return nil
}

func (e *Encoder) checkNames(r Record) error {
	for name := range r {
		if !e.names[name] {
			return fmt.Errorf("%w: there is no column %q", ErrShape, name)
		}
	}
	return nil
}
