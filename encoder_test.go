package gonet

import (
	"bytes"
	"context"
	"encoding/json"
	"errors"
	"math"
	"reflect"
	"runtime"
	"strings"
	"testing"
)

var testColumns = []Column{
	{Name: "age", Type: Number},
	{Name: "country", Type: Category},
	{Name: "member", Type: Number},
}

func mustEncoder(t testing.TB, columns []Column, records []Record) *Encoder {
	t.Helper()
	e, err := NewEncoder(columns, records)
	if err != nil {
		t.Fatal(err)
	}
	return e
}

func testEncoder(t testing.TB) *Encoder {
	// The mean age is 30 with a standard deviation of 10.
	return mustEncoder(t, testColumns, []Record{
		{"age": 20, "country": "US", "member": true},
		{"age": 40.0, "country": "DE", "member": false},
		{"country": "", "member": true},
		{"age": nil, "country": "US", "member": false},
	})
}

func TestEncode(t *testing.T) {
	e := testEncoder(t)
	if e.Size() != 6 {
		t.Errorf("Size = %d, want 6", e.Size())
	}
	for _, tt := range []struct {
		name   string
		record Record
		want   []float64 // age, age missing, DE, US, country missing, member
	}{
		{"known", Record{"age": 50, "country": "DE", "member": true}, []float64{2, 0, 1, 0, 0, 1}},
		{"unknown category", Record{"age": 30, "country": "FR", "member": false}, []float64{0, 0, 0, 0, 0, -1}},
		{"missing", Record{"member": 1}, []float64{0, 1, 0, 0, 1, 1}},
		{"NaN is missing", Record{"age": math.NaN(), "country": "US", "member": 1}, []float64{0, 1, 0, 1, 0, 1}},
		{"empty number is missing", Record{"age": "", "country": "US", "member": 1}, []float64{0, 1, 0, 1, 0, 1}},
		// It never was in the training data, so it only counts as average.
		{"missing for the first time", Record{"age": 20, "country": "US"}, []float64{-1, 0, 0, 1, 0, 0}},
	} {
		got, err := e.Encode(tt.record)
		if err != nil || !near(got, tt.want) {
			t.Errorf("%s: got %v, %v, want %v", tt.name, got, err, tt.want)
		}
	}
}

func TestEncodeNumberTypes(t *testing.T) {
	e := mustEncoder(t, []Column{{Name: "n", Type: Number}}, []Record{{"n": 0}, {"n": 2}})
	for _, n := range []any{
		3, int8(3), int16(3), int32(3), int64(3), uint(3), uint8(3), uint16(3), uint32(3), uint64(3), float32(3), 3.0,
	} {
		if got, err := e.Encode(Record{"n": n}); err != nil || got[0] != 2 {
			t.Errorf("%T: got %v, %v, want 2", n, got, err)
		}
	}
}

type (
	ownText  string
	ownInt   int
	ownUint  uint8
	ownFloat float32
	ownBool  bool
)

func TestEncodeOtherNumberTypes(t *testing.T) {
	e := mustEncoder(t, []Column{{Name: "n", Type: Number}}, []Record{{"n": 0}, {"n": 2}, {}}) // mean 1, spread 1
	for _, tt := range []struct {
		value any
		want  []float64
	}{
		{new(3), []float64{2, 0}},
		{new(3.0), []float64{2, 0}},
		{new(true), []float64{0, 0}},
		{json.Number("3"), []float64{2, 0}},
		{json.Number("0.3e1"), []float64{2, 0}},
		{new(json.Number("3")), []float64{2, 0}},
		{ownInt(3), []float64{2, 0}},
		{ownUint(3), []float64{2, 0}},
		{ownFloat(3), []float64{2, 0}},
		{ownBool(true), []float64{0, 0}},
		{ownBool(false), []float64{-1, 0}},
		{(*int)(nil), []float64{0, 1}},
		{(*float64)(nil), []float64{0, 1}},
		{new(math.NaN()), []float64{0, 1}},
		{new(""), []float64{0, 1}},
		{ownText(""), []float64{0, 1}},
		{json.Number(""), []float64{0, 1}},
	} {
		if got, err := e.Encode(Record{"n": tt.value}); err != nil || !near(got, tt.want) {
			t.Errorf("%T %v: got %v, %v, want %v", tt.value, tt.value, got, err, tt.want)
		}
	}
}

func TestEncodeOtherCategoryTypes(t *testing.T) {
	records := []Record{{"c": 8001}, {"c": "true"}, {"c": "x"}, {}}
	e := mustEncoder(t, []Column{{Name: "c", Type: Category}}, records)
	code, yes, text, missing := []float64{1, 0, 0, 0}, []float64{0, 1, 0, 0}, []float64{0, 0, 1, 0}, []float64{0, 0, 0, 1}
	unknown := make([]float64, 4)
	for _, tt := range []struct {
		value any
		want  []float64
	}{
		{"8001", code}, {8001, code}, {int16(8001), code}, {uint64(8001), code}, {8001.0, code}, {float32(8001), code},
		{ownInt(8001), code}, {new(8001), code}, {new(8001.0), code}, {new("8001"), code},
		{json.Number("8001"), code}, {json.Number("8001.0"), code}, {json.Number("8.001e3"), code},
		{true, yes}, {ownBool(true), yes}, {new(true), yes},
		{ownText("x"), text}, {new("x"), text}, {new(ownText("x")), text},
		{(*string)(nil), missing}, {(*int)(nil), missing}, {new(""), missing}, {ownText(""), missing},
		{json.Number(""), missing}, {math.NaN(), missing}, {new(math.NaN()), missing},
		{"08001", unknown}, {-8001, unknown}, {false, unknown}, {uint64(math.MaxUint64), unknown}, {float64(1 << 53), unknown},
	} {
		if got, err := e.Encode(Record{"c": tt.value}); err != nil || !reflect.DeepEqual(got, tt.want) {
			t.Errorf("%T %v: got %v, %v, want %v", tt.value, tt.value, got, err, tt.want)
		}
	}
}

// Go decodes numbers in JSON as float64, or json.Number with UseNumber.
func TestCodesFromJSON(t *testing.T) {
	e := mustEncoder(t, []Column{{Name: "zip", Type: Category}, {Name: "age", Type: Number}},
		[]Record{{"zip": 8001, "age": 20}, {"zip": 9000, "age": 40}})
	want, err := e.Encode(Record{"zip": 9000, "age": 40})
	if err != nil {
		t.Fatal(err)
	}
	for _, useNumber := range []bool{false, true} {
		d := json.NewDecoder(strings.NewReader(`{"zip": 9000, "age": 40}`))
		if useNumber {
			d.UseNumber()
		}
		var r Record
		if err := d.Decode(&r); err != nil {
			t.Fatal(err)
		}
		if got, err := e.Encode(r); err != nil || !reflect.DeepEqual(got, want) {
			t.Errorf("UseNumber %v: got %v, %v, want %v", useNumber, got, err, want)
		}
	}
}

func TestPredictRecords(t *testing.T) {
	nn := mustNew(t, Config{Encoder: testEncoder(t), Layers: []Layer{{8, ReLU}, {2, Sigmoid}}, Seed: 1})
	records := make([]Record, 3000) // enough for several cores
	want := make([][]float64, len(records))
	for i := range records {
		records[i] = Record{"age": i % 90, "country": []string{"US", "DE", "FR", ""}[i%4], "member": i%3 == 0}
		if i%5 == 0 {
			delete(records[i], "age") // what the record before left behind must not count
		}
		var err error
		if want[i], err = nn.PredictRecord(records[i]); err != nil {
			t.Fatal(err)
		}
	}
	for _, cores := range []int{1, 4} {
		func() {
			defer runtime.GOMAXPROCS(runtime.GOMAXPROCS(cores))
			if got, err := nn.PredictRecords(records); err != nil || !reflect.DeepEqual(got, want) {
				t.Errorf("%d cores: results differ from PredictRecord (err %v)", cores, err)
			}
		}()
	}
	if got, err := nn.PredictRecords(nil); err != nil || len(got) != 0 {
		t.Errorf("no records: got %v, %v", got, err)
	}
	records[7], records[2000] = Record{"age": "x"}, Record{"agee": 1}
	if got, err := nn.PredictRecords(records); !errors.Is(err, ErrValue) || !strings.Contains(err.Error(), "record 7:") || got != nil {
		t.Errorf("got %v, want ErrValue for record 7", err)
	}
	plain := mustNew(t, Config{Inputs: 1, Layers: []Layer{{1, Linear}}})
	if _, err := plain.PredictRecords(records); !errors.Is(err, ErrConfig) {
		t.Errorf("without an encoder: got %v, want ErrConfig", err)
	}
}

func TestMinCount(t *testing.T) {
	records := []Record{{"c": "a"}, {"c": "b"}, {"c": "a"}, {"c": "c"}, {"c": "b"}}
	e := mustEncoder(t, []Column{{Name: "c", Type: Category, MinCount: 2}}, records)
	got, err := e.EncodeAll(records)
	if want := [][]float64{{1, 0}, {0, 1}, {1, 0}, {0, 0}, {0, 1}}; err != nil || !reflect.DeepEqual(got, want) {
		t.Errorf("got %v, %v, want %v", got, err, want)
	}
}

func TestEncodeRejectsInvalidRecords(t *testing.T) {
	e := testEncoder(t)
	for name, tt := range map[string]struct {
		record Record
		want   error
	}{
		"unknown column":        {Record{"agee": 1}, ErrShape},
		"text for number":       {Record{"age": "20"}, ErrValue},
		"fraction for text":     {Record{"country": 1.5}, ErrValue},
		"float too large":       {Record{"country": 1e17}, ErrValue},
		"float32 too large":     {Record{"country": float32(1 << 25)}, ErrValue},
		"infinite for text":     {Record{"country": math.Inf(1)}, ErrValue},
		"JSON fraction":         {Record{"country": json.Number("1.5")}, ErrValue},
		"JSON text":             {Record{"country": json.Number("x")}, ErrValue},
		"JSON number too large": {Record{"age": json.Number("1e400")}, ErrValue},
		"own text for number":   {Record{"age": ownText("20")}, ErrValue},
		"pointer to text":       {Record{"age": new("20")}, ErrValue},
		"pointer to a pointer":  {Record{"age": new(new(1))}, ErrValue},
		"address":               {Record{"age": uintptr(1)}, ErrValue},
		"pointer to a list":     {Record{"country": &[]string{"US"}}, ErrValue},
		"list":                  {Record{"country": []string{"US"}}, ErrValue},
		"infinite":              {Record{"age": math.Inf(1)}, ErrValue},
	} {
		if got, err := e.Encode(tt.record); !errors.Is(err, tt.want) || got != nil {
			t.Errorf("%s: got %v, %v, want %v", name, got, err, tt.want)
		}
		if _, err := e.EncodeAll([]Record{{}, tt.record}); !errors.Is(err, tt.want) || !strings.Contains(err.Error(), "record 1") {
			t.Errorf("%s: EncodeAll: %v, want %v for record 1", name, err, tt.want)
		}
	}
	small := mustEncoder(t, []Column{{Name: "n", Type: Number}}, []Record{{"n": 0}, {"n": 1e-100}})
	if _, err := small.Encode(Record{"n": 1e300}); !errors.Is(err, ErrValue) {
		t.Errorf("too large after scaling: %v, want ErrValue", err)
	}
}

func TestNewEncoderRejectsInvalidColumns(t *testing.T) {
	number, category := Column{Name: "a", Type: Number}, Column{Name: "a", Type: Category}
	numbers, categories := []Record{{"a": 1}, {"a": 2}}, []Record{{"a": "x"}}
	for name, tt := range map[string]struct {
		columns []Column
		records []Record
		want    error
	}{
		"no records":           {[]Column{number}, nil, ErrShape},
		"no columns":           {nil, []Record{{}}, ErrConfig},
		"no name":              {[]Column{{Type: Number}}, []Record{{"": 1}}, ErrConfig},
		"same name":            {[]Column{number, number}, numbers, ErrConfig},
		"unknown type":         {[]Column{{Name: "a", Type: "date"}}, numbers, ErrConfig},
		"unknown column":       {[]Column{number}, []Record{{"a": 1, "b": 2}}, ErrShape},
		"wrong type":           {[]Column{number}, categories, ErrValue},
		"always missing":       {[]Column{number}, []Record{{}, {"a": nil}}, ErrValue},
		"range too large":      {[]Column{number}, []Record{{"a": -1e308}, {"a": 1e308}}, ErrValue},
		"negative MinCount":    {[]Column{{Name: "a", Type: Category, MinCount: -1}}, categories, ErrConfig},
		"MinCount for numbers": {[]Column{{Name: "a", Type: Number, MinCount: 1}}, numbers, ErrConfig},
		"MinCount too high":    {[]Column{{Name: "a", Type: Category, MinCount: 2}}, categories, ErrConfig},
		"invalid UTF-8":        {[]Column{category}, []Record{{"a": "\xff"}}, ErrConfig},
	} {
		if e, err := NewEncoder(tt.columns, tt.records); !errors.Is(err, tt.want) || e != nil {
			t.Errorf("%s: got %v, want %v", name, err, tt.want)
		}
	}
}

func TestEncoderInConfig(t *testing.T) {
	e, layers := testEncoder(t), []Layer{{1, Linear}}
	for name, cfg := range map[string]Config{
		"other size": {Inputs: 5, Encoder: e, Layers: layers},
		"empty":      {Encoder: &Encoder{}, Layers: layers},
		"scaling": {Encoder: e, Layers: layers,
			Scaling: Scaling{Offsets: make([]float64, 6), Scales: []float64{1, 1, 1, 1, 1, 1}}},
	} {
		if _, err := New(cfg); !errors.Is(err, ErrConfig) {
			t.Errorf("%s: %v, want ErrConfig", name, err)
		}
	}
	nn := mustNew(t, Config{Inputs: 1, Layers: layers})
	if _, err := nn.PredictRecord(Record{}); !errors.Is(err, ErrConfig) || nn.Encoder() != nil {
		t.Errorf("PredictRecord without an encoder: %v, want ErrConfig", err)
	}
	nn = mustNew(t, Config{Encoder: e, Layers: layers})
	if _, err := nn.PredictRecord(Record{"agee": 1}); !errors.Is(err, ErrShape) {
		t.Errorf("PredictRecord with an unknown column: %v, want ErrShape", err)
	}
}

// Whether someone buys depends on a category, and on a value being missing. The
// network must learn both, and still know them after saving and loading.
func TestLearnFromRecords(t *testing.T) {
	var records []Record
	var targets [][]float64
	for i := range 120 {
		r, buys := Record{"age": 20 + i%50, "country": []string{"DE", "FR", "US"}[i%3], "member": i%2 == 0}, 0.0
		if i%4 == 0 {
			delete(r, "age")
		}
		if (i%3 == 1) != (i%4 == 0) {
			buys = 1
		}
		records, targets = append(records, r), append(targets, []float64{buys})
	}
	e := mustEncoder(t, testColumns, records)
	inputs, err := e.EncodeAll(records)
	if err != nil {
		t.Fatal(err)
	}
	nn := mustNew(t, Config{Encoder: e, Layers: []Layer{{8, Tanh}, {1, Sigmoid}}, Seed: 1})
	if _, err := nn.Fit(context.Background(), Dataset{Inputs: inputs, Targets: targets}, TrainConfig{
		Loss: BinaryCrossEntropy, Optimizer: Adam{LearningRate: 0.02}, Epochs: 200, Seed: 1,
	}); err != nil {
		t.Fatal(err)
	}

	var buf bytes.Buffer
	if err := nn.Clone().Save(&buf); err != nil {
		t.Fatal(err)
	}
	loaded, err := Load(&buf)
	if err != nil {
		t.Fatal(err)
	}
	if !reflect.DeepEqual(loaded, nn) || loaded.Encoder() == nil {
		t.Fatal("loaded network differs from the saved one")
	}
	for i, r := range records {
		got, err := loaded.PredictRecord(r)
		if err != nil {
			t.Fatal(err)
		}
		if math.Abs(got[0]-targets[i][0]) > 0.1 {
			t.Errorf("record %d: got %v, want %v", i, got[0], targets[i][0])
		}
	}
}

// TestLoadVersion3 reads a file that must stay readable. Do not change it.
func TestLoadVersion3(t *testing.T) {
	nn, err := LoadFile("testdata/model-v3.json")
	if err != nil {
		t.Fatal(err)
	}
	for input, want := range map[string]float64{
		`{"amount": 16, "country": "US"}`: 1003,
		`{"amount": 8, "country": "DE"}`:  99,
		`{"amount": 8, "country": "FR"}`:  -1,
		`{"amount": null}`:                10010,
	} {
		var r Record
		if err := json.Unmarshal([]byte(input), &r); err != nil {
			t.Fatal(err)
		}
		if got, err := nn.PredictRecord(r); err != nil || !near(got, []float64{want}) {
			t.Errorf("%s: got %v, %v, want %v", input, got, err, want)
		}
	}
	var buf bytes.Buffer
	if err := nn.Save(&buf); err != nil || !strings.Contains(buf.String(), `"version":3,`) {
		t.Errorf("saved as %s, %v", buf.String(), err)
	}
}

func TestLoadRejectsInvalidEncoder(t *testing.T) {
	file := func(version, columns string) string {
		return `{"format":"gonet","version":` + version + `,"inputs":2,` + columns +
			`"layers":[{"size":1,"activation":"linear","weights":[1,2],"biases":[3]}]}`
	}
	const valid = `"encoder":[{"name":"a","type":"category","missing":false,"categories":["x","y"]}],`
	if _, err := Load(strings.NewReader(file("3", valid))); err != nil {
		t.Fatal(err)
	}
	for name, content := range map[string]string{
		"version 2":            file("2", valid),
		"no encoder":           file("3", ""),
		"no columns":           file("3", `"encoder":[],`),
		"size":                 file("3", `"encoder":[{"name":"a","type":"category","categories":["x"]}],`),
		"no categories":        file("3", `"encoder":[{"name":"a","type":"category","missing":true}],`),
		"same category":        file("3", `"encoder":[{"name":"a","type":"category","categories":["x","x"]}],`),
		"null category":        file("3", `"encoder":[{"name":"a","type":"category","categories":["x",null]}],`),
		"category with scale":  file("3", `"encoder":[{"name":"a","type":"category","scale":1,"categories":["x","y"]}],`),
		"number without scale": file("3", `"encoder":[{"name":"a","type":"number","missing":true,"offset":1}],`),
		"zero scale":           file("3", `"encoder":[{"name":"a","type":"number","missing":true,"offset":1,"scale":0}],`),
		"unknown type":         file("3", `"encoder":[{"name":"a","type":"date","missing":true}],`),
		"with scaling":         file("3", valid+`"scaling":{"offsets":[1,2],"scales":[3,4]},`),
	} {
		if nn, err := Load(strings.NewReader(content)); !errors.Is(err, ErrModel) || nn != nil {
			t.Errorf("%s: Load = %v, %v, want ErrModel", name, nn, err)
		}
	}
}
