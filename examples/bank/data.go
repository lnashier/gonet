package main

import (
	"crypto/sha256"
	"encoding/csv"
	"encoding/hex"
	"errors"
	"fmt"
	"io"
	"net/http"
	"os"
	"path/filepath"
	"strconv"

	"github.com/lnashier/gonet"
)

const (
	datasetURL = "https://archive.ics.uci.edu/static/public/222/data.csv"
	datasetSum = "94a5cb4b7d461dab12f7f6123723054911fbdd28d84a2c4ec92378af019be686" // SHA-256
)

// columns are what we know about a customer before the call. The file has three
// more: the length of the call, which is not known then, and its day and month,
// which say little about calls in later years.
var columns = []gonet.Column{
	{Name: "age", Type: gonet.Number},
	{Name: "job", Type: gonet.Category},
	{Name: "marital", Type: gonet.Category},
	{Name: "education", Type: gonet.Category},
	{Name: "default", Type: gonet.Category},  // has failed to pay back a loan
	{Name: "balance", Type: gonet.Number},    // in euros, average over a year
	{Name: "housing", Type: gonet.Category},  // has a loan for a home
	{Name: "loan", Type: gonet.Category},     // has another loan
	{Name: "contact", Type: gonet.Category},  // the kind of phone
	{Name: "campaign", Type: gonet.Number},   // calls in this campaign, with this one
	{Name: "pdays", Type: gonet.Number},      // days since the last campaign; missing for new customers
	{Name: "previous", Type: gonet.Number},   // calls before this campaign
	{Name: "poutcome", Type: gonet.Category}, // the result of the last campaign; missing for new customers
}

// duration is the length of the call in seconds. See the README for why not to
// use it.
var duration = gonet.Column{Name: "duration", Type: gonet.Number}

// customer is one row of the dataset: what is known before the call, and
// whether they bought.
type customer struct {
	record gonet.Record
	bought bool
}

func columnsWith(withDuration bool) []gonet.Column {
	if withDuration {
		return append([]gonet.Column{duration}, columns...)
	}
	return columns
}

// download fetches the dataset, unless it is there already.
func download(name string) error {
	if content, err := os.ReadFile(name); err == nil && sum(content) == datasetSum {
		return nil
	}
	response, err := http.Get(datasetURL)
	if err != nil {
		return err
	}
	defer response.Body.Close()
	if response.StatusCode != http.StatusOK {
		return fmt.Errorf("%s: %s", datasetURL, response.Status)
	}
	content, err := io.ReadAll(io.LimitReader(response.Body, 100<<20))
	if err != nil {
		return err
	}
	if sum(content) != datasetSum {
		return fmt.Errorf("%s: the content is not as expected", datasetURL)
	}
	if err := os.MkdirAll(filepath.Dir(name), 0o755); err != nil {
		return err
	}
	return os.WriteFile(name, content, 0o644)
}

func sum(content []byte) string {
	s := sha256.Sum256(content)
	return hex.EncodeToString(s[:])
}

func readFile(name string, withDuration bool) ([]customer, error) {
	f, err := os.Open(name)
	if err != nil {
		return nil, err
	}
	defer f.Close()
	customers, err := read(f, withDuration)
	if err != nil {
		return nil, fmt.Errorf("%s: %w", name, err)
	}
	return customers, nil
}

// read reads the dataset. The first line has the names of the columns.
func read(r io.Reader, withDuration bool) ([]customer, error) {
	file := csv.NewReader(r)
	header, err := file.Read()
	if err != nil {
		return nil, err
	}
	positions := map[string]int{}
	for i, name := range header {
		positions[name] = i
	}
	columns := columnsWith(withDuration)
	for _, name := range append(names(columns), "y") {
		if _, ok := positions[name]; !ok {
			return nil, fmt.Errorf("column %s is missing", name)
		}
	}

	var customers []customer
	for {
		row, err := file.Read()
		if errors.Is(err, io.EOF) {
			return customers, nil
		}
		if err != nil {
			return nil, err
		}
		line, _ := file.FieldPos(0)
		c := customer{record: gonet.Record{}}
		for _, column := range columns {
			value, err := parse(column, row[positions[column.Name]])
			if err != nil {
				return nil, fmt.Errorf("line %d: %s: %w", line, column.Name, err)
			}
			c.record[column.Name] = value
		}
		switch y := row[positions["y"]]; y {
		case "yes":
			c.bought = true
		case "no":
		default:
			return nil, fmt.Errorf("line %d: y is %q, want yes or no", line, y)
		}
		customers = append(customers, c)
	}
}

// parse returns the value of a column for a Record, or nil if it is missing.
// Every dataset has its own signs for that. This one has two: the text NaN, and
// -1 for the days since a campaign that never was. As numbers or categories, they
// would look like real values.
func parse(column gonet.Column, text string) (any, error) {
	if text == "NaN" || column.Name == "pdays" && text == "-1" {
		return nil, nil
	}
	if column.Type == gonet.Category {
		return text, nil
	}
	return strconv.ParseFloat(text, 64)
}

func names(columns []gonet.Column) []string {
	var names []string
	for _, c := range columns {
		names = append(names, c.Name)
	}
	return names
}

type parts struct{ training, validation, test []customer }

// split puts the oldest 60% in training, the next 20% in validation and the
// newest 20% in test, as in real use: a network scores customers who are called
// after it was trained. The rows of the dataset are in the order of the calls.
// A random split is only for comparison.
func split(customers []customer, random bool) (parts, error) {
	if random {
		training, validation, test, err := gonet.Split(customers, 0.2, 0.2, 1)
		return parts{training, validation, test}, err
	}
	first, second := len(customers)*60/100, len(customers)*80/100
	return parts{customers[:first], customers[first:second], customers[second:]}, nil
}
