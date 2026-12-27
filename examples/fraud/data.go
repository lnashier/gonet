package main

import (
	"bufio"
	"cmp"
	"crypto/md5"
	"encoding/hex"
	"errors"
	"fmt"
	"io"
	"math"
	"os"
	"slices"
	"strconv"
	"strings"

	"github.com/lnashier/gonet"
)

const (
	anonymized = 28             // the dataset's columns V1 to V28
	inputs     = anonymized + 1 // and the amount
)

// transaction is one row of the dataset. Its fields are arrays and numbers, so
// that == finds exact duplicates.
type transaction struct {
	time   float64 // seconds since the first transaction
	amount float64
	v      [anonymized]float64
	fraud  bool
}

// input returns what the network sees. The time is left out: it only grows, so
// new transactions are always outside the range seen in training. A few
// amounts are huge, which the logarithm evens out.
func (t transaction) input() []float64 {
	return append([]float64{math.Log1p(t.amount)}, t.v[:]...)
}

// readFile reads the dataset, and checks that it is the expected file.
func readFile(name, wantMD5 string) ([]transaction, error) {
	f, err := os.Open(name)
	if err != nil {
		return nil, err
	}
	defer f.Close()

	hash := md5.New()
	transactions, err := readARFF(io.TeeReader(f, hash))
	if err != nil {
		return nil, fmt.Errorf("%s: %w", name, err)
	}
	if got := hex.EncodeToString(hash.Sum(nil)); got != wantMD5 {
		return nil, fmt.Errorf("%s: MD5 is %s, want %s: the file is damaged or not the right one", name, got, wantMD5)
	}
	return transactions, nil
}

// readARFF reads transactions in the ARFF format: a line starting with
// @attribute for each column, then @data, then comma-separated rows.
func readARFF(r io.Reader) ([]transaction, error) {
	var (
		transactions []transaction
		columns      = map[string]int{}
		order        []int // where to find time, amount, V1 to V28 and class
		scanner      = bufio.NewScanner(r)
	)
	for number := 1; scanner.Scan(); number++ {
		line := strings.TrimSpace(scanner.Text())
		if line == "" || strings.HasPrefix(line, "%") {
			continue
		}
		if order != nil {
			t, err := parseRow(line, len(columns), order)
			if err != nil {
				return nil, fmt.Errorf("line %d: %w", number, err)
			}
			transactions = append(transactions, t)
			continue
		}
		switch fields := strings.Fields(line); strings.ToLower(fields[0]) {
		case "@attribute":
			if len(fields) < 3 {
				return nil, fmt.Errorf("line %d: incomplete attribute", number)
			}
			columns[unquote(fields[1])] = len(columns)
		case "@data":
			var err error
			if order, err = columnOrder(columns); err != nil {
				return nil, err
			}
		}
	}
	if err := scanner.Err(); err != nil {
		return nil, err
	}
	if len(transactions) == 0 {
		return nil, errors.New("no transactions found")
	}
	return transactions, nil
}

func columnOrder(columns map[string]int) ([]int, error) {
	names := []string{"Time", "Amount"}
	for i := range anonymized {
		names = append(names, fmt.Sprintf("V%d", i+1))
	}
	names = append(names, "Class")

	order := make([]int, len(names))
	for i, name := range names {
		column, ok := columns[name]
		if !ok {
			return nil, fmt.Errorf("column %s is missing", name)
		}
		order[i] = column
	}
	return order, nil
}

func parseRow(line string, columns int, order []int) (transaction, error) {
	fields := strings.Split(line, ",")
	if len(fields) != columns {
		return transaction{}, fmt.Errorf("got %d values, want %d", len(fields), columns)
	}
	var t transaction
	numbers := []*float64{&t.time, &t.amount}
	for i := range t.v {
		numbers = append(numbers, &t.v[i])
	}
	for i, n := range numbers {
		var err error
		if *n, err = strconv.ParseFloat(strings.TrimSpace(fields[order[i]]), 64); err != nil {
			return transaction{}, err
		}
	}
	if t.amount < 0 {
		return transaction{}, fmt.Errorf("amount is %v, must not be negative", t.amount)
	}
	switch class := unquote(strings.TrimSpace(fields[order[len(order)-1]])); class {
	case "0":
	case "1":
		t.fraud = true
	default:
		return transaction{}, fmt.Errorf("class is %q, want 0 or 1", class)
	}
	return t, nil
}

func unquote(s string) string {
	return strings.Trim(s, `'"`)
}

// removeDuplicates keeps the first of any transactions that are the same in
// every column. Otherwise the same one could be in both training and test data.
func removeDuplicates(transactions []transaction) []transaction {
	seen := make(map[transaction]bool, len(transactions))
	var unique []transaction
	for _, t := range transactions {
		if !seen[t] {
			seen[t] = true
			unique = append(unique, t)
		}
	}
	return unique
}

// splits are the three parts of the dataset, from the oldest to the newest.
type splits struct {
	training, validation, test []transaction
}

// splitByTime puts the oldest 60% in training, the next 20% in validation and
// the newest 20% in test, as in real use: a model scores transactions that are
// newer than those it was trained on.
func splitByTime(transactions []transaction) splits {
	sorted := slices.Clone(transactions)
	slices.SortStableFunc(sorted, func(a, b transaction) int { return cmp.Compare(a.time, b.time) })
	first, second := len(sorted)*60/100, len(sorted)*80/100
	return splits{sorted[:first], sorted[first:second], sorted[second:]}
}

// load reads the dataset and prepares its three parts.
func load(name, wantMD5 string) (splits, error) {
	all, err := readFile(name, wantMD5)
	if err != nil {
		return splits{}, err
	}
	unique := removeDuplicates(all)
	s := splitByTime(unique)
	fmt.Printf("Read %d transactions, removed %d duplicates\n", len(all), len(all)-len(unique))
	fmt.Printf("%-12s %12s %8s\n", "", "transactions", "frauds")
	for _, part := range []struct {
		name         string
		transactions []transaction
	}{{"training", s.training}, {"validation", s.validation}, {"test", s.test}} {
		fmt.Printf("%-12s %12d %8d\n", part.name, len(part.transactions), countFrauds(part.transactions))
	}
	return s, nil
}

func countFrauds(transactions []transaction) int {
	n := 0
	for _, t := range transactions {
		if t.fraud {
			n++
		}
	}
	return n
}

// dataset converts transactions for gonet. The target is 1 for fraud.
func dataset(transactions []transaction) gonet.Dataset {
	var data gonet.Dataset
	for _, t := range transactions {
		target := 0.0
		if t.fraud {
			target = 1
		}
		data.Inputs = append(data.Inputs, t.input())
		data.Targets = append(data.Targets, []float64{target})
	}
	return data
}

func labels(transactions []transaction) []bool {
	frauds := make([]bool, len(transactions))
	for i, t := range transactions {
		frauds[i] = t.fraud
	}
	return frauds
}
