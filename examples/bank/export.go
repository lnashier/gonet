package main

import (
	"bufio"
	"encoding/binary"
	"errors"
	"os"
	"path/filepath"

	"github.com/lnashier/gonet"
)

// export writes the parts as compare.py reads them: a row of numbers for each
// customer, with the encoded inputs and then 1 for buyers and 0 for others.
func export(data parts, folder string, o options) error {
	encoder, err := gonet.NewEncoder(columnsWith(o.duration), records(data.training))
	if err != nil {
		return err
	}
	for name, customers := range map[string][]customer{"training": data.training, "validation": data.validation, "test": data.test} {
		d, err := encode(encoder, customers)
		if err != nil {
			return err
		}
		if err := writeRows(filepath.Join(folder, name+".f64"), d); err != nil {
			return err
		}
	}
	return nil
}

func writeRows(name string, d gonet.Dataset) error {
	f, err := os.Create(name)
	if err != nil {
		return err
	}
	w := bufio.NewWriter(f)
	for i, input := range d.Inputs {
		err = errors.Join(err, binary.Write(w, binary.LittleEndian, input), binary.Write(w, binary.LittleEndian, d.Targets[i]))
	}
	return errors.Join(err, w.Flush(), f.Close())
}
