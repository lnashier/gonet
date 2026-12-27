package help

import (
	"github.com/lnashier/gonet"
	"os"
	"path/filepath"
)

// Save writes the network to the named file, replacing any existing file and
// creating missing parent directories.
func Save(name string, nn gonet.Network) error {
	if err := os.MkdirAll(filepath.Dir(name), 0o755); err != nil {
		return err
	}
	file, err := os.Create(name)
	if err != nil {
		return err
	}
	if err := nn.Save(file); err != nil {
		file.Close()
		return err
	}
	return file.Close()
}
