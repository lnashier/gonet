package help

import (
	"github.com/lnashier/gonet"
	"os"
)

// Save writes the network to the named file, replacing any existing file.
func Save(name string, nn gonet.Network) error {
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
