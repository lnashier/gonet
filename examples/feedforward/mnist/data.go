package mnist

import (
	"compress/gzip"
	"encoding/binary"
	"fmt"
	"os"

	"github.com/lnashier/gonet"
)

// loadDataset reads images and their labels. The images are flattened and
// scaled to values from 0 to 1.
func loadDataset(imagesPath, labelsPath string) (gonet.Dataset, []uint8, error) {
	images, err := readImages(imagesPath)
	if err != nil {
		return gonet.Dataset{}, nil, fmt.Errorf("%s: %w", imagesPath, err)
	}
	labels, err := readLabels(labelsPath)
	if err != nil {
		return gonet.Dataset{}, nil, fmt.Errorf("%s: %w", labelsPath, err)
	}
	if len(images) != len(labels) {
		return gonet.Dataset{}, nil, fmt.Errorf("got %d images but %d labels", len(images), len(labels))
	}

	var data gonet.Dataset
	for i, img := range images {
		if labels[i] >= classes {
			return gonet.Dataset{}, nil, fmt.Errorf("label %d is %d, want 0 to %d", i, labels[i], classes-1)
		}
		data.Inputs = append(data.Inputs, flattenImage(img))
		data.Targets = append(data.Targets, gonet.OneHot(int(labels[i]), classes))
	}
	return data, labels, nil
}

func readLabels(filename string) ([]uint8, error) {
	file, err := os.Open(filename)
	if err != nil {
		return nil, err
	}
	defer file.Close()

	gzipReader, err := gzip.NewReader(file)
	if err != nil {
		return nil, err
	}
	defer gzipReader.Close()

	var magic uint32
	if err := binary.Read(gzipReader, binary.BigEndian, &magic); err != nil {
		return nil, err
	}
	if magic != 0x0801 {
		return nil, fmt.Errorf("invalid magic number for label file")
	}

	var numLabels uint32
	if err := binary.Read(gzipReader, binary.BigEndian, &numLabels); err != nil {
		return nil, err
	}

	labels := make([]uint8, numLabels)
	if err := binary.Read(gzipReader, binary.BigEndian, &labels); err != nil {
		return nil, err
	}

	return labels, nil
}

func readImages(filename string) ([][][]uint8, error) {
	file, err := os.Open(filename)
	if err != nil {
		return nil, err
	}
	defer file.Close()

	gzipReader, err := gzip.NewReader(file)
	if err != nil {
		return nil, err
	}
	defer gzipReader.Close()

	var magic uint32
	if err := binary.Read(gzipReader, binary.BigEndian, &magic); err != nil {
		return nil, err
	}
	if magic != 0x0803 {
		return nil, fmt.Errorf("invalid magic number for image file")
	}

	var numImages uint32
	if err := binary.Read(gzipReader, binary.BigEndian, &numImages); err != nil {
		return nil, err
	}

	var numRows, numCols uint32
	if err := binary.Read(gzipReader, binary.BigEndian, &numRows); err != nil {
		return nil, err
	}
	if err := binary.Read(gzipReader, binary.BigEndian, &numCols); err != nil {
		return nil, err
	}

	images := make([][][]uint8, numImages)

	for i := range images {
		images[i] = make([][]uint8, numRows)
		for j := range images[i] {
			images[i][j] = make([]uint8, numCols)
			for k := range images[i][j] {
				var pixel uint8
				err = binary.Read(gzipReader, binary.BigEndian, &pixel)
				if err != nil {
					return nil, err
				}
				images[i][j][k] = pixel
			}
		}
	}

	return images, nil
}

func flattenImage(image [][]uint8) []float64 {
	var flattened []float64
	for _, row := range image {
		for _, col := range row {
			flattened = append(flattened, float64(col)/255.0)
		}
	}
	return flattened
}
