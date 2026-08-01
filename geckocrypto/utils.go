package geckocrypto

import (
	"fmt"

	"github.com/kshedden/gonpy"
	"github.com/tuneinsight/lattigo/v6/core/rlwe"
)

// Read1dFromNpy obtain 1d array from a numpy file
//
// Args:
//
//	filepath: the path to the numpy file
//
// Returns:
//
//	data: the 1d array
func Read1dFromNpy(filepath string) []float64 {
	reader, err := gonpy.NewFileReader(filepath)
	if err != nil {
		panic(err)
	}
	data, err := reader.GetFloat64()
	if err != nil {
		panic(err)
	}
	return data
}

// Read2dFromNpy obtain 2d array from a numpy file
//
// Args:
//
//	filepath: the path to the numpy file
//
// Returns:
//
//	array2d: a batch of inputs with first dimension as batch dim
func Read2dFromNpy(filepath string) [][]float64 {
	reader, err := gonpy.NewFileReader(filepath)
	if err != nil {
		panic(err)
	}
	data, err := reader.GetFloat64()
	if err != nil {
		panic(err)
	}
	size_1st := reader.Shape[0]
	size_2nd := reader.Shape[1]
	array2d := make([][]float64, size_1st)
	for i := range size_1st {
		array2d[i] = data[i*size_2nd : (i+1)*size_2nd]
	}
	return array2d
}

func CiphertextsToBinaries(ciphertexts []*rlwe.Ciphertext) [][]byte {
	ciphertextBinaries := make([][]byte, len(ciphertexts))
	for i, ct := range ciphertexts {
		ctBinary, err := ct.MarshalBinary()
		if err != nil {
			panic(fmt.Sprintf("Error marshaling ciphertext %d: %v", i, err))
		}
		ciphertextBinaries[i] = ctBinary
	}
	return ciphertextBinaries
}

func CiphertextsFromBinaries(ciphertextBinaries [][]byte) []*rlwe.Ciphertext {
	ciphertexts := make([]*rlwe.Ciphertext, len(ciphertextBinaries))
	for i, ctBinary := range ciphertextBinaries {
		ciphertexts[i] = new(rlwe.Ciphertext)
		if err := ciphertexts[i].UnmarshalBinary(ctBinary); err != nil {
			panic(fmt.Sprintf("Error unmarshaling ciphertext %d: %v", i, err))
		}
	}
	return ciphertexts
}
