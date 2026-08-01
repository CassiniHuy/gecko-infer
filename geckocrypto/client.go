package geckocrypto

import (
	"fmt"

	"github.com/tuneinsight/lattigo/v6/core/rlwe"
	"github.com/tuneinsight/lattigo/v6/schemes/ckks"
)

type ClientKeys struct {
	SecretKey          *rlwe.SecretKey
	PublicKey          *rlwe.PublicKey
	RelinearizationKey *rlwe.RelinearizationKey
	GaloisKeys         []*rlwe.GaloisKey
}

type ClientOps struct {
	Encryptor *rlwe.Encryptor
	Decryptor *rlwe.Decryptor
	Encoder   *ckks.Encoder
}

func GenKeys(params *ckks.Parameters) *ClientKeys {
	kgen := ckks.NewKeyGenerator(*params)

	sk := kgen.GenSecretKeyNew()
	pk := kgen.GenPublicKeyNew(sk)

	rlk := kgen.GenRelinearizationKeyNew(sk)

	gal_elems := rlwe.GaloisElementsForInnerSum(params.GetRLWEParameters(), 1, params.N())
	galk := kgen.GenGaloisKeysNew(gal_elems, sk)

	keys := new(ClientKeys)
	keys.SecretKey = sk
	keys.PublicKey = pk
	keys.RelinearizationKey = rlk
	keys.GaloisKeys = galk
	return keys
}

func (keys *ClientKeys) GenServerKeysBinarys() ([]byte, []byte, [][]byte) {
	publicKeyBinary, err := keys.PublicKey.MarshalBinary()
	if err != nil {
		panic(fmt.Sprintf("Error marshaling public key: %v", err))
	}
	relinearizationKeyBinary, err := keys.RelinearizationKey.MarshalBinary()
	if err != nil {
		panic(fmt.Sprintf("Error marshaling relinearization key: %v", err))
	}
	galoisKeysBinary := make([][]byte, len(keys.GaloisKeys))
	for i, gk := range keys.GaloisKeys {
		galoisKeysBinary[i], err = gk.MarshalBinary()
		if err != nil {
			panic(fmt.Sprintf("Error marshaling Galois key %d: %v", i, err))
		}
	}
	return publicKeyBinary, relinearizationKeyBinary, galoisKeysBinary
}

func (keys *ClientKeys) GenKeyBinarys() (secretKeyBinary []byte, publicKeyBinary []byte,
	relinearizationKeyBinary []byte, galoisKeysBinary [][]byte) {
	publicKeyBinary, relinearizationKeyBinary, galoisKeysBinary = keys.GenServerKeysBinarys()
	secretKeyBinary, err := keys.SecretKey.MarshalBinary()
	if err != nil {
		panic(fmt.Sprintf("Error marshaling secret key: %v", err))
	}
	return secretKeyBinary, publicKeyBinary, relinearizationKeyBinary, galoisKeysBinary
}

func (keys *ClientKeys) GetKeysFromBinary(secretKeyBinary []byte, publicKeyBinary []byte,
	relinearizationKeyBinary []byte, galoisKeysBinary [][]byte) {

	secretKey := new(rlwe.SecretKey)
	if err := secretKey.UnmarshalBinary(secretKeyBinary); err != nil {
		panic(fmt.Sprintf("Error unmarshaling secret key: %v", err))
	}

	publicKey := new(rlwe.PublicKey)
	if err := publicKey.UnmarshalBinary(publicKeyBinary); err != nil {
		panic(fmt.Sprintf("Error unmarshaling public key: %v", err))
	}
	relinearizationKey := rlwe.RelinearizationKey{}
	if err := relinearizationKey.UnmarshalBinary(relinearizationKeyBinary); err != nil {
		panic(fmt.Sprintf("Error unmarshaling relinearization key: %v", err))
	}

	galoisKeys := make([]*rlwe.GaloisKey, len(galoisKeysBinary))
	for i, gkBinary := range galoisKeysBinary {
		galoisKeys[i] = new(rlwe.GaloisKey)
		if err := galoisKeys[i].UnmarshalBinary(gkBinary); err != nil {
			panic(fmt.Sprintf("Error unmarshaling Galois key %d: %v", i, err))
		}
	}

	keys.SecretKey = secretKey
	keys.PublicKey = publicKey
	keys.RelinearizationKey = &relinearizationKey
	keys.GaloisKeys = galoisKeys
}

func (keys *ClientKeys) GenClientOps(params *ckks.Parameters) *ClientOps {
	encryptor := ckks.NewEncryptor(*params, keys.PublicKey)
	decryptor := ckks.NewDecryptor(*params, keys.SecretKey)
	encoder := ckks.NewEncoder(*params)
	ops := new(ClientOps)
	ops.Encryptor = encryptor
	ops.Decryptor = decryptor
	ops.Encoder = encoder
	return ops
}

// Encrypt encrypts a slice of float64 values into a slice of ciphertexts
//
// Args:
//
//	params: the parameters for the encryption
//	ops: the operators for the encryption
//	values: the values to encrypt
//
// Returns:
//
//	A slice of ciphertexts
func (ops *ClientOps) Encrypt(params *ckks.Parameters, values []float64) []*rlwe.Ciphertext {
	ciphertexts := make([]*rlwe.Ciphertext, 0)
	n_level := params.MaxLevel()
	for i := 0; i < len(values); i += params.MaxSlots() {
		plaintext := ckks.NewPlaintext(*params, n_level)
		end_position := min(i+params.MaxSlots(), len(values))
		ops.Encoder.Encode(values[i:end_position], plaintext)
		ciphertext, err := ops.Encryptor.EncryptNew(plaintext)
		if err != nil {
			panic(err)
		}
		ciphertexts = append(ciphertexts, ciphertext)
	}
	return ciphertexts
}

// Decrypt decrypts a slice of ciphertexts into a slice of float64 values
//
// Args:
//
//	params: the parameters for the encryption
//	ops: the operators for the encryption
//	ciphertexts: the ciphertexts to decrypt
//
// Returns:
//
//	A slice of float64 values
func (ops *ClientOps) Decrypt(params *ckks.Parameters, ciphertexts []*rlwe.Ciphertext) []float64 {
	values := make([]float64, 0)
	for _, ciphertext := range ciphertexts {
		values_decrypted := make([]float64, params.MaxSlots())
		plaintext := ops.Decryptor.DecryptNew(ciphertext)
		if err := ops.Encoder.Decode(plaintext, values_decrypted); err != nil {
			panic(err)
		}
		values = append(values, values_decrypted...)
	}
	return values
}

//=================================================
// Exposed interfaces
//=================================================

func GenClientKeyBinarys(paramBytes []byte) ([]byte, []byte, []byte, [][]byte) {
	params := GetParamsFromBinary(paramBytes)
	keys := GenKeys(params)
	secretKeyBinary, publicKeyBinary, relinearizationKeyBinary, galoisKeysBinary := keys.GenKeyBinarys()
	return secretKeyBinary, publicKeyBinary, relinearizationKeyBinary, galoisKeysBinary
}

func GenEncryptedBinarys(paramBytes []byte, pubKeyBytes []byte, values []float64) [][]byte {
	params := GetParamsFromBinary(paramBytes)
	pub_key := new(rlwe.PublicKey)
	if err := pub_key.UnmarshalBinary(pubKeyBytes); err != nil {
		panic("Error unmarshaling public key: " + err.Error())
	}
	encryptor := ckks.NewEncryptor(*params, pub_key)
	encoder := ckks.NewEncoder(*params)
	ops := new(ClientOps)
	ops.Encryptor = encryptor
	ops.Encoder = encoder

	ciphertexts := ops.Encrypt(params, values)
	return CiphertextsToBinaries(ciphertexts)
}

func DecryptValues(paramBytes []byte, skKeyBytes []byte, ciphertextBinaries [][]byte) []float64 {
	params := GetParamsFromBinary(paramBytes)
	sk := new(rlwe.SecretKey)
	if err := sk.UnmarshalBinary(skKeyBytes); err != nil {
		panic(fmt.Sprintf("Error unmarshaling secret key: %v", err))
	}
	decryptor := ckks.NewDecryptor(*params, sk)
	encoder := ckks.NewEncoder(*params)
	if len(ciphertextBinaries) == 0 {
		panic("No ciphertexts to decrypt")
	}
	if len(ciphertextBinaries[0]) == 0 {
		panic("Ciphertext binary is empty")
	}
	ops := new(ClientOps)
	ops.Decryptor = decryptor
	ops.Encoder = encoder

	ciphertexts := CiphertextsFromBinaries(ciphertextBinaries)
	values := ops.Decrypt(params, ciphertexts)
	return values
}
