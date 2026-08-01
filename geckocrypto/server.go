package geckocrypto

import (
	"os"
	"path/filepath"
	"strconv"
	"strings"
	"time"

	"github.com/tuneinsight/lattigo/v6/core/rlwe"
	"github.com/tuneinsight/lattigo/v6/schemes/ckks"
)

type ServerKeys struct {
	PublicKey          *rlwe.PublicKey
	RelinearizationKey *rlwe.RelinearizationKey
	GaloisKeys         []*rlwe.GaloisKey
}

type ServerOps struct {
	Encryptor *rlwe.Encryptor
	Encoder   *ckks.Encoder
	Evaluator *ckks.Evaluator
}

func GetServerKeysFromKeyBinary(params *ckks.Parameters,
	publicKeyBinary []byte,
	relinearizationKeyBinary []byte,
	galoisKeysBinary [][]byte) *ServerKeys {
	publicKey := rlwe.NewPublicKey(*params)
	err := publicKey.UnmarshalBinary(publicKeyBinary)
	if err != nil {
		panic("Error unmarshaling public key: " + err.Error())
	}
	relinearizationKey := rlwe.NewRelinearizationKey(*params)
	err = relinearizationKey.UnmarshalBinary(relinearizationKeyBinary)
	if err != nil {
		panic("Error unmarshaling relinearization key: " + err.Error())
	}
	galoisKeys := make([]*rlwe.GaloisKey, len(galoisKeysBinary))
	for i, galoisKeyBinary := range galoisKeysBinary {
		galoisKey := rlwe.NewGaloisKey(*params)
		if err := galoisKey.UnmarshalBinary(galoisKeyBinary); err != nil {
			panic("Error unmarshaling galois key: " + err.Error())
		}
		galoisKeys[i] = galoisKey
	}
	server_keys := new(ServerKeys)
	server_keys.PublicKey = publicKey
	server_keys.RelinearizationKey = relinearizationKey
	server_keys.GaloisKeys = galoisKeys
	return server_keys
}

func (keys *ServerKeys) GenServerOps(params *ckks.Parameters) *ServerOps {
	if keys == nil {
		panic("ServerKeys is nil")
	}
	if params == nil {
		panic("Parameters are nil")
	}
	encryptor := ckks.NewEncryptor(*params, keys.PublicKey)
	encoder := ckks.NewEncoder(*params)
	evaluator := keys.GenEvaluator(params)
	ops := ServerOps{
		Encryptor: encryptor,
		Encoder:   encoder,
		Evaluator: evaluator,
	}
	return &ops
}

func (keys *ServerKeys) GenEvaluator(params *ckks.Parameters) *ckks.Evaluator {
	evk := rlwe.NewMemEvaluationKeySet(keys.RelinearizationKey, keys.GaloisKeys...)
	return ckks.NewEvaluator(*params, evk)
}

// ===============================================
// Model Runtime Parameters Functions
// ===============================================

// ReadModelParams reads the model parameters from the given path.
//
// The model parameters are stored in the following format:
//
//	weight: [layer_n][out_channels][in_channels]
func ReadModelParams(path string) ([][][]float64, [][]float64) {
	var layers_weights [][][]float64
	var layers_biases [][]float64
	files, err := os.ReadDir(path)
	if err != nil {
		panic(err)
	}
	layer_idx := 0
	for _, weight_file := range files {
		// find the correct file
		if weight_file.IsDir() {
			continue
		}
		filename := weight_file.Name()
		if !strings.HasPrefix(filename, "fcs.") || !strings.HasSuffix(filename, "weight.npy") {
			continue
		}
		parts := strings.Split(filename, ".")
		layer_idx_parsed, err := strconv.Atoi(parts[1])
		if err != nil {
			panic(err)
		}
		if layer_idx_parsed != layer_idx {
			panic("layer_idx mismatch")
		}
		bias_filename := strings.Replace(filename, "weight", "bias", 1)
		bias_file := filepath.Join(path, bias_filename)
		if _, err := os.Stat(bias_file); os.IsNotExist(err) {
			panic(err)
		}
		layer_idx++
		// read params from the file
		weights := Read2dFromNpy(filepath.Join(path, filename))
		biases := Read1dFromNpy(bias_file)
		layers_weights = append(layers_weights, weights)
		layers_biases = append(layers_biases, biases)
	}
	return layers_weights, layers_biases
}

func (ops *ServerOps) LoadLinearParams(weights [][][]float64, biases [][]float64) [][]*LinearParams {
	var layers_params [][]*LinearParams
	if weights == nil || biases == nil {
		panic("weights or biases are nil")
	}
	if ops == nil {
		panic("ops is nil")
	}
	for i := range biases {
		var layer_params []*LinearParams
		if i%2 == 0 {
			layer_params = NewDenseMultiLinearParams(weights[i], biases[i], ops.Encoder)
		} else {
			layer_params = NewSparseMultiLinearParams(weights[i], biases[i], ops.Encoder)
		}
		layers_params = append(layers_params, layer_params)
	}
	return layers_params
}

func (ops *ServerOps) LoadStatics(
	n_class uint64,
) *ModelStatics {
	approx_relu_coefs := GenApproxReLUCoefs(ops.Encoder)
	s2d_coefs := GenSparseToDenseLogitsCoefs(ops.Encoder, n_class)
	divisor := GenClassNumberDivisor(ops.Encoder, n_class)
	statics := ModelStatics{
		ApproxReLUCoefs:          approx_relu_coefs,
		SparseToDenseLogitsCoefs: s2d_coefs,
		ClassNumberDivisor:       divisor,
	}
	return &statics
}

func (ops *ServerOps) LoadModel(path string, nclass uint64) *ModelParams {
	weights, biases := ReadModelParams(path)
	if len(weights) != len(biases) {
		panic("weights and biases length mismatch")
	}
	linearParams := ops.LoadLinearParams(weights, biases)
	if len(linearParams) != len(weights) {
		panic("linearParams and weights length mismatch")
	}
	staticCoefs := ops.LoadStatics(nclass)
	if staticCoefs == nil {
		panic("staticCoefs is nil")
	}
	return &ModelParams{
		LinearWeights: linearParams,
		StaticCoefs:   staticCoefs,
	}
}

// ===============================================
// Exposed Interfaces
// ===============================================

func GenModelParamBytes(
	paramBytes []byte,
	modelPath string,
	n_class uint64) []byte {
	params := GetParamsFromBinary(paramBytes)
	encoder := ckks.NewEncoder(*params)
	ops := new(ServerOps)
	ops.Encoder = encoder

	modelParams := ops.LoadModel(modelPath, n_class)
	if modelParams == nil {
		panic("modelParams is nil")
	}
	modelBytes := modelParams.Serialize()
	if modelBytes == nil {
		panic("modelBytes is nil")
	}
	return modelBytes
}

func GetLatentOutputs(
	paramBytes []byte,
	publicKeyBinary []byte,
	relinearizationKeyBinary []byte,
	galoisKeysBinary [][]byte,
	modelBytes []byte,
	inputBytes [][]byte) ([]byte, float64) {
	params := GetParamsFromBinary(paramBytes)
	serverKeys := GetServerKeysFromKeyBinary(params, publicKeyBinary, relinearizationKeyBinary, galoisKeysBinary)
	serverOps := serverKeys.GenServerOps(params)
	modelParams := DeserializeModelParams(modelBytes)

	input_cts := CiphertextsFromBinaries(inputBytes)
	startTime := time.Now()
	probs_ct := serverOps.RunLatentModel(modelParams, input_cts)
	end2endTime := float64(time.Since(startTime).Milliseconds())
	probs_bytes, err := probs_ct.MarshalBinary()
	if err != nil {
		panic("Error marshaling output ciphertext: " + err.Error())
	}
	return probs_bytes, end2endTime
}
