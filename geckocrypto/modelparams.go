package geckocrypto

import (
	"bytes"
	"encoding/gob"

	"github.com/tuneinsight/lattigo/v6/core/rlwe"
	"github.com/tuneinsight/lattigo/v6/schemes/ckks"
)

// ========================================
// Model Params Generation Functions
// ========================================

// LinearParams represents the parameters for a linear operation.
//
// If sparse=false, the weights are used for dense-to-sparse linear layer.
//
//	Weights: i-th slot is the weight value for i-th value of input (if you concat the slice and view as one)
//	Bias: i-th slot is the same bias value of certain linear layer's out channel
//
// If sparse=true, the weights are used for sparse-to-dense linear layer.
//
//	Weights: i-th slot is the weight value of linear layer's i-th out channel for on the same input value (if you concat the slice and view as one)
//	Bias: i-th slot is the bias value of linear layer's i-th out channel
type LinearParams struct {
	sparse  bool
	Weights []*rlwe.Plaintext
	Bias    *rlwe.Plaintext
}

type ApproxReLUCoefs struct {
	Coef1 *rlwe.Plaintext
	Coef2 *rlwe.Plaintext
}

type ModelStatics struct {
	ApproxReLUCoefs          *ApproxReLUCoefs
	SparseToDenseLogitsCoefs []*rlwe.Plaintext
	ClassNumberDivisor       *rlwe.Plaintext
}

type ModelParams struct {
	LinearWeights [][]*LinearParams
	StaticCoefs   *ModelStatics
}

// approx_relu(x) = 0.0131555717886246 * x**2 + 0.499999999964823 * x
func GenApproxReLUCoefs(encoder *ckks.Encoder) *ApproxReLUCoefs {
	params := encoder.GetParameters()
	coef1 := ckks.NewPlaintext(params, params.MaxLevel())
	coef2 := ckks.NewPlaintext(params, params.MaxLevel())
	values1 := make([]float64, params.MaxSlots())
	values2 := make([]float64, params.MaxSlots())
	for i := range values1 {
		values1[i] = 0.0131555717886246
		values2[i] = 0.499999999964823
	}
	if err := encoder.Encode(values1, coef1); err != nil {
		panic(err)
	}
	if err := encoder.Encode(values2, coef2); err != nil {
		panic(err)
	}
	return &ApproxReLUCoefs{
		Coef1: coef1,
		Coef2: coef2,
	}
}

// GenSparseToDenseLogitsCoefs generates a list of plaintexts representing the coefficients of a dense to sparse logits operation.
//
// Args:
//
//	encoder: the ckks.Encoder
//	n_class: the number of classes
//
// Returns:
//
//	the list of plaintexts representing the coefficients
func GenSparseToDenseLogitsCoefs(encoder *ckks.Encoder, n_class uint64) []*rlwe.Plaintext {
	var coefs []*rlwe.Plaintext
	params := encoder.GetParameters()
	for i := uint64(0); i < n_class; i++ {
		coef := ckks.NewPlaintext(params, params.MaxLevel())
		values := make([]float64, params.MaxSlots())
		values[i] = 1
		if err := encoder.Encode(values, coef); err != nil {
			panic(err)
		}
		coefs = append(coefs, coef)
	}
	return coefs
}

// GenClassNumberDivisor generates a plaintext representing the divisor for the number of classes.
//
// Args:
//
//	encoder: the ckks.Encoder
//	n_class: the number of classes
//
// Returns:
//
//	the plaintext representing the divisor 1/n_class
func GenClassNumberDivisor(encoder *ckks.Encoder, n_class uint64) *rlwe.Plaintext {
	params := encoder.GetParameters()
	coef := ckks.NewPlaintext(params, params.MaxLevel())
	values := make([]float64, params.MaxSlots())
	for i := range values {
		values[i] = 1.0 / float64(n_class)
	}
	if err := encoder.Encode(values, coef); err != nil {
		panic(err)
	}
	return coef
}

// NewDenseLinearParams generates the parameters for a dense linear operation.
//
// Args:
//
//	weights: the weights for the linear operation
//	bias: the bias for the linear operation
//	encoder: the ckks.Encoder
//
// Returns:
//
//	the linear parameters for dense-to-sprase linear operation
func NewDenseLinearParams(weights []float64, bias float64, encoder *ckks.Encoder) *LinearParams {
	var w_pts []*rlwe.Plaintext
	var b_pt *rlwe.Plaintext
	// Encode weights
	params := encoder.GetParameters()
	for i := 0; i < len(weights); i += params.MaxSlots() {
		pt := ckks.NewPlaintext(params, params.MaxLevel())
		end_pos := min(i+params.MaxSlots(), len(weights))
		if err := encoder.Encode(weights[i:end_pos], pt); err != nil {
			panic(err)
		}
		w_pts = append(w_pts, pt)
	}
	// Encode bias
	var bias_vector = make([]float64, params.MaxSlots())
	for i := range bias_vector {
		bias_vector[i] = bias
	}
	b_pt = ckks.NewPlaintext(params, params.MaxLevel())
	if err := encoder.Encode(bias_vector, b_pt); err != nil {
		panic(err)
	}
	lparams := LinearParams{
		sparse:  false,
		Weights: w_pts,
		Bias:    b_pt,
	}
	return &lparams
}

// NewDenseMultiLinearParams generates the parameters for a sparse linear operation.
//
// Args:
//
//	weights: the weights for the linear operation
//	bias: the bias for the linear operation
//	encoder: the ckks.Encoder
//
// Returns:
//
//	the list of linear parameters for dense-to-sparse linear layer
func NewDenseMultiLinearParams(weights [][]float64, biases []float64, encoder *ckks.Encoder) []*LinearParams {
	var layers_params []*LinearParams
	for j := range biases {
		layers_params = append(layers_params, NewDenseLinearParams(weights[j], biases[j], encoder))
	}
	return layers_params
}

// NewSparseMultiLinearParams generates the parameters for a sparse linear operation.
//
// Args:
//
//	weights: the weights for the linear operation
//	biases: the bias for the linear operation
//	encoder: the ckks.Encoder
//
// Returns:
//
//	the list of linear parameters for sparse-to-dense linear layer
func NewSparseMultiLinearParams(weights [][]float64, biases []float64, encoder *ckks.Encoder) []*LinearParams {
	var layers_params []*LinearParams
	// Encode weights in sparse form
	params := encoder.GetParameters()
	for i := 0; i < len(biases); i += params.MaxSlots() {
		var w_pts []*rlwe.Plaintext
		var b_pt *rlwe.Plaintext
		end_pos := min(i+params.MaxSlots(), len(biases))
		weights_slice := weights[i:end_pos]
		bias_slice := biases[i:end_pos]
		// Encode weights
		for in_i := range weights_slice[0] { // for each in-channel
			w_pt := ckks.NewPlaintext(params, params.MaxLevel())
			w_pt_values := make([]float64, params.MaxSlots())
			for out_i := range weights_slice { // for each out-channel
				w_pt_values[out_i] = weights_slice[out_i][in_i]
			}
			if err := encoder.Encode(w_pt_values, w_pt); err != nil {
				panic(err)
			}
			w_pts = append(w_pts, w_pt)
		}
		// Encode biases
		b_pt = ckks.NewPlaintext(params, params.MaxLevel())
		if err := encoder.Encode(bias_slice, b_pt); err != nil {
			panic(err)
		}
		lparams := LinearParams{
			sparse:  true,
			Weights: w_pts,
			Bias:    b_pt,
		}
		layers_params = append(layers_params, &lparams)
	}
	return layers_params
}

func init() {
	gob.Register(&rlwe.Plaintext{})
}

func (mp *ModelParams) Serialize() []byte {
	buf := &bytes.Buffer{}
	enc := gob.NewEncoder(buf)
	if err := enc.Encode(mp); err != nil {
		panic(err)
	}
	return buf.Bytes()
}

func DeserializeModelParams(data []byte) *ModelParams {
	buf := bytes.NewBuffer(data)
	dec := gob.NewDecoder(buf)
	var mp ModelParams
	if err := dec.Decode(&mp); err != nil {
		panic(err)
	}
	return &mp
}
