package geckocrypto

import (
	"sync"

	"github.com/tuneinsight/lattigo/v6/core/rlwe"
	"github.com/tuneinsight/lattigo/v6/schemes/ckks"
)

// ========================================
// Neural Network Inference Functions
// ========================================

// DenseToSparseLinear performs a linear operation on a single channel of ciphertexts.
//
// Args:
//
//	evaluator: the ckks.Evaluator
//	ciphertexts: the input in dense representation. Note that the input will be corrupted.
//	lparams: the layer params to use for the linear operation
//
// Returns:
//
//	the output with all slots filled in the same channel value
func DenseToSparseLinear(
	evaluator *ckks.Evaluator,
	ciphertexts []*rlwe.Ciphertext,
	lparams *LinearParams) *rlwe.Ciphertext {
	var w_list []*rlwe.Plaintext
	var b *rlwe.Plaintext
	var result *rlwe.Ciphertext
	if lparams.sparse {
		panic("DenseToSparseLinear: lparams is for sparse linear operation")
	}
	w_list, b = lparams.Weights, lparams.Bias
	// Multiply and accumulate into one ciphertext
	for i := range ciphertexts {
		ct := ciphertexts[i]
		w := w_list[i]
		if err := evaluator.Mul(ct, w, ct); err != nil {
			panic(err)
		}
		if err := evaluator.Rescale(ct, ct); err != nil {
			panic(err)
		}
		if i == 0 {
			result = ct.CopyNew()
		} else {
			if err := evaluator.Add(result, ct, result); err != nil {
				panic(err)
			}
		}
	}
	// Inner accumulate
	if err := evaluator.InnerSum(result, 1, result.Slots(), result); err != nil {
		panic(err)
	}
	// Add bias
	if err := evaluator.Add(result, b, result); err != nil {
		panic(err)
	}
	return result
}

// DenseToSparseMultiLinear performs a linear operation on multiple channels of ciphertexts.
//
// Args:
//
//	evaluator: the ckks.Evaluator
//	ciphertexts: the input in dense representation.
//	lparams: the layer params to use for the linear operation
//
// Returns:
//
//	the outputs represented in sparse form
func DenseToSparseMultiLinear(
	evaluator *ckks.Evaluator,
	ciphertexts []*rlwe.Ciphertext,
	lparams []*LinearParams) []*rlwe.Ciphertext {
	var result []*rlwe.Ciphertext
	for i := range lparams {
		var inputs []*rlwe.Ciphertext
		for j := range ciphertexts {
			inputs = append(inputs, ciphertexts[j].CopyNew())
		}
		result = append(result, DenseToSparseLinear(evaluator, inputs, lparams[i]))
	}
	return result
}

// DenseToSparseMultiLinearGo is a concurrent version of DenseToSparseMultiLinear.
func DenseToSparseMultiLinearGo(
	evaluator *ckks.Evaluator,
	ciphertexts []*rlwe.Ciphertext,
	lparams []*LinearParams) []*rlwe.Ciphertext {

	numParams := len(lparams)
	result := make([]*rlwe.Ciphertext, numParams)
	ch := make(chan struct {
		index int
		ct    *rlwe.Ciphertext
	}, numParams)
	var wg sync.WaitGroup

	for i := range lparams {
		wg.Add(1)
		go func(i int) {
			defer wg.Done()
			inputs := make([]*rlwe.Ciphertext, len(ciphertexts))
			for j := range ciphertexts {
				inputs[j] = ciphertexts[j].CopyNew()
			}
			ct := DenseToSparseLinear(evaluator.ShallowCopy(), inputs, lparams[i])
			ch <- struct {
				index int
				ct    *rlwe.Ciphertext
			}{i, ct}
		}(i)
	}

	go func() {
		wg.Wait()
		close(ch)
	}()

	for res := range ch {
		result[res.index] = res.ct
	}

	return result
}

// mulAllThenAccumulate multiplies all ciphertexts with the weights and accumulates them into one ciphertext.
func mulAllThenAccumulate(ciphertexts []*rlwe.Ciphertext, lparam *LinearParams, evaluator *ckks.Evaluator) *rlwe.Ciphertext {
	var multi_results []*rlwe.Ciphertext
	// Multiply
	for j := range ciphertexts {
		ct_j := ciphertexts[j].CopyNew()
		if err := evaluator.Mul(ct_j, lparam.Weights[j], ct_j); err != nil {
			panic(err)
		}
		if err := evaluator.Rescale(ct_j, ct_j); err != nil {
			panic(err)
		}
		multi_results = append(multi_results, ct_j)
	}
	// Accumulate into one ciphertext
	for j := 1; j < len(multi_results); j++ {
		if err := evaluator.Add(multi_results[0], multi_results[j], multi_results[0]); err != nil {
			panic(err)
		}
	}
	// Add bias
	if err := evaluator.Add(multi_results[0], lparam.Bias, multi_results[0]); err != nil {
		panic(err)
	}
	return multi_results[0]
}

func multiplyThenRescale(
	evaluator *ckks.Evaluator,
	ctin *rlwe.Ciphertext,
	w *rlwe.Plaintext,
	ctout *rlwe.Ciphertext) {
	if err := evaluator.Mul(ctin, w, ctout); err != nil {
		panic(err)
	}
	if err := evaluator.Rescale(ctout, ctout); err != nil {
		panic(err)
	}
}

// mulAllThenAccumulateGo is a concurrent version of mulAllThenAccumulate.
func mulAllThenAccumulateGo(ciphertexts []*rlwe.Ciphertext, lparam *LinearParams, evaluator *ckks.Evaluator) *rlwe.Ciphertext {
	var multi_results []*rlwe.Ciphertext
	ch := make(chan *rlwe.Ciphertext)
	var wg sync.WaitGroup
	for j := range ciphertexts {
		wg.Add(1)
		go func(j int) {
			defer wg.Done()
			ct_j := ciphertexts[j].CopyNew()
			multiplyThenRescale(evaluator.ShallowCopy(), ct_j, lparam.Weights[j], ct_j)
			ch <- ct_j
		}(j)
	}

	go func() {
		wg.Wait()
		close(ch)
	}()

	for ct := range ch {
		multi_results = append(multi_results, ct)
	}

	// Accumulate into one ciphertext
	for j := 1; j < len(multi_results); j++ {
		if err := evaluator.Add(multi_results[0], multi_results[j], multi_results[0]); err != nil {
			panic(err)
		}
	}
	// Add bias
	if err := evaluator.Add(multi_results[0], lparam.Bias, multi_results[0]); err != nil {
		panic(err)
	}
	return multi_results[0]
}

// SparseToDenseMultiLinear performs a linear operation on multiple channels of ciphertexts.
//
// Args:
//
//	evaluator: the ckks.Evaluator
//	ciphertexts: the input in sparse representation
//	lparams: the layer params to use for the linear operation
//
// Returns:
//
//	the outputs represented in dense form
func SparseToDenseMultiLinear(
	evaluator *ckks.Evaluator,
	ciphertexts []*rlwe.Ciphertext,
	lparams []*LinearParams) []*rlwe.Ciphertext {
	var results []*rlwe.Ciphertext
	for i := range lparams {
		var result *rlwe.Ciphertext = mulAllThenAccumulate(ciphertexts, lparams[i], evaluator)
		results = append(results, result)
	}
	return results
}

// SparseToDenseMultiLinearGo is a concurrent version of SparseToDenseMultiLinear.
func SparseToDenseMultiLinearGo(
	evaluator *ckks.Evaluator,
	ciphertexts []*rlwe.Ciphertext,
	lparams []*LinearParams) []*rlwe.Ciphertext {
	var results []*rlwe.Ciphertext
	for i := range lparams { // for commonly-used linear layers, the loop will end in only one iteration
		var result *rlwe.Ciphertext = mulAllThenAccumulateGo(ciphertexts, lparams[i], evaluator)
		results = append(results, result)
	}
	return results
}

func ApproxReLUForOne(evaluator *ckks.Evaluator, ct *rlwe.Ciphertext, coefs *ApproxReLUCoefs) *rlwe.Ciphertext {
	// Multiply x**2
	ct_sq := ct.CopyNew()
	if err := evaluator.MulRelin(ct, ct, ct_sq); err != nil {
		panic(err)
	}
	if err := evaluator.Rescale(ct_sq, ct_sq); err != nil {
		panic(err)
	}
	// Multiply a * x**2
	if err := evaluator.Mul(ct_sq, coefs.Coef1, ct_sq); err != nil {
		panic(err)
	}
	if err := evaluator.Rescale(ct_sq, ct_sq); err != nil {
		panic(err)
	}
	// Multiply b * x
	ct_mul := ct.CopyNew()
	if err := evaluator.Mul(ct, coefs.Coef2, ct_mul); err != nil {
		panic(err)
	}
	if err := evaluator.Rescale(ct_mul, ct_mul); err != nil {
		panic(err)
	}
	// Add a * x**2 + b * x
	if err := evaluator.Add(ct_sq, ct_mul, ct_sq); err != nil {
		panic(err)
	}
	return ct_sq
}

// approx_relu(x) = 0.0131555717886246 * x**2 + 0.499999999964823 * x
func ApproxReLU(evaluator *ckks.Evaluator, cts []*rlwe.Ciphertext, coefs *ApproxReLUCoefs) []*rlwe.Ciphertext {
	for i := range cts {
		ct := cts[i]
		cts[i] = ApproxReLUForOne(evaluator, ct, coefs)
	}
	return cts
}

func ApproxReLUGo(evaluator *ckks.Evaluator, cts []*rlwe.Ciphertext, coefs *ApproxReLUCoefs) []*rlwe.Ciphertext {
	ch := make(chan struct {
		index int
		ct    *rlwe.Ciphertext
	}, len(cts))
	var wg sync.WaitGroup
	for i := range cts {
		wg.Add(1)
		go func(i int) {
			defer wg.Done()
			ct := ApproxReLUForOne(evaluator.ShallowCopy(), cts[i], coefs)
			ch <- struct {
				index int
				ct    *rlwe.Ciphertext
			}{i, ct}
		}(i)
	}

	go func() {
		wg.Wait()
		close(ch)
	}()

	for res := range ch {
		cts[res.index] = res.ct
	}

	return cts
}

// SparseLogitsAverage yields the average of a list of logits in sparse representation.
//
// Args:
//
//	evaluator: the ckks.Evaluator
//	logits: the input in sparse representation
//	divisor: the divisor for the number of classes
//
// Returns:
//
//	the logits average
func SparseLogitsAverage(evaluator *ckks.Evaluator, logits []*rlwe.Ciphertext, divisor *rlwe.Plaintext) *rlwe.Ciphertext {
	var result = logits[0].CopyNew()
	for i := 1; i < len(logits); i++ {
		if err := evaluator.Add(result, logits[i], result); err != nil {
			panic(err)
		}
	}
	if err := evaluator.Mul(result, divisor, result); err != nil {
		panic(err)
	}
	if err := evaluator.Rescale(result, result); err != nil {
		panic(err)
	}
	return result
}

// SparseToDenseLogits performs a dense to sparse logits operation.
//
// Args:
//
//	evaluator: the ckks.Evaluator
//	sparse_logits: the input in sparse representation. The slice length should be the same as the number of classes.
//	coefs: the coefficients to use for the operation. The slice length should be the same as the number of classes.
//
// Returns:
//
//	the output in dense representation
//
// ! here we assume the number of classes is less than the number of slots
func SparseToDenseLogits(
	evaluator *ckks.Evaluator,
	sparse_logits []*rlwe.Ciphertext,
	coefs []*rlwe.Plaintext) *rlwe.Ciphertext {
	var result *rlwe.Ciphertext
	for i := range sparse_logits {
		ct := sparse_logits[i]
		coef := coefs[i]
		if err := evaluator.Mul(ct, coef, ct); err != nil {
			panic(err)
		}
		if err := evaluator.Rescale(ct, ct); err != nil {
			panic(err)
		}
		if i == 0 {
			result = ct.CopyNew()
		} else {
			if err := evaluator.Add(result, ct, result); err != nil {
				panic(err)
			}
		}
	}
	return result
}

// SparseToDenseLogitsGo is a concurrent version of SparseToDenseLogits.
func SparseToDenseLogitsGo(
	evaluator *ckks.Evaluator,
	sparse_logits []*rlwe.Ciphertext,
	coefs []*rlwe.Plaintext) *rlwe.Ciphertext {
	var result *rlwe.Ciphertext
	ch := make(chan struct {
		index int
		ct    *rlwe.Ciphertext
	}, len(sparse_logits))
	var wg sync.WaitGroup
	for i := range sparse_logits {
		wg.Add(1)
		go func(i int) {
			defer wg.Done()
			ct := sparse_logits[i].CopyNew()
			coef := coefs[i]
			multiplyThenRescale(evaluator.ShallowCopy(), ct, coef, ct)
			ch <- struct {
				index int
				ct    *rlwe.Ciphertext
			}{i, ct}
		}(i)
	}

	go func() {
		wg.Wait()
		close(ch)
	}()

	for res := range ch {
		if result == nil {
			result = res.ct
		} else {
			if err := evaluator.Add(result, res.ct, result); err != nil {
				panic(err)
			}
		}
	}

	return result
}

// SparseToCompactDenseLogits yields a compact dense logits operation by subtracting the average.
//
// Args:
//
//	evaluator: the ckks.Evaluator
//	sparse_logits: the input in sparse representation. The slice length should be the same as the number of classes.
//	coefs: the coefficients to use for the operation. The slice length should be the same as the number of classes.
//	divisor: the divisor for the number of classes
//
// Returns:
//
//	the compact logits in dense representation
//
// ! here we assume the number of classes is less than the number of slots
// ! (which is the case for most models of several thousand classes)
func SparseToCompactDenseLogits(
	evaluator *ckks.Evaluator,
	sparse_logits []*rlwe.Ciphertext,
	coefs []*rlwe.Plaintext,
	divisor *rlwe.Plaintext) *rlwe.Ciphertext {
	average := SparseLogitsAverage(evaluator, sparse_logits, divisor)
	dense_logits := SparseToDenseLogits(evaluator, sparse_logits, coefs)
	if err := evaluator.Sub(dense_logits, average, dense_logits); err != nil {
		panic(err)
	}
	return dense_logits
}

// SparseToCompactDenseLogitsGo is a concurrent version of SparseToCompactDenseLogits.
func SparseToCompactDenseLogitsGo(
	evaluator *ckks.Evaluator,
	sparse_logits []*rlwe.Ciphertext,
	coefs []*rlwe.Plaintext,
	divisor *rlwe.Plaintext) *rlwe.Ciphertext {
	average := SparseLogitsAverage(evaluator, sparse_logits, divisor)
	dense_logits := SparseToDenseLogitsGo(evaluator, sparse_logits, coefs)
	if err := evaluator.Sub(dense_logits, average, dense_logits); err != nil {
		panic(err)
	}
	return dense_logits
}

// CompactDenseLogits yields a compact dense logits operation by subtracting the average.
//
// Args:
//
//	evaluator: the ckks.Evaluator
//	logits: the input in dense representation. Note that the input will be corrupted.
//	divisor: the divisor for the number of classes
//
// Returns:
//
//	the compact logits in dense representation
func CompactDenseLogits(evaluator *ckks.Evaluator, ciphertexts []*rlwe.Ciphertext, divisor *rlwe.Plaintext) *rlwe.Ciphertext {
	// Compute the average of the logits
	logits := ciphertexts[0] // ! here we assume the number of classes is less than the number of slots
	average := logits.CopyNew()
	if err := evaluator.InnerSum(average, 1, average.Slots(), average); err != nil {
		panic(err)
	}
	// Divide by the number of classes
	if err := evaluator.Mul(average, divisor, average); err != nil {
		panic(err)
	}
	if err := evaluator.Rescale(average, average); err != nil {
		panic(err)
	}
	// subtract the average from the logits
	if err := evaluator.Sub(logits, average, logits); err != nil {
		panic(err)
	}
	return logits
}

// ApproxReLUMLP performs a multi-layer perceptron operation with approximate ReLU activation.
//
// Args:
//
//	evaluator: the ckks.Evaluator
//	params: the list of linear parameters for each layer
//	ciphertexts: the input in dense representation
//	relu_coefs: the coefficients for the approximate ReLU activation
//	todense_coefs: the coefficients for the dense logits operation
//	divisor: the divisor for the number of classes
//
// Returns:
//
//	the output in dense representation
func ApproxReLUMLP(
	evaluator *ckks.Evaluator,
	params [][]*LinearParams,
	ciphertexts []*rlwe.Ciphertext,
	relu_coefs *ApproxReLUCoefs,
	todense_coefs []*rlwe.Plaintext,
	divisor *rlwe.Plaintext) *rlwe.Ciphertext {
	var probs *rlwe.Ciphertext
	n_layers := len(params)
	for i := range params {
		if i == 0 {
			ciphertexts = DenseToSparseMultiLinear(evaluator, ciphertexts, params[i])
		} else {
			ciphertexts = SparseToDenseMultiLinear(evaluator, ciphertexts, params[i])
		}
		if i < n_layers-1 {
			ciphertexts = ApproxReLU(evaluator, ciphertexts, relu_coefs)
		}
	}
	if n_layers%2 == 1 {
		probs = SparseToCompactDenseLogits(evaluator, ciphertexts, todense_coefs, divisor)
	} else {
		probs = CompactDenseLogits(evaluator, ciphertexts, divisor)
	}
	return probs
}

// ApproxReLUMLPGo is a concurrent version of ApproxReLUMLP.
func ApproxReLUMLPGo(
	evaluator *ckks.Evaluator,
	params [][]*LinearParams,
	ciphertexts []*rlwe.Ciphertext,
	relu_coefs *ApproxReLUCoefs,
	todense_coefs []*rlwe.Plaintext,
	divisor *rlwe.Plaintext) *rlwe.Ciphertext {
	var probs *rlwe.Ciphertext
	// Print network communication
	n_layers := len(params)
	for i := range params {
		if i == 0 {
			ciphertexts = DenseToSparseMultiLinearGo(evaluator, ciphertexts, params[i])
		} else {
			ciphertexts = SparseToDenseMultiLinearGo(evaluator, ciphertexts, params[i])
		}
		if i < n_layers-1 {
			ciphertexts = ApproxReLUGo(evaluator, ciphertexts, relu_coefs)
		}
	}
	if n_layers%2 == 1 {
		probs = SparseToCompactDenseLogitsGo(evaluator, ciphertexts, todense_coefs, divisor)
	} else {
		probs = CompactDenseLogits(evaluator, ciphertexts, divisor)
	}
	return probs
}

// ========================================
// Model Inference and Statistics Functions
// ========================================
func (ops *ServerOps) RunLatentModel(
	model_params *ModelParams,
	ciphertexts []*rlwe.Ciphertext,
) *rlwe.Ciphertext {
	evaluator := ops.Evaluator
	if evaluator == nil {
		panic("Evaluator is nil")
	}
	if len(ciphertexts) == 0 {
		panic("No ciphertexts provided")
	}
	if model_params == nil {
		panic("model_params are nil")
	}
	// Run the MLP
	probs := ApproxReLUMLPGo(
		evaluator,
		model_params.LinearWeights,
		ciphertexts,
		model_params.StaticCoefs.ApproxReLUCoefs,
		model_params.StaticCoefs.SparseToDenseLogitsCoefs,
		model_params.StaticCoefs.ClassNumberDivisor,
	)
	return probs
}
