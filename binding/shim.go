// shim.go
package main

/*
#include <stdlib.h>
#include <stdint.h>
*/
import "C"
import (
	"unsafe"

	"gecko/geckocrypto"
)

// helper to free C-allocated buffers

//export CFreeBytesPtr
func CFreeBytesPtr(ptr *C.uchar) {
	C.free(unsafe.Pointer(ptr))
}

//export CFreeDoublePtr
func CFreeDoublePtr(ptr *C.double) {
	C.free(unsafe.Pointer(ptr))
}

//export CFreeBytesPtrPtr
func CFreeBytesPtrPtr(ptr **C.uchar, count C.int) {
	ptrs := (*[1 << 20]*C.uchar)(unsafe.Pointer(ptr))[:count:count]
	for i := 0; i < int(count); i++ {
		C.free(unsafe.Pointer(ptrs[i]))
	}
	C.free(unsafe.Pointer(ptr))
}

// ------------------------------------------------------------
//                      PARAMETER FUNCTIONS
// ------------------------------------------------------------

//export GenParamsBinary_C
func GenParamsBinary_C(depth C.int, outLen *C.int) *C.uchar {
	data := geckocrypto.GenParamsBinary(int(depth))
	*(*C.int)(unsafe.Pointer(outLen)) = C.int(len(data))
	return (*C.uchar)(C.CBytes(data))
}

//export PrintParamsBinary_C
func PrintParamsBinary_C(paramPtr *C.uchar, paramLen C.int) {
	paramsBytes := C.GoBytes(unsafe.Pointer(paramPtr), C.int(paramLen))
	params := geckocrypto.GetParamsFromBinary(paramsBytes)
	if params == nil {
		panic("Parameters are nil")
	}
	geckocrypto.PrintParams(params)
}

// ------------------------------------------------------------
//                      CLIENT FUNCTIONS
// ------------------------------------------------------------

//export GenClientKeyBinarys_C
func GenClientKeyBinarys_C(
	paramPtr *C.uchar, paramLen C.int,
	outSkPtr **C.uchar, outSkLen *C.int,
	outPubPtr **C.uchar, outPubLen *C.int,
	outRelinPtr **C.uchar, outRelinLen *C.int,
	outGkPtrs ***C.uchar, outGkLens **C.int, outGkCount *C.int,
) {
	paramsBytes := C.GoBytes(unsafe.Pointer(paramPtr), C.int(paramLen))

	skBin, pubBin, relinBin, gkBinSlice := geckocrypto.GenClientKeyBinarys(paramsBytes)

	// secret key
	*outSkLen = C.int(len(skBin))
	*outSkPtr = (*C.uchar)(C.CBytes(skBin))

	// public key
	*outPubLen = C.int(len(pubBin))
	*outPubPtr = (*C.uchar)(C.CBytes(pubBin))

	// relinearization key
	*outRelinLen = C.int(len(relinBin))
	*outRelinPtr = (*C.uchar)(C.CBytes(relinBin))

	// galois keys array
	count := len(gkBinSlice)
	*outGkCount = C.int(count)

	// pointers array
	ptrs := C.malloc(C.size_t(count) * C.size_t(unsafe.Sizeof(uintptr(0))))
	cptrs := (*[1 << 20]*C.uchar)(ptrs)[:count:count]

	// lengths array — notice this is **C.int now
	lensArr := C.malloc(C.size_t(count) * C.size_t(unsafe.Sizeof(C.int(0))))
	clens := (*[1 << 20]C.int)(lensArr)[:count:count]

	for i, bin := range gkBinSlice {
		cptrs[i] = (*C.uchar)(C.CBytes(bin))
		clens[i] = C.int(len(bin))
	}

	*outGkPtrs = (**C.uchar)(ptrs)
	*outGkLens = (*C.int)(lensArr)
}

//export GenEncryptedBinarys_C
func GenEncryptedBinarys_C(paramPtr *C.uchar, paramLen C.int,
	pubPtr *C.uchar, pubLen C.int,
	valsPtr *C.double, valsLen C.int,
	outArr ***C.uchar, outLens *C.int, outCount *C.int) {
	// Reconstruct inputs
	paramsBytes := C.GoBytes(unsafe.Pointer(paramPtr), C.int(paramLen))
	pubBytes := C.GoBytes(unsafe.Pointer(pubPtr), C.int(pubLen))
	// Read values
	slice := (*[1 << 30]C.double)(unsafe.Pointer(valsPtr))[:valsLen:valsLen]
	values := make([]float64, int(valsLen))
	for i, v := range slice {
		values[i] = float64(v)
	}

	cipherBinaries := geckocrypto.GenEncryptedBinarys(paramsBytes, pubBytes, values)
	count := len(cipherBinaries)
	*outLens = C.int(len(cipherBinaries[0]))
	*outCount = C.int(count)

	// Allocate C arrays
	cArr := C.malloc(C.size_t(count) * C.size_t(unsafe.Sizeof(uintptr(0))))

	ptrs := (*[1 << 20]*C.uchar)(cArr)[:count:count]

	for i, bin := range cipherBinaries {
		ptrs[i] = (*C.uchar)(C.CBytes(bin))
	}

	*outArr = (**C.uchar)(cArr)
}

//export DecryptValues_C
func DecryptValues_C(paramPtr *C.uchar, paramLen C.int,
	skPtr *C.uchar, skLen C.int,
	ctArr **C.uchar, ctLen C.int, ctCount C.int,
	outVals **C.double, outCount *C.int) {
	paramsBytes := C.GoBytes(unsafe.Pointer(paramPtr), C.int(paramLen))
	skBytes := C.GoBytes(unsafe.Pointer(skPtr), C.int(skLen))

	// Reconstruct ciphertext binaries
	ptrs := (*[1 << 20]*C.uchar)(unsafe.Pointer(ctArr))
	cts := make([][]byte, int(ctCount))
	for i := 0; i < int(ctCount); i++ {
		CTSlice := C.GoBytes(unsafe.Pointer(ptrs[i]), C.int(ctLen))
		cts[i] = CTSlice
	}

	values := geckocrypto.DecryptValues(paramsBytes, skBytes, cts)

	// pack into C array
	n := C.int(len(values))
	*outCount = n
	cOut := C.malloc(C.size_t(n) * C.size_t(unsafe.Sizeof(C.double(0))))
	dptrs := (*[1 << 30]C.double)(cOut)
	for i, v := range values {
		dptrs[i] = C.double(v)
	}
	*outVals = (*C.double)(cOut)
}

// ------------------------------------------------------------
//                      SERVER FUNCTIONS
// ------------------------------------------------------------

//export GenModelParamBytes_C
func GenModelParamBytes_C(paramPtr *C.uchar, paramLen C.int,
	modelPath *C.char, nClass C.int,
	outLen *C.int) *C.uchar {
	paramsBytes := C.GoBytes(unsafe.Pointer(paramPtr), C.int(paramLen))
	mp := C.GoString(modelPath)
	modelBytes := geckocrypto.GenModelParamBytes(paramsBytes, mp, uint64(nClass))
	*outLen = C.int(len(modelBytes))
	return (*C.uchar)(C.CBytes(modelBytes))
}

//export GetLatentOutputs_C
func GetLatentOutputs_C(paramPtr *C.uchar, paramLen C.int,
	pubPtr *C.uchar, pubLen C.int,
	relPtr *C.uchar, relLen C.int,
	gkPtrs **C.uchar, gkLens *C.int, gkCount C.int,
	modelPtr *C.uchar, modelLen C.int,
	inArr **C.uchar, inLens C.int, inCount C.int,
	outLen *C.int, outRuntime *C.double) *C.uchar {
	// Convert inputs
	paramsBytes := C.GoBytes(unsafe.Pointer(paramPtr), C.int(paramLen))
	// 1) copy publicKeyBinary
	pubBytes := C.GoBytes(unsafe.Pointer(pubPtr), C.int(pubLen))
	// 2) copy relinKeyBinary
	relBytes := C.GoBytes(unsafe.Pointer(relPtr), C.int(relLen))
	// 3) reconstruct [][]byte for galoisKeysBinary
	n := int(gkCount)
	gkSlice := (*[1 << 20]*C.uchar)(unsafe.Pointer(gkPtrs))[:n:n]
	lenSlice := (*[1 << 20]C.int)(unsafe.Pointer(gkLens))[:n:n]
	gkBytes := make([][]byte, n)
	for i := 0; i < n; i++ {
		gkBytes[i] = C.GoBytes(unsafe.Pointer(gkSlice[i]), lenSlice[i])
	}
	// Convert model params
	modelBytes := C.GoBytes(unsafe.Pointer(modelPtr), C.int(modelLen))
	// Reconstruct input ciphertexts
	inPtrs := (*[1 << 20]*C.uchar)(unsafe.Pointer(inArr))[:inCount:inCount]
	inputBytes := make([][]byte, inCount)
	for i := 0; i < int(inCount); i++ {
		inputBytes[i] = C.GoBytes(unsafe.Pointer(inPtrs[i]), C.int(inLens))
	}

	outBytes, runtime := geckocrypto.GetLatentOutputs(paramsBytes, pubBytes, relBytes, gkBytes, modelBytes, inputBytes)
	*outLen = C.int(len(outBytes))
	*outRuntime = C.double(runtime)
	return (*C.uchar)(C.CBytes(outBytes))
}

func main() {}
