package geckocrypto

import (
	"fmt"

	"github.com/tuneinsight/lattigo/v6/examples"
	"github.com/tuneinsight/lattigo/v6/schemes/ckks"
)

func PrintParams(params *ckks.Parameters) {
	fmt.Printf("LogN: %d\n", params.LogN())
	fmt.Printf("LogQP: %v\n", params.LogQP())
	fmt.Printf("LogQ: %v\n", params.LogQ())
	fmt.Printf("LogQi: %v\n", params.LogQi())
	fmt.Printf("LogP: %v\n", params.LogP())
	fmt.Printf("LogPi: %v\n", params.LogPi())
	fmt.Printf("LogScale: %d\n", params.LogDefaultScale())
	fmt.Printf("Levels: %d\n", params.MaxLevel())
	fmt.Printf("MaxSlots: %d\n", params.MaxSlots())
}

// LogN: 13
// LogQP: 218.00074408268742
// LogQ: 183.00074270678488
// LogQi: [33 30 30 30 30 30]
// LogP: 35.00000137590254
// LogPi: [35]
// LogScale: 30
// Levels: 5
// MaxSlots: 8192
func GenParamsDepth5() *ckks.Parameters {
	var err error
	var params ckks.Parameters
	if params, err = ckks.NewParametersFromLiteral(
		examples.CKKSRealParamsN13QP218,
	); err != nil {
		panic(err)
	}
	return &params
}

// LogN: 14
// LogQP: 438.00080304274746
// LogQ: 352.0008033867125
// LogQi: [46 34 34 34 34 34 34 34 34 34]
// LogP: 85.99999965603497
// LogPi: [43 43]
// LogScale: 34
// Levels: 9
// MaxSlots: 16384
func GenParamsDepth9() *ckks.Parameters {
	var err error
	var params ckks.Parameters
	if params, err = ckks.NewParametersFromLiteral(
		examples.CKKSRealParamsN14QP438,
	); err != nil {
		panic(err)
	}
	return &params
}

// LogN: 15
// LogQP: 880.9999717971957
// LogQ: 730.9999717940046
// LogQi: [51 40 40 40 40 40 40 40 40 40 40 40 40 40 40 40 40 40]
// LogP: 150.00000000319108
// LogPi: [50 50 50]
// LogScale: 40
// Levels: 17
// MaxSlots: 32768
func GenParamsDepth17() *ckks.Parameters {
	var err error
	var params ckks.Parameters
	if params, err = ckks.NewParametersFromLiteral(
		examples.CKKSRealParamsN15QP881,
	); err != nil {
		panic(err)
	}
	return &params
}

// LogN: 16
// LogQP: 1761.0000111141885
// LogQ: 1541.000011114304
// LogQi: [56 45 45 45 45 45 45 45 45 45 45 45 45 45 45 45 45 45 45 45 45 45 45 45 45 45 45 45 45 45 45 45 45 45]
// LogP: 219.99999999988455
// LogPi: [55 55 55 55]
// LogScale: 45
// Levels: 33
// MaxSlots: 65536
func GenParamsDepth33() *ckks.Parameters {
	var err error
	var params ckks.Parameters
	if params, err = ckks.NewParametersFromLiteral(
		examples.CKKSRealParamsPN16QP1761,
	); err != nil {
		panic(err)
	}
	return &params
}

func GenParams(depth int) *ckks.Parameters {
	var params *ckks.Parameters
	switch depth {
	case 5:
		params = GenParamsDepth5()
	case 9:
		params = GenParamsDepth9()
	case 17:
		params = GenParamsDepth17()
	case 33:
		params = GenParamsDepth33()
	default:
		panic("Invalid depth. Please choose from 5, 9, 17, or 33.")
	}
	return params
}

func GetParamsFromBinary(paramsBinary []byte) *ckks.Parameters {
	params := new(ckks.Parameters)
	if err := params.UnmarshalBinary(paramsBinary); err != nil {
		panic("Error unmarshaling parameters: " + err.Error())
	}
	return params
}

// =================================================
// Exposed interfaces
// =================================================
func GenParamsBinary(depth int) (paramsBinary []byte) {
	params := GenParams(depth)
	if params == nil {
		panic("Parameters are nil")
	}
	paramsBinary, err := params.MarshalBinary()
	if err != nil {
		panic(err)
	}
	return paramsBinary
}

func PrintParamsBinary(paramsBinary []byte) {
	params := GetParamsFromBinary(paramsBinary)
	if params == nil {
		panic("Parameters are nil")
	}
	PrintParams(params)
}
