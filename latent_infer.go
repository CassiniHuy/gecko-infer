package main

import (
	"flag"
	"fmt"
	"os"
	"strconv"
	"time"

	"gecko/geckocrypto"

	"github.com/tuneinsight/lattigo/v6/core/rlwe"
)

func printResultsComparison(grouthTruth []float64, ypredicted []float64) {
	// Print ground truth slice
	fmt.Println("Ground truth:")
	for i, v := range grouthTruth {
		fmt.Printf("%.4f", v)
		if i < len(grouthTruth)-1 {
			fmt.Print(" ")
		}
	}
	fmt.Println()

	// Print predicted slice
	fmt.Println("Predicts:")
	for i, v := range ypredicted {
		fmt.Printf("%.4f", v)
		if i < len(ypredicted)-1 {
			fmt.Print(" ")
		}
	}
	fmt.Println()
}

func TestMLP(model_path string, data_path string, ytrue_path string, n_classes uint64, depth int) {
	// * [Setup] (0) Setup parameters
	fmt.Printf("[Setup] (0): Setting up parameters with depth %d\n", depth)
	params := geckocrypto.GenParams(depth)
	geckocrypto.PrintParams(params)

	// * [Setup] (Client-Side.1) Generate keys
	fmt.Printf("[Setup] (Client-Side.1): Generating keys")
	client_keys := geckocrypto.GenKeys(params)
	client_ops := client_keys.GenClientOps(params)

	// * [Setup] (Client-Side.2) Export keys for the remote server
	fmt.Printf("[Setup] (Client-Side.2): Exporting keys for the remote server\n")
	pubKeyBin, relKeyBin, gkKeysBin := client_keys.GenServerKeysBinarys()

	// * [Setup] (Server-Side.1) Receive the public keys
	fmt.Printf("[Setup] (Server-Side.1): Receiving the public keys\n")
	server_keys := geckocrypto.GetServerKeysFromKeyBinary(
		params, pubKeyBin, relKeyBin, gkKeysBin)
	server_ops := server_keys.GenServerOps(params)

	// * [Setup] (Server-Side.2) Load the model
	fmt.Printf("[Setup] (Server-Side.2): Loading the model from %s of %d classes\n", model_path, n_classes)
	model_params := server_ops.LoadModel(model_path, n_classes)

	total_time_list := make([]time.Duration, 0)
	mlp_time_list := make([]time.Duration, 0)
	total_commu_list := make([]int, 0)

	data_batches := geckocrypto.Read2dFromNpy(data_path) // Test data
	ytrue_batches := make([][]float64, 0)                // True labels
	if len(ytrue_path) != 0 {
		ytrue_batches = geckocrypto.Read2dFromNpy(ytrue_path)
	}

	fmt.Printf("Get data batches of size %d\n", len(data_batches))
	for i := range data_batches {
		fmt.Printf("===============================================\n")
		total_time_start := time.Now()

		// * [Online] (1. Client-Side) Encrypt the input data
		fmt.Printf("[Online] (1. Client-Side): Encrypting the input data %d th input\n", i)
		ciphertexts := client_ops.Encrypt(params, data_batches[i])
		fmt.Printf("%d th input: got ciphertext polynomial num = %d\n", i, len(ciphertexts))
		ctsBinaries := geckocrypto.CiphertextsToBinaries(ciphertexts)

		// * [Online] (2. Server-Side) Receive inputs & run the MLP model
		fmt.Printf("[Online] (2. Server-Side): Receiving inputs and running the MLP model\n")
		cts_input := geckocrypto.CiphertextsFromBinaries(ctsBinaries)
		mlp_time_start := time.Now()
		ypred_ct := server_ops.RunLatentModel(model_params, cts_input)
		mlp_time := time.Since(mlp_time_start)
		ypredCt_binaries := geckocrypto.CiphertextsToBinaries([]*rlwe.Ciphertext{ypred_ct})
		fmt.Printf("MLP Evaluation Time = %v\n", mlp_time)

		// * [Online] (3. Client-Side) Receive the output ciphertexts and decrypt
		fmt.Printf("[Online] (3. Client-Side): Receiving the output ciphertexts and decrypting\n")
		ct_output := geckocrypto.CiphertextsFromBinaries(ypredCt_binaries)
		ypred_values := client_ops.Decrypt(params, ct_output)

		total_time := time.Since(total_time_start)
		commu := len(ctsBinaries)*len(ctsBinaries[0]) + len(ypredCt_binaries)*len(ypredCt_binaries[0])
		fmt.Printf("Total (Crypto+Marshal) time = %v\n", total_time)
		fmt.Printf("Communication = %d Bytes\n", commu)
		total_time_list = append(total_time_list, total_time)
		total_commu_list = append(total_commu_list, commu)
		mlp_time_list = append(mlp_time_list, mlp_time)

		// compare
		if len(ytrue_batches) != 0 {
			printResultsComparison(ytrue_batches[i], ypred_values[:n_classes])
		}
		fmt.Printf("===============================================\n\n")
	}
	// Print mean and std of time and commu
	fmt.Printf("\n\n\n")
	mean_time := time.Duration(0)
	mean_commu := 0
	mean_mlp_time := time.Duration(0)
	for _, v := range total_time_list {
		mean_time += v
	}
	for _, v := range total_commu_list {
		mean_commu += v
	}
	for _, v := range mlp_time_list {
		mean_mlp_time += v
	}
	mean_time /= time.Duration(len(total_time_list))
	mean_commu /= len(total_commu_list)
	mean_mlp_time /= time.Duration(len(mlp_time_list))
	fmt.Printf("Mean MLP Evaluation Time (%d Runs) = %v\n", len(data_batches), mean_mlp_time)
	fmt.Printf("Mean Total Time (%d Runs) = %v\n", len(data_batches), mean_time)
	fmt.Printf("Mean Communication (%d Runs) = %d Bytes\n", len(data_batches), mean_commu)
}

func main() {
	// Define flags with names like --model-path, --data-path, etc.
	modelPath := flag.String("model-path", "", "Path to the model file (required)")
	dataPath := flag.String("data-path", "", "Path to the data file (required)")
	ytruePath := flag.String("ytrue-path", "", "Path to the ytrue file (optional)")
	nClassesStr := flag.String("n-classes", "", "Number of classes (required)")
	nDepth := flag.Int("depth", 5, "Depth of the model (5, 9, 17, or 33, default is 5)")

	// Parse the flags
	flag.Parse()

	// Check that the required flags are provided.
	if *modelPath == "" || *dataPath == "" || *nClassesStr == "" {
		fmt.Println("Usage: <program> --model-path <path> --data-path <path> [--ytrue-path <path>] --n-classes <number>")
		flag.PrintDefaults()
		os.Exit(1)
	}

	// Convert n-classes flag from string to uint64.
	nClasses, err := strconv.ParseUint(*nClassesStr, 10, 64)
	if err != nil {
		fmt.Printf("Invalid value for --n-classes: %v\n", err)
		os.Exit(1)
	}

	// Call your function with the provided arguments.
	TestMLP(*modelPath, *dataPath, *ytruePath, nClasses, *nDepth)
}
