package main

import (
	"encoding/base64"
	"encoding/json"
	"fmt"
	"log"
	"net/http"
	"os"
	"strconv"
	"sync"
	"time"

	"gecko/geckocrypto"

	"github.com/tuneinsight/lattigo/v6/core/rlwe"
	"github.com/tuneinsight/lattigo/v6/schemes/ckks"
	"gopkg.in/yaml.v3"
)

// =========================================================================
// Structures
// =========================================================================

type ModelServer struct {
	ckksParams        ckks.Parameters
	loadedModelParams *geckocrypto.ModelParams
}

type KeyItem struct {
	timestamp time.Time
	serverOps *geckocrypto.ServerOps // server operations
}

type InputItem struct {
	timestamp time.Time
	inputCts  []*rlwe.Ciphertext // input ciphertexts
}

// Key push process
type KeyRequest struct {
	Pub string   `json:"pub"` // base64 of publicKey
	Rel string   `json:"rel"` // base64 of relinKey
	Gks []string `json:"gks"` // base64 list of galois keys
}

type KeyResponse struct {
	KeyId string `json:"keyid"` // key identity
}

// Key push process
type InputRequest struct {
	Inputs []string `json:"inputs"` // base64 list of input ciphertexts
}

type InputResponse struct {
	InpId string `json:"inpid"` // input identity
}

// Evaluation process
type EvalRequest struct {
	KeyId string `json:"keyid"` // key identity
	InpId string `json:"inpid"` // input identity
}

type EvalResponse struct {
	Output  string  `json:"output"`  // base64 of output ciphertext
	Runtime float64 `json:"runtime"` // evaluation time in seconds
}

type ModelCfg struct {
	Path    string `yaml:"path"`
	Classes uint64 `yaml:"classes"`
}

type Config struct {
	Caltech      ModelCfg `yaml:"CALTECH_MODEL"`
	Pets         ModelCfg `yaml:"PETS_MODEL"`
	Pn           ModelCfg `yaml:"PN_MODEL"`
	CircuitDepth int      `yaml:"CIRCUIT_DEPTH"`
	HTTPPort     int      `yaml:"HTTP_PORT"`
}

// =========================================================================
// Static Vars
// =========================================================================
// global map + mutex
var (
	keyItems   = make(map[string]*KeyItem)
	inputItems = make(map[string]*InputItem)
	keyMut     sync.Mutex
	inpMut     sync.Mutex
)

func init() {
	// start the cleanup goroutine as soon as the program starts
	go cleanupExpiredKeyRequests()
	go cleanupExpiredInputRequests()
}

// cleanupExpiredKeyRequests runs forever, once per minute
// and removes any UserRequest older than 10 minute.
const KEY_EXPIRE_MIN = 10

func cleanupExpiredKeyRequests() {
	ticker := time.NewTicker(time.Minute)
	defer ticker.Stop()

	for now := range ticker.C {
		cutoff := now.Add(-KEY_EXPIRE_MIN * time.Minute)

		keyMut.Lock()
		for keyReqID, req := range keyItems {
			if req.timestamp.Before(cutoff) {
				delete(keyItems, keyReqID)
				log.Printf("removed expired request for key request %q", keyReqID)
			}
		}
		keyMut.Unlock()
		log.Printf("There are %d key items in the map", len(keyItems))
	}
}

// cleanupExpiredInputRequests runs forever, once per minute
// and removes any UserRequest older than 10 minute.
const INPUT_EXPIRE_MIN = 1

func cleanupExpiredInputRequests() {
	ticker := time.NewTicker(time.Minute)
	defer ticker.Stop()

	for now := range ticker.C {
		cutoff := now.Add(-INPUT_EXPIRE_MIN * time.Minute)

		inpMut.Lock()
		for inputReqID, req := range inputItems {
			if req.timestamp.Before(cutoff) {
				delete(inputItems, inputReqID)
				log.Printf("removed expired request for input request %q", inputReqID)
			}
		}
		inpMut.Unlock()
		log.Printf("There are %d input items in the map", len(inputItems))
	}
}

// =========================================================================
// Server Funcs
// =========================================================================

func CreateModelServer(params ckks.Parameters, model_path string, n_classes uint64) *ModelServer {
	msvr := new(ModelServer)
	msvr.ckksParams = params
	encoder := ckks.NewEncoder(msvr.ckksParams)
	server_ops := geckocrypto.ServerOps{Encoder: encoder}
	msvr.loadedModelParams = server_ops.LoadModel(model_path, n_classes)
	return msvr
}

func (msvr ModelServer) RunModelByKeys(pubKey []byte, relKey []byte, galoisKeys [][]byte, inputs [][]byte) ([]byte, float64) {
	server_keys := geckocrypto.GetServerKeysFromKeyBinary(&msvr.ckksParams, pubKey, relKey, galoisKeys)
	server_ops := server_keys.GenServerOps(&msvr.ckksParams)
	input_cts := geckocrypto.CiphertextsFromBinaries(inputs)

	startTime := time.Now()
	out_ct := server_ops.RunLatentModel(msvr.loadedModelParams, input_cts)
	out_bytes := geckocrypto.CiphertextsToBinaries([]*rlwe.Ciphertext{out_ct})[0]
	duration := time.Since(startTime).Milliseconds()

	return out_bytes, float64(duration)
}

func (msvr ModelServer) keyHandler(w http.ResponseWriter, r *http.Request) {
	var req KeyRequest
	if err := json.NewDecoder(r.Body).Decode(&req); err != nil {
		http.Error(w, "invalid JSON", http.StatusBadRequest)
		return
	}

	pubBytes, err := base64.StdEncoding.DecodeString(req.Pub)
	if err != nil {
		http.Error(w, "bad pub encoding", http.StatusBadRequest)
		return
	}

	relBytes, err := base64.StdEncoding.DecodeString(req.Rel)
	if err != nil {
		http.Error(w, "bad rel encoding", http.StatusBadRequest)
		return
	}

	// galois keys
	gkBytes := make([][]byte, len(req.Gks))
	for i, enc := range req.Gks {
		b, err := base64.StdEncoding.DecodeString(enc)
		if err != nil {
			http.Error(w, "bad gk encoding", http.StatusBadRequest)
			return
		}
		gkBytes[i] = b
	}

	serverKeys := geckocrypto.GetServerKeysFromKeyBinary(&msvr.ckksParams, pubBytes, relBytes, gkBytes)
	ops := serverKeys.GenServerOps(&msvr.ckksParams)
	userReq := new(KeyItem)
	userReq.timestamp = time.Now()
	userReq.serverOps = ops

	// store the request in the map
	requestID := fmt.Sprintf("%d", userReq.timestamp.UnixNano())
	keyMut.Lock()
	keyItems[requestID] = userReq
	keyMut.Unlock()

	// encode and respond
	resp := KeyResponse{
		KeyId: requestID,
	}
	w.Header().Set("Content-Type", "application/json")
	json.NewEncoder(w).Encode(resp)
}

func (msvr ModelServer) inputHandler(w http.ResponseWriter, r *http.Request) {
	var req InputRequest
	if err := json.NewDecoder(r.Body).Decode(&req); err != nil {
		http.Error(w, "invalid JSON", http.StatusBadRequest)
		return
	}

	// inputs
	inBytes := make([][]byte, len(req.Inputs))
	for i, enc := range req.Inputs {
		b, err := base64.StdEncoding.DecodeString(enc)
		if err != nil {
			http.Error(w, "bad input encoding", http.StatusBadRequest)
			return
		}
		inBytes[i] = b
	}

	inputs := geckocrypto.CiphertextsFromBinaries(inBytes)
	userReq := new(InputItem)
	userReq.timestamp = time.Now()
	userReq.inputCts = inputs

	// store the request in the map
	requestID := fmt.Sprintf("%d", userReq.timestamp.UnixNano())
	inpMut.Lock()
	inputItems[requestID] = userReq
	inpMut.Unlock()

	// encode and respond
	resp := InputResponse{
		InpId: requestID,
	}
	w.Header().Set("Content-Type", "application/json")
	json.NewEncoder(w).Encode(resp)
}

func (msvr ModelServer) evaluateHandler(w http.ResponseWriter, r *http.Request) {
	var req EvalRequest
	if err := json.NewDecoder(r.Body).Decode(&req); err != nil {
		http.Error(w, "invalid JSON", http.StatusBadRequest)
		return
	}

	// retrieve the user request by ID
	keyMut.Lock()
	keyReq, exists := keyItems[req.KeyId]
	keyMut.Unlock()
	if !exists {
		http.Error(w, "Key ID not found", http.StatusNotFound)
		return
	}
	inpMut.Lock()
	inpReq, exists := inputItems[req.InpId]
	inpMut.Unlock()
	if !exists {
		http.Error(w, "Input ID not found", http.StatusNotFound)
		return
	}

	// run the model
	startTime := time.Now()
	out_ct := keyReq.serverOps.RunLatentModel(msvr.loadedModelParams, inpReq.inputCts)
	runtime := time.Since(startTime).Milliseconds()
	outBytes := geckocrypto.CiphertextsToBinaries([]*rlwe.Ciphertext{out_ct})[0]

	// encode and respond
	resp := EvalResponse{
		Output:  base64.StdEncoding.EncodeToString(outBytes),
		Runtime: float64(runtime),
	}
	w.Header().Set("Content-Type", "application/json")
	json.NewEncoder(w).Encode(resp)
}

func RegisterApiServer(name string, modelPath string, n_classes uint64, nDepth int) {
	params := geckocrypto.GenParams(nDepth)
	geckocrypto.PrintParams(params)
	msvr := CreateModelServer(*params, modelPath, n_classes)

	http.HandleFunc("/"+name+"/keys", msvr.keyHandler)
	http.HandleFunc("/"+name+"/input", msvr.inputHandler)
	http.HandleFunc("/"+name+"/eval", msvr.evaluateHandler)
}

// =========================================================================
// Main function
// =========================================================================

func main() {
	// 1) read & parse config.yaml
	data, err := os.ReadFile("serve/server_config.yaml")
	if err != nil {
		log.Fatalf("failed to read config.yaml: %v", err)
	}
	var cfg Config
	if err := yaml.Unmarshal(data, &cfg); err != nil {
		log.Fatalf("failed to parse config.yaml: %v", err)
	}

	// cfg.Caltech,
	RegisterApiServer("caltech", cfg.Caltech.Path, cfg.Caltech.Classes, cfg.CircuitDepth)
	fmt.Printf("started server for caltech of path: /%s\n", "caltech")

	// cfg.Pets,
	RegisterApiServer("pets", cfg.Pets.Path, cfg.Pets.Classes, cfg.CircuitDepth)
	fmt.Printf("started server for pets of path: /%s\n", "pets")

	// cfg.Pn,
	RegisterApiServer("pn", cfg.Pn.Path, cfg.Pn.Classes, cfg.CircuitDepth)
	fmt.Printf("started server for pn of path: /%s\n", "pn")

	http_port_str := strconv.Itoa(cfg.HTTPPort)
	log.Printf("▶️ FHE service listening on :%s\n", http_port_str)
	log.Fatal(http.ListenAndServe("0.0.0.0:"+http_port_str, nil))
	// 4) block forever
	select {}
}
