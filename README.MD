# Gecko: Fast Private Inference via Secure Public Encoder Offloading

This repository contains the implementation of **Gecko**, a private-inference framework that moves a frozen, task-agnostic public encoder outside the cryptographic boundary and evaluates only a compact proprietary predictor under Fully Homomorphic Encryption (FHE).


## Repository layout

```text
.
├── gecko/                    # Public encoder, feature projection, HFG, and training code
├── geckocrypto/              # Go/Lattigo FHE implementation
├── attack/                   # Model-extraction experiments
├── baseline/                 # Transfer-learning and comparison baselines
├── libs/                     # CUDA Hadamard-transform extensions
├── scripts/                  # Experiment and analysis scripts
├── serve/                    # Two-party WebUI demo
├── gecko_train.py            # Train the HFG and proprietary predictor
├── gecko_client_infer.py     # Build client representations and reference outputs
├── gecko_server_tonpy.py     # Fuse HFG and export predictor weights for FHE
└── latent_infer.go            # Standalone encrypted-inference example
```

## Requirements

- A CUDA-capable GPU is required for predictor training, mutual-information estimation, and model-extraction experiments.
- The prepared FHE example can run on a CPU.
- Python dependencies are recorded in `environment.yml`.
- The FHE implementation uses Go 1.23.4 and Lattigo v6, as recorded in `go.mod`.
- Fastfood projection imports both Hadamard-transform extensions. Build them from `libs/fwh_cuda/` and `libs/hadacore/` by following the README in each directory before running the Python pipeline.

Hardware and software differences can change the latency and communication results reported by the example.

## Train a Gecko predictor

The default configuration uses a frozen `resnetv2_50` backbone, hierarchical features, a 2,000-dimensional Fastfood projection per selected layer, HFG, and a compact MLP with a degree-2 ReLU approximation.

Run the following command from the repository root (CIFAR-10 is used as an example):

```bash
python gecko_train.py --task cifar10
```

A run directory containing the public encoder, private predictor, output mapping, configuration, and logs is created under `results/cifar10/`:

```text
results/cifar10/<run-name>/
├── args.json
├── gecko_types.json
├── hps.json
├── latent_model/
│   ├── latent_model.json
│   └── latent_model.pth
├── states.json
├── x_prior/
│   ├── input_prior_params.json
│   └── input_prior_params.pkl
└── y_prior/
    └── output_prior_params.json
```

The public backbone must remain frozen and task-agnostic to match the revised Gecko design. You may select another supported pretrained backbone, for example:

```bash
python gecko_train.py --task cifar10 --backbone mobilenetv3_small_050
```

Backbone names follow [timm's model notation](https://huggingface.co/docs/timm/reference/models). See `gecko/module/feats/select.py` for the model families instrumented for hierarchical feature extraction, `gecko/hparams.py` for defaults, and `python gecko_train.py --help` for command-line options.

Supported task identifiers are:

```text
cifar10, cifar100, stl10, mnist, oxfordiiitpet, caltech101, imagenet,
eurosat, bloodmnist, organsmnist, pathmnist, pneumoniamnist,
dermamnist, breastmnist, fsdd
```

The `fsdd` loader consumes precomputed mel-spectrogram images. Dataset download and preprocessing requirements are implemented in `gecko/data/load.py`.

## Run the private-inference example

The repository includes prepared CIFAR-10 client representations and single-layer predictor weights, so the FHE stage can be run without first training a model.

### 1. Generate the public representation

For a trained run, use the saved `x_prior/` artifact to execute the frozen public encoder and its hierarchical projections:

```bash
python gecko_client_infer.py \
  --task cifar10 \
  --x-prior results/cifar10/<run-name>/x_prior/
```

Add the saved predictor to generate centered-logit reference outputs for checking the FHE result:

```bash
python gecko_client_infer.py \
  --task cifar10 \
  --x-prior results/cifar10/<run-name>/x_prior/ \
  --latent-model results/cifar10/<run-name>/latent_model/
```

Use `--cpu` to perform public encoding without CUDA. The script saves `x.npy` and, when `--latent-model` is supplied, `y.npy` under `results/client-infer/<run-name>/`.

In the deployment described by the paper, public encoding is performed locally by the client. If it is moved to another machine, that path must independently protect the raw user input.

### 2. Export the proprietary predictor

Export the trained predictor to NumPy arrays for the Go FHE implementation:

```bash
python gecko_server_tonpy.py \
  --latent-model results/cifar10/<run-name>/latent_model/
```

This step fuses HFG into the first fully connected layer and saves the resulting weights under `results/server-model/<run-name>/`:

```text
results/server-model/<run-name>/
├── args.json
├── fcs.0.bias.npy
└── fcs.0.weight.npy
```

### 3. Evaluate the predictor under FHE

To run the included prepared example:

```bash
go run latent_infer.go \
  --n-classes 10 \
  --model-path results/server-model/relu_approx_mlp_104000_10-2025-00-00_00-00-00/ \
  --data-path results/client-infer/cifar10-resnetv2_50_fastfood_project-16-2025-00-00_00-00-00/x.npy \
  --ytrue-path results/client-infer/cifar10-resnetv2_50_fastfood_project-16-2025-00-00_00-00-00/y.npy
```

For a newly trained model, replace `--model-path` and `--data-path` with the directories produced in the previous steps. `--ytrue-path` is optional and prints the plaintext reference next to the decrypted FHE result. Use `--depth` when the predictor requires a multiplicative depth other than the default value of 5; accepted values are 5, 9, 17, and 33.

The decrypted values are centered logits. Apply softmax on the client to obtain the final class probabilities.

## WebUI demo

The `serve/` directory contains a two-party demonstration for:

- Pneumonia detection with chest X-rays
- Oxford-IIIT Pet recognition
- Caltech-101 object recognition

A recorded walkthrough is included as `gecko-webui-demo.mp4`. See `serve/README.MD` for the model-resource layout and launch commands.

