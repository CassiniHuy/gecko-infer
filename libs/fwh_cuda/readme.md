# Fast Walsh Hadamard Transform

This is the source code for the CPU/CUDA implementation of the Fast Walsh-Hadamard Transform (FWHT). The library has been adapted from the [COMPACTER repository](https://github.com/rabeehk/compacter/tree/e123daaaee59488e305297b9685c084edc07b5c0/seq2seq/projections/fwh_cuda). The original CUDA version was transformed into a batched version using ChatGPT-o3-mini-high.

# Installation

- change directory to the code
```shell
cd libs/fwh_cuda
```

- Compilation works on:
    - gcc and g++ 9.5.0
    - nvcc and cuda toolkit of version 12.4
        - make sure headers ready: `echo $CPLUS_INCLUDE_PATH` -> `/usr/local/cuda-12.4/targets/x86_64-linux/include/` or `/home/username/miniconda3/envs/envname/include` if in a conda env
        - make sure bin ready: `echo $LD_LIBRARY_PATH` -> `/usr/local/cuda-12.4/lib64` or `/home/username/miniconda3/envs/envname/lib` if in a conda env
    - Pytorch 2.5.1

- installation
```shell
pip install .
rm -r build/
rm -r fast_walsh_hadamard_transform.egg-info/
```
