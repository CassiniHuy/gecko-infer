# Applied AI repo

This is an accelerated version of fast-walsh-hadamard transform.

The source code is from [HadaCore](https://pytorch.org/blog/hadacore/) in [Applied AI repo](https://github.com/pytorch-labs/applied-ai/tree/main/kernels/cuda/inference/hadamard_transform). 


# Installation

- change directory to the code
```shell
cd libs/hadacore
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
rm -r faster_hadamard_transform.egg-info/
```
