# * Install fast_walsh_hadamard_transform (cuda) in lib/fwh_cuda folder
# * Install faster_hadamard_transform (cuda) in lib/hadacore folder if needed
import torch
import numpy as np
import faster_hadamard_transform as hadacore_transform # comment this line if you don't have hadacore's version installed
import fast_walsh_hadamard_transform as fwh_transform
from typing import Callable


def fast_walsh_hadamard_torched(x: torch.Tensor, axis: int = 0, normalize: bool = True):
    # These codes are from Armen Aghajanyan from facebook, from paper
    # Intrinsic Dimensionality Explains the Effectiveness of Language Model Fine-Tuning
    # https://arxiv.org/abs/2012.13255
    # https://github.com/rabeehk/compacter/blob/e123daaaee59488e305297b9685c084edc07b5c0/seq2seq/projections/intrinsic.py
    orig_shape = x.size()
    assert axis >= 0 and axis < len(orig_shape), (
        "For a vector of shape %s, axis must be in [0, %d] but it is %d"
        % (orig_shape, len(orig_shape) - 1, axis)
    )
    h_dim = orig_shape[axis]
    h_dim_exp = int(round(np.log(h_dim) / np.log(2)))
    assert h_dim == 2 ** h_dim_exp, (
        "hadamard can only be computed over axis with size that is a power of two, but"
        " chosen axis %d has size %d" % (axis, h_dim)
    )

    working_shape_pre = [int(torch.prod(torch.tensor(orig_shape[:axis])))]
    working_shape_post = [
        int(torch.prod(torch.tensor(orig_shape[axis + 1:])))
    ]
    working_shape_mid = [2] * h_dim_exp
    working_shape = working_shape_pre + working_shape_mid + working_shape_post

    ret = x.view(working_shape)

    for ii in range(h_dim_exp):
        dim = ii + 1
        arrs = torch.chunk(ret, 2, dim=dim)
        assert len(arrs) == 2
        ret = torch.cat((arrs[0] + arrs[1], arrs[0] - arrs[1]), axis=dim)

    if normalize:
        ret = ret / np.sqrt(float(h_dim))

    ret = ret.view(orig_shape)

    return ret


def hadacore_forward_cuda(input: torch.Tensor) -> torch.Tensor:
    """Forward pass of the Hadamard transform using the HadaCore lib. 
    Note: Only support vector size up to 2**15=32768.

    Args:
        input (torch.Tensor): Input tensor.

    Returns:
        torch.Tensor: Transformed tensor (normalized).
    """        
    input_dtype = input.dtype
    result_f16: torch.Tensor = hadacore_transform.hadamard_transform(
        input.to(dtype=torch.float16), inplace=False) # HadaCore only support fp16 or bfp16
    return result_f16.to(dtype=input_dtype)


fwh_transform_cuda: Callable[[torch.Tensor, bool], torch.Tensor] = fwh_transform.fast_walsh_hadamard_transform
def hadacore_forward_fwh(input: torch.Tensor) -> torch.Tensor:
    """Forward pass of the Hadamard transform using the fast walsh-hadamard transform.

    Args:
        input (torch.Tensor): Input tensor.

    Returns:
        torch.Tensor: Transformed tensor (normalized).
    """
    # use normalize=True to maintain consistency with hadacore_forward_cuda
    return fwh_transform_cuda(input.float(), True)



class FastWalshHadamard(torch.autograd.Function):
    @staticmethod
    def forward(ctx, input: torch.Tensor) -> torch.Tensor:
        """Forward pass of the Hadamard transform.

        Args:
            input (torch.Tensor): Input tensor.

        Returns:
            Tensor: Transformed tensor (normalized).
        """        
        if input.is_cuda:
            return hadacore_forward_fwh(input)
        else:
            dim_idx = input.dim() - 1
            return fast_walsh_hadamard_torched(input.float(), axis=dim_idx, normalize=True)

    @staticmethod
    def backward(ctx, grad_output: torch.Tensor):
        if grad_output.is_cuda:
            return hadacore_forward_fwh(grad_output.clone().float()).to(grad_output)
        else:
            dim_idx = input.dim() - 1
            return fast_walsh_hadamard_torched(grad_output.clone().float(), axis=dim_idx, normalize=True).to(grad_output)

class FastWalshHadamardHadaCore(torch.autograd.Function):
    @staticmethod
    def forward(ctx, input: torch.Tensor) -> torch.Tensor:
        """Forward pass of the Hadamard transform using hadacore (up to 2**15 size).

        Args:
            input (torch.Tensor): Input tensor.

        Returns:
            Tensor: Transformed tensor (normalized).
        """        
        if input.is_cuda:
            return hadacore_forward_cuda(input)
        else:
            dim_idx = input.dim() - 1
            return fast_walsh_hadamard_torched(input.float(), axis=dim_idx, normalize=True)

    @staticmethod
    def backward(ctx, grad_output: torch.Tensor):
        if grad_output.is_cuda:
            return hadacore_forward_cuda(grad_output.clone().float()).to(grad_output)
        else:
            dim_idx = input.dim() - 1
            return fast_walsh_hadamard_torched(grad_output.clone().float(), axis=dim_idx, normalize=True).to(grad_output)

def fast_walsh_hadamard(x: torch.Tensor, use_hadacore: bool = False) -> torch.Tensor:
    """Fast Walsh-Hadamard transform.

    Args:
        x (torch.Tensor): Input tensor.
        use_hadacore (bool, optional): Whether use the hadacore for acceleration. Defaults to False.

    Returns:
        torch.Tensor: Transformed tensor.
    """    
    if use_hadacore:
        return FastWalshHadamardHadaCore.apply(x)
    else:
        return FastWalshHadamard.apply(x)

