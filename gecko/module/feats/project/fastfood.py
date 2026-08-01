import torch
import numpy as np
from torch.nn import functional as F
from .hadamard import fast_walsh_hadamard
from .projector import FeatureProjector, randgen

def gen_params(size: int, reduced_to: int | None = -1, random_seed: torch.Generator | int | None = None
               ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Generate parameters for random projection.

    Args:
        size (int): Size of the input tensor.
        reduced_to (int | None, optional): Reduced size. It does not matter if the desired size is smaller. Defaults to -1.
        random_seed (torch.Generator | int | None): Random seed. Defaults to None.

    Returns:
        tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]: Parameters.
    """    
    rand_gen = randgen(random_seed)
    reduced_to = -1 if reduced_to is None else reduced_to
    raw_size = size if size > reduced_to else reduced_to
    mat_logn = int(np.ceil(np.log(raw_size) / np.log(2)))
    mat_n = 2 ** mat_logn
    # Generate binary diagonal matrix
    bin_diag: torch.Tensor = torch.FloatTensor(
                mat_n).uniform_(0, 2, generator=rand_gen).type(torch.LongTensor)
    bin_diag = (bin_diag * 2 - 1)
    bin_diag.requires_grad_(False)
    # Generate random permutation vector
    perm_vec = torch.randperm(mat_n, generator=rand_gen)
    perm_vec.requires_grad_(False)
    # Generate random diagonal matrix
    rand_diag = torch.FloatTensor(mat_n,).normal_(generator=rand_gen)
    rand_diag.requires_grad_(False)
    divisor = torch.sqrt(torch.sum(torch.pow(rand_diag, 2)) / mat_n)
    return bin_diag, perm_vec, rand_diag, divisor

def transform(input_tensor: torch.Tensor, 
              reduced_to: int, 
              bin_diag: torch.Tensor, 
              perm_vec: torch.Tensor, 
              rand_diag: torch.Tensor, 
              divisor: torch.Tensor,
              use_hadacore: bool = False) -> torch.Tensor:
    """Random projection using Fastfood transform.

    Args:
        input_tensor (torch.Tensor): Input tensor.
        reduced_to (int): Reduced size.
        bin_diag (torch.Tensor): Binary diagonal matrix.
        perm_vec (torch.Tensor): Permutation vector.
        rand_diag (torch.Tensor): Random diagonal matrix.
        divisor (torch.Tensor): Divisor.
        use_hadacore (bool, optional): Whether use the hadacore for acceleration. Defaults to False.

    Raises:
        ValueError: Reduced size must be less than input size.

    Returns:
        torch.Tensor: Transformed tensor.
    """    
    input_size = input_tensor.shape[-1]
    ori_shape = input_tensor.shape
    input_reshaped = input_tensor.reshape([-1, input_size])
    assert bin_diag.shape == perm_vec.shape == rand_diag.shape, 'Shape mismatch.'
    mat_n = bin_diag.shape[0]
    if reduced_to > mat_n:
        raise ValueError('Reduced size must be less than matrix size.')
    input_tensor_padded = F.pad(input_reshaped, pad=(0, mat_n - input_size), value=0.0, mode="constant")
    # HGPiH(BX)
    bx_tensor = input_tensor_padded * bin_diag
    # HGPi(HBX)
    hbx_tensor = fast_walsh_hadamard(bx_tensor, use_hadacore)
    # HG(PiHBX)
    perm_index = perm_vec.unsqueeze(0).expand(*hbx_tensor.shape[:-1], perm_vec.shape[0])
    pihbx_tensor = torch.gather(hbx_tensor, dim=-1, index=perm_index)
    # H(GPiHBX)
    gpihbx_tensor = pihbx_tensor * rand_diag
    # (HGPiHBX)
    hgpihbx_tensor = fast_walsh_hadamard(gpihbx_tensor, use_hadacore)
    ret = hgpihbx_tensor / divisor
    ret = torch.narrow(ret, dim=-1, start=0, length=reduced_to)
    return ret.reshape(ori_shape[:-1] + (reduced_to,))

def project_mlp(feat: torch.Tensor, 
                reduced_to: int,
                params: tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, int], 
                use_hadacore: bool = False) -> torch.Tensor:
    """Random projection for MLP features of shape [B, D] along D dimension.

    Args:
        feat (torch.Tensor): Feature tensor of shape [B, D].
        reduced_to (int): Reduced size D'.
        params (tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]): Parameters.
        use_hadacore (bool, optional): Whether use the hadacore for acceleration. Defaults to False.

    Returns:
        torch.Tensor: Reduced tensor of shape [B, D'].
    """
    bin_diag, perm_vec, rand_diag, divisor = params
    return transform(feat, reduced_to, bin_diag, perm_vec, rand_diag, divisor, use_hadacore)

def project_conv(feat: torch.Tensor,
                 reduced_to: int,
                 params: tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, int], 
                 use_hadacore: bool = False) -> torch.Tensor:
    """Random projection for Conv features of shape [B, C, H, W] along [H, W] dimension.

    Args:
        feat (torch.Tensor): Feature tensor of shape [B, C, H, W].
        reduced_to (int): Reduced size D.
        params (tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]): Parameters.
        use_hadacore (bool, optional): Whether use the hadacore for acceleration. Defaults to False.

    Returns:
        torch.Tensor: Reduced tensor of shape [B, C, D].
    """
    bin_diag, perm_vec, rand_diag, divisor, mat_n = params
    feat_reshaped = feat.flatten(start_dim=2)
    feat_projed = transform(feat_reshaped, reduced_to, bin_diag, perm_vec, rand_diag, divisor, use_hadacore)
    return feat_projed

def project_attns(feats: torch.Tensor,
                  reduced_to: int,
                  params: tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, int], 
                  use_hadacore: bool = False) -> torch.Tensor:
    """Random projection for attention features of shape [B, L, D] along L dimension.

    Args:
        feats (torch.Tensor): Feature tensor of shape [B, L, D].
        reduced_to (int): Reduced size L'.
        params (tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]): Parameters.
        use_hadacore (bool, optional): Whether use the hadacore for acceleration. Defaults to False.

    Returns:
        torch.Tensor: Reduced tensor of shape [B, L', D].
    """
    bin_diag, perm_vec, rand_diag, divisor, mat_n = params
    feats_permuted = feats.permute(0, 2, 1)
    feats_permuted_projected = transform(feats_permuted, reduced_to, bin_diag, perm_vec, rand_diag, divisor, use_hadacore)
    feats_projected = feats_permuted_projected.permute(0, 2, 1)
    return feats_projected


class FastfoodProjector(FeatureProjector):
    """Fastfood projection projector."""
    def __init__(self, reduced_size: int, only_spatial_dim: bool, 
                 input_dim: int, random_seed: int | torch.Generator | None = None, 
                 use_hadacore: bool = False):
        """Initialize the FastfoodProjector.

        Args:
            reduced_size (int): Desired output size.
            only_spatial_dim (bool): Whether to reduce spatial dimensions only.
            input_dim (int): Input dimension
            random_seed (int | torch.Generator | None, optional): Random seed. Defaults to None.
            use_hadacore (bool, optional): Whether use the hadacore for acceleration. Defaults to False.
        """
        super().__init__(reduced_size, only_spatial_dim)
        self.input_dim = input_dim
        self.use_hadacore = use_hadacore
        params = gen_params(self.input_dim, self.reduced_size, random_seed=random_seed)
        self.bin_diag, self.perm_vec, self.rand_diag, self.divisor = \
            torch.nn.Parameter(params[0], requires_grad=False), \
            torch.nn.Parameter(params[1], requires_grad=False), \
            torch.nn.Parameter(params[2], requires_grad=False), \
            torch.nn.Parameter(params[3], requires_grad=False)
        self.params = [self.bin_diag, self.perm_vec, self.rand_diag, self.divisor]

    def project_conv(self, feat: torch.Tensor) -> torch.Tensor:
        """Random projection for Conv features of shape [B, C, H, W] along [H, W] dimension.

        Args:
            feat (torch.Tensor): Feature tensor of shape [B, C, H, W].

        Returns:
            torch.Tensor: Reduced tensor of shape [B, C, D].
        """
        return project_conv(feat, self.reduced_size, self.params, self.use_hadacore)

    def project_mlp(self, feat: torch.Tensor) -> torch.Tensor:
        """Random projection for MLP features of shape [B, D] along D dimension.

        Args:
            feat (torch.Tensor): Feature tensor of shape [B, D].

        Returns:
            torch.Tensor: Reduced tensor of shape [B, D'].
        """
        return project_mlp(feat, self.reduced_size, self.params, self.use_hadacore)

    def project_attns(self, feats: torch.Tensor) -> torch.Tensor:
        """Random projection for attention features of shape [B, L, D] along L dimension.

        Args:
            feats (torch.Tensor): Feature tensor of shape [B, L, D].

        Returns:
            torch.Tensor: Reduced tensor of shape [B, L', D].
        """
        return project_attns(feats, self.reduced_size, self.params, self.use_hadacore)
