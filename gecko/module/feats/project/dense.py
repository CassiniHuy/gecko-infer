import torch
from .projector import FeatureProjector, randgen

def gen_matrix(input_dim: int, output_dim: int, random_seed: int | torch.Generator | None) -> torch.Tensor:
    """Get a random projection matrix.

    Args:
        input_dim (int): Input dimension.
        output_dim (int): Output dimension.
        random_seed (int | torch.Generator | None): Random seed.

    Returns:
        torch.Tensor: Random projection matrix.
    """
    if output_dim <= 0:
        raise ValueError('Output dimension must be greater than 0.')
    rand_gen = randgen(random_seed)
    return torch.randn(input_dim, output_dim, generator=rand_gen) / input_dim**0.5

def project_conv(feat: torch.Tensor, matrix: torch.Tensor) -> torch.Tensor:
    """Random projection for Conv features of shape [B, C, H, W] along [H, W] dimension.

    Args:
        feat (torch.Tensor): Feature tensor of shape [B, C, H, W].
        matrix (torch.Tensor): Random projection matrix of shape [H*W, D].

    Returns:
        torch.Tensor: Reduced tensor of shape [B, C, D].
    """
    feat_reshaped = feat.flatten(start_dim=2)
    return torch.matmul(feat_reshaped, matrix)

def project_mlp(feat: torch.Tensor, matrix: torch.Tensor) -> torch.Tensor:
    """Random projection for MLP features of shape [B, D] along D dimension.

    Args:
        feat (torch.Tensor): Feature tensor of shape [B, D].
        matrix (torch.Tensor): Random projection matrix of shape [D, D'].

    Returns:
        torch.Tensor: Reduced tensor of shape [B, D'].
    """
    return torch.matmul(feat, matrix)

def project_attns(feats: torch.Tensor, matrix: torch.Tensor) -> torch.Tensor:
    """Random projection for attention features of shape [B, L, D] along L dimension.

    Args:
        feats (torch.Tensor): Feature tensor of shape [B, L, D].
        matrix (torch.Tensor): Random projection matrix of shape [L, L'].

    Returns:
        torch.Tensor: Reduced tensor of shape [B, L', D].
    """
    feats_permuted = feats.permute(0, 2, 1)
    feats_permuted_projected = torch.matmul(feats_permuted, matrix)
    feats_projected = feats_permuted_projected.permute(0, 2, 1)
    return feats_projected


class RandomProjector(FeatureProjector):
    """Random projection projector."""
    def __init__(self, reduced_size: int, only_spatial_dim: bool, 
                 input_dim: int, random_seed: int | torch.Generator | None = None):
        """Initialize the RandomProjector.

        Args:
            reduced_size (int): Desired output size.
            only_spatial_dim (bool): Whether to reduce spatial dimensions only.
            input_dim (int): Input dimension
            random_seed (int | torch.Generator | None, optional): Random seed. Defaults to None.
        """
        super().__init__(reduced_size, only_spatial_dim)
        self.matrix = torch.nn.Parameter(gen_matrix(input_dim, reduced_size, random_seed), requires_grad=False)
        self.random_seed = random_seed

    def project_conv(self, feat: torch.Tensor) -> torch.Tensor:
        """Random projection for Conv features of shape [B, C, H, W] along [H, W] dimension.

        Args:
            feat (torch.Tensor): Feature tensor of shape [B, C, H, W].
            
        Returns:
            torch.Tensor: Reduced tensor of shape [B, C, D].
        """
        return project_conv(feat, self.matrix)

    def project_mlp(self, feat: torch.Tensor) -> torch.Tensor:
        """Random projection for MLP features of shape [B, D] along D dimension.

        Args:
            feat (torch.Tensor): Feature tensor of shape [B, D].

        Returns:
            torch.Tensor: Reduced tensor of shape [B, D'].
        """
        return project_mlp(feat, self.matrix)

    def project_attns(self, feats: torch.Tensor) -> torch.Tensor:
        """Random projection for attention features of shape [B, L, D] along L dimension.

        Args:
            feats (torch.Tensor): Feature tensor of shape [B, L, D].

        Returns:
            torch.Tensor: Reduced tensor of shape [B, L', D].
        """
        return project_attns(feats, self.matrix)