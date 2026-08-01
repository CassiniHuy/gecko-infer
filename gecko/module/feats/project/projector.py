import torch
from abc import ABC, abstractmethod

class FeatureProjector(ABC, torch.nn.Module):
    """Abstract class for feature projector."""
    def __init__(self, reduced_size: int, only_spatial_dim: bool):
        """Initialize the feature projector.

        Args:
            reduced_size (int): Desired output size.
            only_spatial_dim (bool): Whether to reduce spatial dimensions only.
        """
        super().__init__()
        self.reduced_size = reduced_size
        self.only_spatial_dim = only_spatial_dim

    @abstractmethod
    def project_conv(self, feat: torch.Tensor) -> torch.Tensor:
        """Project Conv features of shape [B, C, H, W] along [H, W] dimension.

        Args:
            feat (torch.Tensor): Feature tensor of shape [B, C, H, W].

        Returns:
            torch.Tensor: Reduced tensor of shape [B, C, D].
        """
        pass

    @abstractmethod
    def project_mlp(self, feat: torch.Tensor) -> torch.Tensor:
        """Project MLP features of shape [B, D] along D dimension.

        Args:
            feat (torch.Tensor): Feature tensor of shape [B, D].

        Returns:
            torch.Tensor: Reduced tensor of shape [B, D'].
        """
        pass

    @abstractmethod
    def project_attns(self, feats: torch.Tensor) -> torch.Tensor:
        """Project attention features of shape [B, L, D] along L dimension.

        Args:
            feats (torch.Tensor): Feature tensor of shape [B, L, D].

        Returns:
            torch.Tensor: Reduced tensor of shape [B, L', D].
        """
        pass
    
    def forward(self, feats: torch.Tensor) -> torch.Tensor:
        """Project the intermediate features.

        Args:
            feats (torch.Tensor): Intermediate features. Support shapes [B, C, H, W], [B, L, D], [B, D].

        Returns:
            torch.Tensor: Reduced features.
        """
        if len(feats.shape) == 4: # [B, C, H, W]
            if self.only_spatial_dim:
                return self.project_conv(feats)
            else:
                return self.project_mlp(feats.flatten(start_dim=1))
        elif len(feats.shape) == 3: # [B, L, D]
            if self.only_spatial_dim:
                return self.project_attns(feats)
            else:
                return self.project_mlp(feats.flatten(start_dim=1))
        elif len(feats.shape) == 2: # [B, D]
            if self.only_spatial_dim:
                return feats
            else:
                return self.project_mlp(feats)
        else:
            raise ValueError(f'Unsupported feature shape {feats.shape}')

class IdentityProjector(FeatureProjector):
    """Identity projector."""
    def __init__(self):
        super().__init__(reduced_size=0, only_spatial_dim=False)

    def project_conv(self, feat: torch.Tensor) -> torch.Tensor:
        return feat

    def project_mlp(self, feat: torch.Tensor) -> torch.Tensor:
        return feat

    def project_attns(self, feats: torch.Tensor) -> torch.Tensor:
        return feats
        
def randgen(random_seed: int | torch.Generator | None = None) -> torch.Generator:
    """Get the random number generator.

    Args:
        random_seed (int | torch.Generator | None, optional): Random seed. Defaults to None.

    Returns:
        torch.Generator: Random number generator.
    """
    if random_seed is not None:
        rand_gen = torch.Generator().manual_seed(random_seed) \
            if isinstance(random_seed, int) else random_seed
    else:
        rand_gen = None
    return rand_gen