import torch
from .projector import FeatureProjector


# * Average Pooling
def avg_conv(feat: torch.Tensor, reduced_size: int) -> torch.Tensor:
    """Average pooling for Conv features of shape [B, C, H, W] along [H, W] dimension.

    Args:
        feat (torch.Tensor): Feature tensor of shape [B, C, H, W].
        reduced_size (int): Desired output shape of [H', W'].

    Returns:
        torch.Tensor: Reduced tensor of shape [B, C, H', W'].
    """
    reduced_size = (reduced_size, reduced_size)
    if reduced_size[0] > 0 and reduced_size[1] > 0:
        output_size = reduced_size
    else:
        raise ValueError('Output size must be greater than 0.')
    return torch.nn.functional.adaptive_avg_pool2d(feat, output_size)

def avg_mlp(feat: torch.Tensor, reduced_size: int) -> torch.Tensor:
    """Average pooling for MLP features of shape [B, D] along D dimension.

    Args:
        feat (torch.Tensor): Feature tensor of shape [B, D].
        reduced_size (int): Desired output shape of D'.

    Returns:
        torch.Tensor: Reduced tensor of shape [B, D'].
    """
    if reduced_size > 0:
        output_size = reduced_size
    else:
        raise ValueError('Output size must be greater than 0.')
    return torch.nn.functional.adaptive_avg_pool1d(feat, output_size)

def avg_attns(feats: torch.Tensor, reduced_size: int) -> torch.Tensor:
    """Average pooling for attention features of shape [B, L, D] along L dimension.

    Args:
        feats (torch.Tensor): Feature tensor of shape [B, L, D].
        reduced_size (int): Desired output shape of L'.

    Returns:
        torch.Tensor: Reduced tensor of shape [B, L', D].
    """
    if reduced_size > 0:
        output_size = reduced_size
    else:
        raise ValueError('Output size must be greater than 0.')
    feats_permuted = feats.permute(0, 2, 1)
    feats_permuted_avged = torch.nn.functional.adaptive_avg_pool1d(feats_permuted, output_size)
    feats_avged = feats_permuted_avged.permute(0, 2, 1)
    return feats_avged


class AverageProjector(FeatureProjector):
    """Average pooling projector."""
    def project_conv(self, feat: torch.Tensor) -> torch.Tensor:
        """Average pooling for Conv features of shape [B, C, H, W] along [H, W] dimension.

        Args:
            feat (torch.Tensor): Feature tensor of shape [B, C, H, W].

        Returns:
            torch.Tensor: Reduced tensor of shape [B, C, H', W'].
        """
        return avg_conv(feat, self.reduced_size)

    def project_mlp(self, feat: torch.Tensor) -> torch.Tensor:
        """Average pooling for MLP features of shape [B, D] along D dimension.

        Args:
            feat (torch.Tensor): Feature tensor of shape [B, D].

        Returns:
            torch.Tensor: Reduced tensor of shape [B, D'].
        """
        return avg_mlp(feat, self.reduced_size)

    def project_attns(self, feats: torch.Tensor) -> torch.Tensor:
        """Average pooling for attention features of shape [B, L, D] along L dimension.

        Args:
            feats (torch.Tensor): Feature tensor of shape [B, L, D].

        Returns:
            torch.Tensor: Reduced tensor of shape [B, L', D].
        """
        return avg_attns(feats, self.reduced_size)

