import numpy as np
from math import ceil

# * Feature size and shape related methods

def get_project_input_dim(only_spatial_dim: bool, shape: tuple[int,...]) -> int:
    """Calculate how many features need to be reduced.

    Args:
        only_spatial_dim (bool): Whether to reduce spatial dimensions only.
        shape (tuple[int,...]): Shape of the intermediate feature.

    Returns:
        int: Size of the features to reduce.
    """
    if len(shape) == 4: # conv feature map of shape [B, C, H, W]
        if only_spatial_dim:
            input_dim = shape[2] * shape[3]
        else:
            input_dim = shape[1] * shape[2] * shape[3]
    elif len(shape) == 3: # attention feature of shape [B, L, D]
        if only_spatial_dim:
            input_dim = shape[1]
        else:
            input_dim = shape[2] * shape[1]
    elif len(shape) == 2: # linear feature of shape [B, D]
        input_dim = shape[1]
    else:
        raise ValueError(f'Unsupported feature shape {shape}')
    return input_dim

def get_size_reduced_to(downsample_rate: int, shape: tuple[int,...], only_spatial_dim: bool, spatial_flatten: bool) -> int:
    """Get the output size to reduce.

    Args:
        downsample_rate (int): Downsample factor.
        shape (tuple[int,...]): Shape of the intermediate feature.
        only_spatial_dim (bool): Whether to reduce spatial dimensions only.
        spatial_flatten (bool): Whether to flatten the spatial features and view as 1-dimensional.

    Returns:
        int: Output size to reduce.
    """
    if downsample_rate < 0:
        raise ValueError('downsample_rate must be greater than 0 or reduced_size must be greater than 0.')
    if len(shape) == 4: # [B, C, H, W]
        if only_spatial_dim:
            if spatial_flatten:
                output_size = ceil(shape[2] * shape[3] / downsample_rate)
            else:
                output_size = ceil(shape[3] / downsample_rate) # Here we assume shape[2] == shape[3]
        else:
            output_size = ceil(shape[1] * shape[2] * shape[3] / downsample_rate)
    elif len(shape) == 3: # [B, L, D]
        if only_spatial_dim:
            output_size = ceil(shape[1] / downsample_rate)
        else:
            output_size = ceil(shape[2] * shape[1] / downsample_rate)
    elif len(shape) == 2: # [B, D]
        if only_spatial_dim:
            output_size = ceil(shape[1])
        else:
            output_size = ceil(shape[1] / downsample_rate)
    else:
        raise ValueError(f'Unsupported feature shape {shape}')
    return output_size

def larger_reduced_size(shape: tuple[int,...], reduced_size: int, only_spatial_dim: bool) -> bool:
    """Check whether the features is enlarged after reduction.

    Args:
        shape (tuple[int,...]): Shape of the feature.
        reduced_size (int): Desired output size.
        only_spatial_dim (bool): Whether to reduce spatial dimensions

    Returns:
        bool: Whether the feature should be reduced.
    """
    size_to_reduce = get_project_input_dim(only_spatial_dim, shape)
    return size_to_reduce <= np.prod(reduced_size).item()

def get_reduced_feat_shape(reduced_size: int, shape: tuple[int,...], only_spatial_dim: bool, spatial_flatten: bool) -> tuple[int,...]:
    """Get the shape of the reduced feature.

    Args:
        reduced_size (int): Desired output size.
        shape (tuple[int,...]): Shape of the intermediate feature.
        only_spatial_dim (bool): Whether to reduce spatial dimensions only.
        spatial_flatten (bool): Whether to flatten the spatial features and view as 1-dimensional.

    Returns:
        tuple[int,...]: Shape of the reduced feature.
    """
    if len(shape) == 4: # [B, C, H, W]
        if only_spatial_dim:
            if spatial_flatten:
                return (shape[0], shape[1], reduced_size)
            else:
                return (shape[0], shape[1], reduced_size, reduced_size)
        else:
            return (shape[0], reduced_size)
    elif len(shape) == 3: # [B, L, D]
        if only_spatial_dim:
            return (shape[0], reduced_size, shape[2])
        else:
            return (shape[0], reduced_size)
    elif len(shape) == 2: # [B, D]
        if only_spatial_dim:
            return shape
        else:
            return (shape[0], reduced_size)
    else:
        raise ValueError(f'Unsupported feature shape {shape}')
