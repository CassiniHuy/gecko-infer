import torch
from dataclasses import dataclass
from torch import Tensor
from . import reduce_utils as frutils
from . import project


'''
Expect three types of tensors:
1. 4D tensor (Conv features): [B, C, H, W]
    which is the feature map of convolutional networks 
        whose spatial dimension is [H, W]
2. 3D tensor (Attention features): [B, L, D]
    which is the attention features of models like ViT 
        whose spatial dimension is L
3. 2D tensor (MLP features): [B, D]
    which is the linear features like logits,
        no spatial dimension
'''

VALID_KERNEL_TYPES = ['average_pool', 'random_project', 'fastfood_project', 'identity']
@dataclass
class ReduceConfig:
    kernel: str = 'average_pool'                    # Choose from ['average_pool', 'random_project', 'fastfood_project', None]
    only_spatial_dim: bool = True                   # Only reduce spatial (conv/attention) features. 
    reduced_size: int | None = None                 # strictly positive
                                                    # For 4D features of conv maps, it means (reduced_size, reduced_size)
    downsample_rate: int | None = None              # Only works if reduced_size is unset
    allow_enlarge: bool = True                      # Allow the reduced size to be larger than the original size
    hadacore: bool = False                          # Only works for 'fastfood_project' kernel


class FeatReducer():
    def __init__(self, 
                 configs: dict[str, ReduceConfig], 
                 shapes: dict[str, tuple[int,...]],
                 params: dict[str, Tensor] = None,
                 random_seed: int | torch.Generator | None = None):
        """Initialize the FeatReducer.

        Args:
            configs (dict[str, ReduceConfig]): Configuration for each layer.
            shapes (dict[str, tuple[int,...]]): Shape of the intermediate features.
            params (dict[str, dict[str, Tensor]], optional): Parameters for random projection. Defaults to None.
            random_seed (int | torch.Generator, optional): Random seed for random projection. Defaults to None.
        """        
        self.configs = configs
        self.shapes = shapes
        self._init_configs()
        self.projectors: dict[str, project.FeatureProjector] = dict()
        self._init_projectors(params, random_seed)
        
    def _init_configs(self):
        """Check the configuration of the reducer."""
        for layer in self.configs.keys():
            assert self.configs[layer].kernel in VALID_KERNEL_TYPES, f'Invalid kernel type {self.configs[layer].kernel}'
            if self.configs[layer].kernel is not None and self.configs[layer].reduced_size is None:
                if self.configs[layer].downsample_rate is None:
                    raise RuntimeError(f'No reduction size or downsample rate set for layer {layer}')
                self.configs[layer].reduced_size = frutils.get_size_reduced_to(
                    self.configs[layer].downsample_rate,
                    self.shapes[layer],
                    self.configs[layer].only_spatial_dim,
                    'project' in self.configs[layer].kernel)

    def _init_projectors(self, params: dict[str, dict[str, Tensor]] = None, 
                         random_seed: int | torch.Generator | None = None):
        """Initialize the parameters of the reducer."""
        for layer_name, config in self.configs.items():
            shape = self.shapes[layer_name]
            if config.kernel == 'random_project':
                input_dim = frutils.get_project_input_dim(config.only_spatial_dim, shape)
                projector = project.RandomProjector(config.reduced_size, config.only_spatial_dim, input_dim, random_seed)
            elif config.kernel == 'fastfood_project':
                input_dim = frutils.get_project_input_dim(config.only_spatial_dim, shape)
                projector = project.FastfoodProjector(config.reduced_size, config.only_spatial_dim, input_dim, random_seed, config.hadacore)
            elif config.kernel == 'average_pool':
                projector = project.AverageProjector(config.reduced_size, config.only_spatial_dim)
            elif config.kernel == 'identity':
                projector = project.IdentityProjector()
            else:
                raise ValueError(f'Unsupported reduction kernel {config.kernel}')
            if params is not None:
                projector.load_state_dict(params[layer_name])
            self.projectors[layer_name] = projector

    def reduced_shapes(self) -> dict[str, tuple[int,...]]:
        """Return the shapes of the reduced features.

        Returns:
            dict[str, tuple[int,...]]: Shapes of the reduced features.
        """
        reduced_shapes = dict()
        for layer, shape in self.shapes.items():
            config = self.configs[layer]
            if config.kernel == 'identity':
                reduced_shapes[layer] = tuple(shape)
            elif config.allow_enlarge is False and\
                  frutils.larger_reduced_size(shape, config.reduced_size, config.only_spatial_dim):
                reduced_shapes[layer] = tuple(shape)
            else:
                reduced_shapes[layer] = frutils.get_reduced_feat_shape(
                    config.reduced_size, shape, config.only_spatial_dim, 'project' in config.kernel)
        return reduced_shapes

    def params_dict(self) -> dict:
        """Return the configuration of the reducer.

        Returns:
            dict: Configuration of the reducer.
        """
        params = {layer: projector.state_dict() for layer, projector in self.projectors.items()}
        params_dict = {
            'configs': self.configs,
            'shapes': self.shapes,
            'params': params
        }
        return params_dict
    
    def move_params_to(self, device: torch.device):
        """Move the parameters to a device.

        Args:
            device (torch.device): Device to move the parameters to.
        """        
        for layer, projector in self.projectors.items():
            projector.to(device)
    
    def load_params_dict(self, config: dict):
        """Load the configuration of the reducer.

        Args:
            config (dict): Configuration of the reducer.
        """        
        self.configs = config['configs']
        self.shapes = config['shapes']
        params: dict[str, dict[str, Tensor]] = config['params']
        for layer, state_dict in params.items():
            self.projectors[layer].load_state_dict(state_dict)
        
    def __call__(self, feats: dict[str, Tensor], return_dict: bool = False) -> Tensor | dict[str, Tensor]:
        """Reduce the intermediate features into a single vector.

        Args:
            feats (dict[str, Tensor]): Intermediate features.

        Returns:
            Tensor: Reduced and flattened features.
        """
        reduced_feats = self.feature_reduce(feats, self.configs, self.projectors)
        if return_dict:
            return reduced_feats
        flattened_feats = self.flatten_feats(reduced_feats)
        return flattened_feats

    @classmethod
    def feature_reduce(cls, 
                       feats: dict[str, Tensor],
                       configs: dict[str, ReduceConfig],
                       projectors: dict[str, project.FeatureProjector]) -> dict[str, Tensor]:
        """Reduce the spatial dimension of the intermediate features.

        Args:
            feats (dict[str, Tensor]): Intermediate features.
            configs (dict[str, ReduceConfig]): Configuration for the layers.
            projectors (dict[str, project.FeatureProjector]): Projectors for the layers.

        Returns:
            dict[str, Tensor]: Reduced features.
        """
        reduced_feats = dict()
        for layer_name, feat in feats.items():
            config = configs[layer_name]
            if config.allow_enlarge is False and\
                  frutils.larger_reduced_size(feat.shape, config.reduced_size, config.only_spatial_dim): # Skip reduction
                reduced_feats[layer_name] = feat
                continue
            if config.kernel is None: # No reduction
                reduced_feats[layer_name] = feat
            else:
                reduced_feats[layer_name] = projectors[layer_name](feat)
        return reduced_feats
    
    @classmethod
    def flatten_feats(cls, feats: dict[str, Tensor]) -> Tensor:
        """Flatten the intermediate features.

        Args:
            feats (dict[str, Tensor]): Intermediate features.

        Returns:
            Tensor: Flattened features.
        """        
        return torch.cat([feat.flatten(start_dim=1) for feat in feats.values()], dim=1)

    @classmethod
    def create_from_params_dict(cls, config: dict) -> 'FeatReducer':
        """Create a FeatReducer object from a configuration dict.

        Args:
            config (dict): Configuration of the reducer.

        Returns:
            FeatReducer: FeatReducer object.
        """        
        return cls(config['configs'], config['shapes'], config['params'])
    
    @classmethod
    def create_shapes_dict(cls, feats: dict[str, Tensor]) -> dict[str, tuple[int,...]]:
        """Create a dictionary of shapes for the intermediate features.

        Args:
            feats (dict[str, Tensor]): Intermediate features.

        Returns:
            dict[str, tuple[int,...]]: Dictionary of shapes.
        """        
        return {layer: feat.shape for layer, feat in feats.items()}
