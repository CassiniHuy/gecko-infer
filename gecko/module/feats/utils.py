import torch
import torchvision.transforms.v2 as transform
import torchvision.io as tvio
from typing import Callable
from PIL import Image
from .extract import FeatExtractor
from .pretrain import create_model, PretrainInfo
from .reduce import FeatReducer, ReduceConfig
from .select import FeatSelector

def freeze_norm_layers(model: torch.nn.Module, verbose: bool = False) -> torch.nn.Module:
    for name, module in model.named_modules():
        if isinstance(module, torch.nn.BatchNorm2d) or isinstance(module, torch.nn.LayerNorm):
            module.eval()  # keep running mean/std fixed
            if verbose:
                print(f'Freeze {name}')
    return model

def freeze(model: torch.nn.Module, layer_name: str = None, freeze_all: bool = False) -> torch.nn.Module:
    """freeze the layers before layer_name (included)

    Args:
        model (torch.nn.Module): the model.
        layer_name (str): the layer name. 
            If unset and all=False, unfreeze freeze_all layers. Defaults to None.
        freeze_all (bool): freeze all layers. Defaults to False.

    Returns:
        torch.nn.Module: the model with some layers frozen
    """    
    if layer_name is None and freeze_all is False:
        updatable = True
    else:
        updatable = False
    for name, module in model.named_modules():
        for param in module.parameters():
            param.requires_grad = updatable
        if name == layer_name:
            updatable = True
    return model

def create_feat_extractor(model_name: str, 
                          backbone_only: bool = False, 
                          return_output: bool = False,
                          final_feat_only: bool = False,
                          ) -> tuple[FeatExtractor, PretrainInfo]:
    """Create a feature extractor from the given model name.

    Args:
        model_name (str): Name of the model in the timm library.
        backbone_only (bool, optional): Whether to extract only the backbone layers. Defaults to False.
        return_output (bool, optional): Whether to return the output of the model. Defaults to False.
        final_feat_only (bool): Only extract the final feature of the backbone. Defaults to False.

    Returns:
        tuple[FeatExtractor, PretrainInfo]: Feature extractor and pretrain information.
    """
    model, config = create_model(model_name, pretrained=True)
    layer_names = FeatSelector.get_feats_layers(model_name, model, backbone_only, final_feat_only)
    feat_extractor = FeatExtractor(model, layer_names, return_output=return_output)
    return feat_extractor, config

########### YAMNet
class PreprocessYAMNetBatch:
    """
    Map a batch of 3×224×224 grayscale‐derived RGB images back into
    YAMNet‐style log-mel patches.

    Input:
      x  Tensor[B,3,224,224], floats in [0,1]
    Output:
      Tensor[B,1,96,64], floats standardized to YAMNet's μ/σ
    """
    def __init__(
        self,
        dB_range: float = 80.0,
        mean:    float = -4.2677393,
        std:     float =  4.5689974,
    ):
        self.dB_range = dB_range
        self.mean     = mean
        self.std      = std

    def __call__(self, x: torch.Tensor) -> torch.Tensor:
        # [B,3,224,224] → [B,1,224,224]
        x = x.mean(dim=1, keepdim=True)

        # [0..1] → [–dB_range .. 0]
        x = x * self.dB_range - self.dB_range

        # Resize to YAMNet’s (frames, mel) = (96, 64)
        # F.interpolate size = (height, width) = (96,64)
        x = torch.nn.functional.interpolate(
            x,
            size=(96, 64),
            mode='bilinear',
            align_corners=False
        )  # now [B,1,96,64]

        # Standardize to YAMNet’s global mean/std
        x = (x - self.mean) / self.std  # broadcast over [B,1,96,64]

        return x

def create_yamnet_transform():
    return transform.Compose([
        transform.ToImage(),
        transform.ToDtype(torch.float, scale=True),
        PreprocessYAMNetBatch(),
    ])
########### YAMNet


def create_infer_transform(config: PretrainInfo) -> Callable[[torch.Tensor | Image.Image], torch.Tensor]:
    """Create the transform for inference.

    Args:
        config (PretrainInfo): Pretrain information.

    Returns:
        transform.Compose: Transform for inference.
    """
    ########### YAMNet
    if config.model_name == 'yamnet':
        return create_yamnet_transform()
    ########### YAMNet
    return transform.Compose([
        transform.ToImage(),
        transform.Resize(config.input_size),
        transform.ToDtype(torch.float, scale=True),
        transform.Normalize(mean=config.mean, std=config.std)
    ])

def load_pil_image(image_path: str) -> Image.Image:
    """Load an image from the given path.

    Args:
        image_path (str): Path to the image.

    Returns:
        Image.Image: PIL Image.
    """
    return Image.open(image_path).convert('RGB')

def load_tensor_image(image_path: str, sacle: bool = False) -> torch.Tensor:
    """Load an image from the given path.

    Args:
        image_path (str): Path to the image.
        sacle (bool, optional): Whether to scale the pixel values. Defaults to False.

    Returns:
        torch.Tensor: Image tensor.
    """
    img = tvio.decode_image(image_path, mode='RGB')
    if sacle:
        img = transform.functional.to_dtype(img, torch.float, scale=True)
    return img

def get_feat_shapes(feat_extractor: FeatExtractor, dummy_input: torch.Tensor) -> dict[str, tuple[int]]:
    """Get the shapes of the intermediate features.

    Args:
        feat_extractor (FeatExtractor): Feature extractor.
        dummy_input (torch.Tensor): Dummy input.

    Returns:
        dict[str, tuple[int]]: Dictionary of shapes.
    """
    feats = feat_extractor(dummy_input)
    shapes = {layer: feat.shape for layer, feat in feats.items()}
    return shapes

def create_reducer_configs(kernel_type: str | None, 
                           shapes: dict[str, tuple[int]],
                           reduced_size: int | tuple[int, int] | None = None, 
                           downsample_rate: int | None = None,
                           only_spatial_dim: bool = False) -> dict[str, ReduceConfig]:
    """Create a configuration for the feature reducer.

    Args:
        kernel_type (str | None): Type of the kernel.
        shapes (dict[str, tuple[int]]): Shapes of the intermediate features.
        reduced_size (int | tuple[int, int] | None, optional): Reduced output size. Defaults to None.
        downsample_rate (int | None, optional): Downsample rate. Used only if reduced_size is unset. Defaults to None.
        only_spatial_dim (bool, optional): Whether to reduce spatial dimensions only. Defaults to False.

    Returns:
        dict[str, ReduceConfig]: Configuration for the feature reducer.
    """
    configs = dict()
    for layer in shapes.keys():
        config = ReduceConfig(kernel=kernel_type,
                              reduced_size=reduced_size,
                              downsample_rate=downsample_rate,
                              only_spatial_dim=only_spatial_dim)
        configs[layer] = config
    return configs

def create_feat_extractor_nd_reducer(model_name: str, 
                                     backbone_only: bool = False,
                                     kernel_type: str | None = None,
                                     reduced_size: int | tuple[int, int] | None = None, 
                                     downsample_rate: int | None = None,
                                     only_spatial_dim: bool = True,
                                     rand_gen: int | torch.Generator | None = None,
                                     final_feat_only: bool = False
                                     ) -> tuple[FeatExtractor, FeatReducer, PretrainInfo]:
    """Create a feature extractor and a feature reducer from the given model name.

    Args:
        model_name (str): Name of the model in the timm library.
        backbone_only (bool, optional): Whether to extract only the backbone layers. Defaults to False.
        kernel_type (str | None): Type of the kernel. Defaults to None.
        reduced_size (int | tuple[int, int] | None, optional): Reduced output size. Defaults to None.
        downsample_rate (int | None, optional): Downsample rate. Used only if reduced_size is unset. Defaults to None.
        only_spatial_dim (bool, optional): Whether to reduce spatial dimensions only. Defaults to True.
        rand_gen (int | torch.Generator | None): Random seed. Defaults to None.
        final_feat_only (bool): Only extract the final feature of the backbone. Defaults to False.

    Returns:
        tuple[FeatExtractor, FeatReducer, PretrainInfo]: Feature extractor, feature reducer, and pretrain information.
    """
    model, config = create_model(model_name, pretrained=True)
    layer_names = FeatSelector.get_feats_layers(model_name, model, backbone_only, final_feat_only)
    feat_extractor = FeatExtractor(model, layer_names)
    shapes = get_feat_shapes(feat_extractor, torch.randn([1, config.channels, *config.input_size]))
    configs = create_reducer_configs(kernel_type, shapes, reduced_size, downsample_rate, only_spatial_dim)
    reducer = FeatReducer(configs, shapes, random_seed=rand_gen)
    return feat_extractor, reducer, config
