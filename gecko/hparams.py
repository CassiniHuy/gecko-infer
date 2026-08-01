from dataclasses import dataclass


@dataclass
class GeckoConfig:
    n_class: int
    # Latent model
    model_type: str = 'relu_approx_mlp'
    hidden_dims: tuple = ()
    # Feature Attention
    attention_num: int = None
    temperature: float = 0.5
    temperature_decay: bool = False
    temperature_decay_base: float = 0.8
    temperature_min: float = 0.05
    # Feature Mask
    use_feature_mask: bool = True
    layer_wise_mask: bool = True
    # Input Prior
    backbone: str = 'resnetv2_50'
    reduce_method: str = 'fastfood_project'
    reduced_size: int = 2000
    only_spatial_dim: bool = False
    final_feat_only: bool = False
    division_size: int = None


@dataclass
class LatentModelTrainHPs:
    ###### Set for every run ######
    # Train HPs
    save_path: str
    random_seed: int = 2025

    ###### Optimizer
    lr: float = 1e-3
    weight_decay: float = 5e-4

    ###### Dataset
    valset_ratio: float = 0

    ###### Early stop / Search over epoch and lr ######
    early_stop: int = -1 # negative for disable
    epoch: int = 100

    ###### Constants at most times ######
    restore_from_ckpt: str = None
    save_best_on_val: bool = True
    save_every_epoch: int = -1
    batch: int = 256
    
    ###### Loss hyperparameters
    cel_weight: float = 0.1
    temperature: float = 4.0

    ###### Data augmentation
    use_augmentation: bool = True
    pad_proportion: float = 0.125
    padding_mode: str = 'reflect'
    crop_size_ratio: float = 0.875 # crop_size = int(crop_size_ratio * input_size)
    vertical_flip: bool = False