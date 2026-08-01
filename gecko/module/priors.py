import pathlib, json
import torch
import numpy as np
import torchvision.transforms.v2 as transforms
import torch.utils.data as tudata
from typing import Any, Callable
from abc import abstractmethod
from .mod import GeckoModule
from . import feats, mi

class GenerativePrior(GeckoModule):
    mod_name: str = 'generative_prior'
    def __init__(self, random_seed: int | None | torch.Generator = None):
        super().__init__()
        if random_seed is None:
            self.random_generator = None
        else:
            self.random_generator = torch.Generator().manual_seed(random_seed) \
                if isinstance(random_seed, int) else random_seed
    """Abstract class for generative priors."""
    @abstractmethod
    def latent_dim(self) -> int:
        """Return the dimension of the latent space."""    
        raise NotImplementedError
    
    @abstractmethod
    def params(self) -> dict[str, Any]:
        """Return the parameters of the prior."""
        raise NotImplementedError
    
    @abstractmethod
    def load_params(self, params: dict[str, Any]):
        """Load the parameters of the prior."""
        raise NotImplementedError
    
    @abstractmethod
    def generate(self, latent_encodings: torch.Tensor) -> torch.Tensor:
        """latent encodings of shape [B, D] -> raw space of shape [B, *]."""
        raise NotImplementedError
    
    @abstractmethod
    def inverse(self, raw_data: torch.Tensor) -> torch.Tensor:
        """raw space of shape [B, *] -> latent encodings of shape [B, D]."""
        raise NotImplementedError


class InputPrior(GenerativePrior):
    mod_name: str = 'input_prior'
    def generate(self, latent_encodings: torch.Tensor):
        raise NotImplementedError("Generation is not supported for InputPrior.")
    
class OutputPrior(GenerativePrior):
    mod_name: str = 'output_prior'
    def inverse(self, raw_data: torch.Tensor):
        raise NotImplementedError("Inverse is not supported for OutputPrior.")
    
    def generate(self, latent_encodings: torch.Tensor, 
                 log_prob: bool = False, 
                 temperature: float = 1) -> torch.Tensor:
        raise NotImplementedError("Generation is not implemented.")

class InputNoninfoPrior(InputPrior):
    """Non-informative input prior."""
    mod_name: str = 'input_noninfo_prior'
    def __init__(self, input_size: int, input_channels: int, 
                 input_mean: tuple[float], input_std: tuple[float], **kwargs):
        super().__init__(**kwargs)
        self.input_size = input_size
        self.input_channels = input_channels
        self.device_on = torch.device('cpu')
        self.input_mean = input_mean
        self.input_std = input_std
        self.preprocess = transforms.Compose([
                              transforms.ToImage(),
                              transforms.Resize(input_size),
                              transforms.ToDtype(torch.float, scale=True),
                              transforms.Normalize(mean=input_mean, std=input_std)
                          ])

    def str_dict(self) -> dict[str, Any]:
        return {'input_size': self.input_size, 'input_channels': self.input_channels}
    
    def notation_str(self):
        return 'noninfo_{}_{}'.format(self.input_size, self.input_channels)
    
    def latent_dim(self) -> int:
        return (self.input_size**2) * self.input_channels
    
    def params(self) -> dict[str, Any]:
        return {'input_size': self.input_size, 'input_channels': self.input_channels}
    
    def load_params(self, params: dict[str, Any]):
        self.input_size = params['input_size']
        self.input_channels = params['input_channels']

    def inverse(self, raw_data: torch.Tensor):
        return self.preprocess(raw_data).reshape(raw_data.shape[0], -1)
    
    def save(self, save_path: str):
        save_parent_path = pathlib.Path(save_path)
        if not save_parent_path.exists():
            save_parent_path.mkdir(parents=True)
        json_path = save_parent_path.joinpath('input_prior_params.json')
        with open(json_path, 'w') as f:
            json.dump(self.params(), f, indent=4)
    
    @classmethod
    def load(cls, load_path: str) -> 'InputNoninfoPrior':
        load_parent_path = pathlib.Path(load_path)
        with open(load_parent_path.joinpath('input_prior_params.json')) as jsonf:
            prior_info = json.load(jsonf)
        prior = cls(prior_info['input_size'], prior_info['input_channels'])
        return prior
    
    def device(self) -> torch.device:
        return self.device_on
    
    def cuda(self):
        self.device_on = torch.device('cuda')

    def cpu(self):
        self.device_on = torch.device('cpu')



input_backbone_prior_default_args: dict = {
    'backbone': None,
    'reduce_method': 'fastfood_project',
    'reduced_dim_per_layer': 2000,
    'spatial_reduce_only': False,
    'final_feat_only': False,
    'division_size': None,
}

class InputBackbonePrior(InputPrior):
    """Input generative prior using a pre-trained backbone."""    
    mod_name: str = 'input_backbone_prior'
    def __init__(self, 
                 backbone: str, 
                 reduce_method: str,
                 reduced_dim_per_layer: int, 
                 spatial_reduce_only: bool,
                 final_feat_only: bool = False,
                 division_size: int = None,
                 init_params: bool = True,
                 **kwargs):
        """Initialize the prior.

        Args:
            backbone (str): Name of the pre-trained backbone.
            reduce_method (str): Feature reduction method. Choose from ['average_pool', 'fastfood_project'].
            reduced_dim_per_layer (int): Reduce the feature to this dimension per layer.
            spatial_reduce_only (bool): Whether to reduce the spatial dimension only.
            final_feat_only (bool): Only extract the final feature of the backbone. 
                If it's set to True, reduction will be omitted. Defaults to False.
            division_size (int): Split the input into smaller patches of this size. Defaults to None.
            init_params (bool): Whether to initialize the parameters.
        """        
        super().__init__(**kwargs)
        self.backbone = backbone
        self.reduce_method = reduce_method
        self.reduced_dim_per_layer = reduced_dim_per_layer
        self.spatial_reduce_only = spatial_reduce_only
        self.final_feat_only = final_feat_only
        self.division_size = division_size
        self.input_prep: Callable[[torch.Tensor], torch.Tensor]
        self.fext: feats.FeatExtractor
        self.fred: feats.FeatReducer
        self.fcfg: feats.PretrainInfo
        if init_params:
            self._init_inverse()
    
    def _init_param_states(self):
        """Initialize the states of the params."""
        self.input_prep = feats.utils.create_infer_transform(self.fcfg)
        self.fext.model.eval()

    def _init_inverse(self):
        """Initialize the generative inverse."""
        if self.final_feat_only is True:
            self.reduce_method, self.reduced_size, downsample_rate = 'identity', None, 1
        else:
            self.reduce_method, self.reduced_size, downsample_rate = \
                self.reduce_method, self.reduced_dim_per_layer, None
        fext, fred, fcfg = feats.utils.create_feat_extractor_nd_reducer(
            self.backbone, False,
            self.reduce_method, self.reduced_size, downsample_rate,
            self.spatial_reduce_only,
            rand_gen=self.random_generator,
            final_feat_only=self.final_feat_only)
        self.fext, self.fred, self.fcfg = fext, fred, fcfg
        self._init_param_states()

    def _inter_feat_shapes(self):
        return [np.prod(shape[1:]).item() for shape in self.fred.reduced_shapes().values()]
    
    def _get_division_num(self):
        """Get the number of divisions for the input patches."""
        if self.division_size is None:
            return 1
        # assume self.fcfg.input_size = loaded image size
        n_patches = np.ceil(self.fcfg.input_size[0] / self.division_size) * np.ceil(self.fcfg.input_size[1] / self.division_size)
        return int(n_patches)

    def latent_dim(self) -> int:
        return sum(self._inter_feat_shapes()) * self._get_division_num()
    
    def str_dict(self) -> dict[str, Any]:
        return {'backbone': self.backbone, 'reduce_method': self.reduce_method, 
                'reduced_dim_per_layer': self.reduced_dim_per_layer, 
                'spatial_reduce_only': self.spatial_reduce_only, 
                'final_feat_only': self.final_feat_only,
                'division_size': self.division_size,
                'latent_dim': self.latent_dim()}
    
    def notation_str(self):
        return self.backbone + '_' + self.reduce_method
    
    def device(self) -> torch.device:
        # here we assume other parameters are on the same device
        return next(self.fext.model.parameters()).device
    
    def cuda(self):
        self.fext.model.cuda()
        self.fred.move_params_to('cuda')
    
    def cpu(self):
        self.fext.model.cpu()
        self.fred.move_params_to('cpu')

    def params(self) -> dict[str, Any]:
        fcfg_params = {'backbone.configs': self.fcfg.__dict__}
        fext_params = {'extractor.' + key: value for key, value in self.fext.params_dict().items()}
        fred_params = {'reducer.' + key: value for key, value in self.fred.params_dict().items()}
        return {**fcfg_params, **fext_params, **fred_params}
    
    def load_params(self, params: dict[str, Any]):
        fext_params = {key.removeprefix('extractor.'): value for key, value in params.items() if key.startswith('extractor.')}
        fred_params = {key.removeprefix('reducer.'): value for key, value in params.items() if key.startswith('reducer.')}
        fcfg_params = {key.removeprefix('backbone.'): value for key, value in params.items() if key.startswith('backbone.')}
        self.fcfg = feats.PretrainInfo(**fcfg_params['configs'])
        if fext_params.get('model') is None:
            fext_params['model'], _ = feats.create_model(self.backbone, pretrained=self.fcfg.weight_path)
        self.fext = feats.FeatExtractor.create_from_params_dict(fext_params)
        self.fred = feats.FeatReducer.create_from_params_dict(fred_params)
        self._init_param_states()

    def _prior_info_dict(self):
        fred_configs = {key: value.__dict__ for key, value in self.fred.configs.items()}
        prior_info = self.str_dict()
        prior_info.update({
                      'backbone.cfg.__dict__': self.fcfg.__dict__,
                      'reduced_shapes': self.fred.reduced_shapes(),
                      'extractor.return_layers': self.fext.return_layers,
                      'reducer.shapes': self.fred.shapes, 'reducer.configs.__dict__': fred_configs})
        return prior_info

    def save(self, save_path: str, save_backbone: bool = False):
        save_parent_path = pathlib.Path(save_path)
        if not save_parent_path.exists():
            save_parent_path.mkdir(parents=True)
        json_path = save_parent_path.joinpath('input_prior_params.json')
        with open(json_path, 'w') as f:
            json.dump(self._prior_info_dict(), f, indent=4)
        self.fext.unhook()
        params_dict = self.params()
        if save_backbone is False: # Except the pretrained weights for saving space
            params_dict['extractor.model'] = None
        torch.save(params_dict, save_parent_path.joinpath('input_prior_params.pkl'))
        self.fext.hook()
    
    @classmethod
    def _load_prior_info_dict(self, json_path: str) -> dict[str, Any]:
        with open(json_path) as jsonf:
            loaded_args = json.load(jsonf)
        init_args = input_backbone_prior_default_args
        for key in init_args.keys():
            try:
                init_args[key] = loaded_args[key]
            except KeyError:
                pass
        return init_args
    
    @classmethod
    def load(cls, load_path: str) -> 'InputBackbonePrior':
        load_parent_path = pathlib.Path(load_path)
        init_args = cls._load_prior_info_dict(load_parent_path.joinpath('input_prior_params.json'))
        prior = cls(**init_args, init_params=False)
        # input_prior_params.pkl is the file that actually matters
        params = torch.load(load_parent_path.joinpath('input_prior_params.pkl'), 
                            weights_only=False, map_location='cpu')
        prior.load_params(params)
        return prior
    
    def _split_into_patches(self, raw_data: torch.Tensor) -> list[torch.Tensor]:
        """Split the input data into patches of size division_size."""
        if self.division_size is None:
            return [raw_data]
        patches = []
        for i in range(0, raw_data.shape[2], self.division_size):
            for j in range(0, raw_data.shape[3], self.division_size):
                patch = raw_data[:, :, i:i+self.division_size, j:j+self.division_size]
                patches.append(patch)
        return patches

    def inverse_dict(self, raw_data: torch.Tensor) -> list[dict[str, torch.Tensor]]:
        """Inverse the raw data to a list of dictionaries containing latent encodings."""
        patches = self._split_into_patches(raw_data)
        latent_encodings = []
        for patch in patches:
            patch_prep = self.input_prep(patch)
            raw_latent = self.fext(patch_prep)
            reduced_latent = self.fred(raw_latent, return_dict=True)
            latent_encodings.append(reduced_latent)
        return latent_encodings
    
    def flatten_dicts_into_tensor(self, latent_dicts: list[dict[str, torch.Tensor]]) -> torch.Tensor:
        """Flatten the list of dictionaries into a single tensor."""
        flattend_dict = dict()
        for key in latent_dicts[0].keys():
            flattend_dict[key] = torch.cat([d[key].flatten(start_dim=1) for d in latent_dicts], dim=1)
        return self.fred.flatten_feats(flattend_dict)
    
    def inverse(self, raw_data: torch.Tensor, return_dict: bool = False
                ) -> torch.Tensor | list[dict[str, torch.Tensor]]:
        reduced_feats_dict = self.inverse_dict(raw_data)
        if return_dict:
            return reduced_feats_dict
        reduced_latent = self.flatten_dicts_into_tensor(reduced_feats_dict)
        return reduced_latent
    
    def estimate_mi(self, 
                    dataloader: tudata.DataLoader, 
                    image_size: int,
                    return_reference_value: bool = False,
                    cfg: mi.MIEstimatorConfig = None,
                    only_label: int = None,
                    samples_num: int = None,
                    truncate: int = None,
                    logger=None,
                    ) -> tuple[float, float]:
        '''Estimate the mutual information between x and y and return the mean and std of the estimate.
        If return_reference_value is True, return the reference value.
        '''
        if cfg is None:
            cfg = mi.MIEstimatorConfig()

        # data collecting
        if self.fcfg.model_name == 'yamnet':
            prep = feats.utils.create_infer_transform(feats.PretrainInfo('resnet50', None, 128, 3, 
                                                                         (0.5, 0.5, 0.5), (0.5, 0.5, 0.5)))
        else:
            prep = feats.utils.create_infer_transform(self.fcfg)
        downscale = transforms.Resize(image_size)
        x_prep = lambda x : downscale(prep(x))

        if truncate:
            y_f = lambda x: self.inverse(x)[:, :truncate]
            logger.info(f"Truncate y to {truncate} dimensions.")
        else:
            y_f = lambda x: self.inverse(x)
            
        if self.fcfg.model_name == 'yamnet':
            y_norm = 0.5, 0.5
        else:
            y_norm = (np.mean(self.fcfg.mean), np.mean(self.fcfg.std)) # take average

        if logger:
            logger.info(f"y_norm: {y_norm}")

        x, y = mi.MIEstimator.generate_data(dataloader, x_prep, y_f, only_label, samples_num, y_norm)
        if logger:
            logger.info(f"x shape: {x.shape}, y shape: {y.shape if y is not None else None}")
        # Mutual information estimator
        estimator = mi.MIEstimator(cfg, x.shape[1], y.shape[1])
        if return_reference_value:
            return estimator.estimate_baseline(x, logger)
        else:
            return estimator.estimate(x, y, logger)

class OutputSoftmaxPrior(OutputPrior):
    """Output generative prior using softmax function."""
    mod_name: str = 'output_softmax_prior'
    def __init__(self, num_classes: int, **kwargs):
        """Initialize the prior.

        Args:
            num_classes (int): Number of classes.
        """        
        super().__init__(**kwargs)
        self.num_classes = num_classes
        self.softmax = torch.nn.Softmax(dim=-1)
        self.log_softmax = torch.nn.LogSoftmax(dim=-1)
        self.works_on = torch.device('cpu')

    def latent_dim(self) -> int:
        return self.num_classes
    
    def str_dict(self) -> dict[str, Any]:
        return {'num_classes': self.num_classes}
    
    def notation_str(self):
        return 'softmax_{}'.format(self.num_classes)
    
    def device(self) -> torch.device:
        return self.works_on
    
    def cuda(self):
        self.works_on = torch.device('cuda')
        self.softmax.to(self.works_on)
        self.log_softmax.to(self.works_on)

    def cpu(self):
        self.works_on = torch.device('cpu')
        self.softmax.to(self.works_on)
        self.log_softmax.to(self.works_on)

    def params(self) -> dict[str, Any]:
        return {'num_classes': self.num_classes}
    
    def load_params(self, params: dict[str, Any]):
        self.num_classes = params['num_classes']

    def save(self, save_path: str):
        save_parent_path = pathlib.Path(save_path)
        if not save_parent_path.exists():
            save_parent_path.mkdir(parents=True)
        json_path = save_parent_path.joinpath('output_prior_params.json')
        with open(json_path, 'w') as f:
            json.dump(self.params(), f, indent=4)

    @classmethod
    def load(cls, load_path: str) -> 'OutputSoftmaxPrior':
        load_parent_path = pathlib.Path(load_path)
        with open(load_parent_path.joinpath('output_prior_params.json')) as jsonf:
            prior_info = json.load(jsonf)
        prior = cls(prior_info['num_classes'])
        return prior
    
    def generate(self, latent_encodings: torch.Tensor, 
                 log_prob: bool = False,
                 temperature: float = 1) -> torch.Tensor:
        if log_prob:
            return self.log_softmax(latent_encodings / temperature)
        else:
            return self.softmax(latent_encodings / temperature)
    
