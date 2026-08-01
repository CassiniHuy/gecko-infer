import pathlib, json
import torch
from torch import nn, Tensor
from thop import profile, clever_format
from typing import Any, Callable
from .mod import GeckoModule


class FeatureAttention(nn.Module):
    '''Level-wise Feature Attention.'''
    def __init__(self, input_dim: int, reduced_size: int | None = None, attention_num: int = 1, 
                 temperature: float = 0.5):
        super().__init__()
        self.input_dim = input_dim
        self.reduced_size = reduced_size
        self.attention_num = attention_num
        self.temperature = temperature
        self._init_params()
        assert self.reduced_size is not None

    def _init_params(self):
        # * Init attention weights
        if self.reduced_size is None:
            self.reduced_size = self.input_dim
        assert self.input_dim % self.reduced_size == 0, 'Input dim must be divisible by reduced_size'
        self.attn_raw_weights = nn.ParameterList([nn.Parameter(torch.randn(self._layer_num)) 
                                                    for _ in range(self.attention_num)])

    @property
    def _layer_num(self) -> int:
        assert self.reduced_size is not None
        return self.input_dim // self.reduced_size

    @property
    def _mlp_input_dim(self) -> int:
        '''Return the input dimension of the MLP.'''
        assert self.reduced_size is not None
        return self.reduced_size * self.attention_num
    
    def attention_weights(self) -> list[Tensor]:
        '''Return the attention weights of the model.'''
        weights = []
        for raw_weight in self.attn_raw_weights:
            raw_weight = raw_weight / self.temperature
            attn_weight = torch.nn.functional.softmax(raw_weight, dim=-1)
            weights.append(attn_weight)
        return weights
    
    def _attn_forward(self, x: tuple[Tensor,...]) -> Tensor:
        '''Forward pass of the attention.
        input x: [[B, Lr], [B, Lr], ...] of length len(feats_len)
        output: [B, Lr*attention_num]
        '''
        attention_weights = self.attention_weights()
        if len(self.attn_raw_weights) == 0:
            raise RuntimeError('Attention weights are not initialized.')
        # raw_weight = [raw_weight0, raw_weight1, ...] of length attention_num
        # raw_weight_i = [len(feats_len)]
        # for each raw_weight_i:
        #    x -> [B, Lr]: raw_weight_i_0 * x0 + raw_weight_i_1 * x1 + ...
        # Note that each xi is a vector
        attn_feats = []
        for attn_weight in attention_weights:
            weighted_feats = [attn_weight[i] * x[i] for i in range(len(x))]
            # sum up all feats into one vector
            attn_feats.append(torch.stack(weighted_feats, dim=1).sum(dim=1))
        return torch.cat(attn_feats, dim=1)
        
    def forward(self, x: Tensor) -> Tensor:
        '''Forward pass of the model.'''
        assert self.reduced_size is not None
        x_split_lens = [self.reduced_size,] * self._layer_num
        x_splits = torch.split(x, x_split_lens, dim=1)
        x = self._attn_forward(x_splits)
        return x
    
    def to_matrix(self) -> torch.Tensor:
        """
        Return the matrix M of shape [attn_layer_out_dim, layer_in_dim] 
        such that for any input x of shape [batch, layer_in_dim], 
        feature_attention_layer(x) is equivalent to torch.matmul(x, M.permute(1, 0)).
        
        The matrix M has shape (attention_num * reduced_size, input_dim) and is constructed
        as block rows, where each block row for an attention head is:
            [w0 * I, w1 * I, ..., w_{k-1} * I]
        with the softmax weights w0, ..., w_{k-1} computed from the corresponding raw weights.
        """
        # Retrieve the softmax-normalized attention weights.
        # Each weight tensor has shape (k,), where k = input_dim / reduced_size.
        attn_weights = self.attention_weights()  # list of tensors
        # Get dimensions from the layer.
        reduced_size = self.reduced_size
        assert reduced_size is not None
        n_layers = self._layer_num  # number of feature splits
        attention_num = self.attention_num
        input_dim = self.input_dim
        # Initialize the matrix M with zeros.
        # M will have shape (attention_num * reduced_size, input_dim)
        M = torch.zeros(attention_num * reduced_size, input_dim, device=attn_weights[0].device)
        # Build each block row corresponding to an attention head.
        for j, weights in enumerate(attn_weights):
            # Each attention head contributes a block row from row index j*reduced_size to (j+1)*reduced_size.
            for i in range(n_layers):
                # Determine the columns corresponding to the i-th feature split.
                col_start = i * reduced_size
                col_end = (i + 1) * reduced_size
                # The block is the identity matrix scaled by the softmax weight.
                M[j * reduced_size:(j + 1) * reduced_size, col_start:col_end] = weights[i] * torch.eye(reduced_size, device=M.device)
        return M # [attn_layer_out_dim, layer_in_dim]
    
    def fuse_into_linear(self, linear: nn.Linear) -> nn.Linear:
        '''
        Given a linear layer with input channel of attn_layer_out_dim,
        fuse the feature attention module into it and return a new linear layer with input dimension layer_in_dim
        '''
        # Get the matrix M from the feature attention layer.
        attn_m = self.to_matrix()  # [attn_layer_out_dim, layer_in_dim]
        # Get the weight matrix W from the linear layer.
        linear_w = linear.weight  # [out_channels, attn_layer_out_dim]
        # Get the bias vector b from the linear layer.
        linear_b = linear.bias  # [out_channels]
        # Compute the new weight matrix W' as the product of M and W.
        new_weight = torch.matmul(linear_w, attn_m)  # [out_channels, layer_in_dim]
        # Create a new linear layer with the new weight matrix and the same bias.
        new_linear = nn.Linear(attn_m.shape[1], linear_w.shape[0])
        new_linear.weight = nn.Parameter(new_weight)
        new_linear.bias = nn.Parameter(linear_b)
        # Return the new linear layer.
        return new_linear


class FeatureMask(nn.Module):
    '''Level-wise Feature Attention.'''
    def __init__(self, input_dim: int, layer_wise: bool = True, reduced_size: int | None = None):
        super().__init__()
        self.input_dim = input_dim
        self.layer_wise = layer_wise
        self.reduced_size = reduced_size
        self._init_params()

    def _init_params(self):
        #* init mask
        if self.layer_wise:
            assert self.reduced_size is not None, 'reduced_size must be specified if layer_wise is True'
            assert self.input_dim % self.reduced_size == 0, 'Input dim must be divisible by reduced_size'
            self.mask_raw_weights = nn.Parameter(torch.randn(self._layer_num))
        else:
            self.mask_raw_weights = nn.Parameter(torch.randn(self.input_dim))
    
    @property
    def _layer_num(self) -> int:
        assert self.reduced_size is not None, 'reduced_size must be specified'
        return self.input_dim // self.reduced_size
    
    def masks(self) -> Tensor:
        '''Return the attention masks in [0, 1] of the model.'''
        assert self.reduced_size is not None, 'reduced_size must be specified'
        if self.layer_wise:
            mask = torch.sigmoid(self.mask_raw_weights)
            mask = torch.repeat_interleave(mask, self.reduced_size, dim=0)
            mask = mask.view(self.input_dim)
        else:
            mask = torch.nn.functional.sigmoid(self.mask_raw_weights)
        return mask
    
    def forward(self, x: Tensor) -> Tensor:
        '''Forward pass of the model.'''
        #* get the mask
        mask = self.masks()
        #* apply the mask
        x = x * mask
        return x
    
    def fuse_into_linear(self, linear: nn.Linear) -> nn.Linear:
        '''
        fuse two linear operation into one,
        Given a linear layer with input channel of input_dim,
        fuse the feature attention module into it and return a new linear layer
        '''
        #* get the mask
        mask = self.masks()  # [input_dim]
        #* get the weight matrix W from the linear layer.
        linear_w = linear.weight  # [out_channels, input_dim]
        #* get the bias vector b from the linear layer.
        linear_b = linear.bias  # [out_channels]
        #* compute the new weight matrix W' as the product of M and W.
        new_weight = linear_w * mask  # [out_channels, input_dim]
        #* create a new linear layer with the new weight matrix and the same bias.
        new_linear = nn.Linear(self.input_dim, linear_w.shape[0])
        new_linear.weight = nn.Parameter(new_weight)
        new_linear.bias = nn.Parameter(linear_b)
        #* return the new linear layer.
        return new_linear


class LatentModel(GeckoModule, nn.Module):
    '''Latent model works in latent spaces.'''
    mod_name: str = 'latent_model'
    def __init__(self, input_dim: int, output_dim: int, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.input_dim = input_dim
        self.output_dim = output_dim
        self.macs: int | None = None
        self.params: int | None = None

    def get_macs_nd_params(self, format: bool = False) -> tuple[int | str, int | str]:
        '''Return the number of MACs and parameters of the model.'''
        if self.macs is None or self.params is None:
            items = profile(self, inputs=(torch.randn(1, self.input_dim).to(self.device()),))
            if len(items) == 2:
                self.macs, self.params = items
            else:
                raise RuntimeError('Profile failed, please check the model.')
        if format:
            return clever_format((self.macs, self.params))
        assert (isinstance(self.macs, int) and isinstance(self.params, int)) or \
               (isinstance(self.macs, str) and isinstance(self.params, str)), \
               'MACs and params must be both int or both str.'
        return self.macs, self.params 
    
    def str_dict(self) -> dict[str, Any]:
        '''Return the string dictionary of the model.'''
        return {'input_dim': self.input_dim, 'output_dim': self.output_dim}

    def device(self) -> torch.device:
        '''Return the device of the model.'''
        return next(self.parameters()).device
    
    def cuda(self):
        """Move the prior to the GPU."""
        self.to('cuda')
    
    def cpu(self):
        """Move the prior to the CPU."""
        self.to('cpu')
    
    def save(self, path: str) -> None:
        '''Save the model to the path.'''
        root_path = pathlib.Path(path)
        root_path.mkdir(parents=True, exist_ok=True)
        json_path = root_path.joinpath('latent_model.json')
        json_dict = self.str_dict()
        with open(json_path, 'w') as json_file:
            json.dump(json_dict, json_file, indent=4)
        weight_path = root_path.joinpath('latent_model.pth')
        torch.save(self.state_dict(), weight_path)

    @classmethod
    def load(cls, path: str, load_weights: bool = True) -> 'LatentModel':
        '''Load the model from the path.'''
        root_path = pathlib.Path(path)
        json_path = root_path.joinpath('latent_model.json')
        with open(json_path, 'r') as json_file:
            json_dict = json.load(json_file)
        weight_path = root_path.joinpath('latent_model.pth')
        model = cls(**json_dict)
        if load_weights:
            model.load_state_dict(torch.load(weight_path, weights_only=True), strict=False)
        return model


class LogitsModel(LatentModel):
    '''Latent model that outputs logits.'''
    mod_name: str = 'logits_model'
    @classmethod
    def centered_log_ratio(cls, logits: torch.Tensor) -> torch.Tensor:
        logits_mean = logits.mean(dim=-1)
        logits_compact = logits - logits_mean.unsqueeze(-1)
        return logits_compact
    
    def __call__(self, x: Tensor, compact_logits: bool = True) -> Tensor:
        '''Forward pass of the model.'''
        logits = self.forward(x)
        if compact_logits:
            return self.centered_log_ratio(logits)
        return logits


class FeatureAttentionMLP(LogitsModel):
    '''MLP model with square activation function.
    To enable Hierarchical Feature Attention, you should specify both reduced_size and attention_num.
    '''
    mod_name: str = 'mlp'
    def __init__(self, input_dim: int, output_dim: int, hidden_dims: list[int], 
                 activation: Callable[[Tensor], Tensor], reduced_size: int | None = None,
                 attention_num: int | None = None, temperature: float = 0.5,
                 temperature_decay: bool = False, temperature_decay_base: float = 0.8,
                    temperature_min: float = 0.05,
                 use_feature_mask: bool = False, layer_wise_mask: bool = True,
                 *args, **kwargs):
        super().__init__(input_dim, output_dim, *args, **kwargs)
        self.hidden_dims = hidden_dims
        self.activation = activation
        self.reduced_size = reduced_size
        self.attention_num = attention_num
        self.temperature = temperature
        self.temperature_decay = temperature_decay
        self.temperature_decay_base = temperature_decay_base
        self.temperature_min = temperature_min
        self.use_feature_mask = use_feature_mask
        self.layer_wise_mask = layer_wise_mask
        self._realtime_temperature = self.temperature
        # init layers
        self.feature_mask = None
        self.feature_attention = None
        self._first_fc_input_dim = self.input_dim
        self._init_feat_prep_layers()
        self._init_regular_layers()
    
    def update_state(self):
        if self.attention_num and self.temperature_decay:
            self._realtime_temperature = max(self.temperature * self.temperature_decay_base, self.temperature_min)
    
    def _init_feat_prep_layers(self):
        #* init feature mask
        if self.use_feature_mask:
            self.feature_mask = FeatureMask(self.input_dim, self.layer_wise_mask, self.reduced_size)
        #* init feature attention
        if self.attention_num is not None:
            assert self.reduced_size is not None, 'reduced_size must be specified if attention_num is specified'
            assert self.temperature > 0, 'temperature must be positive'
            self.feature_attention = FeatureAttention(self.input_dim, self.reduced_size, 
                                                      self.attention_num, self.temperature)
            self._first_fc_input_dim = self.feature_attention._mlp_input_dim
    
    def _init_regular_layers(self):
        #* init linear layers
        if len(self.hidden_dims) == 0:
            self.fcs: nn.ModuleList = nn.ModuleList([nn.Linear(self._first_fc_input_dim, self.output_dim)])
        else:
            latent_dims = [self._first_fc_input_dim] + self.hidden_dims + [self.output_dim]
            self.fcs: nn.ModuleList = nn.ModuleList([nn.Linear(latent_dims[i], latent_dims[i+1]) 
                                            for i in range(len(latent_dims) - 1)])

    def forward(self, x: Tensor) -> Tensor:
        '''Forward pass of the model.'''
        if self.feature_mask is not None:
            x = self.feature_mask(x)
        if self.feature_attention is not None:
            x = self.feature_attention(x)
        for fc in self.fcs[:-1]:
            x = self.activation(fc(x))
        return self.fcs[-1](x)
    
    def str_dict(self) -> dict[str, Any]:
        '''Return the string dictionary of the model.'''
        param_dict = {'hidden_dims': self.hidden_dims,
                      'reduced_size': self.reduced_size,
                      'attention_num': self.attention_num,
                      'temperature': self.temperature,
                      'temperature_decay': self.temperature_decay,
                      'temperature_decay_base': self.temperature_decay_base,
                      'temperature_min': self.temperature_min,
                      'use_feature_mask': self.use_feature_mask,
                      'layer_wise_mask': self.layer_wise_mask}
        param_dict.update(super().str_dict())
        return param_dict
    
    def notation_str(self) -> str:
        '''Return the notation string of the model.'''
        notation_splits = [self.mod_name, str(self.input_dim)]
        if self.feature_attention is not None:
            notation_splits.append(f'attn_{self.feature_attention._mlp_input_dim}')
        for fc in self.fcs:
            notation_splits.append(str(fc.out_features))
        return "_".join(notation_splits)
    

class SquareMLP(FeatureAttentionMLP):
    '''MLP model with square activation function.'''
    mod_name = 'square_mlp'
    def __init__(self, input_dim: int, output_dim: int, hidden_dims: list[int], *args, **kwargs):
        super().__init__(input_dim, output_dim, hidden_dims, torch.square, *args, **kwargs)    


class ReluMLP(FeatureAttentionMLP):
    '''MLP model with ReLU activation function.'''
    mod_name: str = 'relu_mlp'
    def __init__(self, input_dim: int, output_dim: int, hidden_dims: list[int], *args, **kwargs):
        super().__init__(input_dim, output_dim, hidden_dims, torch.nn.functional.relu, *args, **kwargs)
    

def relu_poly(x: Tensor):
    return 0.0131555717886246 * torch.square(x) + 0.499999999964823 * x

class ReluApproxMLP(FeatureAttentionMLP):
    '''MLP model with Approximated ReLU activation function.'''
    mod_name: str = 'relu_approx_mlp'
    def __init__(self, input_dim: int, output_dim: int, hidden_dims: list[int], *args, **kwargs):
        super().__init__(input_dim, output_dim, hidden_dims, relu_poly, *args, **kwargs)

class ReLuApproxConvMLP(FeatureAttentionMLP):
    '''ConvMLP model with Approximated ReLU activation function.'''
    mod_name: str = 'relu_approx_conv_mlp'
    def __init__(self, input_dim: int, output_dim: int, hidden_dims: list[int], 
                 conv_filters: list[int] = [32, 16, 8], 
                 *args, **kwargs):
        self.conv_filters = conv_filters
        super().__init__(input_dim, output_dim, hidden_dims, relu_poly, *args, **kwargs)
    
    def _init_regular_layers(self):
        #* init conv layers
        assert len(self.conv_filters) > 0, 'conv_filters must be specified for ReLuApproxConvMLP'
        conv_dims = [1] + self.conv_filters
        self.convs: nn.ModuleList = nn.ModuleList([nn.Conv1d(conv_dims[i], conv_dims[i+1], kernel_size=7, stride=2)
                                            for i in range(len(conv_dims) - 1)])
        self._first_fc_input_dim = None
        #* init linear layers
        if len(self.hidden_dims) == 0:
            self.fcs: nn.ModuleList = nn.ModuleList([nn.LazyLinear(self.output_dim)])
        else:
            first_layer = nn.LazyLinear(self.hidden_dims[0])
            latent_dims = self.hidden_dims + [self.output_dim]
            self.fcs: nn.ModuleList = nn.ModuleList([nn.Linear(latent_dims[i], latent_dims[i+1]) 
                                            for i in range(len(latent_dims) - 1)])
            self.fcs = nn.ModuleList([first_layer, *self.fcs])

    def forward(self, x: Tensor) -> Tensor:
        '''Forward pass of the model.'''
        if self.feature_mask is not None:
            x = self.feature_mask(x)
        if self.feature_attention is not None:
            x = self.feature_attention(x)
        #* apply conv layers
        x = x.unsqueeze(1)
        for conv in self.convs:
            x = self.activation(conv(x))
        #* flatten
        x = x.flatten(start_dim=1)
        #* apply linear layers
        for fc in self.fcs[:-1]:
            x = self.activation(fc(x))
        return self.fcs[-1](x)
    
    def str_dict(self) -> dict[str, Any]:
        '''Return the string dictionary of the model.'''
        param_dict = {'conv_filters': self.conv_filters}
        param_dict.update(super().str_dict())
        return param_dict
    
    def notation_str(self) -> str:
        '''Return the notation string of the model.'''
        notation_splits = [self.mod_name, str(self.input_dim)]
        if self.feature_attention is not None:
            notation_splits.append(f'attn_{self.feature_attention._mlp_input_dim}')
        for conv in self.convs:
            notation_splits.append(str(conv.out_channels))
        notation_splits.append('fc')
        notation_splits.append(str(self.fcs[0].in_features))
        for fc in self.fcs:
            notation_splits.append(str(fc.out_features))
        return "_".join(notation_splits)

def create_latent_model(model_type: str, input_dim: int, output_dim: int, **kwargs) -> LatentModel:
    '''Create a latent model based on the configuration.'''
    # find the model class according to mod_name==model_type
    model_class = None
    for model_cls in FeatureAttentionMLP.__subclasses__(): # ! only consider FeatureAttentionMLP subclasses
        if model_cls.mod_name == model_type:
            model_class = model_cls
            break
    if model_class is None:
        raise ValueError('Model type {} not found.'.format(model_type))
    # create the model
    model = model_class(input_dim, output_dim, **kwargs)
    return model
