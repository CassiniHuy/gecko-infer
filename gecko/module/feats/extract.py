from operator import attrgetter
from torch import nn, Tensor
from torch.utils.hooks import RemovableHandle


class FeatExtractor():
    def __init__(self, 
                 model: nn.Module, 
                 return_layers: list[str],
                 return_output: bool=False):
        """Extract intermediate features from a model.

        Args:
            model (nn.Module): Model to extract features from.
            return_layers (list[str]): List of layer names to extract features from. 
            return_output (bool, optional): Whether to return the final output. Defaults to False.
        """        
        self.model: nn.Module = model
        self.return_layers: list[str] = return_layers
        self.return_output: bool = return_output
        self.hook()
    
    def _init_vars(self):
        self._handles: dict[str, RemovableHandle] = dict()
        self._feats: dict[str, Tensor] = dict()
        
    def _hook_callee_factory(self, 
                             layer_name: str, 
                             final_return: bool = False
                             ) -> callable:
        def _hook_callee(module, input, output):
            self._feats[layer_name] = output
            if final_return:
                raise StopIteration()
        return _hook_callee
    
    def hook(self):
        """Register forward hooks for the layers specified in return_layers.

        Raises:
            AttributeError: If the layer is not found in the model.
        """        
        self._init_vars()
        for layer_idx, layer_name in enumerate(self.return_layers):
            try:
                layer: nn.Module = attrgetter(layer_name)(self.model)
                stop_sign = (layer_idx==len(self.return_layers)-1) and self.return_output
                hook_callee = self._hook_callee_factory(layer_name, stop_sign)
                handle = layer.register_forward_hook(hook_callee)
            except AttributeError as e:
                raise RuntimeError(f'Layer {layer_name} not found')
            self._handles[layer_name] = handle
            
    def unhook(self):
        for _, handle in self._handles.items():
            handle.remove()
        self._init_vars()
        
    def __del__(self):
        self.unhook()
        
    def __call__(self, *args, **kwargs) -> dict[str, Tensor]:
        """Return a dict containg layer names and their corresponding features.

        Returns:
            dict[str, Tensor]: Dict containing layer names and their corresponding features.
        
        Raises:
            RuntimeError: If no hooks are registered.
        """        
        if len(self._handles) == 0:
            raise RuntimeError('No hooks registered. Please call hook() first.')
        self._feats = dict()
        output = None
        try:
            output = self.model(*args, **kwargs)
        except StopIteration:
            pass
        if self.return_output:
            return self._feats, output
        return self._feats
    
    def params_dict(self) -> dict[str, list[str] | nn.Module]:
        """Return a dict containing the configuration of the extractor.

        Returns:
            dict[str, list[str] | nn.Module]: Dict containing the configuration of the extractor.
        """        
        return {
            'return_layers': self.return_layers,
            'return_output': self.return_output,
            'model': self.model
        }
    
    def load_params_dict(self, config: dict):
        """Load the configuration of the extractor.

        Args:
            config (dict): Configuration of the extractor.
        """        
        self.return_layers = config['return_layers']
        self.return_output = config['return_output']
        self.model = config['model']
        self.hook()
    
    @classmethod
    def create_from_params_dict(cls, config: dict) -> 'FeatExtractor':
        """Create a FeatExtractor object from a configuration dict.

        Args:
            config (dict): Configuration of the extractor.

        Returns:
            FeatExtractor: FeatExtractor object.
        """        
        return cls(config['model'], config['return_layers'], config['return_output'])
