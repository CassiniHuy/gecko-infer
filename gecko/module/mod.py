from abc import ABC, abstractmethod
from typing import Any
from torch import device

class GeckoModule(ABC):
    '''Base class for all gecko modules.'''    
    mod_name: str = 'gecko_module'
    @abstractmethod
    def str_dict(self) -> dict[str, Any]:
        '''Return the string dictionary of the module.'''
        pass
    
    @abstractmethod
    def notation_str(self) -> str:
        '''Return the notation string of the module.'''
        pass

    @abstractmethod
    def save(self, path: str) -> None:
        '''Save the module to the path.'''
        pass

    @classmethod
    @abstractmethod
    def load(cls, path: str) -> 'GeckoModule':
        '''Load the module from the path.'''
        pass
    
    @abstractmethod
    def device(self) -> device:
        """Return the device of the prior."""
        raise NotImplementedError
    
    @abstractmethod
    def cuda(self):
        """Move the prior to the GPU."""
        raise NotImplementedError
    
    @abstractmethod
    def cpu(self):
        """Move the prior to the CPU."""
        raise NotImplementedError
    