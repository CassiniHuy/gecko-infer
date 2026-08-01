from torch import nn, Tensor, no_grad
from . import module

class ModuleWrapper(nn.Module):
    def __init__(self,
                 x_prior: module.InputBackbonePrior,
                 y_prior: module.OutputSoftmaxPrior,
                 latent_model: module.LogitsModel,
                 xprior_grad: bool = False,
                 *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.x_prior = x_prior
        self.y_prior = y_prior
        self.latent_model = latent_model
        self.xprior_grad = xprior_grad

    def forward(self, x: Tensor) -> Tensor:
        if self.xprior_grad:
            x_latent = self.x_prior.inverse(x)
        else:
            with no_grad():
                x_latent = self.x_prior.inverse(x)
        y_logits = self.latent_model(x_latent, False)
        return y_logits
    
    def zero_grad(self, set_to_none = True):
        self.x_prior.fext.model.zero_grad()
        return super().zero_grad(set_to_none)