import torch
import torch.nn.functional as torchf
from torch import Tensor
from typing import Callable

from . import module as gmod
from . import utils as gutils

def celoss_forward(images: Tensor, targets: Tensor, 
                   x_prior: gmod.InputPrior, 
                   y_prior: gmod.OutputPrior, 
                   latent_model: gmod.LatentModel) -> tuple[Tensor, Tensor]:
    '''Compute the log-softmax and cross-entropy loss of the model.

    Args:
        images (Tensor): The input images.
        targets (Tensor): The target labels.
        x_prior (gmod.InputPrior): The input prior.
        y_prior (gmod.OutputPrior): The output prior.
        latent_model (gmod.LatentModel): The latent model.

    Returns:
        tuple[Tensor, Tensor]: The log-softmax and cross-entropy
            loss of the model.
    '''
    y_logprobs = gutils.pipeline_infer(images, x_prior, y_prior, latent_model, False, True)
    loss: torch.Tensor = torchf.nll_loss(y_logprobs, targets)
    return y_logprobs, loss

def distill_loss_forward(images: Tensor, targets: Tensor,  
                         x_prior: gmod.InputPrior, 
                         y_prior: gmod.OutputPrior, 
                         latent_model: gmod.LatentModel,
                         teacher: Callable[[Tensor], Tensor],
                         temperature: float = 4,
                         cel_weight: float = 0.1) -> tuple[Tensor, Tensor, tuple[Tensor, Tensor]]:
    '''Compute the log-softmax and distillation loss of the model.

    Args:
        images (Tensor): The input images.
        targets (Tensor): The target labels.
        x_prior (gmod.InputPrior): The input prior.
        y_prior (gmod.OutputPrior): The output prior.
        latent_model (gmod.LatentModel): The latent model.
        teacher (Callable[[Tensor], Tensor]): The teacher model which output logits.
        temperature (float, optional): The temperature of the distillation. Defaults to 1.
        cel_weight (float, optional): The weight of the cross-entropy loss. Defaults to 0.1.

    Returns:
        tuple[Tensor, Tensor, tuple[Tensor, Tensor]]: The log-softmax, total loss, and
            the distillation and cross-entropy loss of the model.
    '''
    p_logprobs = gutils.pipeline_infer(images, x_prior, y_prior, latent_model, False, True, temperature)
    q_probs = torchf.softmax(teacher(images) / temperature, dim=-1).detach()
    teach_loss: torch.Tensor = torchf.kl_div(p_logprobs, q_probs, reduction='batchmean') * (temperature ** 2)
    cel_loss: torch.Tensor = torchf.nll_loss(p_logprobs, targets)
    loss: torch.Tensor = cel_loss * cel_weight + teach_loss * (1 - cel_weight)
    return p_logprobs, loss, (teach_loss, cel_loss)