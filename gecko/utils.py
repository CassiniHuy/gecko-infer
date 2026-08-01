import datetime, pathlib, json
import numpy as np
import torch
import torchvision.transforms.v2 as transforms

from torch import Tensor
from tqdm import tqdm
from typing import Callable

from . import data
from . import module as gmod
from .wrapper import ModuleWrapper
from . import hparams


# * Tensor tool funcs
def refine_augment_for_task(hps: hparams.LatentModelTrainHPs, task: str) -> hparams.LatentModelTrainHPs:
    # avoid augmentation for medical images
    if task in ['bloodmnist', 'organsmnist', 'pathmnist', 'pneumoniamnist', 'octmnist', 'dermamnist', 'breastmnist', 'fsdd']:
        hps.use_augmentation = False
    return hps

def get_augment_transform(input_size: int, pad_proportion: float, padding_mode: str, vertical_flip: bool = False) -> transforms.Compose:
    transforms_list = [
        transforms.ToImage(),
        transforms.RandomCrop(input_size, 
                              padding=int(pad_proportion*input_size), 
                              pad_if_needed=True,
                              padding_mode=padding_mode),
        transforms.RandomHorizontalFlip(),
    ]
    if vertical_flip:
        transforms_list.append(transforms.RandomVerticalFlip())
    aug_prep = transforms.Compose(transforms_list)
    return aug_prep

# * non-tensor tool funcs
def timestamp() -> str:
    return datetime.datetime.now().strftime(r'%Y-%m-%d_%H-%M-%S')

def save_to_npy(tensor: Tensor, file_path: str):
    file = pathlib.Path(file_path)
    file.parent.mkdir(parents=True, exist_ok=True)
    np.save(file, tensor.detach().cpu().numpy().astype(np.float64))

# * pipeline tool funcs
def create_latent_model(model_type: str, 
                        x_prior: gmod.InputBackbonePrior, 
                        y_prior: gmod.OutputSoftmaxPrior, 
                        **kwargs) -> gmod.LatentModel:
    latent_hps = {'hidden_dims': kwargs.get('hidden_dims', ()),
                  'reduced_size': x_prior.reduced_size,
                  'attention_num': kwargs.get('attention_num', None),
                  'temperature': kwargs.get('temperature', .5),
                  'temperature_decay': kwargs.get('temperature_decay', False),
                  'temperature_decay_base': kwargs.get('temperature_decay_base', 0.8),
                  'temperature_min': kwargs.get('temperature_min', 0.05),
                  'use_feature_mask': kwargs.get('use_feature_mask', False),
                  'layer_wise_mask': kwargs.get('layer_wise_mask', True),}
    return gmod.create_latent_model(model_type, x_prior.latent_dim(), y_prior.latent_dim(), **latent_hps)

def create_pipeline(backbone: str,
                    reduce_method: str,
                    reduced_size: int,
                    only_spatial_dim: bool,
                    n_class: int,
                    model_type: str,
                    final_feat_only: bool=False,
                    division_size: int = None,
                    **kwargs) -> tuple[gmod.InputBackbonePrior, gmod.OutputSoftmaxPrior, gmod.LatentModel]:
    x_prior = gmod.InputBackbonePrior(backbone, reduce_method, reduced_size, only_spatial_dim, final_feat_only, division_size)
    y_prior = gmod.OutputSoftmaxPrior(n_class)
    latent_model = create_latent_model(model_type, x_prior, y_prior, **kwargs)
    return x_prior, y_prior, latent_model

def save_pipeline(path: str,
                  x_prior: gmod.GenerativePrior, 
                  y_prior: gmod.GenerativePrior, 
                  latent_model: gmod.LatentModel,
                  suffix: int | None = None):
    root = pathlib.Path(path)
    x_prior_path = root.joinpath('x_prior')
    y_prior_path = root.joinpath('y_prior')
    latent_model_path = root.joinpath(f'latent_model{f"-{suffix}" if suffix else ""}')
    types_path = root.joinpath('gecko_types.json')
    x_prior.save(x_prior_path)
    y_prior.save(y_prior_path)
    latent_model.save(latent_model_path)
    type_dict = dict(x_prior_type=x_prior.__class__.__name__, 
                     y_prior_type=y_prior.__class__.__name__, 
                     latent_model_type=latent_model.__class__.__name__)
    with open(types_path, 'w') as f:
        json.dump(type_dict, f, indent=4)

def load_pipeline(path: str, load_latent_weights: bool = True
                  ) -> tuple[gmod.GenerativePrior, gmod.GenerativePrior, gmod.LatentModel]:
    root = pathlib.Path(path)
    try:
        with open(root.joinpath('gecko_types.json'), 'r') as f:
            gecko_types = json.load(f)
    except FileNotFoundError:
        with open(root.joinpath('hps.json'), 'r') as f:
            gecko_types = json.load(f)
    x_prior = getattr(gmod.priors, gecko_types['x_prior_type']).load(root.joinpath('x_prior'))
    y_prior = getattr(gmod.priors, gecko_types['y_prior_type']).load(root.joinpath('y_prior'))
    latent_model = getattr(gmod.latent, gecko_types['latent_model_type']).load(list(root.glob('latent_model*'))[0], load_latent_weights)
    return x_prior, y_prior, latent_model

def pipeline_infer(x: Tensor,
                   x_prior: gmod.InputPrior, 
                   y_prior: gmod.OutputPrior, 
                   latent_model: gmod.LogitsModel,
                   compact_logits: bool = True,
                   log_prob: bool = False,
                   temperature: float = 1,) -> Tensor:
    with torch.no_grad():
        x_latent = x_prior.inverse(x)
    y_latent = latent_model(x_latent, compact_logits)
    y = y_prior.generate(y_latent, log_prob, temperature)
    return y

# * pipelines of different priors
def create_tl_pipeline(backbone: str,
                       n_class: int,
                       model_type: str,
                       **kwargs
                       ) -> tuple[gmod.InputBackbonePrior, gmod.OutputSoftmaxPrior, gmod.LatentModel]:
    x_prior = gmod.InputBackbonePrior(backbone, 'identity', -1, False, final_feat_only=True)
    y_prior = gmod.OutputSoftmaxPrior(n_class)
    cfg = hparams.GeckoConfig(n_class=n_class, model_type=model_type, 
                              use_feature_mask=False, layer_wise_mask=False, **kwargs)
    latent_model = create_latent_model(x_prior=x_prior, y_prior=y_prior, **vars(cfg))
    return x_prior, y_prior, latent_model

def create_noninfo_pipeline(n_class: int, input_size: int, input_channel: int, model_type: str, **kwargs,
                            ) -> tuple[gmod.OutputSoftmaxPrior, gmod.OutputSoftmaxPrior, gmod.LatentModel]:
    y_prior = gmod.OutputSoftmaxPrior(n_class)
    x_prior = gmod.InputNoninfoPrior(input_size, input_channel,
                                            (0.4914, 0.4822, 0.4465), (0.2023, 0.1994, 0.2010))
    latent = create_latent_model(model_type, x_prior, y_prior, **kwargs)
    return x_prior, y_prior, latent

# * evaluation tool funcs
def calculate_acc(preds: list[int] | Tensor, truths: list[int] | Tensor) -> float:
    if isinstance(preds, list):
        preds = torch.tensor(preds)
    if isinstance(truths, list):
        truths = torch.tensor(truths)
    return torch.eq(preds.reshape(-1), truths.reshape(-1)).float().mean().item()

@torch.no_grad()
def evaluate_model(task_name: str, 
             batch: int,
             model: Callable[[Tensor], Tensor]
             ) -> float:
    """Evaluate a callable model on test split. Note that the model should receive uint8/byte data type.
    """
    testset = data.load_dataset(task_name, train=False)
    test_loader = data.utils.dataloader(
        testset, batch, shuffle=False, pin_memory=False)
    n_steps = len(test_loader)
    progress = tqdm(test_loader)
    preds, truths = list(), list()
    for i_step, (images, targets) in enumerate(progress):
        # Inference
        images, targets = images.cuda(), targets.cuda()
        outputs = model(images)
        # Compute Metric
        preds.extend(torch.argmax(outputs, dim=1).cpu().reshape(-1).numpy().tolist())
        truths.extend(targets.cpu().reshape(-1).numpy().tolist())
        realtime_acc = calculate_acc(preds, truths)
        progress.set_description('Test: Step {0}/{1} Acc: {2:.4f} Num: {3}'.format(
            i_step, n_steps, realtime_acc, len(truths)))
    overall_acc = calculate_acc(preds, truths)
    return overall_acc

@torch.no_grad()
def evaluate(task_name: str, 
             batch: int,
             x_prior: gmod.GenerativePrior, 
             y_prior: gmod.GenerativePrior, 
             latent_model: gmod.LatentModel,
             ) -> float:
    """Evaluate the gecko pipeline on test split
    """
    infer_func = lambda images: pipeline_infer(images, x_prior, y_prior, latent_model, True)
    return evaluate_model(task_name, batch, infer_func)

# * gecko as module
def gecko_to_module(x_prior: gmod.InputPrior, 
                    y_prior: gmod.OutputPrior, 
                    latent_model: gmod.LatentModel, 
                    task_image_size: int,
                    xprior_grad: bool = False,
                    ) -> tuple[ModuleWrapper, int, float, float]:
    x_prior.cuda()
    model = ModuleWrapper(x_prior, y_prior, latent_model, xprior_grad)
    input_size, input_mean, input_std = task_image_size, 0., 1.
    return model, input_size, input_mean, input_std

def load_gecko_like_model(path: str, task_image_size: int, xprior_grad: bool = False
                          ) -> tuple[ModuleWrapper, int, float, float]:
    xprior, yprior, latent = load_pipeline(path)
    return gecko_to_module(xprior, yprior, latent, task_image_size, xprior_grad)