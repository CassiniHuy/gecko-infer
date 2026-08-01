import torch, timm
import torchvision.transforms.v2 as transforms
from torch.nn.utils import prune
from torch import nn
from typing import Callable

from gecko import data
from .cifar_resnet import ResNet18, ResNet34, ResNet50, ResNet101, ResNet152
from .ckpt_path import paths

#############################
# * Model types

cifar_models = { # CIFAR of 32x32 need custom models for baseline
    'resnet18': ResNet18,
    'resnet34': ResNet34,
    'resnet50': ResNet50,
    'resnet101': ResNet101,
    'resnet152': ResNet152
}

def get_baseline_model(task: str, name: str, pretrained: bool = False) -> torch.nn.Module:
    # ! pretrained is only valid for timm models
    if task == 'cifar10' and name in list(cifar_models.keys()):
        return cifar_models[name]()
    else:
        return timm.create_model(name, pretrained=pretrained, num_classes=data.utils.task_n_class[task])

#############################
# * Model preprocess args

def get_input_size_nd_norm(
        task: str, name: str, trained: bool = False
        ) -> tuple[int, tuple[int, int, int], tuple[int, int, int]]:
    if task == 'cifar10' and (name in list(cifar_models.keys())):
        return 32, (0.4914, 0.4822, 0.4465), (0.2023, 0.1994, 0.2010)
    else:
        model_cfg = timm.models.get_pretrained_cfg(name)
        input_size = model_cfg.input_size[-1]
        mean = model_cfg.mean
        std = model_cfg.std
        return input_size, mean, std

def get_transform(task: str, name: str) -> transforms.Compose:
    input_size, mean, std = get_input_size_nd_norm(task, name)
    return transforms.Compose([
        transforms.ToImage(),
        transforms.Resize(input_size),
        transforms.ToDtype(torch.float32, scale=True),
        transforms.Normalize(mean, std),
    ])

#############################
# * Model Prune
def reset_critical_neurons(model: nn.Module, remove_rate: float) -> nn.Module:
    layer_num = 0
    for module in model.modules():
        if layer_num < 2 and isinstance(module, nn.Conv2d):
            layer_num += 1
            prune.ln_structured(module, name="weight", amount=(1 - remove_rate), n=1, dim=0)
            insig_mask = 1 - module.weight_mask.detach().clone()
            module.register_buffer("insig_mask", insig_mask)
            with torch.no_grad():
                module.weight_mask.copy_(1 - module.weight_mask)
            prune.remove(module, "weight")
            weight = module.weight.data
            for i in range(weight.size(0)):
                if torch.all(module.insig_mask[i] == 0).item():
                    torch.nn.init.kaiming_normal_(weight[i].unsqueeze(0), mode='fan_out', nonlinearity='relu',
                                                  generator=torch.Generator(device='cuda').manual_seed(2025))
            def freeze_insig_grad(grad, mask=module.insig_mask):
                mask_expanded = mask.reshape(grad.shape)
                return grad * (1 - mask_expanded)
            module.weight.register_hook(freeze_insig_grad)
        elif isinstance(module, nn.Linear) or isinstance(module, nn.Conv2d) or isinstance(module, nn.BatchNorm2d):
            for param in module.parameters():
                param.requires_grad = False
            module.eval()
    return model

#############################
# * Model load

def load_cifar_model_weight(model: torch.nn.Module, ckpt_weight: str):
    try:
        model_states = torch.load(ckpt_weight, weights_only=True)['net']
    except KeyError:
        model_states = torch.load(ckpt_weight, weights_only=True)
    # ! relying on sorted keys
    model_param_keys_sorted = sorted(model.state_dict().keys())
    model_states_keys_sorted = sorted(model_states.keys())
    model_states = {model_param_keys_sorted[i]: model_states[model_states_keys_sorted[i]] 
                    for i in range(len(model_param_keys_sorted))}
    model.load_state_dict(model_states)
    return model

def load_model_weight(model: torch.nn.Module, task: str, ckpt_weight: str) -> torch.nn.Module:
    if task == 'cifar10':
        return load_cifar_model_weight(model, ckpt_weight)
    else:
        model_states = torch.load(ckpt_weight, weights_only=True)
        model.load_state_dict(model_states)
        return model

def load_model(task: str, name: str, ckpt_path: str = None, pretrained: bool = False, cuda: bool = True) -> torch.nn.Module:
    model: torch.nn.Module = get_baseline_model(task, name, pretrained)
    if ckpt_path:
        model = load_model_weight(model, task, ckpt_path)
        model.eval()
    if cuda:
        model.cuda()
    return model

def load_trained_model(task: str, model_name: str, ckpt: str = None
                       ) -> tuple[torch.nn.Module, int, tuple[int, int, int], tuple[int, int, int]]:
    weight = ckpt if ckpt else paths[task][model_name]
    model = load_model(task, model_name, weight)
    input_size, input_mean, input_std = get_input_size_nd_norm(task, model_name, trained=True)
    return model, input_size, input_mean, input_std

def load_infer_pipeline(model: torch.nn.Module, 
                        preprocess: Callable[[torch.Tensor], torch.Tensor]
                        ) -> Callable[[torch.Tensor], torch.Tensor]:
    def infer(x):
        with torch.no_grad():
            return model(preprocess(x))
    return infer

def wrap_with_resizer(model: torch.nn.Module, size: int):
    resizer = transforms.Resize(size)
    return torch.nn.Sequential(resizer, model)