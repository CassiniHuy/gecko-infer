import torch, timm, pathlib
from dataclasses import dataclass
from torch.hub import download_url_to_file


@dataclass
class PretrainInfo:
    model_name: str
    weight_path: str | None
    input_size: tuple[int, int] | int
    channels: int
    mean: tuple[float,float,float] | float
    std: tuple[float,float,float] | float


def load_default_pretrain_cfg(model_name: str, cache_dir: str = None):
    if cache_dir is None:
        cache_dir = timm.models._hub.get_cache_dir()
    cfg = timm.models.get_pretrained_cfg(model_name)
    if cfg is None:
        raise RuntimeError(f"Unknown Model ({model_name})")
    cfg = cfg.__dict__
    weight_url = cfg['url']
    if weight_url:
        weight_filepath = pathlib.Path(cache_dir, pathlib.Path(weight_url).name)
        if not weight_filepath.exists():
            print(f'Downloading {weight_url} to {weight_filepath} ...')
            download_url_to_file(weight_url, str(weight_filepath))
    else:
        weight_filepath = pathlib.Path(cache_dir, f"{cfg['architecture']}.{cfg['tag']}.pth")
        if not weight_filepath.exists():
            temp_m = timm.create_model(model_name, pretrained=True)
            torch.save(temp_m.state_dict(), weight_filepath)
            del temp_m
    cfg.pop('url')
    cfg['file'] = str(weight_filepath)
    return cfg

########### YAMNet
def load_yamnet_model():
    import qai_hub as hub
    from qai_hub_models.models.yamnet import Model
    torch_model = Model.from_pretrained()
    return torch_model

def load_yamnet_cfg():
    return PretrainInfo(
        model_name='yamnet',
        weight_path=None,
        input_size=(96, 64),
        channels=1,
        mean=1,
        std=1
    )
########### YAMNet


def create_model(model_name: str,
                 num_classes: int = None,
                 pretrained: bool | str | None = True,
                 cache_dir: str = None) -> tuple[torch.nn.Module, PretrainInfo]:
    ########### YAMNet
    if model_name == 'yamnet':
        model = load_yamnet_model()
        config = load_yamnet_cfg()
        model.eval()
        return model, config
    ########### YAMNet
    weight_path = None
    if pretrained is None:
        model = timm.create_model(model_name, num_classes=num_classes, pretrained=False)
    else:
        pretrain_cfg = load_default_pretrain_cfg(model_name, cache_dir)
        if isinstance(pretrained, str):
            pretrain_cfg['file'] = pretrained
        model = timm.create_model(model_name, num_classes=num_classes, 
                                  pretrained_cfg=pretrain_cfg, pretrained=True)
        weight_path = pretrain_cfg['file']
    config = PretrainInfo(model_name=model_name,
                            weight_path=weight_path,
                            input_size=model.default_cfg['input_size'][-2:],
                            channels=model.default_cfg['input_size'][0],
                            mean=model.default_cfg['mean'],
                            std=model.default_cfg['std'])
    model.eval()
    return model, config
