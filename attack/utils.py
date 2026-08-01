import torch
import numpy as np
import torchvision.transforms.v2 as transforms
from art.estimators.classification import PyTorchClassifier
from typing import Callable
import gecko

# * data loader
def load_data_as_np(dataset: torch.utils.data.Dataset, num: int = None, load_batch: int = 256) -> tuple[np.ndarray, np.ndarray]:
    if num is not None:
        num = min(num, len(dataset))
    else:
        num = len(dataset)
    dataloader = gecko.data.utils.dataloader(dataset, batch_size=load_batch, shuffle=True)
    data_chunks = list()
    for image_batch, target_batch in dataloader:
        data_chunks.append((image_batch.numpy() / 255 , target_batch.numpy()))
        if num / load_batch <= len(data_chunks):
            break
    data = np.concatenate([chunk[0] for chunk in data_chunks], axis=0)
    targets = np.concatenate([chunk[1] for chunk in data_chunks], axis=0)
    return data, targets


# * art model wrapper
input_scale = transforms.ToDtype(torch.float32, scale=True)

def get_art_model_wrapper(model: torch.nn.Module, 
                          input_size: int, 
                          input_channels: int, 
                          input_mean: tuple | float, 
                          input_std: tuple | float, 
                          num_classes: int,
                          lr: float = None) -> PyTorchClassifier:
    '''
    Get ART warpped model. Note that the wrapper receives scaled (values in [0, 1]) but unnormalized input.
    Use logits = model_wrapper.predict(batch_scaled_input, training_mode=False, batch_size=BATCH_SIZE) to eval.
    '''
    if lr is not None:
        optimizer = torch.optim.AdamW(model.parameters(), lr=lr)
    else:
        optimizer = None
    classifier = PyTorchClassifier(
        model=model,
        loss=torch.nn.CrossEntropyLoss(),
        input_shape=(input_channels, input_size, input_size),
        nb_classes=num_classes,
        preprocessing=(input_mean, input_std),
        channels_first=True,
        optimizer=optimizer
    )
    return classifier

def get_infer_callable(model_wrapper: PyTorchClassifier, cuda: bool = True) -> Callable[[torch.Tensor], torch.Tensor]:
    if cuda:
        model_wrapper.model.cuda()
    def infer(x: torch.Tensor) -> torch.Tensor:
        x = input_scale(x)
        x = model_wrapper.predict(x.cpu(), training_mode=False, batch_size=x.shape[0])
        x = torch.tensor(x)
        return x
    return infer