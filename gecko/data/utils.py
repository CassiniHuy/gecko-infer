import torch
import torch.utils.data as tudata

def subset_dataset(dataset: tudata.Dataset, ratio: float, random_seed: int | None | torch.Generator = None
                  ) -> tuple[tudata.Subset, tudata.Subset]:
    """Split a dataset into two subsets.

    Args:
        dataset (tudata.Dataset): Dataset to split.
        ratio (float): Ratio of the first subset.
        random_seed (int | Generator | None): Random seed for shuffling.

    Returns:
        (tudata.Subset, tudata.Subset): Two subsets.
    """
    assert 0 <= ratio <= 1, 'Ratio must be in (0, 1).'
    if random_seed is not None:
        generator = torch.Generator().manual_seed(random_seed) if isinstance(random_seed, int) else random_seed
    else:
        generator = None
    set1, set2 = tudata.random_split(dataset, [ratio, 1 - ratio], generator=generator)
    return set1, set2

def dataloader(dataset: tudata.Dataset, batch_size: int, 
               shuffle: bool, random_seed: int | None | torch.Generator = None, pin_memory: bool = True,
              ) -> tudata.DataLoader:
    """Create a dataloader for a dataset.

    Args:
        dataset (tudata.Dataset): Dataset to load.
        batch_size (int): Batch size.
        shuffle (bool): Whether to shuffle the data.
        random_seed (int | None | Generator): Random seed for shuffling.
        pin_memory (bool): Whether to pin memory. Default: True.

    Returns:
        tudata.DataLoader: Dataloader.
    """
    if random_seed is not None:
        generator = torch.Generator().manual_seed(random_seed) if isinstance(random_seed, int) else random_seed
    else:
        generator = None
    return tudata.DataLoader(dataset, batch_size=batch_size, 
                             shuffle=shuffle, generator=generator, pin_memory=pin_memory)


task_n_class = {
    'cifar10': 10,
    'cifar100': 100,
    'stl10': 10,
    'mnist': 10,
    'oxfordiiitpet': 37,
    'caltech101': 101,
    'imagenet': 1000,
    'eurosat': 10,
    'bloodmnist': 8,
    'organsmnist': 11,
    'pathmnist': 9,
    'pneumoniamnist': 2,
    'dermamnist': 7,
    'breastmnist': 2,
    'fsdd': 10,
}

task_image_size = {
    'cifar10': 32,
    'cifar100': 32,
    'stl10': 96,
    'mnist': 28,
    'oxfordiiitpet': 224,
    'caltech101': 224,
    'imagenet': 224,
    'eurosat': 64,
    'bloodmnist': 128,
    'organsmnist': 128,
    'pathmnist': 128,
    'pneumoniamnist': 128,
    'dermamnist': 128,
    'breastmnist': 128,
    'fsdd': 224,
}

task_in_channels = {
    'cifar10': 3,
    'cifar100': 3,
    'stl10': 3,
    'mnist': 1,
    'oxfordiiitpet': 3,
    'caltech101': 3,
    'imagenet': 3,
    'eurosat': 3,
    'bloodmnist': 3,
    'organsmnist': 1,
    'pathmnist': 3,
    'pneumoniamnist': 1,
    'dermamnist': 3,
    'breastmnist': 1,
    'fsdd': 1,
}